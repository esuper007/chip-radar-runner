"""Everything a viewer can open, in a real browser: python acceptance/page.py <results folder> [--quick] [--all]

  stocks   every stock of every market is opened and read: figures, labels, reasons and what to do with it have to follow from the data
  choices  every version, size and frequency, on a computer and on a phone, light and dark: no error, no text running out of the
           page, and the sentences and tables say what the data say
--quick opens only the stocks that are ranked or held; --all also repeats the stocks with every version of the rule.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
MARKETS = ("tw", "us", "cn", "hk", "jp")
bad: dict[str, list] = {}
done = {"stocks": 0, "screens": 0, "labels": 0}


def fail(what: str, detail: str = "") -> None:
    bad.setdefault(what, []).append(detail)


def serve(folder: Path) -> int:
    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=str(folder)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s.server_address[1]


def site(dist: Path, page: Path) -> Path:
    d = Path(tempfile.mkdtemp(prefix="page_"))
    shutil.copy(page, d / "index.html")
    (d / "data").mkdir()
    for m in (*MARKETS, "mix"):
        if (dist / m).exists():
            os.symlink((dist / m).resolve(), d / "data" / m)
    (d / "data" / "_sync.json").write_text('{"synced_at":"2026-12-31T23:00:00Z"}')
    return d


def browser(p):
    for exe in (None, "/usr/bin/google-chrome", "/usr/bin/chromium"):
        try:
            return p.chromium.launch(**({"executable_path": exe} if exe else {}), args=["--no-sandbox", "--disable-background-networking"])
        except Exception:
            continue
    raise SystemExit("no browser")


def tab(b, port: int, w: int, h: int, phone=False, dark=False, prefs=None, market="mix"):
    cx = b.new_context(viewport={"width": w, "height": h}, is_mobile=phone, has_touch=phone, color_scheme="dark" if dark else "light")
    cx.route(re.compile(r"^https://"), lambda r: r.abort())
    pg = cx.new_page()
    errs: list = []
    pg.on("pageerror", lambda e: errs.append(str(e)[:200]))
    pg.on("console", lambda m: errs.append(m.text[:200]) if m.type == "error" and "ERR_" not in m.text and "favicon" not in m.text else None)
    pg.add_init_script("try{localStorage.setItem('prefs2',%s);localStorage.setItem('market','%s')}catch(e){}" % (json.dumps(json.dumps({"v": 3, **(prefs or {})})), market))
    pg.goto(f"http://127.0.0.1:{port}/index.html")
    pg.wait_for_function("document.querySelectorAll('.panel:not([hidden])').length>0 && !/載入中/.test(document.getElementById('asof').textContent)", timeout=60000)
    return cx, pg, errs


BROKEN = re.compile(r"undefined|NaN|\bnull\b|Infinity(?! [A-Z])|\[object|�|−−|\+-|--%")


def look(pg, errs, where: str, phone: bool) -> str:
    """What every screen has to satisfy, whatever it shows."""
    done["screens"] += 1
    t = pg.inner_text("#main")
    if m := BROKEN.search(t):
        fail("broken text", f"{where}: {t[max(0, m.start() - 30):m.end() + 20]!r}")
    if errs:
        fail("error in the browser", f"{where}: {errs[:2]}")
        errs.clear()
    W = pg.viewport_size["width"]                                      # not innerWidth: a phone zooms out to fit a page that is too wide
    if pg.evaluate("document.documentElement.scrollWidth") > W + 1:
        fail("page is wider than the screen", where)
    out = pg.evaluate("""W=>{const o=[];for(const e of document.querySelectorAll('.panel:not([hidden]) *')){const r=e.getBoundingClientRect();if(!r.width||!r.height||r.right<=W+2)continue;
      let q=e,ok=false;while(q=q.parentElement){const s=getComputedStyle(q).overflowX;if(s==='auto'||s==='scroll'||s==='hidden'){ok=true;break}}if(!ok&&!e.closest('svg'))o.push(e.tagName+'.'+e.className+' '+(e.innerText||'').slice(0,30))}return o.slice(0,3)}""", W)
    if out:
        fail("something sticks out of the page", f"{where}: {out}")
    return t


def pct(x, d=1):
    v = round(x * 100 + 0.0, 12)
    s = f"{abs(v) + 1e-9:,.{d}f}"
    if abs(abs(v) * 10 ** d % 1 - .5) < 1e-6:
        HALF.add(("-" if v < 0 else "") + s + "%")
    return ("-" if v < 0 and float(s.replace(',', '')) else "") + s + "%"


def has(t: str, want: str, what: str, where: str) -> None:
    near = {want}
    if m := re.search(r"([+-]?)([\d,]+\.\d)%$", want):                # 24.35% may be shown as 24.3% or 24.4%: the data file is already rounded
        near |= {f"{want[:m.start()]}{m[1]}{float(m[2].replace(',', '')) + q:,.1f}%" for q in ((-.1, .1) if AT_HALF(want) else ())}
    if not any(x in t for x in near):
        fail(what, f"{where}: {want}")


HALF: set = set()


def AT_HALF(s: str) -> bool:
    return s.lstrip("+") in HALF


def market_page(pg, t: str, s: dict, ver: str, key: str, where: str) -> None:
    v = s["v"][ver]
    b, f = v["book"][key], v["perf"][key]["full"]
    for k in ("ann", "ann_b"):
        has(t, pct(f[k]), f"results: {k}", where)
    for k in ("mdd", "mdd_b", "rdd", "rdd_w"):
        has(t, pct(-f[k]), f"results: {k}", where)
    rows = pg.evaluate("[...document.querySelectorAll('#holdBody>table.hm tbody tr')].map(r=>[r.dataset.c,r.querySelector('.pill')?.innerText,r.querySelector('td.t')?.innerText])")
    held = {h["c"]: h for h in b["held"]}
    if b.get("core"):
        held[b["core"]["c"]] = b["core"]
    if {r[0] for r in rows} != set(held):
        fail("list of holdings", where)
    for c, pill, tot in rows:
        h = held.get(c, {})
        if h is b.get("core"):
            continue
        sell = h["s"] == "sell"
        if sell != ("賣" in (pill or "") and "可能" not in pill) or (h["s"] == "keep" and not h.get("to") and pill != "續抱"):
            fail("state of a holding", f"{where} {c}: {pill} / {h['s']}")
    wait = pg.evaluate("[...document.querySelectorAll('#buyBody tbody tr')].map(r=>r.dataset.c)")
    if wait != b["wait"]:
        fail("waiting list", where)
    n = len(b["held"]) + bool(b.get("core"))
    has(t, f"持股名單 {n} 檔", "number of holdings", where)
    sells = [h for h in b["held"] if h["s"] == "sell"]
    top = pg.inner_text(".ans").replace("\n", "")
    act = bool(sells or b["buys"] or any(h.get("to") for h in b["held"]) or (b.get("core") or {}).get("do"))
    if not act and re.search(r"[買賣] \d+ 檔|減碼", top):
        fail("headline asks for orders that do not exist", f"{where}: {top}")
    if act and "不用動" in top:
        fail("headline says nothing to do although there are orders", f"{where}: {top}")
    avoid = pg.evaluate("[...document.querySelectorAll('#avoidBody button')].map(r=>r.dataset.open)")
    if avoid != v["avoid"]:
        fail("list to avoid", where)
    years = [y for y in v["perf"][key]["years"] if y.get("b") is not None]
    lag = sum(y["p"] < y["b"] for y in years)
    has(t, f"{len(years)} 年中有 {lag} 年輸給" if lag else f"回測的 {len(years)} 年都贏過", "years behind the fund", where)
    has(t, f"今天有 {v['n_pass']} 檔過關", "number that passes", where)


def claims(t: str, s: dict, ver: str, where: str) -> None:
    """Sentences that say what the results mean have to agree with the results."""
    v, facts = s["v"], {f["k"]: f for f in s["study"].get("facts") or []}
    f = lambda k, key, q: v[k]["perf"][key]["full"][q]
    keys = [k for k in v[ver]["perf"]]
    gap = [f(ver, k, "ann") - f("calm" if ver == "rev" else "rev", k, "ann") for k in keys] if {"rev", "calm"} <= set(v) and ver in ("rev", "calm") else []
    note = v[ver].get("note") or ""
    for said, true in (("報酬較高", gap and min(gap) > 0), ("報酬較低", gap and max(gap) < 0), ("落後指數時也落後較多", gap and all(f("rev", k, "rdd") < f("calm", k, "rdd") for k in keys)),
                       ("不會大幅落後", gap and all(f("rev", k, "rdd") < f("calm", k, "rdd") for k in keys)), ("搭配 20 檔落後更少", all(f(ver, a + "20", "rdd") > f(ver, a + "10", "rdd") for a in "MQ")),
                       ("報酬在兩者之間", ver == "both" and all(f("calm", k, "ann") < f("both", k, "ann") < f("rev", k, "ann") for k in keys)), ("比積極少", ver == "both" and all(f("both", k, "rdd") > f("rev", k, "rdd") for k in keys))):
        if said in note and not true:
            fail("a sentence about a version is not true", f"{where}: {said}")
    worth = lambda k: k in facts and facts[k]["x"] > 0 and (facts[k]["t"] or 0) > 2
    for said, true in (("台股最有效的籌碼數據", worth("small_chg_13w") and all(x["x"] <= facts["small_chg_13w"]["x"] for k, x in facts.items() if not re.match("x_|rev_|vol_", k))),
                       ("追高，後來通常比較差", worth("ret_20")), ("股價後來通常比較弱", worth("margin_chg_20")), ("波動低的股票單獨看沒有比較會漲", facts.get("vol_60", {}).get("x", 1) <= 0),
                       ):
        if (said in t or said in json.dumps(s["gates"], ensure_ascii=False)) and not true:
            fail("a sentence about a fact is not true", f"{where}: {said}")


def facts_table(pg, s: dict, where: str) -> None:
    """成績與依據: every line of the table of single facts."""
    rows = pg.evaluate("[...document.querySelectorAll('#proofBody details table tbody tr')].map(r=>[...r.cells].map(c=>c.innerText.trim())).filter(r=>r.length===7)")
    got = {r[0]: r for r in rows}
    sg = lambda x: "—" if x is None else ("+" if round(x * 100, 1) > 0 else "") + pct(x)
    for f in s["study"].get("facts") or []:
        r = got.get(f["label"])
        if not r:
            fail("single facts: line is missing", f"{where}: {f['label']}")
            continue
        t = "—" if f["t"] is None else f"{f['t']:.1f}"
        near = {t} if f["t"] is None else {t, f"{f['t'] + .005:.1f}", f"{f['t'] - .005:.1f}"}
        if r[3] != f"{f['pos']}／{f['years']}" or r[4].replace("-0.0", "0.0") not in {x.replace("-0.0", "0.0") for x in near} or not {r[2]} & {sg(f["x"] + q) for q in (0, 5e-5, -5e-5)} or not {r[5]} & {sg(None if f["oos"] is None else f["oos"] + q) for q in (0, 5e-5, -5e-5)}:
            fail("single facts: figures", f"{where}: {r}")


OWN = {"buy": ("買進", "偏強"), "sell": ("賣出", "轉弱"), "hold": ("續抱，不加碼",), "doubt": ("觀望",), "fail": (), "none": ()}


def own_page(pg, errs, dist: Path, m: str, s: dict, every: bool, phone: bool) -> None:
    """個股最佳化: the evidence and every stock's advice."""
    d = json.loads((dist / m / "own.js").read_text())
    name = {"tw": "台股", "us": "美股", "cn": "陸股"}[m]
    if m != "tw":
        pg.wait_for_selector(f"#ownSeg [data-k={m}]")
        pg.click(f"#ownSeg [data-k={m}]")
    pg.wait_for_function("n=>document.querySelector('#ownProofNote')?.innerText.startsWith(n)", arg=name, timeout=60000)
    pg.evaluate("()=>{const b=document.createElement('button');b.id='accOwn';b.style.display='none';document.body.append(b)}")
    pg.evaluate("document.querySelectorAll('details').forEach(d=>d.open=true)")
    where = f"single stocks {m}"
    t, x, e = look(pg, errs, where, phone), d.get("tested"), d["evidence"]
    if x and x.get("past") is not None:
        for k, w in (("past", f"{x['past']:+.1f}%"), ("next", f"{x['next']:+.1f}%"), ("plus", f"隔年只有 {x['plus']}% 的股票"), ("rules", f"每檔試 {x['rules']} 種規則")):
            if w.replace("+0.0", "0.0").replace("-0.0", "0.0") not in t.replace("+0.0", "0.0").replace("-0.0", "0.0"):
                fail(f"single stocks: {k}", f"{where}: {w}")
        f = next(iter(s["v"].values()))["perf"]["M10"]["full"]
        if ("沒有贏過原本的全市場規則" in t) != (x["next"] < (f["ann"] - f["ann_b"]) * 100):
            fail("single stocks: who won", where)
        if "ic_own" in x and ("都幾乎沒有預測力" in t) != (max(abs(x["ic_own"]), abs(x["ic_peers"])) < .03):
            fail("single stocks: worth of the scores", where)
    else:
        if "還沒有結果" not in t:
            fail("single stocks: test without results", where)
    gap = [None if not (q := e.get(k, {}).get("60")) or None in (q.get("buy"), q.get("sell")) else q["buy"] - q["sell"] for k in ("pass", "fail")]
    if x and None not in gap and ("以後也比較準。" in t) != (gap[0] > gap[1] + .005):
        fail("single stocks: what passing is worth", f"{where}: {gap}")
    codes = list(d["rows"])
    for c in codes if every else codes[::max(1, len(codes) // 60)]:
        pg.evaluate("([c,m])=>{const b=document.getElementById('accOwn');b.dataset.own=c;b.dataset.m=m;b.click()}", [c, m])
        pg.wait_for_function("c=>document.querySelector('#ownBody>p')?.innerText.startsWith(c)", arg=c)
        t, st = pg.inner_text("#ownBody"), d["rows"][c][0]
        done["labels"] += 1
        pill = pg.inner_text("#ownBody .pill")
        if BROKEN.search(t) or (OWN[st] and not any(w in pill for w in OWN[st])) or (not OWN[st] and any(w in pill for w in ("買進", "賣出", "續抱"))):
            fail("single stocks: advice", f"{where} {c}: {st} / {pill}")


def mix_page(t: str, x: dict, k: str, where: str) -> None:
    f = x["v"][k]["full"]
    for q in ("ann", "ann_b"):
        has(t, pct(f[q]), f"three markets: {q}", where)
    for q in ("mdd", "mdd_b", "rdd", "rdd_w"):
        has(t, pct(-f[q]), f"three markets: {q}", where)
    w = x["v"][k]["now"]["w"]
    if abs(sum(w.values()) - 1) > .002:
        fail("three markets: shares do not add up", where)
    for y in x["v"][k]["years"]:
        d = y["p"] - y["b"]
        has(t, ("+" if round(d * 100, 1) > 0 else "") + pct(d), "three markets: difference of a year", f"{where} {y['y']}")


def main() -> None:
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    quick, every = "--quick" in sys.argv, "--all" in sys.argv
    dist = Path(a[0])
    page = Path(a[1]) if len(a) > 1 else HERE.parent / "dashboard" / "index.html"
    folder = site(dist, page)
    port = serve(folder)
    only = next((x.split("=")[1] for x in sys.argv if x.startswith("--only=")), None)
    sums = {m: json.loads((dist / m / "summary.js").read_text()) for m in MARKETS if (dist / m / "summary.js").exists()}
    mix = json.loads((dist / "mix" / "summary.js").read_text()) if (dist / "mix" / "summary.js").exists() else None
    if only:
        sums, mix = {m: s for m, s in sums.items() if m == only}, mix if only == "mix" else None
    js = (HERE / "page.js").read_text()
    with sync_playwright() as p:
        b = browser(p)
        # --- every choice
        first = next(iter(mix["v"])).split("|")[0] if mix else None
        for w, h, phone, dark in ((1280, 900, False, False), (390, 844, True, True)):
            if mix:
                for k in mix["v"]:
                    ver, key, sp = k.split("|")
                    cx, pg, errs = tab(b, port, w, h, phone, dark, {"ver": {"tw": ver}, "freq": key[0], "n": key[1:], "split": sp})
                    pg.evaluate("document.querySelectorAll('details').forEach(d=>d.open=true)")
                    where = f"three markets {k} {w}px"
                    mix_page(look(pg, errs, where, phone), mix, k, where)
                    cx.close()
            for m, s in sums.items():
                for ver in s.get("v") or [None]:
                    for key in (("M10", "M20", "Q10", "Q20") if ver else ("M10",)):
                        cx, pg, errs = tab(b, port, w, h, phone, dark, {"ver": {m: ver} if ver else {}, "freq": key[0], "n": key[1:]}, m)
                        pg.wait_for_timeout(150)
                        pg.wait_for_function("document.querySelector('#holdBody tr,#listBody tr')!==null", timeout=60000)
                        pg.evaluate("document.querySelectorAll('details').forEach(d=>d.open=true)")
                        where = f"{m} {ver} {key} {w}px"
                        t = look(pg, errs, where, phone)
                        if ver:
                            market_page(pg, t, s, ver, key, where)
                            claims(t, s, ver, where)
                            facts_table(pg, s, where)
                        cx.close()
                if (dist / m / "own.js").exists():
                    cx, pg, errs = tab(b, port, w, h, phone, dark, market="own")
                    own_page(pg, errs, dist, m, s, every, phone)
                    cx.close()
        # --- every stock
        for m, s in sums.items():
            for ver in (list(s.get("v") or [None]) if every else list(s.get("v") or [None])[:1]):
                for key in ("M10",):
                    cx, pg, errs = tab(b, port, 1280, 900, prefs={"ver": {m: ver} if ver else {}, "freq": key[0], "n": key[1:]}, market=m)
                    pg.wait_for_function("document.querySelector('#holdBody tr,#listBody tr')!==null", timeout=60000)
                    codes = None
                    if quick:
                        rows = json.loads((dist / m / "screen.js").read_text())["rows"]
                        codes = [r["c"] for i, r in enumerate(rows) if (r["ok"] and (i % 4 == 0 or m == "tw")) or i % 40 == 0]
                    pg.set_default_timeout(0)
                    r = pg.evaluate(f"async a=>await ({js})(a)", {"market": m, "codes": codes, "ver": ver, "key": key})
                    done["stocks"] += r["seen"]["n"]
                    done["labels"] += r["seen"]["labels"]
                    for k, x in r["bad"].items():
                        bad.setdefault(f"stock: {k}", []).extend([f"{m} {ver}: {z}" for z in x["some"]] + [""] * (x["n"] - len(x["some"])))
                    if errs:
                        fail("error in the browser", f"{m} stocks: {errs[:2]}")
                    cx.close()
        b.close()
    shutil.rmtree(folder)
    for k, x in sorted(bad.items()):
        print(f"FAIL  page  {k}  {len(x)}" + ("  " + " || ".join(z for z in x[:3] if z) if "--show" in sys.argv else ""))
    print(f"page: {done['stocks']} stocks opened, {done['labels']} labels read, {done['screens']} screens, {len(bad)} kinds of errors")
    sys.exit(min(len(bad), 99))


if __name__ == "__main__":
    main()
