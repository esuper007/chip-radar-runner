"""Helper of the scheduled task that keeps the dashboard page up to date. Runs in the task's own workspace.

  python3 scripts/sync.py refresh [--all]                  start the daily job of every market whose results are old, wait up to 8 minutes
  python3 scripts/sync.py wait                             wait another 8 minutes
  python3 scripts/sync.py collect OUT PREV                 copy the published results to OUT/data, list the files that changed since
                                                           PREV (= data/_sync.json of the page, "-" if there is none)
  python3 scripts/sync.py remind OUT WATCH PREFS STATE     text of the reminder; the new state is written to OUT/state.json
                                                           (WATCH, PREFS, STATE: json files or "-")

Exit code 3 = nothing to do, 4 = jobs still running. Needs `gh` with access to both repositories. Nothing here prints prices or holdings of others.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUNNER, DATA = "esuper007/chip-radar-runner", "esuper007/chip-radar"
MARKETS = {"tw": "台股", "us": "美股", "cn": "陸股", "hk": "港股", "jp": "日股"}
# UTC offset, and the local hour from which the day's chip data is published
READY = {"tw": (8, 21.75), "us": (-5, 18.5), "cn": (8, 18.0), "hk": (8, 18.5), "jp": (9, 18.0)}


def gh(*a, check=True) -> str:
    r = subprocess.run(["gh", *a], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def expected(m: str) -> dt.date:
    """Latest weekday whose data should be out. Exchange holidays are not known here: the job then simply finds nothing new."""
    off, hour = READY[m]
    now = utcnow() + dt.timedelta(hours=off)
    d = now.date() if now.hour + now.minute / 60 >= hour else now.date() - dt.timedelta(days=1)
    while d.weekday() > 4:
        d -= dt.timedelta(days=1)
    return d


def fetch_dist() -> Path:
    d = Path(tempfile.mkdtemp())
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "dist", f"https://github.com/{DATA}", str(d)], check=True)
    return d


def asof(d: Path, m: str) -> str:
    p = d / m / "summary.js"
    return json.loads(p.read_text())["asof"] if p.exists() else ""


def runs() -> list[dict]:
    r = json.loads(gh("api", f"repos/{RUNNER}/actions/workflows/market-daily.yml/runs?per_page=40"))["workflow_runs"]
    return [{"id": x["id"], "m": x["display_title"].split()[-1], "status": x["status"], "ok": x["conclusion"] == "success", "at": x["created_at"]} for x in r]


def ready_at(m: str, d: dt.date) -> str:
    """UTC time from which a run can have seen the data of day d."""
    off, hour = READY[m]
    return (dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=hour - off)).strftime("%Y-%m-%dT%H:%M:%SZ")


def stale(m: str, have: str, mine: list[dict]) -> bool:
    """Is a new run worth it? Not when the day is there, nor when a run after the data was due found nothing newer
    less than six hours ago: a holiday, or a source that is late."""
    day = expected(m)
    if have >= str(day):
        return False
    since = max(ready_at(m, day), (utcnow() - dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return not any(x["ok"] and x["at"] >= since for x in mine)


def refresh(force: bool) -> None:
    d = fetch_dist()
    have = {m: asof(d, m) for m in MARKETS}
    log = runs()
    old = []
    for m in MARKETS:
        mine = [x for x in log if x["m"] == m]
        if not force and not stale(m, have[m], mine):
            continue
        if not any(x["status"] != "completed" for x in mine):
            gh("api", "-X", "POST", f"repos/{RUNNER}/actions/workflows/market-daily.yml/dispatches", "-f", "ref=main", "-f", f"inputs[market]={m}")
            time.sleep(1)
        old.append(m)
    print("資料日", have, "更新中", old or "無")
    if not old:
        sys.exit(3)
    time.sleep(15)
    wait(8)


def wait(minutes: float) -> None:
    """Exit code 4 = still running, call again."""
    end = time.time() + minutes * 60
    while True:
        r = runs()
        left = [x["m"] for x in r if x["status"] != "completed"]
        if not left:
            break
        if time.time() > end:
            print("還在跑", left)
            sys.exit(4)
        time.sleep(20)
    d = fetch_dist()
    since = (utcnow() - dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    print("更新後資料日", {m: asof(d, m) for m in MARKETS}, "近兩小時失敗的工作", [x["m"] for x in r if x["at"] >= since and not x["ok"]] or "無")


def collect(out: Path, prev: str) -> None:
    d = fetch_dist()
    old = json.loads(Path(prev).read_text()).get("files", {}) if prev != "-" else {}
    data = out / "data"
    shutil.rmtree(data, ignore_errors=True)
    files, asofs = {}, {}
    for m in [*MARKETS, "mix"]:                             # mix = the three markets as one portfolio
        for f in sorted((d / m).glob("*.js")):
            json.loads(f.read_text())                       # must be valid JSON: the page cannot read anything else
            t = data / m / f.name
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, t)
            files[f"data/{m}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
        if m in MARKETS:
            asofs[m] = asof(d, m)
    changed = [k for k, v in files.items() if old.get(k) != v]
    gone = [k for k in old if k not in files]
    (data / "_sync.json").write_text(json.dumps({"synced_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "asof": asofs, "files": files}))
    if not changed and not gone:
        print("沒有變動", asofs)
        sys.exit(3)
    up = changed + ["data/_sync.json"]
    print(json.dumps({"asof": asofs, "files": [{"as": k, "path": str((out / k).resolve())} for k in up], "remove": gone}, ensure_ascii=False))


def load(p: str) -> dict:
    if p == "-" or not Path(p).exists():
        return {}
    x = json.loads(Path(p).read_text() or "{}")
    return x.get("data", x) if isinstance(x, dict) else {}


def remind(out: Path, watch: str, prefs: str, state: str) -> None:
    items, pref, seen = load(watch).get("items", []), load(prefs), load(state)
    freq = pref.get("freq") if pref.get("freq") in ("M", "Q") else "M"
    size = pref.get("n") if pref.get("v", 0) >= 3 and pref.get("n") in ("20", "10") else "10"      # as on the page
    msg, new = [], {"markets": {}}
    for m, name in MARKETS.items():
        s = json.loads((out / "data" / m / "summary.js").read_text())
        was = seen.get("markets", {}).get(m, {})
        cur = {"asof": s["asof"], "own": {}, "data": [x["name"] for x in s["alerts"].get("data", [])]}
        mine = [x["c"] for x in items if x.get("m") == m]
        lines = []
        late = (expected(m) - dt.date.fromisoformat(s["asof"])).days
        cur["late"] = late > 4
        if cur["late"] and not was.get("late"):
            lines.append(f"資料停在 {s['asof']}，已經 {late} 天沒有更新（連假期間屬正常）")
        for x in cur["data"]:
            if x not in was.get("data", []):
                lines.append(f"資料檢查需要注意：{x}")
        if "v" in s:
            vk = (pref.get("ver") or {}).get(m)
            vk = vk if vk in s["v"] else next(iter(s["v"]))
            rows = {r["c"]: r for r in json.loads((out / "data" / m / "screen.js").read_text())["rows"]}
            nm = lambda c, n: c if m == "us" else f"{n} {c}"
            b, R = s["v"][vk]["book"][freq + size], s["rule"]
            if s["asof"] != was.get("asof"):
                sell = [h for h in b["held"] if h["s"] == "sell"]
                if sell or b["buys"]:
                    lines.append(f"模型下一個交易日收盤：賣 {'、'.join(nm(h['c'], h['n']) for h in sell) or '無'}；買 {'、'.join(nm(h['c'], h['n']) for h in b['buys']) or '無'}")
                trim = [h for h in b["held"] if h.get("to")]
                if trim:
                    lines.append("模型下一個交易日收盤減碼：" + "、".join(f"{nm(h['c'], h['n'])} 從 {h['w']:.1%} 減到 {h['to']:.1%}" for h in trim))
                k = b.get("core") or {}
                if k.get("do"):
                    lines.append(f"{nm(k['c'], k['n'])} 目前 {k['w']:.0%}，指數約 {k['k']:.0%}：" + ("賣掉多的部分" if k["do"] == "sell" else "換股剩下的錢拿來補買"))
                left = (dt.date.fromisoformat(b["next"]) - dt.date.fromisoformat(s["asof"])).days
                if 0 < left <= 4 and was.get("next") != b["next"]:
                    lines.append(f"{b['next']} 是調整日，當天收盤後看新名單")
                    cur["next"] = b["next"]
                else:
                    cur["next"] = was.get("next")
            else:
                cur["next"] = was.get("next")
            waiting = []
            for c in mine:
                if c == (R.get("core") or {}).get("c"):                          # always held at index weight, whatever its total
                    continue
                r = rows.get(c)
                k = (r or {}).get("k", {}).get(vk, [None])[0]
                st = "none" if k is None else "keep" if k >= 100 - R["keep"] else "wait" if k >= 100 - R["exit"] else "out"
                cur["own"][c] = st
                if st == "wait" and b["today"] and s["asof"] != was.get("asof"):
                    waiting.append(f"{nm(c, r['n'])}（總分 {k}）")
                if st == "out" and was.get("own", {}).get(c) != "out":          # a dip out of the top 15% needs no action before the next adjustment day
                    gs = [(s["gates"][g], r["g"].get(g)) for g in s["v"][vk]["gates"] if s["gates"][g].get("need", True)]
                    bad = [q["name"] for q, x in gs if (x < q.get("floor", R["pass"]) if x is not None else not q.get("free"))]
                    lines.append(f"你的股票 {nm(c, r['n'])}：總分 {k}，跌破 {100 - R['exit']}，持有的話該換掉{'（沒過：' + '、'.join(bad) + '）' if bad else ''}")
            if waiting:
                lines.append(f"今天是調整日，你的股票掉出前 {R['keep']}%、持有的話這次換掉：{'、'.join(waiting)}")
        new["markets"][m] = cur
        if lines:
            msg += [f"【{name}】資料日 {s['asof']}"] + ["・" + x for x in lines]
    Path(out / "state.json").write_text(json.dumps(new, ensure_ascii=False))
    print("\n".join(msg) if msg else "沒有新提醒")
    if not msg:
        sys.exit(3)


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "refresh":
        refresh("--all" in a)
    elif c == "wait":
        wait(8)
    elif c == "collect":
        collect(Path(a[0]), a[1])
    elif c == "remind":
        remind(Path(a[0]), *a[1:4])
