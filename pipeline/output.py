"""Write the page's data files to dist/<market>/ (plain JSON with a .js extension, fetched by the page).

  summary.js     the rule, its results, today's buy list, the model portfolio, market chip series, data checks
  screen.js      one row per stock: gates, totals, verdict inputs, raw chip facts
  series_<n>.js  per-stock history for the charts (daily price and total, weekly chip facts), sharded by code
  own.js         the variables that suit each stock, whether that had worked, and what they say today (pipeline/own.py)
  nav.json       daily value of every version of the rule, the fund and the exchange rates: input of pipeline/mix.py, not for the page
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import gates as G
from . import history
from .factors import FactorSet
from .strategy import CORE_BAND, KIN_CORR, KIN_DAYS, pct_rank

DIST = Path("dist")
SHARDS = 8
SERIES_DAYS = 130
HALT_DAYS = 25          # a stock without a trade for longer is no longer shown

# chip facts shown for reference only: they are not part of the rule (label, unit, decimals, factor -> shown value)
REFERENCE = {
    "tw": [("foreign_net_60", "外資 60 日買賣超占股本", "%", 2, 0.01), ("trust_net_60", "投信 60 日買賣超占股本", "%", 2, 0.01), ("foreign_net_20", "外資 20 日買賣超占股本", "%", 2, 0.01), ("trust_net_20", "投信 20 日買賣超占股本", "%", 2, 0.01), ("foreign_ratio", "外資持股比率", "%", 1, 1),
           ("foreign_ratio_chg_60", "外資持股比率 60 日變化", "百分點", 2, 1),
           ("margin_use", "融資使用率", "%", 1, 1), ("margin_chg_20", "融資餘額 20 日變化", "%", 1, 1), ("daytrade_ratio_20", "當沖占成交量", "%", 1, 1),
           ("sbl_ratio", "借券賣出餘額占股本", "%", 2, 1), ("big400_pct", "400 張以上大戶持股", "%", 1, 1), ("big400_chg_4w", "400 張以上大戶持股 4 週變化", "百分點", 2, 1),
           ("big1000_chg_13w", "千張大戶持股一季變化", "百分點", 2, 1), ("insider_pledge_ratio", "董監質押比率", "%", 1, 1)],
    "us": [("inst_own_pct", "13F 機構持股", "%", 1, 1), ("short_interest_pct", "空單占流通股數", "%", 1, 1), ("short_interest_dtc", "空單回補天數", "天", 1, 1),
           ("short_vol_ratio_20", "放空量占成交量", "%", 1, 1), ("ftd_pct_20", "交割失敗占股本", "%", 3, 1), ("insider_buyers_90", "90 日內買進的內部人", "人", 0, 1),
           ("insider_net_buy_90", "內部人 90 日淨買", "", 2, 1)],
    "cn": [("margin_amt_ratio", "融資餘額是日均成交額的幾倍", "倍", 1, 1), ("short_qty_chg_20", "融券餘量 20 日變化", "%", 0, 1),
           ("north_pct", "陸股通持股", "%", 2, 1), ("lhb_inst_60", "龍虎榜機構 60 日淨買（日均成交額的倍數）", "倍", 2, 1),
           ("insider_net_chg", "大股東與董監半年增減持", "%", 2, 1), ("short_dtc", "融券回補天數", "天", 2, 1)],
    "hk": [("south_pct", "港股通（南向）持股", "%", 2, 1), ("south_chg_5", "南向持股 5 日變化", "百分點", 2, 1), ("south_chg_20", "南向持股 20 日變化", "百分點", 2, 1),
           ("short_sell_ratio_20", "沽空占成交量（20 日）", "%", 1, 1), ("short_pos_value_ratio", "淡倉市值是日均成交額的幾倍", "倍", 1, 1), ("short_pos_chg_4w", "淡倉 4 週變化", "%", 1, 1)],
    "jp": [("short_pos_pct", "大口空賣餘額合計", "%", 2, 1), ("short_pos_chg_20", "大口空賣 20 日變化", "百分點", 2, 1), ("short_reporters", "申報空賣的機構數", "家", 0, 1),
           ("margin_ratio_jp", "信用倍率（買殘／賣殘）", "倍", 2, 1), ("margin_buy_pct", "融資買殘占上市股數", "%", 2, 1), ("margin_buy_vol", "融資買殘是日均量的幾倍", "倍", 1, 1),
           ("margin_buy_chg_20", "買殘 20 日變化", "%", 1, 1), ("margin_sell_chg_20", "賣殘 20 日變化", "%", 1, 1)],
}
CHARTS = {"tw": ["le10_pct", "m100_400_pct", "foreign_net_60", "trust_net_60", "foreign_ratio", "sbl_dtc", "short_margin_ratio", "rev_yoy_3m", "big400_pct"],
          "us": ["f13_act_share", "inst_own_pct", "short_interest_pct"], "cn": ["holders_chg_q", "margin_amt_ratio", "margin_chg_20", "short_qty_chg_20", "north_pct"],
          "hk": ["south_pct", "short_sell_ratio_20", "short_pos_value_ratio"], "jp": ["short_pos_pct", "margin_ratio_jp", "margin_buy_vol"]}
CHART_SCALE = {"foreign_net_60": 0.01, "trust_net_60": 0.01}           # factor value x scale = the number shown
CHART_LABELS = {"le10_pct": ("10 張以下小股東持股比例", "%"), "m100_400_pct": ("100–400 張持股比例", "%"), "foreign_net_60": ("外資 60 日買賣超占股本", "%"), "trust_net_60": ("投信 60 日買賣超占股本", "%"), "foreign_ratio": ("外資持股比率", "%"), "sbl_dtc": ("借券賣出回補天數", "天"),
                "short_margin_ratio": ("券資比", "%"), "rev_yoy_3m": ("近 3 個月營收年增率", "%"), "big400_pct": ("400 張以上大戶持股", "%"),
                "f13_act_share": ("持有它的集中型投資人比例", "%"), "inst_own_pct": ("13F 機構持股", "%"), "short_interest_pct": ("空單占流通股數", "%"),
                "holders_chg_q": ("股東戶數和上次公布比的變化", "%"), "margin_amt_ratio": ("融資餘額是日均成交額的幾倍", "倍"), "margin_chg_20": ("融資餘額 20 日變化", "%"), "short_qty_chg_20": ("融券餘量 20 日變化", "%"),
                "north_pct": ("陸股通持股", "%"), "south_pct": ("南向持股", "%"), "short_sell_ratio_20": ("沽空占成交量", "%"),
                "short_pos_value_ratio": ("淡倉是日均成交額的幾倍", "倍"), "short_pos_pct": ("大口空賣餘額", "%"), "margin_ratio_jp": ("信用倍率", "倍"),
                "margin_buy_vol": ("融資買殘是日均量的幾倍", "倍")}


def _r(x, nd=2):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd) if nd else int(round(f))


def _s(x) -> str:
    """Text field: NaN/None -> '' (NaN is not valid JSON)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x)


def shard_of(code: str) -> int:
    return sum(map(ord, code)) % SHARDS


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=_plain)
    if "NaN" in txt or "Infinity" in txt:      # never ship invalid JSON to the page
        txt = json.dumps(json.loads(txt, parse_constant=lambda _: None), ensure_ascii=False, separators=(",", ":"))
    path.write_text(txt)


def clean(folder: Path, keep: set) -> None:
    """Files an earlier version of the page used must not stay in the published folder."""
    if folder.is_dir():
        for f in folder.iterdir():
            if f.is_file() and f.name not in keep:
                f.unlink()


def write_nav(path: Path, cal: pd.DatetimeIndex, series: dict, bench: np.ndarray, **more) -> None:
    """Daily values from the first day every series exists; `bench` are the fund's daily returns."""
    s0 = max(int(np.argmax(np.isfinite(v))) for v in series.values())
    b = np.cumprod(np.r_[1.0, 1 + np.nan_to_num(bench[s0 + 1:])])
    dump(path, {"d": [str(x.date()) for x in cal[s0:]], "v": {k: [_r(x, 5) for x in v[s0:] / v[s0]] for k, v in series.items()}, "b": [_r(x, 5) for x in b], **more})


def write(fs: FactorSet, res: dict | None, freshness: dict, quality: dict, live: dict | None, study: dict | None, fx: dict | None = None, own: dict | None = None) -> dict:
    out_dir, mk = DIST / fs.market, fs.market
    _pct = G.points
    clean(out_dir, {"summary.js", "screen.js", "own.js", "study.json", "nav.json", "walk_nav.json", "basis.json", "history.json"} | {f"series_{i}.js" for i in range(SHARDS)})
    T = len(fs.calendar) - 1
    t = fs.calendar[T]
    alive = fs.price.iloc[-HALT_DAYS:].notna().any()               # a halt for a reduction of capital lasts two to three weeks
    px_now = fs.price.iloc[-HALT_DAYS:].ffill().iloc[-1]
    prev = fs.price.ffill(limit=5)
    chg1 = (prev.iloc[-1] / prev.iloc[-2] - 1) if T else px_now * np.nan
    liquid = fs.liquid.iloc[-1].fillna(False).astype(bool) if fs.liquid is not None else pd.Series(True, index=fs.codes)
    ref = [x for x in REFERENCE.get(mk, []) if x[0] in fs.factors]
    ok = res["ctx"].ok[T] if res else (liquid & alive).values
    refv = {k: fs.factors[k].iloc[-1].values for k, *_ in ref}
    refp = {k: pct_rank(v[None, :], np.asarray(ok, bool)[None, :])[0] for k, v in refv.items()}
    gates = G.GATES.get(mk, {})
    inputs = [i for g in gates.values() for i in (*g.inputs, *((g.must,) if g.must else ()))]
    seen, uniq = set(), []
    for i in inputs:
        if i.key not in seen:
            seen.add(i.key)
            uniq.append(i)
    pos = {c: j for j, c in enumerate(fs.codes)}
    block = res["ctx"].extra.get("block") if res else None
    rows = []
    for c in fs.codes:
        j = pos[c]
        if not alive.iloc[j]:
            continue
        m = fs.meta.loc[c] if c in fs.meta.index else {}
        g = m.get if hasattr(m, "get") else (lambda *_: None)
        row = {"c": str(c), "n": _s(g("name")) or str(c), "i": _s(g("industry")), "x": _s(g("mkt")), "px": _r(px_now.iloc[j], 3), "ch": _r(chg1.iloc[j], 4),
               "ok": bool(ok[j]), "liq": bool(liquid.iloc[j])}
        if res:
            row["g"] = {k: _pct(res["G"][k][T, j]) for k in gates if k in res["G"]}
            row["k"] = {vk: [_pct(v["rank"][T - b, j]) if T >= b else None for b in (0, 1, 5, 20)] for vk, v in res["versions"].items()}
            row["v"] = {i.key: _r(float(res["V"][i.key][T, j]) * i.scale, i.nd) for i in uniq if i.key in res["V"]}
            if block is not None and block[T, j]:
                row["b"] = 1                                 # under disposition in the next session
        row["f"] = {k: _r(refv[k][j] * sc, nd) for k, _, _, nd, sc in ref}
        row["p"] = {k: _pct(refp[k][j]) for k, *_ in ref}
        rows.append(row)
    dump(out_dir / "screen.js", {"asof": str(t.date()), "rows": rows})

    # per-stock history
    win = fs.calendar[-SERIES_DAYS:]
    wk = np.arange(len(win))[::-1][::5][::-1]
    names = [n for n in CHARTS.get(mk, []) if n in fs.factors]
    pxw = fs.price.iloc[-SERIES_DAYS:].values
    fw = {n: fs.factors[n].iloc[-SERIES_DAYS:].values[wk] * CHART_SCALE.get(n, 1) for n in names}
    kw = {vk: v["rank"][-SERIES_DAYS:] for vk, v in res["versions"].items()} if res else {}
    shards: dict[int, dict] = {i: {} for i in range(SHARDS)}
    for r in rows:
        if not (r["ok"] or (r["liq"] and mk not in ("us", "cn"))):
            continue
        j = pos[r["c"]] if r["c"] in pos else None
        if j is None:
            continue
        d = {"px": [_r(v, 3) for v in pxw[:, j]]}
        if kw:
            d["k"] = {vk: [_pct(v) for v in a[:, j]] for vk, a in kw.items()}
        for n in names:
            d[n] = [_r(v, 3) for v in fw[n][:, j]]
        shards[shard_of(r["c"])][r["c"]] = d
    for i, obj in shards.items():
        dump(out_dir / f"series_{i}.js", {"dates": [str(x.date()) for x in win], "wdates": [str(win[i_].date()) for i_ in wk], "data": obj})

    # market chip series
    mwin, mkt = fs.calendar[-250:], {}
    for nm, ser in fs.market_series.items():
        ser = ser.sort_index()
        weekly = len(ser) > 1 and ser.index.to_series().diff().median() > pd.Timedelta(days=4)
        if weekly:
            nm = nm.replace(")", "，每週)")
        elif any(w in nm for w in ("買賣超", "淨", "流入")) and "未平倉" not in nm:       # daily flows: 20-day total
            ser = ser.rolling(20, min_periods=5).sum()
            nm = nm.replace(")", "，20 日累計)") if ")" in nm else nm + "(20 日累計)"
        ser = ser.reindex(mwin).dropna()
        if len(ser):
            mkt[nm] = {"d": [str(x.date()) for x in ser.index], "v": [_r(v, 3) for v in ser.values]}
    summary = {"market": mk, "asof": str(t.date()), "n": len(rows), "n_ok": int(np.sum(ok)), "shards": SHARDS, "market_series": mkt, "freshness": freshness, "quality": quality,
               "ref": [{"k": k, "label": lb, "unit": u, "nd": nd} for k, lb, u, nd, _ in ref],
               "charts": [{"k": n, "label": CHART_LABELS[n][0], "unit": CHART_LABELS[n][1]} for n in names]}
    if fs.closed:
        summary["closed"] = fs.closed
    if res:
        core = res["ctx"].extra.get("core")
        summary["rule"] = {"n": G.N, "sizes": list(G.SIZES), "keep": round((1 - G.KEEP) * 100), "exit": round((1 - G.EXIT) * 100), "pass": round(G.PASS * 100), "grow": list(G.GROW), "kin": {"cap": round(G.KIN_CAP * 100), "corr": KIN_CORR, "days": KIN_DAYS}, "days": [p[1] for p in G.phases(mk, "M")], "cap": round(G.IND_CAP * 100) if (res["ctx"].ind >= 0).any() else None,      # no industry data, no cap
                           "core": {"c": str(fs.codes[core[0]]), "n": _s(fs.meta["name"].get(fs.codes[core[0]])), "w": round(float(core[1][T]), 4), "band": round(CORE_BAND * 100)} if core else None,
                           "anchor": G.ANCHOR[mk], "cost": [round(x, 5) for x in _costs(mk)], "min_value": _min_value(mk), "top": G.TOP_CAP.get(mk), "oos_from": G.OOS_FROM,
                           "bench": _bench(mk)}
        said, differ = G.claims(mk, study), G.compared(mk, res["versions"])
        summary["gates"] = {k: {"name": g.name, "ask": g.ask, "need": g.need, "gap": g.gap, "weight": g.weight, "floor": round(g.floor * 100), "free": g.free, "inputs": [{"k": i.key, "label": i.label, "unit": i.unit, "nd": i.nd, "sign": i.sign, "why": "。".join(x for x in (i.why, said.get(i.key)) if x)} for i in g.inputs
                                                                          if i.key in res["V"]], **({"must": {"k": g.must.key, "label": g.must.label, "unit": g.must.unit, "nd": g.must.nd, "why": g.must.why}} if g.must else {})} for k, g in gates.items() if k in res["G"]}
        summary["v"] = {}
        for vk, v in res["versions"].items():
            r = v["rank"][T]
            bad = [j for j in np.argsort(np.where(np.isfinite(r), r, 9), kind="stable") if np.isfinite(r[j])][:20]
            summary["v"][vk] = {"name": v["name"], "note": "。".join(x for x in ((G.VERSION_NOTES.get(mk, {}) | G.PAIR_NOTES.get(mk, {})).get(vk), differ.get(vk)) if x) or None, "exit": round((1 - v["exit"]) * 100), **({"pair": 1} if v.get("pair") else {}), "gates": v["gates"], "n_pass": v["n_pass"], "list": {str(n): [str(fs.codes[j]) for j in js] for n, js in v["list"].items()},
                                "left": {str(n): [[str(fs.codes[j]), why] for j, why in x.items()] for n, x in v["left"].items()},
                                "names": {str(fs.codes[j]): _s(fs.meta["name"].get(fs.codes[j])) for js in v["list"].values() for j in js},
                                "avoid": [str(fs.codes[j]) for j in bad], "perf": v["perf"], "book": v["book"]}
        books = [b for v in res["versions"].values() for b in v["book"].values()]
        shown = {h["c"] for b in books for k in ("held", "buys", "closed") for h in b[k]} | ({str(fs.codes[core[0]])} if core else set())
        last_px = fs.price.ffill().iloc[-1]                        # also of a stock that has been halted for long: whoever holds it still owns it
        summary["px"] = {c: _r(last_px[c], 3) for c in sorted(shown) if c in last_px.index and np.isfinite(last_px[c])}             # last prices of what the model holds or has just sold: the page works out the viewer's shares
        summary["ex"] = paid_out(fs, shown)
        summary["study"] = study or {}
        summary["live"] = live or {}
        old = out_dir / "nav.json"
        old = json.loads(old.read_text()) if old.exists() else None
        write_nav(out_dir / "nav.json", fs.calendar, {f"{vk}|{k}": x for vk, v in res["versions"].items() for k, x in v["nav"].items()}, res["ctx"].bench,
                  turnover={f"{vk}|{k}": p["turnover"] for vk, v in res["versions"].items() for k, p in v["perf"].items()}, **({"fx": fx} if fx else {}))
        notes = history.update(out_dir, res, old, str(t.date()), pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))
        summary["history"] = history.brief(notes)
        quality["checks"].append(history.check(notes, str(t.date())))
        quality["n"], quality["n_fail"] = len(quality["checks"]), sum(1 for c in quality["checks"] if not c["ok"])
    summary["alerts"] = {"asof": str(t.date()), "data": _failed(quality)}              # for the reminder of the scheduled task
    if own:
        dump(out_dir / "own.js", own)
    dump(out_dir / "summary.js", summary)
    return {"rows": len(rows), "asof": str(t.date())}


def paid_out(fs: FactorSet, codes: set, days: int = 260) -> dict:
    """What a holder of one share received on every day without dividend or after a split: {code: [[date, cash per share, shares per share]]}.
    Read from the traded and the adjusted closes: the ratio between them jumps on such a day. Up to a fifth of the price counts as
    cash (small stock dividends too, which is the same value that day); more, or less than nothing, is a split or a capital reduction."""
    raw = (fs.raw or {}).get("traded")
    if raw is None:
        return {}
    raw, adj, out = raw.iloc[-days:], fs.price.iloc[-days:], {}
    for c in sorted(codes):
        if c not in raw.columns:
            continue
        x = pd.DataFrame({"p": raw[c].astype("float64"), "a": adj[c].astype("float64")}).dropna()
        f = x["a"] / x["p"]
        g, prev = f / f.shift(1), x["p"].shift(1)
        ev = [[str(d.date()), _r(prev[d] * (1 - 1 / g[d]), 4), 1] if 1 < g[d] <= 1.2 else [str(d.date()), 0, _r(g[d], 4)]
              for d in x.index[((g - 1).abs() > 3e-4).values] if g[d] > 1 or g[d] < .95]
        if ev:
            out[c] = ev
    return out


def _costs(mk):
    from .strategy import COSTS
    return COSTS[mk]


def _min_value(mk):
    from .strategy import MIN_VALUE
    return MIN_VALUE[mk]


def _bench(mk):
    from .prices import BENCH
    return {"code": BENCH[mk][0], "name": BENCH[mk][2]}


def _failed(quality: dict | None) -> list:
    """Checks that failed, without those of datasets that are only shown for reference."""
    return [{"name": c["name"], "detail": c.get("detail", "")} for c in (quality or {}).get("checks", []) if not c.get("ok") and c.get("core", True)]
