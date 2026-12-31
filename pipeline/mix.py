"""The three markets as one portfolio, in Taiwan dollars (dist/mix/summary.js).

  python -m pipeline.mix <dist folder>

Every market keeps following its own rule; only the money is split between them. On the first session of every month it is
brought back to the split if a market is off by more than 5 points of the whole (about once a year; doing it every month
gives the same result). The comparison is the same split in the three funds. A bad year of one market's list is usually not
a bad year of the others' (their results against their own funds hardly move together), so the whole falls much less behind.

Every figure is the average of nine portfolios that each adjust on another day of the month (`gates.phases`); the first of
them is the one the page follows.

Input: nav.json of every market (written by `build`) and walk_nav.json (written by `study`). Uses nothing else, so it is
simply recomputed on whatever is in the folder whenever a market publishes (scripts/publish_dist.sh).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import gates as G
from . import strategy as S
from .output import dump

MARKETS = ("tw", "us", "cn")
SPLITS = {"a": (0.5, 0.3, 0.2), "b": (0.4, 0.4, 0.2), "c": (0.5, 0.5, 0.0)}
BAND = 0.05                             # a market may be off by this share of the whole before money is moved
FX_COST = 0.002                         # changing money into another currency, share of the amount
CURRENCY = {"tw": None, "us": "usd", "cn": "cny"}
# trading US and Chinese stocks through a Taiwanese broker costs about this much more per side than the local rates of the backtest
SUB_BROKER = {"tw": 0.0, "us": 0.002, "cn": 0.004}


def series(folder: Path, name: str = "nav.json") -> dict | None:
    """{market: DataFrame of daily values, columns = versions, each as "...|<adjustment day>", and "b"}, in local currency."""
    out = {}
    for m in MARKETS:
        p = folder / m / name
        if not p.exists():
            return None
        x = json.loads(p.read_text())
        ix = pd.DatetimeIndex(x["d"])
        out[m] = pd.DataFrame({**{k: v for k, v in x["v"].items()}, "b": x["b"]}, index=ix, dtype="float64")
    return out


def rates(folder: Path) -> pd.DataFrame | None:
    x = json.loads((folder / "tw" / "nav.json").read_text()).get("fx")
    return None if not x else pd.DataFrame({"usd": x["usd"], "cny": x["cny"]}, index=pd.DatetimeIndex(x["d"]), dtype="float64")


def align(parts: dict, fx: pd.DataFrame | None) -> tuple[pd.DatetimeIndex, dict]:
    """Every market on the days any of them traded, in Taiwan dollars, from the first day all have results. Ends with the
    earliest last day, so that no market is carried forward without prices."""
    lo, hi = max(d.index[0] for d in parts.values()), min(d.index[-1] for d in parts.values())
    cal = pd.DatetimeIndex(sorted(set().union(*(set(d.index) for d in parts.values()))))
    cal = cal[(cal >= lo) & (cal <= hi)]
    out = {}
    for m, d in parts.items():
        x = d.reindex(d.index.union(cal)).sort_index().ffill().reindex(cal)
        c = CURRENCY[m]
        if c and fx is not None:
            r = fx[c]
            x = x.mul(r.reindex(r.index.union(cal)).sort_index().ffill().bfill().reindex(cal), axis=0)
        out[m] = x / x.iloc[0]
    return cal, out


def combine(cal: pd.DatetimeIndex, values: dict, split: tuple, cost: bool = True, state: dict | None = None) -> np.ndarray:
    """Value of the portfolio. `state` receives its present weights and the days on which money was moved."""
    ms = [m for m, w in zip(MARKETS, split) if w > 0]
    w = np.array([x for x in split if x > 0])
    v = np.column_stack([values[m] for m in ms])
    grow = np.vstack([np.ones(len(ms)), v[1:] / v[:-1]])
    first = np.r_[False, cal.month[1:] != cal.month[:-1]]
    cb = np.array([S.COSTS[m][0] + (FX_COST if CURRENCY[m] else 0) for m in ms])
    cs = np.array([S.COSTS[m][1] + (FX_COST if CURRENCY[m] else 0) for m in ms])
    pos, out, moved = w.copy(), np.empty(len(cal)), []
    for t in range(len(cal)):
        pos = pos * grow[t]
        tot = pos.sum()
        if first[t] and np.abs(pos / tot - w).max() > BAND:
            moved.append(str(cal[t].date()))
            d = w * tot - pos
            fee = (np.clip(d, 0, None) @ cb + np.clip(-d, 0, None) @ cs) if cost else 0.0
            pos = w * (tot - fee)
        out[t] = pos.sum()
    if state is not None:
        state.update({"w": {m: round(float(x), 3) for m, x in zip(ms, pos / pos.sum())}, "moves": len(moved), "last": moved[-1] if moved else None})
    return out


def result(cal: pd.DatetimeIndex, navs: list, fund: np.ndarray, detail: bool = True) -> dict:
    """`navs`: the portfolio's value for every adjustment day, the page's own first."""
    r = np.r_[0.0, fund[1:] / fund[:-1] - 1]
    ctx = SimpleNamespace(cal=cal, bench=r, ew=r)
    T, sp = len(cal) - 1, int(cal.searchsorted(pd.Timestamp(G.OOS_FROM)))
    short = lambda vs, lo, hi: {k: v for k, v in (G.across(ctx, vs, lo, hi) or {}).items() if not k.endswith("_ew")}
    out = {"full": short(navs, 0, T)}
    if not detail:
        return out
    if sp > 60:
        out.update({"is": short(navs, 0, sp - 1), "oos": short(navs, sp, T)})
    out["own"] = short(navs[:1], 0, T)
    out["years"] = [{"y": y["y"], "p": y["p"], "b": y["b"]} for y in G.yearly(ctx, navs, 0)]
    nav = np.mean(navs, axis=0)
    w = np.unique(np.r_[np.arange(0, T + 1, 5), T])
    out["curve"] = {"d": [str(cal[i].date()) for i in w], "p": [round(float(nav[i]), 3) for i in w], "b": [round(float(fund[i]), 3) for i in w]}
    return out


def compute(folder: Path) -> dict | None:
    parts = series(folder)
    if parts is None:
        return None
    fx = rates(folder)
    cal, x = align(parts, fx)
    turn = {m: json.loads((folder / m / "nav.json").read_text())["turnover"] for m in MARKETS}
    fund = {s: combine(cal, {m: x[m]["b"].values for m in MARKETS}, w, cost=False) for s, w in SPLITS.items()}
    vers = {m: list(G.VERSIONS[m]) + list(G.PAIRS.get(m, {})) for m in MARKETS}
    vers["tw"] = [vk for vk in vers["tw"] if f"{vk}|M{G.N}|0" in x["tw"]]                         # results written before a version existed
    many = lambda y, m, k: [y[m][c].values for c in y[m] if c.rsplit("|", 1)[0] == k]            # one per adjustment day
    both = lambda c, vs, w, **kw: [combine(c, dict(zip(MARKETS, q)), w, **kw) for q in zip(*(vs[m] for m in MARKETS))]
    keys = [f"{f}{n}" for f in ("M", "Q") for n in G.SIZES]
    out = {"asof": {m: str(parts[m].index[-1].date()) for m in MARKETS}, "to": str(cal[-1].date()), "splits": {s: dict(zip(MARKETS, w)) for s, w in SPLITS.items()},
           "fx": None if fx is None else {"d": str(fx.index[-1].date()), **{c: round(float(fx[c].iloc[-1]), 4) for c in fx}}, "band": round(BAND * 100), "fx_cost": FX_COST, "sub_broker": SUB_BROKER, "v": {}, "one": {}}
    for vk in vers["tw"]:                                   # the other markets have one version
        ver = {"tw": vk, "us": vers["us"][0], "cn": vers["cn"][0]}
        for k in keys:
            nav = {m: many(x, m, f"{ver[m]}|{k}") for m in MARKETS}
            out["one"][f"{vk}|{k}"] = {m: result(cal, nav[m], x[m]["b"].values, detail=False)["full"] for m in MARKETS}
            for s, w in SPLITS.items():
                now: dict = {}
                combine(cal, {m: nav[m][0] for m in MARKETS}, w, state=now)
                r = {**result(cal, both(cal, nav, w), fund[s]), "now": now}
                r["more_cost"] = round(sum(a * 2 * turn[m][f"{ver[m]}|{k}"] * SUB_BROKER[m] for a, m in zip(w, MARKETS)), 4)
                out["v"][f"{vk}|{k}|{s}"] = r
    # how much the three lists' results against their own fund move together (monthly)
    ex = pd.DataFrame({m: pd.Series(np.mean(many(x, m, f"{vers[m][0]}|M{G.N}"), axis=0) / x[m]["b"].values, index=cal).resample("ME").last().pct_change() for m in MARKETS}).dropna()
    c = ex.corr()
    out["corr"] = {f"{a}-{b}": round(float(c.loc[a, b]), 2) for a, b in (("tw", "us"), ("tw", "cn"), ("us", "cn"))}
    walked = series(folder, "walk_nav.json")
    if walked is not None:                                  # the gates chosen again every January from past years only
        wc, y = align(walked, fx)
        ref = {s: combine(wc, {m: y[m]["b"].values for m in MARKETS}, w, cost=False) for s, w in SPLITS.items()}
        out["walk"] = {"from": str(wc[1].date()), "v": {}}
        z = {m: x[m].reindex(x[m].index.union(wc)).sort_index().ffill().reindex(wc) for m in MARKETS}      # the present rule over the same years
        for vk in vers["tw"]:
            col = lambda m, q: f"{vk if m == 'tw' else vers[m][0]}|{q}"
            if all(many(y, m, col(m, q)) for m in MARKETS for q in ("sharpe", "ann")):
                way = {q: {m: many(y, m, col(m, q)) for m in MARKETS} for q in ("sharpe", "ann")} | {"rule": {m: many(z, m, col(m, f"M{G.N}")) for m in MARKETS}}
                out["walk"]["v"][vk] = {s: {q: result(wc, both(wc, way[q], w), ref[s], detail=False)["full"] for q in way} for s, w in SPLITS.items()}
    return out


def main(folder: str) -> None:
    r = compute(Path(folder))
    if r is None:
        print("mix: not every market has results yet")
        return
    dump(Path(folder) / "mix" / "summary.js", r)
    print("mix: done,", len(r["v"]), "versions, up to", r["to"])


if __name__ == "__main__":
    main(sys.argv[1])
