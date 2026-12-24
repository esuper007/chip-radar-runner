"""Live record: every day's buy list and every day's orders of the model portfolio are stored as they were published.
The lists are judged later with prices nobody knew then; the model portfolio's past can no longer change."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import log
from .strategy import Ctx

DATASET, ORDERS = "live", "orders"
HORIZONS = (20, 60, 120)
SINCE = pd.Timestamp("2026-12-24")      # the record starts here; lists stored while the rule was still being built do not count


def record(store, asof: pd.Timestamp, versions: dict, codes: pd.Index) -> None:
    """Keep the first list published for a day: a later rebuild of the same day must not rewrite history."""
    if asof < SINCE:
        return
    have = store.load(DATASET)
    done = set() if have.empty else set(have.loc[pd.to_datetime(have["date"]) == asof, "code"].str.rsplit("|", n=1).str[0])
    rows = [{"date": asof, "code": f"{vk}|{n}|{codes[j]}", "rank": i + 1, "total": float(v["total"][-1, j])}
            for vk, v in versions.items() for n, js in v["list"].items() if f"{vk}|{n}" not in done for i, j in enumerate(js)]
    if rows:
        store.append(DATASET, pd.DataFrame(rows))
    log.info("live record: %d rows for %s", len(rows), asof.date())


def record_orders(store, asof: pd.Timestamp, versions: dict) -> None:
    """What the model portfolio should hold after the next session. The first decision published for a day stays."""
    if asof < SINCE:
        return
    have = store.load(ORDERS)
    done = set() if have.empty else set(have.loc[pd.to_datetime(have["date"]) == asof, "code"].str.rsplit("|", n=1).str[0])
    rows = [{"date": asof, "code": f"{vk}|{freq}|{c}"} for vk, v in versions.items() for freq, cs in v["target"].items()
            if f"{vk}|{freq}" not in done for c in cs]
    if rows:
        store.append(ORDERS, pd.DataFrame(rows))


def load_orders(store) -> dict:
    """{(version, "M20" = monthly with 20 stocks): {date: codes to hold}} of every published day."""
    df = store.load(ORDERS)
    out: dict = {}
    if not df.empty:
        df = df[pd.to_datetime(df["date"]) >= SINCE]
        x = df["code"].str.split("|", n=2, expand=True)
        for d, v, f, c in zip(pd.to_datetime(df["date"]), x[0], x[1], x[2]):
            out.setdefault((v, f), {}).setdefault(d, []).append(c)
    return out


def forced(ctx: Ctx, orders: dict | None) -> dict | None:
    """Published decisions by position in the calendar. A past day nobody published an order for changes nothing (None);
    today is only fixed when its orders are already out."""
    if not orders:
        return None
    col = {str(c): j for j, c in enumerate(ctx.codes)}
    T = len(ctx.cal)
    at = {int(ctx.cal.searchsorted(d)): [col[c] for c in cs if c in col] or None for d, cs in orders.items() if d in ctx.cal}
    if not at:
        return None
    return {t: at.get(t) for t in range(min(at), T) if t in at or t < T - 1}


def model_return(ctx: Ctx, sim) -> dict | None:
    """The model portfolio since it went live, after costs, against the fund and the average stock."""
    t0, T = int(ctx.cal.searchsorted(SINCE)), len(ctx.cal) - 1
    if t0 >= T or not np.isfinite(sim.nav[t0]):
        return None
    grow = lambda r: float(np.prod(1 + np.nan_to_num(r[t0 + 1:])) - 1)
    return {"from": str(ctx.cal[t0].date()), "days": T - t0, "r": round(float(sim.nav[T] / sim.nav[t0] - 1), 4),
            "b": round(grow(ctx.bench), 4), "e": round(grow(ctx.ew), 4)}


def evaluate(store, ctx: Ctx) -> dict:
    """Result of every stored list after 20 / 60 / 120 trading days, bought at the next close, against the fund and the
    average tradable stock. Lists of neighbouring days overlap, so `days` is a count of lists, not of independent tests."""
    none = {"since": str(SINCE.date()), "days": 0, "v": {}}
    df = store.load(DATASET)
    if df.empty:
        return none
    x = df["code"].str.split("|", n=2, expand=True).reindex(columns=range(3))              # version | number of stocks | code
    df = df.assign(date=pd.to_datetime(df["date"]), v=x[0], n=x[1], c=x[2])
    df = df[(df["date"] >= SINCE) & df["c"].notna()]
    if df.empty:
        return none
    col = {c: j for j, c in enumerate(ctx.codes)}
    T = len(ctx.cal)
    b, e = np.cumprod(1 + np.nan_to_num(ctx.bench)), np.cumprod(1 + ctx.ew)
    out = {"since": str(SINCE.date()), "days": int(df["date"].nunique()), "v": {}}
    for (vk, n), g in df.groupby(["v", "n"]):
        res = {}
        for h in HORIZONS:
            r, xb, xe, hit = [], [], [], []
            for d, x in g.groupby("date"):
                t = int(ctx.cal.searchsorted(d))
                if t >= T or ctx.cal[t] != d or t + 1 + h >= T:
                    continue
                js = [col[c] for c in x["c"] if c in col]
                with np.errstate(all="ignore"):
                    v = ctx.ex[t + 1 + h, js] / ctx.px[t + 1, js] - 1
                v = v[np.isfinite(v)]
                if len(v):
                    m, me, mb = float(v.mean()), e[t + 1 + h] / e[t + 1] - 1, b[t + 1 + h] / b[t + 1] - 1
                    r.append(m), xe.append(m - me), xb.append(m - mb), hit.append(float((v > me).mean()))
            if r:
                res[str(h)] = {"days": len(r), "r": round(float(np.mean(r)), 4), "x_ew": round(float(np.mean(xe)), 4),
                               "x_b": round(float(np.mean(xb)), 4), "beat": round(float(np.mean(hit)), 3)}
        out["v"].setdefault(vk, {})[n] = res
    return out
