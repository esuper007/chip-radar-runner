"""Live record: every day's buy list is stored as it was published and judged later with prices nobody knew then."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import log
from .strategy import Ctx

DATASET = "live"
HORIZONS = (20, 60, 120)
SINCE = pd.Timestamp("2026-12-24")      # the record starts here; lists stored while the rule was still being built do not count


def record(store, asof: pd.Timestamp, versions: dict, codes: pd.Index) -> None:
    """Keep the first list published for a day: a later rebuild of the same day must not rewrite history."""
    if asof < SINCE:
        return
    have = store.load(DATASET)
    done = set() if have.empty else set(have.loc[pd.to_datetime(have["date"]) == asof, "code"].str.split("|").str[0])
    rows = [{"date": asof, "code": f"{vk}|{codes[j]}", "rank": i + 1, "total": float(v["total"][-1, j])}
            for vk, v in versions.items() if vk not in done for i, j in enumerate(v["list"])]
    if rows:
        store.append(DATASET, pd.DataFrame(rows))
    log.info("live record: %d rows for %s", len(rows), asof.date())


def evaluate(store, ctx: Ctx) -> dict:
    """Result of every stored list after 20 / 60 / 120 trading days, bought at the next close, against the fund and the
    average tradable stock. Lists of neighbouring days overlap, so `days` is a count of lists, not of independent tests."""
    none = {"since": str(SINCE.date()), "days": 0, "v": {}}
    df = store.load(DATASET)
    if df.empty:
        return none
    df = df.assign(date=pd.to_datetime(df["date"]), v=df["code"].str.split("|").str[0], c=df["code"].str.split("|").str[1])
    df = df[df["date"] >= SINCE]
    if df.empty:
        return none
    col = {c: j for j, c in enumerate(ctx.codes)}
    T = len(ctx.cal)
    b, e = np.cumprod(1 + np.nan_to_num(ctx.bench)), np.cumprod(1 + ctx.ew)
    out = {"since": str(SINCE.date()), "days": int(df["date"].nunique()), "v": {}}
    for vk, g in df.groupby("v"):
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
        out["v"][vk] = res
    return out
