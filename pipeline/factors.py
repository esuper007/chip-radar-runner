"""Wide (date x code) matrices of chip facts.

Every market module provides `build_factors(store) -> FactorSet`. Everything downstream (gates, study, output)
is market-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FactorSet:
    market: str
    calendar: pd.DatetimeIndex                 # trading days
    codes: pd.Index
    factors: dict[str, pd.DataFrame]           # name -> wide frame (date x code)
    price: pd.DataFrame                        # adjusted close, wide
    meta: pd.DataFrame                         # code -> name, industry, mkt
    liquid: pd.DataFrame | None = None         # bool wide mask of stocks shown on the page
    market_series: dict[str, pd.Series] = field(default_factory=dict)  # market-level chip series
    quality: list = field(default_factory=list)                        # build-time data checks
    raw: dict[str, pd.DataFrame] = field(default_factory=dict)         # helper frames: value20, mcap, cost ...
    closed: dict | None = None                                         # weekdays without trading that are known ahead (pipeline/closed.py)


# ---------------------------------------------------------------- wide helpers
def wide(df: pd.DataFrame, col: str, cal: pd.DatetimeIndex, codes: pd.Index,
         ffill_limit: int | None = 0, dtype: str = "float32") -> pd.DataFrame:
    if df is None or df.empty or col not in df.columns:
        return pd.DataFrame(np.nan, index=cal, columns=codes, dtype=dtype)
    w = (df.dropna(subset=[col]).drop_duplicates(["date", "code"], keep="last")
         .pivot(index="date", columns="code", values=col))
    w.index = pd.to_datetime(w.index)
    if ffill_limit != 0:
        w = w.reindex(w.index.union(cal)).sort_index().ffill(limit=ffill_limit)
    w = w.reindex(index=cal, columns=codes)
    return w.astype(dtype)


LISTED_ROWS = 50        # a file with fewer rows than this did not arrive whole


def listed(df: pd.DataFrame, group, code_group, cal: pd.DatetimeIndex, codes: pd.Index, keep: int = 3) -> pd.DataFrame:
    """Days x codes: the exchange's file that would name this stock is there (at most `keep` sessions old). Only then does
    "the stock is not in it" mean that there is none; while the file is missing nobody knows.
    group: exchange of every row, code_group: exchange of every code."""
    n = pd.Series(1, index=pd.MultiIndex.from_arrays([np.asarray(group), pd.to_datetime(df["date"])])).groupby(level=[0, 1]).sum()
    n = n[n >= LISTED_ROWS]
    code_group, out = np.asarray(code_group), np.zeros((len(cal), len(codes)), bool)
    for g in np.unique(code_group):
        day = np.zeros(len(cal), bool)
        at = cal.searchsorted(n.loc[g].index) if g in n.index.get_level_values(0) else []
        for k in range(keep + 1):
            p = np.asarray(at, dtype=int) + k
            day[p[p < len(cal)]] = True
        out[:, code_group == g] = day[:, None]
    return pd.DataFrame(out, index=cal, columns=codes)


class Facts(dict):
    """Facts by name, kept in single precision to save memory, except those whose equal values have to stay equal (`exact`)."""
    def __init__(self, exact=()):
        super().__init__()
        self.exact = set(exact)

    def __setitem__(self, k, v):
        super().__setitem__(k, v if k in self.exact else v.astype("float32", copy=False))

    def update(self, d):
        for k, v in d.items():
            self[k] = v


def exit_price(px: pd.DataFrame) -> pd.DataFrame:
    """Price used for the END of a forward-return window.

    A stock that stops trading (delisted, merged, long suspension) used to have no price at the end of
    the window, so that outcome silently dropped out of every backtest - and the stocks that drop out are
    mostly the losers (survivorship bias). Here the position is valued at its LAST traded price instead:
    the return up to the last trade counts, then it is held at that price. Entry prices still require
    a real trade on the day (use `px` for the start of the window).
    """
    return px.ffill()


def since_start(w: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Blank out dates before a dataset's first observation.

    Event-style data (insider trades, short-position reports, LHB) is missing on days with no
    event, so we fill those with 0 — but only from the day the dataset starts. Filling zeros
    before that would invent years of fake history and poison the backtest.
    """
    if df is None or df.empty:
        return w * np.nan
    first = pd.to_datetime(df["date"]).min()
    out = w.copy()
    out.loc[out.index < first] = np.nan
    return out


def cap_day(w: pd.DataFrame, day: pd.DataFrame) -> pd.DataFrame:
    """Net buying of one day counts for at most `day` (the average volume of a normal day), so that a single block trade
    does not look like a quarter of steady buying."""
    return w.clip(-day, day).where(day.notna(), w)


def rsum(w: pd.DataFrame, n: int, minp: float = 0.6, dtype: str = "float32") -> pd.DataFrame:
    return w.rolling(n, min_periods=max(1, int(n * minp))).sum().astype(dtype)


def day_mean(w: pd.DataFrame, n: int, minp: float = 0.6, dtype: str = "float32") -> pd.DataFrame:
    """Average of n sessions. A day on which the source has nothing for the whole market is left out, it is not a day with nothing."""
    s, lost = rsum(w, n, minp, dtype), w.isna().all(axis=1)
    return s / n if not lost.any() else s.div(n - lost.rolling(n, min_periods=1).sum(), axis=0).astype(dtype)


def streak(w: pd.DataFrame) -> pd.DataFrame:
    """Signed length of the current run of positive / negative values."""
    s = np.sign(w.fillna(0).values)
    out = np.zeros_like(s)
    for i in range(len(s)):
        if i == 0:
            out[i] = s[i]
            continue
        same = (s[i] == np.sign(out[i - 1])) & (s[i] != 0)
        out[i] = np.where(same, out[i - 1] + s[i], s[i])
    return pd.DataFrame(out, index=w.index, columns=w.columns).astype("float32")


def chg(w: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rounded: 49.12 - 49.02 and 12.10 - 12.00 are the same change, whatever the last binary digits say."""
    return snap(w.astype("float64") - w.shift(n)).astype("float32")


def pct_chg(w: pd.DataFrame, n: int) -> pd.DataFrame:
    prev = w.shift(n)
    return snap((w / prev.where(prev.abs() > 0) - 1) * 100).astype("float32")


# Adjusted prices are scaled to the newest close, so the last digits of the whole history change every day. Whatever is ranked or
# compared must not depend on them: prices stay in double precision, and results are rounded far below one price tick, so that two
# equal prices always count as equal (a close at the one-year high is 0 below it, not 0.00001%).
SAME = 4          # decimals of a percentage
SAME_RET = 10     # decimals of a daily return


def snap(x, nd: int = SAME):
    """Rounding that also settles exact halves (a price 25/32 % below its high): they always go up, whatever the last digits say."""
    return np.floor(x * 10.0 ** nd + 0.5 + 1e-5) / 10.0 ** nd


def daily_return(px: pd.DataFrame) -> pd.DataFrame:
    return snap(px / px.shift(1) - 1, SAME_RET)


def with_trade(px: pd.DataFrame, close: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    """Prices of days on which the stock really traded. The price source repeats the old price, with no volume, while a stock is
    suspended; taken for a price, the backtest would buy and sell on such days. A price of zero or less is an error of the source."""
    return px.where((vol != 0) & (px > 0) & (close > 0))


def above(px: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Price against a level, in %."""
    with np.errstate(all="ignore"):
        return snap((np.asarray(px, "float64") / np.asarray(level, "float64") - 1) * 100).astype("float32")


def price_context(px: pd.DataFrame, vol: pd.DataFrame | None, shares: pd.DataFrame | None) -> dict:
    r = daily_return(px)
    f = {"ret_20": snap((px / px.ffill(limit=5).shift(20) - 1) * 100), "vol_60": snap(r.rolling(60, min_periods=40).std() * np.sqrt(252) * 100)}
    if vol is not None and shares is not None:
        f["turnover_20"] = rsum(vol, 20) / 20 / shares.where(shares > 0) * 100
    return {k: v.astype("float32") for k, v in f.items()}


def trading_context(px: pd.DataFrame, vol: pd.DataFrame, close: pd.DataFrame | None = None) -> dict:
    """Helper frames every market shares.
    value20  average daily traded value over 20 days (local currency, as-traded close)
    cost250  volume-weighted average price of the last year = what the average buyer of that year paid
    high250  one-year high of the adjusted close; ma60  its 60-day average"""
    v = vol.fillna(0)
    amt = day_mean((close if close is not None else px).astype("float64") * vol, 20, 0.5, "float64")
    pv = (px * vol).fillna(0).rolling(250, min_periods=120).sum()
    vv = v.rolling(250, min_periods=120).sum()
    p = px.ffill(limit=5)
    return {"value20": amt, "cost250": (pv / vv.where(vv > 0)).astype("float64"),
            "high250": p.rolling(250, min_periods=120).max().astype("float64"),
            "ma60": p.rolling(60, min_periods=48).mean().astype("float64")}
