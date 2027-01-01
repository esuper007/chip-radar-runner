"""籌碼四關: chip gates -> one verdict per stock, a buy list, and what following it would really have earned.

The idea (every rule only uses data that was public on the signal day):
  關卡 1 空方沒盯上   short sellers are not positioned against the stock
  關卡 2 散戶沒擠進來 margin debt and day trading are not crowded
  關卡 3 大錢在買     institutions / insiders are net buyers
  關卡 4 股價有確認   the price is close to its one-year high and above its medium-term average
  關卡 5 營收成長     (Taiwan, optional) monthly revenue is growing

A list is rebuilt on fixed adjustment days (monthly or quarterly). A holding is kept while it still passes the
looser "keep" rules, so the list does not churn. Everything is measured after trading costs, against the ETF an
investor could simply have bought and against the equal-weighted average of all tradable stocks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .factors import SAME_RET, FactorSet, exit_price, snap

# ---------------------------------------------------------------- trading costs (share of traded value)
# buy = broker fee + slippage; sell = broker fee + taxes / duties + slippage. Full published rates, no discount.
SLIP = 0.001
COSTS = {
    "tw": (0.001425 + SLIP, 0.001425 + 0.003 + SLIP),                    # 手續費 0.1425% each way, 證交稅 0.3% on sells
    "us": (0.0 + SLIP, 0.00003 + SLIP),                                  # zero commission, SEC/TAF fees
    "cn": (0.00025 + 0.00001 + SLIP, 0.00025 + 0.00001 + 0.0005 + SLIP),  # 佣金 0.025%, 过户费, 印花税 0.05% on sells
    "hk": (0.001 + 0.001 + 0.0002 + SLIP, 0.001 + 0.001 + 0.0002 + SLIP),
    "jp": (0.0005 + SLIP, 0.0005 + SLIP),
}
SAME_RANK = 9          # decimals of an average of percentiles: two stocks with the same percentiles have to tie, not to differ in the last digit
LIMIT_UP = {"tw": 0.095, "cn": 0.095}          # a close this far up is usually locked limit-up: the order would not fill
# smallest average daily traded value (local currency) for a stock to be on the list
MIN_VALUE = {"tw": 30e6, "us": 10e6, "cn": 100e6, "hk": 20e6, "jp": 200e6}
GONE = 60                                       # sessions without a trade after which a stock that never trades again is written off at its last price
MIN_AGE = 250                                   # trading days of history before a stock is ranked: a one-year high needs a year, and
                                                # right after a listing every holder count changes for reasons that say nothing


CORE_BAND = 0.02                                # the index-weight holding is only traded when it is off by more than this
KIN_CORR, KIN_DAYS = 0.3, 120                   # two stocks belong to one theme when their daily returns beyond the average market
                                                # moved together over the last half year (correlation above this)


# ---------------------------------------------------------------- helpers
def years(cal: pd.DatetimeIndex, lo: int, hi: int) -> float:
    """Calendar years between two positions. A year has about 243 sessions in Taiwan and China, 252 in the US: counting
    sessions as if every market had 252 makes yearly returns look better than they are."""
    return max((cal[hi] - cal[lo]).days, 1) / 365.25


def per_year(cal: pd.DatetimeIndex) -> float:
    """Sessions in a calendar year of this market."""
    return (len(cal) - 1) / years(cal, 0, len(cal) - 1)


def pct_rank(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank (0-1] of every row among `mask`; NaN stays NaN."""
    df = pd.DataFrame(np.where(mask, a, np.nan))
    return df.rank(axis=1, pct=True).values


def nanmean_stack(parts: list) -> np.ndarray:
    s = np.stack(parts)
    with np.errstate(all="ignore"):
        n = np.isfinite(s).sum(axis=0)
        return snap(np.where(n > 0, np.nansum(s, axis=0) / np.maximum(n, 1), np.nan), SAME_RANK)


@dataclass
class Ctx:
    """Aligned numpy views of one market."""
    fs: FactorSet
    cal: pd.DatetimeIndex
    codes: pd.Index
    px: np.ndarray            # adjusted close, NaN on days without a trade
    ex: np.ndarray            # last traded adjusted close (delisted stocks keep it)
    ret: np.ndarray           # daily return on `ex` (0 while halted)
    ok: np.ndarray            # tradable that day: liquid, old enough, trading
    ew: np.ndarray            # daily return of the equal-weighted tradable market
    bench: np.ndarray         # daily total return of the benchmark ETF (NaN before it exists)
    ind: np.ndarray           # industry number per code (-1 unknown)
    market: str
    extra: dict = field(default_factory=dict)


def make_ctx(fs: FactorSet, bench: pd.Series | None = None, min_value: float | None = None) -> Ctx:
    px = fs.price.values.astype("float64")
    ex = exit_price(fs.price).values.astype("float64")
    with np.errstate(all="ignore"):
        ret = ex[1:] / ex[:-1] - 1
    ret = np.vstack([np.zeros((1, px.shape[1])), np.where(np.isfinite(ret), ret, 0.0)])
    ret = snap(np.clip(ret, -0.95, 5.0), SAME_RET)
    traded = np.isfinite(px)
    age = fs.raw["age"].values if "age" in (fs.raw or {}) else np.cumsum(traded, axis=0)
    liq = fs.liquid.fillna(False).values.astype(bool) if fs.liquid is not None else traded
    ok = liq & traded & (age >= MIN_AGE)
    val = (fs.raw or {}).get("value20") if hasattr(fs, "raw") else None
    mv = MIN_VALUE.get(fs.market) if min_value is None else min_value
    if val is not None and mv:
        with np.errstate(all="ignore"):
            ok &= val.values >= mv
    prev = np.vstack([np.zeros((1, ok.shape[1]), bool), ok[:-1]])
    n = prev.sum(axis=1)
    ew = np.where(n >= 30, np.where(prev, ret, 0.0).sum(axis=1) / np.maximum(n, 1), 0.0)
    b = np.full(len(fs.calendar), np.nan)
    if bench is not None and len(bench):
        s = bench.reindex(bench.index.union(fs.calendar)).sort_index().ffill().reindex(fs.calendar)
        b = s.pct_change(fill_method=None).values
    ind = np.full(len(fs.codes), -1)
    if "industry" in fs.meta:
        s = fs.meta["industry"].reindex(fs.codes).fillna("").astype(str)
        if (s != "").mean() > 0.4:
            ind = np.where(s == "", -1, s.astype("category").cat.codes)
    return Ctx(fs, fs.calendar, fs.codes, px, ex, ret, ok, ew, b, np.asarray(ind), fs.market)


# ---------------------------------------------------------------- adjustment days
def schedule(cal: pd.DatetimeIndex, freq: str, anchor: int = 11, phase: int = 0) -> np.ndarray:
    """Positions of the signal days: the first trading day on or after `anchor` of the month.
    freq 'M' = every month, 'Q' = every third month (phase 0 = Jan/Apr/Jul/Oct, 1 = Feb/..., 2 = Mar/...)."""
    out = []
    ym = cal.year * 12 + cal.month - 1
    for m in np.unique(ym):
        if freq == "Q" and (m % 3) != phase:
            continue
        idx = np.where(ym == m)[0]
        late = idx[cal.day[idx] >= anchor]
        if len(late):
            out.append(late[0])
        elif idx[-1] != len(cal) - 1:          # no session after the anchor in that month: next month's first day
            out.append(idx[-1] + 1)
    return np.array(sorted(set(out)), dtype=int)


# ---------------------------------------------------------------- portfolio simulation
@dataclass
class Sim:
    nav: np.ndarray                    # daily net asset value, starts at 1 on `start`
    start: int
    invested: np.ndarray               # share of the portfolio in stocks
    turnover: float                    # one-way turnover per year
    cost: float                        # costs per year, share of the portfolio
    trades: list                       # (entry day, exit day or -1, column, net return)
    holdings: dict                     # signal day -> columns held after that adjustment
    n_avg: float
    weight: np.ndarray = None          # share of the portfolio in every column on the last day
    trims: dict = field(default_factory=dict)      # column -> share it is cut back to at the next close (decided on the last day)


def kin(ctx: Ctx, t: int, j: int, own: list) -> int:
    """How many of the stocks `own` belong to the same theme as j on day t. Official industry codes split one theme (AI servers,
    memory, power equipment ...) into many industries, so what counts is whether the stocks really move together."""
    if not own:
        return 0
    if "beyond" not in ctx.extra:
        ctx.extra["beyond"] = np.nan_to_num(ctx.ret - ctx.ew[:, None]).astype("float32")
    x = ctx.extra["beyond"][max(0, t - KIN_DAYS + 1):t + 1]
    a, b = x[:, j] - x[:, j].mean(), x[:, own] - x[:, own].mean(axis=0)
    d = np.sqrt((a @ a) * (b * b).sum(axis=0))
    return int((np.where(d > 0, a @ b / np.maximum(d, 1e-12), 0) > KIN_CORR).sum())


def simulate(ctx: Ctx, sched: np.ndarray, can_buy: np.ndarray, keep: np.ndarray, score: np.ndarray, n: int,
             start: int = 0, costs: tuple | None = None, ind_cap: float | None = None,
             stop: np.ndarray | None = None, value_weight: np.ndarray | None = None,
             exposure: np.ndarray | None = None, slip: np.ndarray | None = None, forced: dict | None = None,
             core: tuple | None = None, grow: tuple | None = None, kin_cap: float | None = None) -> Sim:
    """Equal slots of 1/n. On each signal day: sell what fails `keep`, then fill empty slots with the best `score`
    among `can_buy`. Orders execute at the close of the next session; what cannot trade that day (halted, locked at the
    daily limit) is not executed. A kept position is left alone (no trimming),
    a slot without a qualified stock stays in cash. `stop[t, j]` sells a holding at the next close between
    adjustments. `value_weight` (T x N) weighs by size instead of equal slots. `slip` (T x N) replaces the flat
    slippage with a bigger one for thinly traded stocks. `forced` {signal day: columns to hold, None = change nothing}
    replaces the decision of days whose orders were already published: later corrections of old data must not change them.
    `core` = (column, target weight per day, adjustment days): one stock that is always held at that weight and is not one of
    the n; the slots share the rest. On an adjustment day it is bought or trimmed back when it is off by more than CORE_BAND.
    `grow` = (a, b): a position that has grown to more than a slots is cut back to b slots at the next close, on any day.
    `kin_cap`: at most this share of the n may come from one theme (see `kin`)."""
    T, N = ctx.px.shape
    cb0, cs0 = costs or COSTS[ctx.market]
    pos = np.zeros(N)
    entry = {}
    cash = 1.0
    nav = np.full(T, np.nan)
    inv = np.zeros(T)
    traded_value = cost_paid = 0.0
    trades, holds, counts = [], {}, []
    sig = {int(s) for s in sched if s >= start}
    pending, trims = None, {}
    slot = lambda t: (1.0 - (cw[t] if core else 0.0)) / n
    first = min(sig) if sig else T
    lim = LIMIT_UP.get(ctx.market)
    traded = np.isfinite(ctx.px)
    last_trade = np.where(traded.any(axis=0), T - 1 - np.argmax(traded[::-1], axis=0), -1)
    cj, cw, cdays = (core[0], core[1], {int(x) for x in core[2]}) if core else (-1, None, set())

    def sellable(j, t):
        """A halted stock and one locked limit-down cannot be sold that day; a delisted one is closed at its last price once that is known."""
        if t > last_trade[j] + GONE:
            return True
        return traded[t, j] and not (lim and ctx.ret[t, j] <= -lim)

    def buyable(j, t):
        """No order fills without a trade that day, or when the stock is locked limit-up."""
        return traded[t, j] and not (lim and ctx.ret[t, j] >= lim)

    def sell(j, t, v=None):
        """The whole position, or a part of it worth v."""
        nonlocal cash, traded_value, cost_paid
        part = v is not None and v < pos[j]
        v = v if part else pos[j]
        cs = cs0 if slip is None else cs0 - SLIP + slip[t - 1, j]
        cash += v * (1 - cs)
        traded_value += v
        cost_paid += v * cs
        if part:
            entry[j] = (entry[j][0], entry[j][1] * (1 - v / pos[j]))
            pos[j] -= v
            return
        e = entry.pop(j)
        trades.append((e[0], t, int(j), v * (1 - cs) / e[1] - 1))
        pos[j] = 0.0

    def buy(j, t, amt, total):
        nonlocal cash, traded_value, cost_paid
        cb = cb0 if slip is None else cb0 - SLIP + slip[t - 1, j]
        amt = min(amt, cash / (1 + cb))
        if amt <= total * 1e-4:
            return
        pos[j] += amt
        cash -= amt * (1 + cb)
        traded_value += amt
        cost_paid += amt * cb
        entry[j] = (entry[j][0], entry[j][1] + amt * (1 + cb)) if j in entry else (t, amt * (1 + cb))

    for t in range(first, T):
        pos *= 1 + ctx.ret[t]
        if pending is not None:
            want, scale, k = pending                          # k: weight of the core holding on an adjustment day, else None
            pending = None
            for j in [j for j in np.flatnonzero(pos) if j not in want and j != cj and sellable(j, t)]:
                sell(j, t)
            total = cash + pos.sum()
            for j, most in trims.items():
                if pos[j] > most * total and sellable(j, t):
                    sell(j, t, pos[j] - most * total)
            if k is not None and pos[cj] > (k + CORE_BAND) * total and sellable(cj, t):
                sell(cj, t, pos[cj] - k * total)
            for j in [j for j in want if pos[j] == 0]:
                if buyable(j, t):
                    buy(j, t, total * want[j] * scale, total)
            if k is not None and pos[cj] < (k - CORE_BAND if pos[cj] > 0 else k) * total and buyable(cj, t):
                buy(cj, t, k * total - pos[cj], total)
        elif stop is not None:
            held = np.flatnonzero(pos)
            for j in held[stop[t - 1, held]] if t > first and len(held) else []:
                if j != cj and entry[j][0] < t and sellable(j, t):
                    sell(j, t)
        nav[t] = cash + pos.sum()
        inv[t] = pos.sum() / nav[t]
        if t in sig:
            fixed = forced is not None and t in forced
            own = [j for j in np.flatnonzero(pos) if j != cj]
            held = [j for j in own if keep[t, j]] if not fixed else own if forced[t] is None else list(forced[t])
            slots = 0 if fixed else n - len(held)
            cand = np.flatnonzero(can_buy[t] & np.isfinite(score[t]) & (pos == 0))
            cand = cand[cand != cj]
            cand = cand[np.argsort(-score[t, cand], kind="stable")]
            pick = []
            cap = int(np.ceil(ind_cap * n)) if ind_cap else None
            alike = max(2, round(kin_cap * n)) if kin_cap else None
            cnt = np.bincount(ctx.ind[held][ctx.ind[held] >= 0], minlength=ctx.ind.max() + 2) if cap else None
            for j in cand:
                if len(pick) >= slots:
                    break
                g = ctx.ind[j]
                if cap and g >= 0 and cnt[g] >= cap:
                    continue
                if alike and kin(ctx, t, int(j), held + pick) >= alike:
                    continue
                if cap and g >= 0:
                    cnt[g] += 1
                pick.append(int(j))
            sel = held + pick
            if value_weight is not None and sel:
                w = np.nan_to_num(value_weight[t, sel])
                w = w / w.sum() if w.sum() > 0 else np.full(len(sel), 1 / len(sel))
                want = dict(zip(sel, w))
            else:
                want = {j: slot(t) for j in sel}
            pending = (want, 1.0 if exposure is None else float(exposure[t]), float(cw[t]) if t in cdays and not (fixed and forced[t] is None) else None)
            whole = cash + pos.sum()
            trims = {int(j): grow[1] * slot(t) for j in held if pos[j] > grow[0] * slot(t) * whole} if grow else {}
            holds[t] = list(map(int, sel))
            counts.append(len(sel))
    for j, e in entry.items():
        trades.append((e[0], -1, int(j), pos[j] / e[1] - 1))
    yrs = years(ctx.cal, min(first, T - 1), T - 1)
    avg = np.nanmean(nav) if np.isfinite(nav).any() else 1.0
    return Sim(nav, first, inv, traded_value / 2 / avg / yrs, cost_paid / avg / yrs, trades, holds,
               float(np.mean(counts)) if counts else 0.0, pos / nav[-1] if np.isfinite(nav[-1]) else pos, trims if T - 1 in sig else {})


# ---------------------------------------------------------------- performance
def _ann(x0: float, x1: float, yrs: float) -> float:
    return (x1 / x0) ** (1 / max(yrs, 1e-9)) - 1 if x0 > 0 and x1 > 0 else -1.0


def _mdd(nav: np.ndarray) -> float:
    peak = np.maximum.accumulate(nav)
    return float((nav / peak - 1).min()) if len(nav) else 0.0


def _tstat(x: np.ndarray, lags: int = 2) -> float | None:
    """Newey-West t statistic of the mean (monthly numbers, slight autocorrelation allowed)."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 12 or x.std() == 0:
        return None
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(max(s, 1e-12) / n))


def perf(ctx: Ctx, nav: np.ndarray, lo: int, hi: int) -> dict | None:
    """Results between positions lo and hi (inclusive) versus the ETF and the equal-weighted market."""
    ok = np.isfinite(nav[lo:hi + 1])
    if ok.sum() < 60:
        return None
    lo += int(np.argmax(ok))
    v = nav[lo:hi + 1] / nav[lo]
    d, yrs = hi - lo, years(ctx.cal, lo, hi)
    ppy = d / yrs
    r = np.diff(v) / v[:-1]
    b = np.nan_to_num(ctx.bench[lo + 1:hi + 1])
    has_b = np.isfinite(ctx.bench[lo + 1:hi + 1]).mean() > 0.95
    e = ctx.ew[lo + 1:hi + 1]
    bv, ev = np.concatenate([[1], np.cumprod(1 + b)]), np.concatenate([[1], np.cumprod(1 + e)])
    mon = pd.Series(np.arange(lo, hi + 1), index=ctx.cal[lo:hi + 1]).groupby([ctx.cal[lo:hi + 1].year, ctx.cal[lo:hi + 1].month]).last().values - lo
    mon = np.concatenate([[0], mon[mon > 0]])
    m = lambda x: x[mon[1:]] / x[mon[:-1]] - 1
    mp, mb, me = m(v), m(bv), m(ev)
    out = {"from": str(ctx.cal[lo].date()), "to": str(ctx.cal[hi].date()), "days": int(d),
           "ann": _ann(1, v[-1], yrs), "ann_ew": _ann(1, ev[-1], yrs), "vol": float(r.std() * np.sqrt(ppy)),
           "mdd": _mdd(v), "mdd_ew": _mdd(ev), "months": int(len(mp)),
           "win_ew": float((mp > me).mean()), "t_ew": _tstat(mp - me)}
    out["sharpe"] = float(r.mean() / r.std() * np.sqrt(ppy)) if r.std() > 0 else None
    if has_b:
        out.update({"ann_b": _ann(1, bv[-1], yrs), "mdd_b": _mdd(bv), "win_b": float((mp > mb).mean()), "t_b": _tstat(mp - mb),
                    "sharpe_b": float(b.mean() / b.std() * np.sqrt(ppy)) if b.std() > 0 else None, **relative(mp - mb, v / bv)})
    return out


def relative(x: np.ndarray, rel: np.ndarray) -> dict:
    """Risk against the fund, from monthly excess returns x and the ratio of the two values: te = how far the yearly result
    usually strays from the fund, ir = excess return per unit of that, rdd = the longest fall behind the fund."""
    te = float(x.std() * np.sqrt(12))
    return {"te": te, "ir": float(x.mean() * 12 / te) if te > 0 else None, "rdd": _mdd(rel)}


def by_year(ctx: Ctx, nav: np.ndarray, start: int) -> list:
    out = []
    yrs = ctx.cal.year
    has_b = np.isfinite(ctx.bench)
    for y in np.unique(yrs[start:]):
        idx = np.where((yrs == y) & (np.arange(len(yrs)) >= start))[0]
        if len(idx) < 15:
            continue
        a = max(idx[0] - 1, start)
        row = {"y": int(y), "p": float(nav[idx[-1]] / nav[a] - 1), "e": float(np.prod(1 + ctx.ew[a + 1:idx[-1] + 1]) - 1)}
        if has_b[idx].mean() > 0.95:
            row["b"] = float(np.prod(1 + np.nan_to_num(ctx.bench[a + 1:idx[-1] + 1])) - 1)
        out.append(row)
    return out


def trade_stats(ctx: Ctx, sim: Sim, lo: int, hi: int) -> dict:
    """Closed trades entered between lo and hi: win rate after costs, versus the market over the same days."""
    ce = np.cumprod(1 + ctx.ew)
    r, x, held = [], [], []
    for a, b, j, v in sim.trades:
        if b < 0 or not lo <= a <= hi:
            continue
        r.append(v)
        x.append(v - (ce[b] / ce[a] - 1))
        held.append(b - a)
    if len(r) < 20:
        return {"n": len(r)}
    r, x = np.array(r), np.array(x)
    best = np.sort(r)[-max(1, round(len(r) / 100)):].sum()                 # how much hangs on the best 1% of the trades
    return {"n": int(len(r)), "top1": float(best / r.sum()) if r.sum() > 0 else None, "win": float((r > 0).mean()), "beat": float((x > 0).mean()), "avg": float(r.mean()),
            "med": float(np.median(r)), "avg_x": float(x.mean()), "avg_win": float(r[r > 0].mean()) if (r > 0).any() else None,
            "avg_loss": float(r[r <= 0].mean()) if (r <= 0).any() else None, "hold": float(np.mean(held))}


# ---------------------------------------------------------------- how much each gate (or state) is worth
def forward_excess(ctx: Ctx, h: int, step: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return after h days (bought at the next close) minus the average of all tradable stocks. (days, matrix)"""
    T = len(ctx.cal)
    days = np.arange(MIN_AGE, T - h - 1, step)
    with np.errstate(all="ignore"):
        r = ctx.ex[days + 1 + h] / ctx.px[days + 1] - 1
    r = np.clip(np.where(ctx.ok[days], r, np.nan), -0.9, 3.0)
    with np.errstate(all="ignore"):
        m = np.nanmean(r, axis=1, keepdims=True)
    return days, r - m


def group_value(ctx: Ctx, days: np.ndarray, x: np.ndarray, sel: np.ndarray, lo: int = 0, hi: int | None = None) -> dict | None:
    """Average forward excess return of the selected stock-days; significance from quarterly averages."""
    hi = len(ctx.cal) if hi is None else hi
    w = (days >= lo) & (days <= hi)
    s = sel[days[w]] & np.isfinite(x[w])
    n = int(s.sum())
    if n < 200:
        return None
    v = np.where(s, x[w], np.nan)
    cnt = s.sum(axis=1)
    with np.errstate(all="ignore"):
        d = np.nanmean(v, axis=1)
    ix = ctx.cal[days[w]]
    q = pd.Series(np.where(cnt >= 3, d, np.nan), index=ix).dropna()
    if len(q) < 8:
        return None
    qq = q.groupby([q.index.year, q.index.quarter]).mean()
    yy = q.groupby(q.index.year).mean()
    flat = v[s]
    return {"n": n, "x": float(q.mean()), "med": float(np.median(flat)), "beat": float((flat > 0).mean()),
            "t": _tstat(qq.values, 1), "years": int(len(yy)), "pos_years": int((yy > 0).sum()), "avg_n": float(cnt.mean())}
