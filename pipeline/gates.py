"""籌碼關卡: which chip facts count in each market, how every stock scores on each gate, and the list that follows.

A gate is one question about a stock ("are its shares moving from small holders to large ones?"). It is answered with one to four measured facts; each
fact is turned into a percentile among all tradable stocks of that day, and the gate is the percentile of their average.
  pass      the stock is better than at least half of the market on that gate (percentile >= 50)
  total     the plain average of the gates of a version, again as a percentile among tradable stocks
  buy list  the 20 (or 10) best totals among the stocks that pass every gate, at most 30% from one industry. Calm in Taiwan
            (need=False) is the exception: as a condition it kept the leaders of every bull market off the list, so it
            only counts in the total
  hold      on an adjustment day (monthly or quarterly) a holding stays if its total is still in the best 15%;
            on any other day it is replaced only if its total has fallen below 60% of the market
  core      Taiwan: TSMC is always held at its weight in the 0050 fund and the list shares the rest. The fund is more than
            half TSMC, so a list of equal parts is mostly a bet against TSMC, which has nothing to do with chips.
Which facts are used was decided by what they were worth after costs (pipeline/research.py). Facts that did not help
are not scored; they are only shown for reference.

Every number of day t uses data that was public on day t, and orders execute at the close of the next session.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import live
from . import strategy as S
from .common import log

N = 20                 # stocks on the list
SIZES = (20, 10)       # the page shows both
CORE = {"tw": ("2330", 0.8, 50)}     # held at index weight: code, share of the other companies' value that is free to trade, companies in the index
KEEP = 0.85            # on an adjustment day a holding stays if its total percentile is at least this (best 15%)
EXIT = 0.40            # on any other day it is replaced once 60% of the market is better
PASS = 0.50            # a gate is passed when the stock is better than half of the market
IND_CAP = 0.30
OOS_FROM = "2021-01-01"      # results before and after this day are shown separately
START = 260                  # trading days of history needed first (one-year high, one-year cost)
SOFT = 0.5             # ranking also covers stocks down to this share of the minimum traded value, so that a holding is
                       # not thrown out because its volume dips a little; buying needs the full minimum
STATES = (("a", 0.95, 1.01), ("b", KEEP, 0.95), ("c", 0.60, KEEP), ("d", EXIT, 0.60), ("e", 0.20, EXIT), ("f", -0.01, 0.20))


@dataclass(frozen=True)
class Inp:
    key: str
    sign: int               # +1 more is better, -1 less is better
    label: str
    unit: str
    nd: int
    why: str
    zero: bool = False      # no record means zero (a stock nobody is short in), not "unknown"
    scale: float = 1.0      # factor value x scale = the number shown


@dataclass(frozen=True)
class Gate:
    name: str
    ask: str
    inputs: tuple
    need: bool = True       # False: counts in the total only, a stock may be bought without passing it
    gap: str = ""           # shown when a stock has no score on this gate


HIGH = Inp("x_high", 1, "距一年高點", "%", 1, "愈接近一年高點，表示這一年買進的人幾乎都賺錢，沒有套牢賣壓")
COST = Inp("x_cost", 1, "高於一年平均成本", "%", 1, "收盤價高過最近一年所有買進者的平均成本（成交量加權），愈高代表持有者愈不急著賣")
CALM = Inp("vol_60", -1, "近 60 日年化波動", "%", 0, "波動愈小，籌碼愈穩，回檔也比較淺")

GATES = {
    "tw": {
        "big": Gate("籌碼在集中", "股票有沒有從小股東手上流向大戶", (
            Inp("small_chg_13w", -1, "10 張以下持股比例一季變化", "百分點", 2, "小股東手上的比例下降，表示股票集中到比較大的持有人手上。單獨檢驗時，這是台股最有效的籌碼數據"),
            Inp("mid_chg_13w", 1, "100–400 張持股比例一季變化", "百分點", 2, "這個級距多半是國內大戶，法人買賣超看不到他們")),
            gap="最近一季股本變動超過 3%（增資、減資或分割），或集保資料不到一季，持股級距不能前後比較，所以沒有分數，也不會買進。"),
        "short": Gate("空方沒盯上", "借券賣出和融券放空的壓力大不大", (
            Inp("sbl_dtc", -1, "借券賣出回補天數", "天", 1, "借券賣出餘額要幾天的成交量才能補完，愈多代表法人空方部位愈重", zero=True),
            Inp("short_margin_ratio", -1, "券資比", "%", 1, "融券餘額相對融資餘額，愈高代表放空的散戶愈多；一起看可以讓回檔變小"))),
        "price": Gate("股價有確認", "股價是不是真的在反映買盤", (HIGH, COST)),
        "calm": Gate("走勢平穩", "漲跌是不是太劇烈", (CALM,), need=False),
        "rev": Gate("營收在成長", "最近公布的月營收有沒有加速", (
            Inp("rev_accel", 1, "營收加速", "百分點", 1, "近 3 個月營收年增率，比三個月前的同一個數字高多少"),
            Inp("rev_yoy_3m", 1, "近 3 個月營收年增率", "%", 1, "最近 3 個月合計營收和去年同期比"))),
    },
    "us": {
        "big": Gate("大錢在買", "大型投資人上一季是不是在加碼", (
            Inp("f13_w_chg", 1, "集中型經理人配置變化", "基點", 1, "持股 5–100 檔、管理 1 億美元以上的投資人，平均把多少資金移到這檔股票"),
            Inp("f13_act_chg", 1, "集中型經理人持有家數變化", "百分點", 2, "持有這檔股票的集中型投資人比例，比上一季增加多少"),
            Inp("f13_top_chg", 1, "列入前十大持股的家數變化", "百分點", 2, "把它放進自己前十大持股的集中型投資人比例變化"),
            Inp("f13_breadth_chg", 1, "全部機構持有家數變化", "百分點", 2, "所有 13F 申報機構中，持有家數比例的變化"))),
        "price": Gate("股價有確認", "股價是不是真的在反映買盤", (HIGH, COST)),
    },
    "cn": {
        "big": Gate("籌碼在集中", "股東人數是不是在減少", (
            Inp("holders_chg_q", -1, "股東戶數季變化", "%", 1, "股東戶數減少，表示股票從散戶集中到少數人手上"),)),
        "price": Gate("股價有確認", "股價是不是站在高檔", (HIGH,)),
        "calm": Gate("走勢平穩", "是不是已經追高或波動太大", (
            CALM, Inp("ret_20", -1, "近 20 日漲跌", "%", 1, "短線沒有急漲，追高在陸股歷來吃虧"))),
    },
}

VERSIONS = {        # the first one is what the page opens with
    "tw": {"rev": ("積極", ("big", "short", "price", "rev")), "calm": ("穩健", ("big", "short", "price", "calm", "rev"))},
    "us": {"core": ("籌碼＋趨勢", ("big", "price"))},
    "cn": {"core": ("籌碼＋趨勢", ("big", "price", "calm"))},
}
VERSION_NOTES = {"tw": {"rev": "不管股價波動大小。報酬較高，落後指數時也落後較多", "calm": "走勢愈平穩，總分愈高。報酬較低，但比較不會大幅落後指數"}}
TOP_CAP = {"us": 1000}          # only the largest companies: the free US price history lacks most delisted small caps
NEED = {"us": "f13_w_chg"}      # stocks without this fact are not ranked
# adjustment day of the month: right after the data that matters is out (TW revenue by the 10th, US 13F by the 15th)
ANCHOR = {"tw": 11, "us": 18, "cn": 11}
Q_PHASE = {"tw": 0, "us": 1, "cn": 2}       # months of the quarterly version: 0 = Jan/Apr/.., 1 = Feb/May/.., 2 = Mar/Jun/..
SLIP_TIERS = {"tw": ((100e6, 0.001), (30e6, 0.0015), (0, 0.003))}


def points(p) -> int | None:
    """Percentile as the whole number shown on the page. Cut, not rounded: 50 means the gate is passed, 85 'best 15%'."""
    return min(99, int(float(p) * 100 + 1e-6)) if np.isfinite(p) else None


# ---------------------------------------------------------------- facts, gates, totals
def facts(ctx: S.Ctx, gates: dict | None = None) -> dict[str, np.ndarray]:
    """Raw values (days x codes) of every input used by the market's gates."""
    fs, R = ctx.fs, ctx.fs.raw
    px = np.where(np.isfinite(ctx.px), ctx.px, np.nan)
    out = {}
    with np.errstate(all="ignore"):
        for g in (gates or GATES[ctx.market]).values():
            for i in g.inputs:
                if i.key == "x_high":
                    out[i.key] = ((px / R["high250"].values - 1) * 100).astype("float32")
                elif i.key == "x_cost":
                    out[i.key] = ((px / R["cost250"].values - 1) * 100).astype("float32")
                elif i.key in fs.factors:
                    out[i.key] = fs.factors[i.key].values
    return out


def context(fs, bench) -> S.Ctx:
    """ctx.ok = stocks that are ranked; ctx.extra["buy"] = stocks that may be bought (traded value above the minimum,
    US: among the 1,000 largest). The average market is the average of the stocks that may be bought."""
    mk = fs.market
    ctx = S.make_ctx(fs, bench, S.MIN_VALUE[mk] * SOFT)
    with np.errstate(all="ignore"):
        buy = ctx.ok & (fs.raw["value20"].values >= S.MIN_VALUE[mk])
    cap = TOP_CAP.get(mk)
    if cap and "mcap" in fs.raw:
        r = np.nan_to_num(pd.DataFrame(np.where(ctx.ok, fs.raw["mcap"].values, np.nan)).rank(axis=1, ascending=False).values, nan=1e9)
        buy &= r <= cap
        ctx.ok = ctx.ok & (r <= cap * 1.2)
    ctx.extra["buy"] = buy
    ctx.extra["core"] = core_weight(ctx)
    prev = np.vstack([np.zeros((1, buy.shape[1]), bool), buy[:-1]])
    n = prev.sum(axis=1)
    ctx.ew = np.where(n >= 30, np.where(prev, ctx.ret, 0.0).sum(axis=1) / np.maximum(n, 1), 0.0)
    return ctx


def core_weight(ctx: S.Ctx) -> tuple | None:
    """(column, weight of every day) of the stock that is held at index weight, estimated from the day's company values.
    The index counts the shares that are free to trade: nearly all of TSMC's, about 80% of the other members'. Against
    four published weights of the 0050 fund (May 2025 to November 2026) the estimate was off by less than one point."""
    c = CORE.get(ctx.market)
    if not c or "mcap" not in ctx.fs.raw or c[0] not in ctx.codes:
        return None
    j = int(ctx.codes.get_loc(c[0]))
    cap = np.where(np.isfinite(ctx.px), np.nan_to_num(ctx.fs.raw["mcap"].values.astype("float64")), 0.0)
    top = -np.partition(-cap, min(c[2], cap.shape[1]) - 1, axis=1)[:, :c[2]].sum(axis=1)
    with np.errstate(all="ignore"):
        w = np.where(cap[:, j] > 0, cap[:, j] / (cap[:, j] + (top - cap[:, j]) * c[1]), np.nan)
    return j, pd.Series(w).ffill().bfill().values


def gate_percentiles(ctx: S.Ctx, V: dict, gates: dict | None = None) -> dict[str, np.ndarray]:
    out = {}
    for k, g in (gates or GATES[ctx.market]).items():
        parts = []
        for i in g.inputs:
            if i.key not in V:
                continue
            a = np.nan_to_num(V[i.key]) if i.zero else V[i.key]
            r = S.pct_rank(a, ctx.ok)
            parts.append(r if i.sign > 0 else 1 - r)
        if parts:
            out[k] = S.pct_rank(S.nanmean_stack(parts), ctx.ok)
    return out


def total(ctx: S.Ctx, G: dict, keys, V: dict | None = None) -> np.ndarray:
    """Average of the gate percentiles (NaN where the market's essential fact is missing)."""
    t = S.nanmean_stack([G[k] for k in keys if k in G])
    need = NEED.get(ctx.market)
    if need and V is not None:
        t = np.where(np.isfinite(V[need]), t, np.nan) if need in V else np.full_like(t, np.nan)
    return np.where(ctx.ok, t, np.nan).astype("float32")


def soft(market: str, keys) -> list:
    """The gates that only count in the total."""
    return [k for k in keys if k in GATES[market] and not GATES[market][k].need]


def all_pass(ctx: S.Ctx, G: dict, keys) -> np.ndarray:
    ok, free = ctx.extra["buy"].copy(), soft(ctx.market, keys)
    with np.errstate(all="ignore"):
        for k in keys:
            ok &= np.isfinite(G[k]) if k in free else G[k] >= PASS
    return ok


def slippage(ctx: S.Ctx) -> np.ndarray | None:
    tiers = SLIP_TIERS.get(ctx.market)
    if not tiers:
        return None
    v = np.nan_to_num(ctx.fs.raw["value20"].values)
    return np.select([v >= lo for lo, _ in tiers], [s for _, s in tiers]).astype("float32")


# ---------------------------------------------------------------- what following the rule earned
def phases(market: str, freq: str) -> list:
    """Three sets of adjustment days; results are averaged so that no lucky calendar decides them."""
    a = ANCHOR[market]
    return [("M", x, 0) for x in (a, (a + 9) % 28 + 1, (a + 19) % 28 + 1)] if freq == "M" else [("Q", a, p) for p in (0, 1, 2)]


def keep_mask(ctx: S.Ctx, r: np.ndarray, sched: np.ndarray, keep: float = KEEP, exit_: float | None = EXIT) -> np.ndarray:
    """Which holdings survive each day: best 15% on adjustment days, better than 40% on the others. A stock halted that
    day has no rank and is left alone; one that never trades again (delisted, merged) is closed at its last price."""
    traded = np.isfinite(ctx.px)
    T = len(traded)
    last = np.where(traded.any(axis=0), T - 1 - np.argmax(traded[::-1], axis=0), -1)
    gone = (np.arange(T)[:, None] > last[None, :]) & (last < T - 60)[None, :]
    z = np.where(np.isfinite(r), r, np.where(traded | gone, 0.0, 1.0))
    k = np.ones_like(ctx.ok) if exit_ is None else z >= exit_
    k[sched] = z[sched] >= keep
    return k


def run(ctx: S.Ctx, tot: np.ndarray, buy: np.ndarray, freq: str, n: int = N, slip=None, keep: float = KEEP, exit_: float | None = EXIT, forced: dict | None = None,
        core: bool = True):
    """Simulate the rule on three calendars. Every day is looked at; empty places are filled from the list.
    `forced`: the published orders of the model portfolio, which is one of the three (see `live`).
    `core`: hold the market's core stock at index weight (Taiwan); False = the list alone."""
    r = S.pct_rank(tot, ctx.ok)
    cw = ctx.extra.get("core") if core else None
    sims = []
    model = 0 if freq == "M" else Q_PHASE[ctx.market]
    for i, (f, a, p) in enumerate(phases(ctx.market, freq)):
        sched = S.schedule(ctx.cal, f, a, p)
        first = sched[sched >= START]
        if not len(first):
            continue
        days = np.arange(first[0], len(ctx.cal)) if exit_ is not None else first
        sims.append(S.simulate(ctx, days, buy & np.isfinite(tot), keep_mask(ctx, r, sched, keep, exit_), tot, n, start=int(first[0]),
                               ind_cap=IND_CAP, slip=slip, forced=forced if i == model else None, core=(*cw, sched) if cw else None))
    s0 = max(x.start for x in sims)
    nav = np.nanmean([x.nav / x.nav[s0] for x in sims], axis=0)
    return sims, nav, s0


def _short(p: dict | None) -> dict | None:
    if not p:
        return None
    keep = ("from", "to", "ann", "ann_b", "ann_ew", "vol", "mdd", "mdd_b", "sharpe", "sharpe_b", "te", "ir", "rdd", "t_b", "t_ew", "win_b", "win_ew", "months")
    return {k: (round(p[k], 4) if isinstance(p[k], float) else p[k]) for k in keep if p.get(k) is not None}


def result(ctx: S.Ctx, sims: list, nav: np.ndarray, s0: int, split: int, freq: str, detail: bool = True) -> dict:
    T = len(ctx.cal) - 1
    out = {"full": _short(S.perf(ctx, nav, s0, T)), "is": _short(S.perf(ctx, nav, s0, split - 1)), "oos": _short(S.perf(ctx, nav, max(s0, split), T)),
           "cost": round(float(np.mean([x.cost for x in sims])), 4), "turnover": round(float(np.mean([x.turnover for x in sims])), 2),
           "n_avg": round(float(np.mean([x.n_avg for x in sims])), 1),
           "invested": round(float(np.mean([x.invested[x.start + 1:].mean() for x in sims])), 3)}
    if not detail:
        return out
    out["years"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in y.items()} for y in S.by_year(ctx, nav, s0)]
    w = np.unique(np.r_[np.arange(s0, T + 1, 5), T])
    b = np.cumprod(1 + np.nan_to_num(ctx.bench))
    e = np.cumprod(1 + ctx.ew)
    out["curve"] = {"d": [str(ctx.cal[i].date()) for i in w], "p": [round(float(nav[i] / nav[s0]), 3) for i in w],
                    "b": [round(float(b[i] / b[s0]), 3) for i in w], "e": [round(float(e[i] / e[s0]), 3) for i in w]}
    ts = [S.trade_stats(ctx, x, s0, T) for x in sims]
    ts = [t for t in ts if t.get("win") is not None]
    if ts:
        out["trades"] = {k: round(float(np.mean([t[k] for t in ts if t.get(k) is not None])), 4)
                         for k in ("n", "win", "beat", "avg", "med", "avg_x", "avg_win", "avg_loss", "hold", "top1") if any(t.get(k) is not None for t in ts)}
    return out


# ---------------------------------------------------------------- what happened after each state
def state_table(ctx: S.Ctx, tot: np.ndarray, buy: np.ndarray, split: int) -> dict:
    """Average result after 20 / 60 / 120 days against the average tradable stock, by where the total stood."""
    r = S.pct_rank(tot, ctx.ok)
    top = np.zeros_like(ctx.ok)
    sc = np.where(buy & np.isfinite(tot), tot, -np.inf)
    kth = -np.partition(-sc, N - 1, axis=1)[:, N - 1:N]
    top = (sc >= kth) & np.isfinite(sc)
    sets = {"list": top}
    with np.errstate(all="ignore"):
        sets.update({k: (r > lo) & (r <= hi) if k != "e" else (r <= hi) for k, lo, hi in STATES})
    out = {}
    for h in (20, 60, 120):
        days, x = S.forward_excess(ctx, h)
        for k, m in sets.items():
            a, o = S.group_value(ctx, days, x, m, START), S.group_value(ctx, days, x, m, split)
            f = lambda z: None if not z else {q: (round(z[q], 4) if isinstance(z[q], float) else z[q]) for q in ("x", "beat", "t", "n", "years", "pos_years") if z.get(q) is not None}
            out.setdefault(k, {})[str(h)] = {"all": f(a), "oos": f(o)}
    return out


# ---------------------------------------------------------------- today
def us_holidays(year: int) -> set:
    """Days without trading in the US between the 18th and the 25th of a month (their adjustment day starts on the 18th)."""
    from pandas.tseries.holiday import GoodFriday, Holiday, USMartinLutherKingJr, USPresidentsDay, nearest_workday
    rules = (USMartinLutherKingJr, USPresidentsDay, GoodFriday, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday))
    return {d for r in rules for d in r.dates(pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31))}


def next_day(last: pd.Timestamp, freq: str, anchor: int, phase: int, market: str = "") -> str:
    """First weekday on or after the anchor of the next month that belongs to the schedule. US holidays are known by rule;
    the long holidays of Taiwan and China can still move a day in January, February or October."""
    y, m = last.year, last.month
    for _ in range(15):
        d = pd.Timestamp(y, m, anchor)
        closed = us_holidays(y) if market == "us" else ()
        while d.weekday() > 4 or d in closed:
            d += pd.Timedelta(days=1)
        if d > last and (freq == "M" or (y * 12 + m - 1) % 3 == phase):
            return str(d.date())
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return ""


def book(ctx: S.Ctx, sim: S.Sim, tot: np.ndarray, freq: str) -> dict:
    """The model portfolio that really follows the rule: what it holds, since when, at what price, and what to do next."""
    t = len(ctx.cal) - 1
    r = S.pct_rank(tot, ctx.ok)[max(0, t - 9):]
    names = ctx.fs.meta["name"] if "name" in ctx.fs.meta else pd.Series(dtype=str)
    nm = lambda j: str(names.get(ctx.codes[j], "") or ctx.codes[j])
    cw, core = ctx.extra.get("core"), None
    held, closed = [], []
    for a, b, j, v in sim.trades:
        row = {"c": str(ctx.codes[j]), "n": nm(j), "d": str(ctx.cal[a].date()), "r": round(float(v), 4)}     # r includes dividends and costs
        if b < 0:
            row["w"] = round(float(sim.weight[j]), 4)
        if cw and j == cw[0]:
            core = row
        elif b < 0:
            seen = r[np.isfinite(r[:, j]), j]                      # no price today (halted, or not in yet): the last total counts
            rk = float(seen[-1]) if len(seen) else None
            row.update({"k": None if rk is None else points(rk), "s": "none" if rk is None else "keep" if rk >= KEEP else
                        "next" if rk >= EXIT or not np.isfinite(ctx.px[t, j]) else "sell"})
            held.append(row)
        elif b >= t - 45:
            row["x"] = str(ctx.cal[b].date())
            closed.append(row)
    held.sort(key=lambda z: -1 if z["k"] is None else z["k"], reverse=True)
    sig = S.schedule(ctx.cal, freq, ANCHOR[ctx.market], 0 if freq == "M" else Q_PHASE[ctx.market])
    out = {"held": held, "closed": sorted(closed, key=lambda z: z["x"], reverse=True)[:20], "last": str(ctx.cal[sig[sig <= t][-1]].date()),
           "today": bool(t in set(sig.tolist())), "next": next_day(ctx.cal[t], freq, ANCHOR[ctx.market], Q_PHASE[ctx.market], ctx.market), "buys": []}
    if core:                                # the stock held at index weight: k = what the fund has today
        k = float(cw[1][t])
        core["k"] = round(k, 4)
        core["do"] = None if not out["today"] or abs(core["w"] - k) <= S.CORE_BAND else "sell" if core["w"] > k else "buy"
        out["core"] = core
    if t in sim.holdings:                   # orders decided today for the next session
        want = {str(ctx.codes[j]) for j in sim.holdings[t]}
        now = {h["c"] for h in held}
        out["buys"] = [{"c": str(ctx.codes[j]), "n": nm(j)} for j in sim.holdings[t] if str(ctx.codes[j]) not in now]
        for h in held:
            if h["c"] not in want:
                h["s"] = "sell"
    return out


def buy_list(ctx: S.Ctx, tot: np.ndarray, buy: np.ndarray, n: int = N) -> list[int]:
    """What the rule would buy if today were the first adjustment day of a new portfolio."""
    t = len(ctx.cal) - 1
    cand = np.flatnonzero(buy[t] & np.isfinite(tot[t]))
    if ctx.extra.get("core"):
        cand = cand[cand != ctx.extra["core"][0]]          # held anyway, at index weight
    cand = cand[np.argsort(-tot[t, cand], kind="stable")]
    cap, cnt, out = int(np.ceil(IND_CAP * n)), {}, []
    for j in cand:
        g = int(ctx.ind[j])
        if g >= 0:
            if cnt.get(g, 0) >= cap:
                continue
            cnt[g] = cnt.get(g, 0) + 1
        out.append(int(j))
        if len(out) >= n:
            break
    return out


def compute(fs, bench: pd.Series | None, orders: dict | None = None) -> dict | None:
    """Everything the page needs for one market with a verified rule. None for markets that only show data.
    `orders`: what the model portfolio was told on the days since it went live, {(version, freq): {date: codes}}."""
    if fs.market not in GATES:
        return None
    ctx = context(fs, bench)
    split = int(np.searchsorted(ctx.cal, pd.Timestamp(OOS_FROM)))
    V = facts(ctx)
    G = gate_percentiles(ctx, V)
    slip = slippage(ctx)
    t = len(ctx.cal) - 1
    out = {"ctx": ctx, "V": V, "G": G, "versions": {}, "n_ok": int(ctx.extra["buy"][t].sum())}
    for vk, (vname, keys) in VERSIONS[fs.market].items():
        tot = total(ctx, G, keys, V)
        buy = all_pass(ctx, G, keys)
        r = S.pct_rank(tot, ctx.ok)
        v = {"name": vname, "gates": list(keys), "total": tot, "rank": r, "pass": buy, "n_pass": int((buy[t] & np.isfinite(tot[t])).sum()),
             "list": {n: buy_list(ctx, tot, buy, n) for n in SIZES}, "perf": {}, "book": {}, "target": {}, "nav": {}}
        for freq in ("M", "Q"):
            for n in SIZES:                      # everything below is stored under e.g. "M20": monthly, 20 stocks
                key = f"{freq}{n}"
                sims, nav, s0 = run(ctx, tot, buy, freq, n, slip=slip, forced=live.forced(ctx, (orders or {}).get((vk, key))))
                v["perf"][key] = result(ctx, sims, nav, s0, split, freq)
                v["nav"][key] = np.where(np.arange(len(nav)) >= s0, nav, np.nan)
                sim = sims[0 if freq == "M" else Q_PHASE[fs.market]]
                v["book"][key] = {**book(ctx, sim, tot, freq), "live": live.model_return(ctx, sim)}
                v["target"][key] = [str(ctx.codes[j]) for j in sim.holdings.get(t, [])]
        out["versions"][vk] = v
        p = v["perf"][f"M{N}"]
        log.info("gates %s/%s: %d tradable, %d pass every gate, list %d, model holds %d", fs.market, vk, out["n_ok"], v["n_pass"],
                 len(v["list"][N]), len(v["book"][f"M{N}"]["held"]))
        if not p["full"]:
            log.warning("gates %s/%s: not enough history for results", fs.market, vk)
    return out
