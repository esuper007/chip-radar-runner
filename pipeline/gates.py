"""籌碼關卡: which chip facts count in each market, how every stock scores on each gate, and the list that follows.

A gate is one question about a stock ("are its shares moving from small holders to large ones?"). It is answered with one to four measured facts; each
fact is turned into a percentile among all tradable stocks of that day, and the gate is the percentile of their average.
  pass      the stock is better than at least half of the market on that gate (percentile >= 50)
  total     the average of the gates of a version, again as a percentile among tradable stocks. A gate can count twice
            (US chips) or not at all (weight 0: a condition only)
  buy list  the 10 (or 20) best totals among the stocks that pass every gate, at most 30% from one industry and 30% from one
            theme (stocks that move together, whatever their industry code says). Some gates (need=False) are no condition and
            only count in the total: calm kept the leaders of every bull market off the list, and the number of
            shareholders and the dealers' buying are good at ordering stocks but poor at excluding them
  hold      on an adjustment day (monthly or quarterly) a holding stays if its total is still in the best 15%;
            on any other day it is replaced only if its total has fallen below 60% of the market (EXITS: below half of it)
  must      a gate can ask for one plain fact on top. Taiwan: the revenue of the last three months has to average more than that
            of the last twelve. A stock that fails it is not bought and, on whatever day that becomes known, sold
  pairs     two versions followed side by side with half of the money each
  size      every place gets the same money; a holding that has grown to twice its share is cut back to that. Without this
            one stock that rose sixteenfold and then lost 60% in three weeks (July 2020) caused the worst fall behind the fund
  block     Taiwan: a stock under disposition (matched only every few minutes, payment in advance) is not bought
  core      Taiwan: TSMC is always held at its weight in the 0050 fund and the list shares the rest. The fund is more than
            half TSMC, so a list of equal parts is mostly a bet against TSMC, which has nothing to do with chips.
Which facts are used was decided by what they were worth after costs (pipeline/research.py). Facts that did not help
are not scored; they are only shown for reference.

Every number of day t uses data that was public on day t, and orders execute at the close of the next session.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import live
from . import strategy as S
from .common import log
from .factors import above

N = 10                 # stocks on the list
SIZES = (10, 20)       # the page shows both
CORE = {"tw": ("2330", 0.8, 50)}     # held at index weight: code, share of the other companies' value that is free to trade, companies in the index
KEEP = 0.85            # on an adjustment day a holding stays if its total percentile is at least this (best 15%)
EXIT = 0.40            # on any other day it is replaced once 60% of the market is better
EXITS = {("tw", "rev"): 0.50}        # versions that let go earlier: tested on 2015-2026, better in all four sizes and frequencies; no difference for "calm"
PASS = 0.50            # a gate is passed when the stock is better than half of the market
IND_CAP = 0.30
KIN_CAP = 0.30         # the same for one theme (strategy.kin)
GROW = (2.0, 1.5)      # a holding that is worth more than two equal places is cut back to one and a half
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
    zero: bool = False      # no record means zero (no insider bought), not "unknown"
    scale: float = 1.0      # factor value x scale = the number shown


@dataclass(frozen=True)
class Gate:
    name: str
    ask: str
    inputs: tuple
    need: bool = True       # False: counts in the total only, a stock may be bought without passing it
    gap: str = ""           # shown when a stock has no score on this gate
    weight: int = 1         # how often it counts in the total; 0 = a condition only
    floor: float = PASS     # percentile that has to be reached
    free: bool = False      # a stock without this fact is not blocked (it cannot be bought on margin, for example)
    must: Inp | None = None      # a fact that has to be above zero, whatever the percentile; at or below it a holding is sold


HIGH = Inp("x_high", 1, "距一年高點", "%", 1, "愈接近一年高點，表示這一年買進的人幾乎都賺錢，沒有套牢賣壓")
COST = Inp("x_cost", 1, "高於一年平均成本", "%", 1, "收盤價高過最近一年所有買進者的平均成本（成交量加權），愈高代表持有者愈不急著賣")
CALM = Inp("vol_60", -1, "近 60 日年化波動", "%", 0, "波動愈小，籌碼愈穩，回檔也比較淺")

GATES = {
    "tw": {
        "big": Gate("籌碼在集中", "股票有沒有從小股東手上流向大戶", (
            Inp("small_chg_13w", -1, "10 張以下持股比例一季變化", "百分點", 2, "小股東手上的比例下降，表示股票集中到比較大的持有人手上"),
            Inp("mid_chg_13w", 1, "100–400 張持股比例一季變化", "百分點", 2, "這個級距多半是國內大戶，法人買賣超看不到他們")),
            gap="最近一季股本變動超過 3%（增資、減資或分割），或集保資料不到一季，持股級距不能前後比較，所以沒有分數，也不會買進。"),
        "short": Gate("空方沒盯上", "借券賣出和融券放空的壓力大不大", (
            Inp("sbl_dtc", -1, "借券賣出回補天數", "天", 1, "借券賣出餘額要幾天的成交量才能補完，愈多代表法人空方部位愈重"),
            Inp("short_margin_ratio", -1, "券資比", "%", 1, "融券餘額相對融資餘額，愈高代表放空的散戶愈多；一起看可以讓回檔變小")),
            gap="交易所這幾天的借券或融資融券資料沒有公布，所以沒有分數，也不會買進。"),
        "price": Gate("股價有確認", "股價是不是真的在反映買盤", (HIGH, COST)),
        "calm": Gate("走勢平穩", "漲跌是不是太劇烈", (CALM,), need=False),
        "rev": Gate("營收在成長", "最近公布的月營收有沒有加速", (
            Inp("rev_accel", 1, "營收加速", "百分點", 1, "近 3 個月營收年增率，比三個月前的同一個數字高多少"),
            Inp("rev_yoy_3m", 1, "近 3 個月營收年增率", "%", 1, "最近 3 個月合計營收和去年同期比")),
            gap="最近沒有連續公布月營收（公司漏報，或上市還不夠久），算不出成長，所以沒有分數，也不會買進。",
            must=Inp("rev_trend", 1, "近 3 個月平均營收比 12 個月平均", "%", 1, "要高於 0。低於 0 代表營收在走下坡：不買，已經持有的也賣掉")),
        "holders": Gate("股東人數減少", "持有這檔股票的人是不是變少了", (
            Inp("holders_chg_13w", -1, "股東人數一季變化", "%", 1, "同樣的股數由比較少的人持有，表示股票在集中"),), need=False),
        "dealer": Gate("自營商在買", "券商自己的資金是不是在買進", (
            Inp("dealer_net_20", 1, "自營商 20 日買賣超占股本", "%", 3, "只算自行買賣，不含為了避險的部位", scale=0.01),), need=False),
    },
    "us": {
        "big": Gate("大錢在買", "大型投資人上一季是不是在加碼", (
            Inp("f13_w_chg", 1, "集中型經理人配置變化", "基點", 1, "持股 5–100 檔、管理 1 億美元以上的投資人，平均把多少資金移到這檔股票"),
            Inp("f13_act_chg", 1, "集中型經理人持有家數變化", "百分點", 2, "持有這檔股票的集中型投資人比例，比上一季增加多少"),
            Inp("f13_top_chg", 1, "列入前十大持股的家數變化", "百分點", 2, "把它放進自己前十大持股的集中型投資人比例變化"),
            Inp("f13_breadth_chg", 1, "全部機構持有家數變化", "百分點", 2, "所有 13F 申報機構中，持有家數比例的變化")), weight=2),
        "price": Gate("股價有確認", "股價是不是真的在反映買盤", (HIGH, COST)),
    },
    "cn": {
        "big": Gate("籌碼在集中", "股東人數是不是在減少", (
            Inp("holders_chg_q", -1, "股東戶數和上次公布比的變化", "%", 1, "公司隔 10 天到一季公布一次。股東戶數減少，表示股票從散戶集中到少數人手上"),),
            gap="半年內沒有公布過股東戶數，所以沒有分數，也不會買進。"),
        "price": Gate("股價有確認", "股價是不是站在高檔", (HIGH,)),
        "calm": Gate("走勢平穩", "是不是已經追高或波動太大", (
            CALM, Inp("ret_20", -1, "近 20 日漲跌", "%", 1, "短線沒有急漲"))),
        "margin": Gate("融資沒有大增", "借錢買進的人是不是突然變多", (
            Inp("margin_chg_20", -1, "融資餘額 20 日變化", "%", 1, "融資增加最多的三分之一不買"),), weight=0, floor=0.33, free=True),
    },
}

VERSIONS = {        # the first one is what the page opens with
    "tw": {"rev": ("積極", ("big", "short", "price", "rev", "holders", "dealer")), "calm": ("穩健", ("big", "short", "price", "calm", "rev", "holders", "dealer"))},
    "us": {"core": ("籌碼＋趨勢", ("big", "price"))},
    "cn": {"core": ("籌碼＋趨勢", ("big", "price", "calm", "margin"))},
}
VERSION_NOTES = {"tw": {"rev": "不管股價波動大小", "calm": "走勢愈平穩，總分愈高"}}
PAIRS = {"tw": {"both": ("積極＋穩健", ("rev", "calm"))}}      # half of the money each, brought back to half every January
PAIR_NOTES = {"tw": {"both": "兩份名單各放一半的錢，最多持有兩倍的檔數"}}


# Sentences that claim something about results are only shown while the results say so.
def claims(market: str, study: dict | None) -> dict:
    """{fact: sentence} for facts whose weekly test (study.json) bears it out."""
    f = {x["k"]: x for x in (study or {}).get("facts") or []}
    worth = lambda k: k in f and f[k]["x"] > 0 and (f[k]["t"] or 0) > 2
    chips = [x["x"] for k, x in f.items() if k[:2] != "x_" and k[:4] != "rev_" and k != "vol_60"]
    out = {}
    if market == "tw" and worth("small_chg_13w") and f["small_chg_13w"]["x"] >= max(chips):
        out["small_chg_13w"] = "單獨檢驗時，這是台股最有效的籌碼數據"
    if market == "cn" and worth("ret_20"):
        out["ret_20"] = "過去在陸股追高，後來通常比較差"
    if market == "cn" and worth("margin_chg_20"):
        out["margin_chg_20"] = "借錢買進的人一擁而上之後，股價後來通常比較弱"
    return out


def compared(market: str, versions: dict) -> dict:
    """{version: sentence} on how the versions of a market differ, where it holds for both sizes and both frequencies."""
    if market != "tw" or not {"rev", "calm", "both"} <= set(versions):
        return {}
    p = {k: v["perf"] for k, v in versions.items()}
    every = lambda a, b, q: all(p[a][k]["full"][q] > p[b][k]["full"][q] for k in p[a])
    more, deep, mid = every("rev", "calm", "ann"), every("calm", "rev", "rdd"), every("rev", "both", "ann") and every("both", "calm", "ann")
    out = {}
    if more:
        out["rev"] = "報酬較高" + ("，落後指數時也落後較多" if deep else "")
        out["calm"] = "報酬較低" + ("，但比較不會大幅落後指數" if deep else "") + ("，搭配 20 檔落後更少" if all(p["calm"][f + "20"]["full"]["rdd"] > p["calm"][f + "10"]["full"]["rdd"] for f in "MQ") else "")
    if mid:
        out["both"] = "報酬在兩者之間" + ("，落後指數時比積極少" if every("both", "rev", "rdd") else "")
    return out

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
            for i in (*g.inputs, *((g.must,) if g.must else ())):
                if i.key == "x_high":
                    out[i.key] = above(px, R["high250"].values)
                elif i.key == "x_cost":
                    out[i.key] = above(px, R["cost250"].values)
                elif i.key in fs.factors:
                    out[i.key] = fs.factors[i.key].values
    return out


def fading(ctx: S.Ctx, V: dict, keys) -> np.ndarray | None:
    """days x codes: a gate of `keys` asks for a fact that is known and not above zero. None when no gate asks for one."""
    out = None
    for k in keys:
        g = GATES[ctx.market].get(k)
        if g and g.must and g.must.key in V:
            with np.errstate(all="ignore"):
                x = V[g.must.key] <= 0
            out = x if out is None else out | x
    return out


def how(ctx: S.Ctx, V: dict, keys, vk: str | None = None) -> dict:
    """The part of a version that decides about selling, for `run`."""
    return {"bad": fading(ctx, V, keys), "exit_": EXITS.get((ctx.market, vk), EXIT)}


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
    ctx.extra["block"] = fs.raw["punish"].values.astype(bool) if "punish" in fs.raw else None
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


def filled(fs, key: str, a: np.ndarray, rows=slice(None)) -> np.ndarray:
    """The fact with the value it is ranked with where there is none: a stock that is not in a list the exchange did publish has no
    short sellers (0). Where the list itself is missing the fact stays unknown."""
    fill = (getattr(fs, "raw", None) or {}).get(f"fill_{key}")
    return a if fill is None else np.where(np.isnan(a), fill.values[rows], a)


def gate_percentiles(ctx: S.Ctx, V: dict, gates: dict | None = None) -> dict[str, np.ndarray]:
    out = {}
    for k, g in (gates or GATES[ctx.market]).items():
        parts = []
        for i in g.inputs:
            if i.key not in V:
                continue
            a = np.nan_to_num(V[i.key]) if i.zero else filled(ctx.fs, i.key, V[i.key])
            r = S.pct_rank(a, ctx.ok)
            parts.append(r if i.sign > 0 else 1 - r)
        if parts:
            out[k] = S.pct_rank(S.snap(np.mean(parts, axis=0), S.SAME_RANK), ctx.ok)          # one of its facts is missing: no score
    return out


def total(ctx: S.Ctx, G: dict, keys, V: dict | None = None, once: bool = False) -> np.ndarray:
    """Average of the gate percentiles, each as often as it counts. NaN where the market's essential fact or a gate that has to be
    passed is missing: an average of the other gates would let missing data earn a high total. once=True: no gate counts more than once."""
    own = GATES[ctx.market]
    times = lambda k: min(own[k].weight, 1) if once else own[k].weight
    t = S.nanmean_stack([G[k] for k in keys if k in G for _ in range(times(k) if k in own else 1)])
    need = NEED.get(ctx.market)
    if need and V is not None:
        t = np.where(np.isfinite(V[need]), t, np.nan) if need in V else np.full_like(t, np.nan)
    for k in keys:
        g = own.get(k)
        if k in G and (g is None or (g.need and not g.free)):
            t = np.where(np.isfinite(G[k]), t, np.nan)
    return np.where(ctx.ok, t, np.nan)


def soft(market: str, keys) -> list:
    """The gates that only count in the total."""
    return [k for k in keys if k in GATES[market] and not GATES[market][k].need]


def unlisted(ctx: S.Ctx, k: str, p: np.ndarray) -> np.ndarray:
    """Stocks a free gate does not apply to: no figure, although the exchange's list is there (China: no margin trading)."""
    known = (getattr(ctx.fs, "raw", None) or {}).get(f"listed_{k}")
    return ~np.isfinite(p) if known is None else ~np.isfinite(p) & known.values


def all_pass(ctx: S.Ctx, G: dict, keys, block: bool = True) -> np.ndarray:
    """Which stocks may be bought. block=False ignores that a stock is under disposition."""
    ok = ctx.extra["buy"].copy()
    if block and ctx.extra.get("block") is not None:
        ok &= ~ctx.extra["block"]
    with np.errstate(all="ignore"):
        for k in keys:
            g = GATES[ctx.market].get(k)
            if g is None or g.need:
                ok &= (G[k] >= (g.floor if g else PASS)) | (unlisted(ctx, k, G[k]) if g and g.free else False)
    return ok


def slippage(ctx: S.Ctx) -> np.ndarray | None:
    tiers = SLIP_TIERS.get(ctx.market)
    if not tiers:
        return None
    v = np.nan_to_num(ctx.fs.raw["value20"].values)
    return np.select([v >= lo for lo, _ in tiers], [s for _, s in tiers]).astype("float32")


# ---------------------------------------------------------------- what following the rule earned
def phases(market: str, freq: str, few: bool = False) -> list:
    """The adjustment days the rule is tried on, the model portfolio's own first. Following the same rule from another day of
    the month changed the yearly return by up to ten points and the worst fall behind the fund by as much, so one day proves
    little: every figure is the average of nine, each followed on its own as an investor would. `few`: three of them."""
    a, q = ANCHOR[market], Q_PHASE[market]
    if few:
        return [("M", x, 0) for x in (a, (a + 9) % 28 + 1, (a + 19) % 28 + 1)] if freq == "M" else [("Q", a, (q + p) % 3) for p in (0, 1, 2)]
    if freq == "M":
        return [("M", a, 0)] + [("M", d, 0) for d in range(2, 27, 3) if abs(d - a) > 1]
    return [("Q", a, q)] + [("Q", d, p) for d in (3, 13, 23) for p in (0, 1, 2) if (d, p) != (13, q)]


def keep_mask(ctx: S.Ctx, r: np.ndarray, sched: np.ndarray, keep: float = KEEP, exit_: float | None = EXIT) -> np.ndarray:
    """Which holdings survive each day: best 15% on adjustment days, better than 40% on the others. A stock halted that
    day has no rank and is left alone; one that never trades again (delisted, merged) is closed at its last price, but only GONE sessions later: on
    the evening of its last trade nobody knew that it was the last. One that trades
    and is large enough but lacks a chip figure stays until the next adjustment day, and is sold if the figure is still missing then."""
    traded = np.isfinite(ctx.px)
    T = len(traded)
    last = np.where(traded.any(axis=0), T - 1 - np.argmax(traded[::-1], axis=0), -1)
    gone = np.arange(T)[:, None] > last[None, :] + S.GONE
    z = np.where(np.isfinite(r), r, np.where(traded | gone, 0.0, 1.0))
    k = np.ones_like(ctx.ok) if exit_ is None else (z >= exit_) | (ctx.ok & ~np.isfinite(r))
    k[sched] = z[sched] >= keep
    return k


def run(ctx: S.Ctx, tot: np.ndarray, buy: np.ndarray, freq: str, n: int = N, slip=None, keep: float = KEEP, exit_: float | None = EXIT, forced: dict | None = None,
        core: bool = True, few: bool = False, grow: tuple | None = GROW, kin: float | None = KIN_CAP, bad: np.ndarray | None = None):
    """Follow the rule from every adjustment day of `phases`. Every session is looked at; empty places are filled from the list.
    Returns the portfolios (the model portfolio first), their average value and the first day all of them exist.
    `forced`: the published orders of the model portfolio (see `live`).
    `core`: hold the market's core stock at index weight (Taiwan); False = the list alone.
    `bad[t, j]`: a further reason to sell a stock that day and not to buy it."""
    r = S.pct_rank(tot, ctx.ok)
    cw = ctx.extra.get("core") if core else None
    buy = buy & np.isfinite(tot) if bad is None else buy & np.isfinite(tot) & ~bad
    sims = []
    for i, (f, a, p) in enumerate(phases(ctx.market, freq, few)):
        sched = S.schedule(ctx.cal, f, a, p)
        first = sched[sched >= START]
        if not len(first):
            continue
        days = np.arange(first[0], len(ctx.cal)) if exit_ is not None else first
        stay = keep_mask(ctx, r, sched, keep, exit_)
        sims.append(S.simulate(ctx, days, buy, stay if bad is None else stay & ~bad, tot, n, start=int(first[0]), ind_cap=IND_CAP,
                               slip=slip, forced=None if i else forced, core=(*cw, sched) if cw else None, grow=grow, kin_cap=kin))
    s0 = max(x.start for x in sims)
    nav = np.nanmean([x.nav / x.nav[s0] for x in sims], axis=0)
    return sims, nav, s0


KEEP_PERF = ("from", "to", "ann", "ann_b", "ann_ew", "vol", "mdd", "mdd_b", "sharpe", "sharpe_b", "te", "ir", "rdd", "t_b", "t_ew", "win_b", "win_ew", "months")


def _short(p: dict | None) -> dict | None:
    if not p:
        return None
    return {k: (round(p[k], 4) if isinstance(p[k], float) else p[k]) for k in KEEP_PERF if p.get(k) is not None}


def across(ctx, navs: list, lo: int, hi: int) -> dict | None:
    """The average result of several portfolios that each follow the rule on their own adjustment day, with the lowest and
    highest yearly return and the longest fall behind the fund among them. Averaging the values first would hide what an
    investor with one adjustment day goes through."""
    ps = [q for q in (S.perf(ctx, v, lo, hi) for v in navs) if q]
    if not ps:
        return None
    out = {k: ps[0][k] if isinstance(ps[0].get(k), (str, int)) else float(np.mean([q[k] for q in ps if q.get(k) is not None]))
           for k in KEEP_PERF if any(q.get(k) is not None for q in ps)}
    out = _short(out)
    if len(ps) > 1:
        out.update({"ann_lo": round(min(q["ann"] for q in ps), 4), "ann_hi": round(max(q["ann"] for q in ps), 4), "days": len(ps)})
        if all(q.get("rdd") is not None for q in ps):
            out["rdd_w"] = round(min(q["rdd"] for q in ps), 4)
    return out


def yearly(ctx, navs: list, s0: int) -> list:
    """Average yearly results of the same portfolios."""
    ys = [S.by_year(ctx, v, s0) for v in navs]
    return [{**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in y[0].items()}, "p": round(float(np.mean([z["p"] for z in y])), 4)} for y in zip(*ys)]


def result(ctx: S.Ctx, sims: list, nav: np.ndarray, s0: int, split: int, freq: str, detail: bool = True) -> dict:
    T = len(ctx.cal) - 1
    navs = [x.nav for x in sims]
    out = {"full": across(ctx, navs, s0, T), "is": across(ctx, navs, s0, split - 1), "oos": across(ctx, navs, max(s0, split), T),
           "cost": round(float(np.mean([x.cost for x in sims])), 4), "turnover": round(float(np.mean([x.turnover for x in sims])), 2),
           "n_avg": round(float(np.mean([x.n_avg for x in sims])), 1),
           "invested": round(float(np.mean([x.invested[x.start + 1:].mean() for x in sims])), 3)}
    if not detail:
        return out
    out["own"] = across(ctx, navs[:1], s0, T)                       # the model portfolio's own adjustment day
    out["years"] = yearly(ctx, navs, s0)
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
def next_day(last: pd.Timestamp, freq: str, anchor: int, phase: int, shut=()) -> str:
    """First trading day on or after the anchor of the next month that belongs to the schedule. `shut`: weekdays without trading
    (pipeline/closed.py); without them a long holiday can move the day."""
    y, m = last.year, last.month
    for _ in range(15):
        d = pd.Timestamp(y, m, anchor)
        while d.weekday() > 4 or str(d.date()) in shut:
            d += pd.Timedelta(days=1)
        if d > last and (freq == "M" or (y * 12 + m - 1) % 3 == phase):
            return str(d.date())
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return ""


def book(ctx: S.Ctx, sim: S.Sim, tot: np.ndarray, freq: str, n: int = N, exit_: float = EXIT, bad: np.ndarray | None = None) -> dict:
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
                        "next" if rk >= exit_ or not np.isfinite(ctx.px[t, j]) else "sell"})
            if row["s"] == "keep" and np.isfinite(ctx.px[t, j]) and not np.isfinite(r[-1, j]):
                row["s"] = "next"                                  # a chip figure is missing: sold on the adjustment day if it still is
            if bad is not None and bad[t, j]:
                row["fade"] = 1
            if j in sim.trims:                                     # grown to more than twice its share: part of it is sold
                row["to"] = round(sim.trims[j], 4)
            held.append(row)
        elif b >= t - 45:
            row["x"] = str(ctx.cal[b].date())
            closed.append(row)
    held.sort(key=lambda z: -1 if z["k"] is None else z["k"], reverse=True)
    sig = S.schedule(ctx.cal, freq, ANCHOR[ctx.market], 0 if freq == "M" else Q_PHASE[ctx.market])
    last = int(sig[sig <= t][-1])                                  # the last adjustment day; its orders were carried out on the session after it (`did`)
    out = {"held": held, "closed": sorted(closed, key=lambda z: z["x"], reverse=True)[:20], "last": str(ctx.cal[last].date()), "did": str(ctx.cal[last + 1].date()) if last < t else None,
           "today": bool(t in set(sig.tolist())), "buys": [],
           "next": next_day(ctx.cal[t], freq, ANCHOR[ctx.market], Q_PHASE[ctx.market], (getattr(ctx.fs, "closed", None) or {}).get("days", ()))}
    if core:                                # the stock held at index weight: k = what the fund has today
        k = float(cw[1][t])
        core["k"] = round(k, 4)
        core["do"] = None if not out["today"] or abs(core["w"] - k) <= S.CORE_BAND else "sell" if core["w"] > k else "buy"
        out["core"] = core
    if t in sim.holdings:                   # orders decided today for the next session
        want = {str(ctx.codes[j]) for j in sim.holdings[t]}
        now = {h["c"] for h in held}
        for h in held:
            if h["c"] not in want:
                h["s"] = "sell"
        # an order needs money: what is in cash and what the sales bring in, one place after the other
        cb, cs = S.COSTS[ctx.market]
        free = 1 - sum(h["w"] for h in held) - (core or {}).get("w", 0) + sum(h["w"] if h["s"] == "sell" else h["w"] - h.get("to", h["w"]) for h in held) * (1 - cs)
        if core and core["do"] == "sell":
            free += (core["w"] - core["k"]) * (1 - cs)
        for j in sim.holdings[t]:
            w = min((1 - (float(cw[1][t]) if cw else 0)) / n, free / (1 + cb))
            if str(ctx.codes[j]) in now or w < 0.001:
                continue
            free -= w * (1 + cb)
            out["buys"].append({"c": str(ctx.codes[j]), "n": nm(j), "w": round(w, 4)})
    for h in held:
        if h["s"] == "sell":
            h.pop("to", None)
    return out


def buy_list(ctx: S.Ctx, tot: np.ndarray, buy: np.ndarray, n: int = N) -> list[int]:
    """What the rule would buy if today were the first adjustment day of a new portfolio."""
    return pick(ctx, tot, buy, n)[0]


def pick(ctx: S.Ctx, tot: np.ndarray, buy: np.ndarray, n: int = N, own: list | None = None, size: int | None = None) -> tuple[list[int], dict]:
    """The list, and the stocks with a higher total than the last one on it that were left out: {column: "ind" | "kin"}.
    `own`: stocks that are already held. They count for the limits of a portfolio of n and are not listed again, so the result is
    what would be bought next, `size` stocks of it."""
    t = len(ctx.cal) - 1
    own = [int(j) for j in own or []]
    cand = np.flatnonzero(buy[t] & np.isfinite(tot[t]))
    cand = cand[~np.isin(cand, own + ([ctx.extra["core"][0]] if ctx.extra.get("core") else []))]          # the core stock is held anyway, at index weight
    cand = cand[np.argsort(-tot[t, cand], kind="stable")]
    cap, alike, cnt, out, left = int(np.ceil(IND_CAP * n)), max(2, round(KIN_CAP * n)), {}, [], {}
    for j in own:
        cnt[int(ctx.ind[j])] = cnt.get(int(ctx.ind[j]), 0) + 1
    for j in cand:
        g = int(ctx.ind[j])
        if g >= 0 and cnt.get(g, 0) >= cap:
            left[int(j)] = "ind"
            continue
        if S.kin(ctx, t, int(j), own + out) >= alike:
            left[int(j)] = "kin"
            continue
        cnt[g] = cnt.get(g, 0) + 1
        out.append(int(j))
        if len(out) >= (size or n):
            break
    return out, left


def waiting(ctx: S.Ctx, sim: S.Sim, tot: np.ndarray, buy: np.ndarray, blocked: np.ndarray | None, n: int, buys: list | tuple = (), size: int = N) -> dict:
    """What the model portfolio would buy next, in this order, once places are free. The holdings that would be sold if today were
    an adjustment day count as free places, `buys` (today's orders) as taken ones. {"wait": codes, "left": [[code, why it is passed over]]}"""
    t = len(ctx.cal) - 1
    r = S.pct_rank(tot[t:], ctx.ok[t:])[0]
    cj, codes = ctx.extra["core"][0] if ctx.extra.get("core") else -1, {str(c): j for j, c in enumerate(ctx.codes)}
    held = [int(j) for a, b, j, _ in sim.trades if b < 0 and j != cj and (t not in sim.holdings or j in sim.holdings[t])] + [codes[x["c"]] for x in buys]
    stay = [j for j in held if r[j] >= KEEP or (not np.isfinite(r[j]) and not np.isfinite(ctx.px[t, j]))]      # halted today: it stays
    free = buy.copy()
    free[t, held] = False
    out, left = pick(ctx, tot, free, n, own=stay, size=size)
    if blocked is not None and out:
        low = min(tot[t, j] for j in out)
        with np.errstate(all="ignore"):
            left.update({int(j): "block" for j in np.flatnonzero(blocked[t] & (tot[t] >= low)) if j not in held})
    return {"wait": [str(ctx.codes[j]) for j in out], "left": [[str(ctx.codes[j]), why] for j, why in list(left.items())[:12]]}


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
        sell = how(ctx, V, keys, vk)
        bad = sell["bad"]
        fine = lambda x: x if bad is None else x & ~bad
        buy = fine(all_pass(ctx, G, keys))
        r = S.pct_rank(tot, ctx.ok)
        v = {"sims": {}, "exit": sell["exit_"], "fade": bad, "name": vname, "gates": list(keys), "total": tot, "rank": r, "pass": buy, "n_pass": int((buy[t] & np.isfinite(tot[t])).sum()),
             "list": {}, "left": {}, "perf": {}, "book": {}, "target": {}, "nav": {}}
        blocked = ctx.extra["block"] & fine(all_pass(ctx, G, keys, block=False)) if ctx.extra["block"] is not None else None      # good enough, but under disposition
        for n in SIZES:
            v["list"][n], v["left"][n] = pick(ctx, tot, buy, n)
            if blocked is not None and v["list"][n]:
                low = min(tot[t, j] for j in v["list"][n])
                with np.errstate(all="ignore"):
                    v["left"][n].update({int(j): "block" for j in np.flatnonzero(blocked[t] & (tot[t] >= low))})
        for freq in ("M", "Q"):
            for n in SIZES:                      # everything below is stored under e.g. "M20": monthly, 20 stocks
                key = f"{freq}{n}"
                sims, nav, s0 = run(ctx, tot, buy, freq, n, slip=slip, forced=live.forced(ctx, (orders or {}).get((vk, key))), **sell)
                v["sims"][key] = sims
                v["perf"][key] = result(ctx, sims, nav, s0, split, freq)
                for i, x in enumerate(sims):             # the value from every adjustment day, for the three-market portfolio
                    v["nav"][f"{key}|{i}"] = np.where(np.arange(len(nav)) >= s0, x.nav, np.nan)
                sim = sims[0]
                b = book(ctx, sim, tot, freq, n, sell["exit_"], bad)
                v["book"][key] = {**b, **waiting(ctx, sim, tot, buy, blocked, n, b["buys"]), "live": live.model_return(ctx, sim)}
                v["target"][key] = [str(ctx.codes[j]) for j in sim.holdings.get(t, [])]
        out["versions"][vk] = v
        p = v["perf"][f"M{N}"]
        log.info("gates %s/%s: %d tradable, %d pass every gate, list %d, model holds %d", fs.market, vk, out["n_ok"], v["n_pass"],
                 len(v["list"][N]), len(v["book"][f"M{N}"]["held"]))
        if not p["full"]:
            log.warning("gates %s/%s: not enough history for results", fs.market, vk)
    for vk, (vname, two) in PAIRS.get(fs.market, {}).items():
        out["versions"][vk] = pair(ctx, vname, *(out["versions"][x] for x in two), split)
    return out


# ---------------------------------------------------------------- two versions side by side
def halves(ctx: S.Ctx, a: S.Sim, b: S.Sim) -> tuple[np.ndarray, float]:
    """Value of two portfolios that start with half of the money each and are brought back to that every January (paying for what
    is moved), and the share of the first one today."""
    s0, T = max(a.start, b.start), len(ctx.cal)
    out, p, fee = np.full(T, np.nan), np.array([0.5, 0.5]), sum(S.COSTS[ctx.market])
    out[s0] = 1.0
    ga, gb = (np.r_[1.0, np.nan_to_num(x.nav[1:] / x.nav[:-1], nan=1.0)] for x in (a, b))
    for t in range(s0 + 1, T):
        p = p * (ga[t], gb[t])
        if ctx.cal[t].year != ctx.cal[t - 1].year:
            v = p.sum()
            v -= abs(p[0] - v / 2) * fee
            p = np.array([v / 2, v / 2])
        out[t] = p.sum()
    return out, float(p[0] / p.sum())


def merge(a: dict, b: dict, wa: float) -> dict:
    """One book out of two. A stock in both has the sum of its weights; when only one of them trades it, `to` is what is left."""
    ws, held = (wa, 1 - wa), {}
    for x, w in zip((a, b), ws):
        for h in x["held"]:
            y = held.setdefault(h["c"], {"rows": [], "w": 0.0, "new": 0.0})
            y["rows"].append((h, w * h["w"]))
            y["w"] += w * h["w"]
            y["new"] += 0.0 if h["s"] == "sell" else w * h.get("to", h["w"])
    buys: dict = {}
    for x, w in zip((a, b), ws):
        for h in x["buys"]:
            if h["c"] in held:
                held[h["c"]]["new"] += w * h["w"]
            else:
                y = buys.setdefault(h["c"], {"c": h["c"], "n": h["n"], "w": 0.0})
                y["w"] = round(y["w"] + w * h["w"], 4)
    rows = []
    for c, y in held.items():
        rs = [r for r, _ in y["rows"]]
        r = {"c": c, "n": rs[0]["n"], "d": min(q["d"] for q in rs), "r": round(sum(q["r"] * v for q, v in y["rows"]) / max(y["w"], 1e-9), 4), "w": round(y["w"], 4)}
        ks = [q["k"] for q in rs if q["k"] is not None]
        r["k"] = round(sum(ks) / len(ks)) if ks else None
        st = {q["s"] for q in rs}
        r["s"] = "sell" if y["new"] < 1e-6 else "keep" if "keep" in st else "next" if st & {"next", "sell"} else "none"
        if any(q.get("fade") for q in rs):
            r["fade"] = 1
        if r["s"] != "sell" and abs(y["new"] - y["w"]) > 0.02 * y["w"]:
            r["to"] = round(y["new"], 4)
        rows.append(r)
    rows.sort(key=lambda z: -1 if z["k"] is None else z["k"], reverse=True)
    out = {k: a[k] for k in ("last", "did", "today", "next")}
    out.update({"held": rows, "buys": list(buys.values()), "closed": sorted([h for x in (a, b) for h in x["closed"] if h["c"] not in held], key=lambda z: z["x"], reverse=True)[:20]})
    if "core" in a and "core" in b:
        c = {**a["core"], "w": round(wa * a["core"]["w"] + (1 - wa) * b["core"]["w"], 4)}
        c["do"] = None if not a["today"] or abs(c["w"] - c["k"]) <= S.CORE_BAND else "sell" if c["w"] > c["k"] else "buy"
        out["core"] = c
    line = [c for q in itertools.zip_longest(a["wait"], b["wait"]) for c in q if c and c not in held and c not in buys]
    out["wait"] = list(dict.fromkeys(line))[:N]
    out["left"] = [list(x) for x in {c: w for c, w in a["left"] + b["left"] if c not in held and c not in out["wait"]}.items()][:12]
    la, lb = a.get("live"), b.get("live")
    out["live"] = {**la, "r": round((la["r"] + lb["r"]) / 2, 4)} if la and lb else None
    return out


def pair(ctx: S.Ctx, name: str, a: dict, b: dict, split: int) -> dict:
    """The two versions followed side by side, in the same form as a version of its own."""
    v = {"name": name, "gates": max(a["gates"], b["gates"], key=len), "rank": (a["rank"] + b["rank"]) / 2, "n_pass": int((a["pass"][-1] | b["pass"][-1]).sum()),
         "exit": EXIT, "pair": True, "list": {}, "left": {}, "perf": {}, "book": {}, "nav": {}}
    v["total"], v["pass"] = v["rank"], a["pass"] & b["pass"]
    for n in SIZES:
        v["list"][n] = list(dict.fromkeys(j for q in itertools.zip_longest(a["list"][n], b["list"][n]) for j in q if j is not None))
        v["left"][n] = {**b["left"][n], **a["left"][n]}
    for key, sa in a["sims"].items():
        sb, both, share = b["sims"][key], [], []
        for x, y in zip(sa, sb):
            nav, w = halves(ctx, x, y)
            share.append(w)
            hold = {t: sorted(set(x.holdings[t]) | set(y.holdings[t])) for t in x.holdings if t in y.holdings}
            both.append(S.Sim(nav, max(x.start, y.start), (x.invested + y.invested) / 2, (x.turnover + y.turnover) / 2, (x.cost + y.cost) / 2, x.trades + y.trades, hold,
                              float(np.mean([len(h) for h in hold.values()])) if hold else 0.0))
        s0 = max(x.start for x in both)
        v["perf"][key] = result(ctx, both, np.nanmean([x.nav / x.nav[s0] for x in both], axis=0), s0, split, key[0])
        for i, x in enumerate(both):
            v["nav"][f"{key}|{i}"] = np.where(np.arange(len(x.nav)) >= s0, x.nav, np.nan)
        v["book"][key] = merge(a["book"][key], b["book"][key], share[0])
    return v
