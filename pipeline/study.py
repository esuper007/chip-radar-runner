"""Weekly evidence behind the rule, shown on the page's 成績與依據 section (dist/<market>/study.json).

  facts      what every single chip fact was worth on its own; used = 1 when the rule scores it that way, -1 the other way round
  drop       the rule without one of its gates; `size` the rule with 30 stocks; `alone` the list without the stock that is
             held at index weight (Taiwan)
  states     what happened after a stock stood in the best 5%, 15%, 40% ... of the market
  tried      other ways of doing it (market timing, trailing stops, more gates ...) with the same costs
  walk       the gates chosen again every January from past years only: what can be expected of the choosing itself
  published  the published chip strategies and the three strongest public strategies of the same kind (`public_tw`), re-run on our own data and costs (Taiwan), comparable funds (US)

Everything is measured after costs, with orders at the close of the session after the signal.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from . import gates as G
from . import strategy as S
from .common import log
from .prices import BENCH

# facts that are tested one by one: (factor, +1 / -1 = the side the literature or common belief calls good)
FACTS = {
    "tw": [("x_high", 1), ("x_cost", 1), ("vol_60", -1), ("foreign_ratio_chg_60", 1), ("foreign_net_20", 1), ("foreign_net_60", 1),
           ("small_chg_13w", -1), ("mid_chg_13w", 1), ("holders_chg_13w", -1), ("big1000_chg_13w", 1),
           ("foreign_streak", 1), ("foreign_ratio", 1), ("trust_net_20", 1), ("trust_net_60", 1), ("trust_streak", 1), ("big_flow_20", 1),
           ("big_flow_60", 1), ("dealer_net_20", 1), ("sbl_ratio", -1), ("sbl_dtc", -1), ("sbl_chg_20", -1), ("sbl_sell_20", -1),
           ("short_margin_ratio", 1), ("short_dtc", -1), ("margin_use", -1), ("margin_ratio", -1), ("margin_chg_20", -1),
           ("daytrade_ratio_20", -1), ("issue_250", -1), ("rev_accel", 1), ("rev_yoy_3m", 1), ("rev_yoy", 1), ("rev_high", 1)],
    "us": [("x_high", 1), ("x_cost", 1), ("vol_60", -1), ("f13_w_chg", 1), ("f13_act_chg", 1), ("f13_top_chg", 1), ("f13_breadth_chg", 1),
           ("f13_act_share", 1), ("short_interest_pct", -1), ("short_interest_dtc", -1), ("short_interest_chg", -1),
           ("short_vol_ratio_20", -1), ("ftd_pct_20", -1), ("insider_buyers_90", 1), ("insider_net_buy_90", 1), ("turnover_20", -1)],
    "cn": [("x_high", 1), ("x_cost", 1), ("vol_60", -1), ("ret_20", -1), ("holders_chg_q", -1), ("margin_chg_20", -1), ("margin_chg_5", -1),
           ("margin_amt_ratio", 1), ("short_qty_chg_20", -1), ("short_dtc", -1), ("lhb_inst_60", 1), ("insider_net_chg", 1)],
}
LABELS = {
    "x_high": "距一年高點", "x_cost": "高於一年平均成本", "vol_60": "近 60 日波動", "ret_20": "近 20 日漲跌", "turnover_20": "週轉率",
    "foreign_ratio_chg_60": "外資持股比率 60 日變化", "foreign_net_20": "外資 20 日買賣超占股本", "foreign_net_60": "外資 60 日買賣超占股本",
    "foreign_streak": "外資連買天數", "foreign_ratio": "外資持股比率", "trust_net_20": "投信 20 日買賣超占股本", "trust_net_60": "投信 60 日買賣超占股本",
    "small_chg_13w": "10 張以下持股比例一季變化", "mid_chg_13w": "100–400 張持股比例一季變化", "holders_chg_13w": "股東人數一季變化",
    "big1000_chg_13w": "千張大戶持股比例一季變化", "trust_streak": "投信連買天數", "big_flow_20": "外資＋投信 20 日買賣超占成交量", "big_flow_60": "外資＋投信 60 日買賣超占成交量",
    "dealer_net_20": "自營商（自行買賣）20 日買賣超", "sbl_ratio": "借券賣出餘額占股本", "sbl_dtc": "借券賣出回補天數", "sbl_chg_20": "借券賣出餘額 20 日變化",
    "sbl_sell_20": "借券賣出占成交量", "short_margin_ratio": "券資比（軋空）", "short_dtc": "融券回補天數", "margin_use": "融資使用率", "margin_ratio": "融資餘額占股本",
    "issue_250": "公司一年來增加的股本（扣掉配息和買回）", "margin_chg_20": "融資餘額 20 日變化", "margin_chg_5": "融資餘額 5 日變化", "daytrade_ratio_20": "當沖占成交量",
    "rev_accel": "營收加速", "rev_yoy_3m": "近 3 個月營收年增率", "rev_yoy": "單月營收年增率", "rev_high": "營收創 12 個月新高",
    "f13_w_chg": "集中型經理人配置變化", "f13_act_chg": "集中型經理人持有家數變化", "f13_top_chg": "列入前十大持股的家數變化",
    "f13_breadth_chg": "全部機構持有家數變化", "f13_act_share": "集中型經理人持有比例", "short_interest_pct": "空單占流通股數",
    "short_interest_dtc": "空單回補天數", "short_interest_chg": "空單半月變化", "short_vol_ratio_20": "場外放空量占成交量", "ftd_pct_20": "交割失敗占股本",
    "insider_buyers_90": "90 日內買進的內部人數", "insider_net_buy_90": "內部人 90 日淨買",
    "holders_chg_q": "股東戶數和上次公布比的變化", "margin_amt_ratio": "融資餘額是日均成交額的幾倍", "short_qty_chg_20": "融券餘量 20 日變化",
    "lhb_inst_60": "龍虎榜機構 60 日淨買", "insider_net_chg": "大股東與董監半年增減持",
}

# gates that were considered and left out; the yearly re-choice (walk) may still pick them
MORE = {
    "tw": {"inst": G.Gate("外資投信在買", "", (G.Inp("foreign_net_60", 1, "", "", 1, ""), G.Inp("trust_net_60", 1, "", "", 1, ""))),
           "retail": G.Gate("散戶沒擠進來", "", (G.Inp("margin_use", -1, "融資使用率", "%", 1, ""),))},
    "us": {"short": G.Gate("空方沒盯上", "", (G.Inp("ftd_pct_20", -1, "", "", 1, ""), G.Inp("short_vol_ratio_20", -1, "", "", 1, ""))),
           "insider": G.Gate("內部人買進", "", (G.Inp("insider_buyers_90", 1, "", "", 1, "", zero=True),)), "calm": G.Gate("走勢平穩", "", (G.CALM,))},
    "cn": {"short": G.Gate("空方沒盯上", "", (G.Inp("short_qty_chg_20", -1, "", "", 1, ""),)),
           "retail": G.Gate("散戶沒擠進來", "", (G.Inp("margin_chg_20", -1, "", "", 1, ""), G.Inp("margin_amt_ratio", 1, "", "", 1, "")))},
}


def _perf(ctx, sims, nav, s0, split, freq):
    return G.result(ctx, sims, nav, s0, split, freq, detail=False)


def _curve(ctx, nav, s0):
    w = np.unique(np.r_[np.arange(s0, len(nav), 5), len(nav) - 1])
    return {"d": [str(ctx.cal[i].date()) for i in w], "p": [round(float(nav[i] / nav[s0]), 3) if np.isfinite(nav[i]) else None for i in w]}


def issuance(ctx: S.Ctx) -> pd.DataFrame:
    """How much of the change of the company's value over one year was new money, not return: positive = new shares were
    sold, negative = dividends and buybacks (percent)."""
    cap = ctx.fs.raw["mcap"].where(ctx.fs.raw["mcap"] > 0).astype("float64")
    with np.errstate(all="ignore"):
        grown = np.log(cap) - np.log(cap.shift(250))
    total = pd.DataFrame(np.cumsum(np.log1p(ctx.ret), axis=0), index=cap.index, columns=cap.columns)
    return ((grown - (total - total.shift(250))) * 100).astype("float32")


# ---------------------------------------------------------------- single facts
def facts_table(ctx: S.Ctx, V: dict, split: int, h: int = 60) -> list[dict]:
    """Best 20% minus worst 20% of the market on one fact, average over the next quarter."""
    days, x = S.forward_excess(ctx, h)
    used = {i.key: i.sign for keys in G.VERSIONS[ctx.market].values() for k in keys[1] for i in G.GATES[ctx.market][k].inputs}
    ix = ctx.cal[days]
    out = []
    for name, sign in FACTS[ctx.market]:
        a = V.get(name)
        if a is None:
            if name not in ctx.fs.factors:
                continue
            a = ctx.fs.factors[name].values
        a = G.filled(ctx.fs, name, a)
        r = S.pct_rank(a, ctx.ok)[days]
        with np.errstate(all="ignore"):
            hi = np.nanmean(np.where((r > 0.8) & np.isfinite(x), x, np.nan), axis=1)
            lo = np.nanmean(np.where((r <= 0.2) & np.isfinite(x), x, np.nan), axis=1)
        d = pd.Series(sign * (hi - lo), index=ix).dropna()
        if len(d) < 60:
            continue
        q, y = d.groupby([d.index.year, d.index.quarter]).mean(), d.groupby(d.index.year).mean()
        i, o = d[d.index < ctx.cal[split]], d[d.index >= ctx.cal[split]]
        t = S._tstat(q.values, 1)
        row = {"k": name, "label": LABELS.get(name, name), "sign": sign, "used": used.get(name, 0) * sign,
               "x": round(float(d.mean()), 4), "t": round(t, 2) if t is not None else None, "years": int(len(y)), "pos": int((y > 0).sum()),
               "is": round(float(i.mean()), 4) if len(i) > 20 else None, "oos": round(float(o.mean()), 4) if len(o) > 20 else None,
               "best": round(float(np.nanmean(hi if sign > 0 else lo)), 4), "worst": round(float(np.nanmean(lo if sign > 0 else hi)), 4)}
        same = row["is"] is None or row["oos"] is None or row["is"] * row["oos"] > 0
        row["ok"] = bool(row["x"] > 0 and t is not None and t >= 2 and same)
        out.append(row)
    return out


# ---------------------------------------------------------------- other ways of doing it
def tried(ctx: S.Ctx, Gp: dict, V: dict, keys, slip, split: int, vk: str | None = None) -> list[dict]:
    R, px, own = ctx.fs.raw, np.where(np.isfinite(ctx.px), ctx.px, np.nan), G.GATES[ctx.market]
    tot, buy = G.total(ctx, Gp, keys, V), G.all_pass(ctx, Gp, keys)
    rows: list = []
    base = G.how(ctx, V, keys, vk)

    def add(name, why, sims, navs=None):
        navs, s0, T = navs or [x.nav for x in sims], max(x.start for x in sims), len(ctx.cal) - 1
        full, oos = G.across(ctx, navs, s0, T) or {}, G.across(ctx, navs, max(s0, split), T) or {}
        rows.append({"name": name, "why": why, "cost": round(float(np.mean([x.cost for x in sims])), 4), **{k: full.get(k) for k in ("ann", "mdd", "sharpe", "ir", "rdd")}, "oos": oos.get("ann")})

    def go(name, why, tot_=tot, buy_=buy, **kw):
        way = {**base, **kw}
        if kw.get("bad") is not None and base["bad"] is not None:
            way["bad"] = kw["bad"] | base["bad"]
        sims, _, s0 = G.run(ctx, tot_, buy_, "M", slip=slip, **way)
        add(name, why, sims)
        return sims, s0
    sims, s0 = go("現在的規則", "")
    fund = BENCH[ctx.market][2]
    if ctx.extra.get("core"):
        nm = ctx.fs.meta["name"].get(ctx.codes[ctx.extra["core"][0]], "")
        go(f"不另外放{nm}，{G.N} 檔平均分", f"{fund}約 {ctx.extra['core'][1][-1] * 100:.0f}% 是{nm}，這樣做等於重押它會輸給大盤", core=False)
    go("漲很多的股票不減碼", "少數大漲的股票占比會愈來愈大，一反轉就拖累全部。台股最慘的一次落後就是這樣來的", grow=None)
    go("不限制同一個題材", "官方產業分類常把同一個題材拆成好幾個產業，只限制產業擋不住", kin=None)
    if base["bad"] is not None:
        go("不看營收趨勢", "近 3 個月平均營收低於 12 個月平均，也照買、不提前賣", bad=None)
    if base["exit_"] != G.EXIT:
        go(f"總分輸給 {round((1 - G.EXIT) * 100)}% 的股票才提前換", "晚一點賣", exit_=G.EXIT)
    if ctx.extra.get("block") is not None:
        go("處置中的股票也買", "處置期間每隔幾分鐘才撮合一次，還要先付款。回測可以成交，實際很難照價買到", buy_=G.all_pass(ctx, Gp, keys, block=False))
    if any(own[k].weight > 1 for k in keys):
        go("籌碼分數不加倍", "籌碼和股價在總分裡各占一半", tot_=G.total(ctx, Gp, keys, V, once=True))
    score = [k for k in keys if not own[k].need and k != "calm"]
    if score:
        rest = [k for k in keys if k not in score]
        go("排名不看" + "和".join(own[k].name for k in score), "只用要過的關卡排名", tot_=G.total(ctx, Gp, rest, V))
    for k in keys:
        if own[k].weight == 0:
            go(f"不管「{own[k].name}」", "拿掉這個條件", buy_=G.all_pass(ctx, Gp, [q for q in keys if q != k]))
    if ctx.market == "tw":
        old = G.gate_percentiles(ctx, G.facts(ctx, MORE["tw"]), MORE["tw"]).get("inst")
        if old is not None:
            G2 = {**Gp, "big": old}
            go("籌碼關卡改看外資和投信買超", "原本的籌碼關卡。有了集保資料之後，法人買超沒有額外的幫助", tot_=G.total(ctx, G2, keys, V), buy_=G.all_pass(ctx, G2, keys))
    go("只在換股日賣，平常都不動", "總分掉很多也等到下次換股日。成績差不多時，保留能早一點換掉的規則", exit_=None)
    if "calm" in G.soft(ctx.market, keys):
        with np.errstate(all="ignore"):
            go(f"「{own['calm'].name}」也要過關才能買", "會擋掉多頭時的領漲股", buy_=buy & (Gp["calm"] >= G.PASS))
    known = ctx.extra["buy"] & np.all([np.isfinite(Gp[k]) for k in keys if own[k].need and not own[k].free], axis=0)
    go("只看總分，不要求每一關都過", "某一關很差可以靠別關補回來。不同市場、檔數和頻率的結果不一致，差距在統計上不明顯，所以保留比較容易自己檢查的規則", buy_=known)
    with np.errstate(all="ignore"):
        hi60 = pd.DataFrame(ctx.ex).rolling(60, min_periods=20).max().values
        go("移動停利：從 60 日高點回檔 15% 就賣", "常見的保護獲利做法", bad=np.nan_to_num(px / hi60 < 0.85).astype(bool))
        go("跌破季線（60 日均線）就賣", "常見的技術停損", bad=np.nan_to_num(px < R["ma60"].values).astype(bool))
        b = pd.Series(np.cumprod(1 + np.nan_to_num(ctx.bench)))
        on = (b >= b.rolling(200, min_periods=100).mean()).values
    add("大盤跌破 200 日均線時持股減半", "用大盤位置決定持股比重", sims, [_overlay(ctx, x.nav, s0, np.where(on, 1.0, 0.5)) for x in sims])
    rets = [np.r_[0.0, np.nan_to_num(x.nav[1:] / x.nav[:-1] - 1)] for x in sims]

    def calmer(x, r):
        vol = pd.Series(r).rolling(60, min_periods=40).std().values * np.sqrt(S.per_year(ctx.cal))
        with np.errstate(all="ignore"):
            return _overlay(ctx, x.nav, s0, np.nan_to_num(np.round(np.minimum(1.0, 0.15 / vol), 1), nan=1.0))
    add("波動變大時減碼", "近 60 日年化波動超過 15% 就照比例減少持股", sims, [calmer(x, r) for x, r in zip(sims, rets)])
    half = lambda r: np.r_[np.full(s0, np.nan), np.cumprod(1 + np.r_[0.0, 0.5 * r[s0 + 1:] + 0.5 * np.nan_to_num(ctx.bench[s0 + 1:])])]
    add(f"一半資金改買{fund}", "最簡單的降低相對風險做法，但多賺的部分也少一半", sims, [half(r) for r in rets])
    only = [k for k in keys if k not in ("price", "calm", "rev")]
    if only and len(only) < len(keys):
        go("只看籌碼關卡，不看股價", "單純的籌碼選股", tot_=G.total(ctx, Gp, only, V), buy_=G.all_pass(ctx, Gp, only), bad=None)
    more = {"tw": [("big1000_chg_13w", 1, "加一關：千張大戶持股增加", "最常見的集保用法"), ("margin_use", -1, "加一關：融資使用率低", "一般認為融資多的股票會被斷頭"), ("daytrade_ratio_20", -1, "加一關：當沖比低", "一般認為當沖多代表籌碼亂"),
                   ("issue_250", -1, "加一關：公司沒有增資", "公司自己賣新股票，通常被當成壞消息")],
            "us": [("short_interest_pct", -1, "加一關：空單比例低", "學術研究認為空單多的股票後來較弱"), ("insider_buyers_90", 1, "加一關：內部人買進", "內部人自己掏錢買"),
                   ("vol_60", -1, "加一關：低波動", "回檔會比較小")],
            "cn": [("short_qty_chg_20", -1, "加一關：融券沒有增加", "放空的人沒有變多"), ("lhb_inst_60", 1, "加一關：龍虎榜機構買超", "機構席位買進"),
                   ("insider_net_chg", 1, "加一關：大股東增持", "公司自己人買進")]}
    for name, sign, label, why in more.get(ctx.market, []):
        if name not in ctx.fs.factors:
            continue
        a = ctx.fs.factors[name].values
        G2 = {**Gp, "_x": S.pct_rank(sign * a, ctx.ok)}
        k2 = list(keys) + ["_x"]
        go(label, why, tot_=G.total(ctx, G2, k2, V), buy_=G.all_pass(ctx, G2, k2))
    return rows


def _overlay(ctx, nav, s0, want):
    """Scale the whole portfolio to `want` (decided at the close, done at the next one), paying costs for every change."""
    r = np.zeros(len(nav))
    r[s0 + 1:] = nav[s0 + 1:] / nav[s0:-1] - 1
    e = np.r_[want[0], want[0], want[:-2]]
    cost = sum(S.COSTS[ctx.market]) / 2
    out = np.full(len(nav), np.nan)
    out[s0] = 1.0
    prev = e[s0]
    for t in range(s0 + 1, len(nav)):
        out[t] = out[t - 1] * (1 + r[t] * e[t] - abs(e[t] - prev) * cost)
        prev = e[t]
    return out


# ---------------------------------------------------------------- choosing the gates from the past only
_job = None


def _work(x):
    return _job(x)


def _all(fn, items: list) -> list:
    """fn(item) for every item, on all processor cores. The workers are copies of this process and share its memory."""
    global _job
    _job = fn
    if (os.cpu_count() or 1) < 2:
        return [fn(x) for x in items]
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        return pool.map(_work, items, chunksize=1)


def style_of(market: str, keys) -> str:
    """Which version's way of selling a set of gates follows: the one that also has, or also lacks, the calm gate."""
    return next((vk for vk, (_, ks) in G.VERSIONS[market].items() if ("calm" in ks) == ("calm" in keys)), next(iter(G.VERSIONS[market])))


def walk(ctx: S.Ctx, Gp: dict, V: dict, slip, split: int) -> tuple[dict, dict]:
    """Every January: take the combination of gates with the best result so far (by return, and by return per unit of
    risk), use it for that year. This is the honest answer to 'would you have picked these gates in time?'
    Where a gate counts twice, counting it once is one of the choices ("x2" marks the double count).
    Returns the numbers for the page, and the daily values of both ways of choosing for three adjustment days."""
    more = G.gate_percentiles(ctx, G.facts(ctx, MORE[ctx.market]), MORE[ctx.market]) if MORE[ctx.market] else {}
    Gp = {**Gp, **more}
    ks = [k for k in list(G.GATES[ctx.market]) + list(more) if k in Gp]
    T, yr = len(ctx.cal), ctx.cal.year.values
    own = G.GATES[ctx.market]
    twice = [k for k in own if own[k].weight > 1]

    def follow(c):
        sub = [k for k in c if k != "x2"]
        sims, _, first = G.run(ctx, G.total(ctx, Gp, sub, V, once="x2" not in c), G.all_pass(ctx, Gp, sub), "M", slip=slip, few=True, **G.how(ctx, V, sub, style_of(ctx.market, sub)))
        return first, np.array([np.nan_to_num(np.r_[0, x.nav[1:] / x.nav[:-1] - 1]) for x in sims], dtype="float32")
    subs = [c for n in range(2, len(ks) + 1) for c in itertools.combinations(ks, n) if sum(own[k].weight > 0 if k in own else 1 for k in c) > 1]
    subs += [c + ("x2",) for c in subs if any(k in c for k in twice)]
    done = _all(follow, subs)
    s0 = max(f for f, _ in done)
    rets = {c: r for c, (_, r) in zip(subs, done)}                  # adjustment days x sessions
    y0 = int(yr[s0]) + 3
    a = int(np.argmax(yr == y0))
    keep = ("ann", "ann_b", "ann_ew", "mdd", "mdd_b", "sharpe", "sharpe_b", "ir", "rdd")
    keep += ("ann_lo", "ann_hi", "rdd_w", "days")
    path = lambda x: [np.r_[np.full(a - 1, np.nan), np.cumprod(1 + np.r_[0, q[a:]])] for q in x]
    short = lambda navs: {k: v for k, v in G.across(ctx, navs, a - 1, T - 1).items() if k in keep}
    names = {k: (own.get(k) or MORE[ctx.market][k]).name for k in ks}
    if twice:
        names["x2"] = "、".join(own[k].name for k in twice) + "加倍"
    out, value = {"from": str(ctx.cal[a].date()), "names": names, "v": {}}, {}
    for vk, (_, keys) in G.VERSIONS[ctx.market].items():
        style = [k for k in ("calm",) if k in keys and not own[k].need]      # what makes a version calm is its style: it stays, everything else is chosen again
        mine = [k for k in rets if all(q in k for q in style)]
        rule = tuple(k for k in ks if k in keys) + (("x2",) if any(k in keys for k in twice) else ())
        v = {"sets": len(mine), "rule": short(path(rets[rule]))}
        for crit in ("sharpe", "ann"):
            x, pick = np.zeros_like(rets[rule]), {}
            for y in range(y0, int(yr[-1]) + 1):
                past = (np.arange(T) > s0) & (yr < y)
                got = lambda k: rets[k][:, past].mean(axis=0)
                best = max(mine, key=lambda k: got(k).mean() / max(got(k).std(), 1e-9) if crit == "sharpe" else got(k).mean())
                pick[str(y)] = list(best)
                w = yr == y
                x[:, w] = rets[best][:, w]
            navs = path(x)
            value.update({f"{vk}|{crit}|{i}": nav for i, nav in enumerate(navs)})
            v[crit] = {**short(navs), "picks": pick}
        out["v"][vk] = v
    return out, value


# ---------------------------------------------------------------- published strategies
def _top(score, mask, n):
    s = np.where(mask & np.isfinite(score), score, -np.inf)
    kth = -np.partition(-s, n - 1, axis=1)[:, n - 1:n]
    return (s >= kth) & (s > -np.inf)


def _z(a, m):
    x = np.where(m, a, np.nan)
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(x, [1, 99], axis=1, keepdims=True)
        x = np.clip(x, lo, hi)
        return (x - np.nanmean(x, axis=1, keepdims=True)) / np.nanstd(x, axis=1, keepdims=True)


def published_tw(ctx: S.Ctx, split: int, slip) -> list[dict]:
    """The published rules, first in the universe the authors used (every listed stock), then only among stocks that trade
    at least NT$30m a day - what an investor could really have bought."""
    F, R = ctx.fs.factors, ctx.fs.raw
    px = np.where(np.isfinite(ctx.px), ctx.px, np.nan)
    with np.errstate(all="ignore"):
        dist = px / R["high250"].values
    listed = np.isfinite(ctx.px) & (np.cumsum(np.isfinite(ctx.px), axis=0) >= S.MIN_AGE)
    out = []

    def add(name, src, claim, note, nav, s0, sims=None, cost=None, freq="M", each=False):
        """each: the average result of the adjustment days, as for the rule itself; otherwise the result of their average value"""
        T, navs = len(ctx.cal) - 1, [x.nav for x in sims or []]
        p = {"full": G.across(ctx, navs, s0, T), "oos": G.across(ctx, navs, max(s0, split), T)} if each else {"full": G._short(S.perf(ctx, nav, s0, len(ctx.cal) - 1)), "oos": G._short(S.perf(ctx, nav, max(s0, split), len(ctx.cal) - 1))}
        out.append({"name": name, "src": src, "claim": claim, "note": note, **p,
                    "cost": round(float(np.mean([x.cost for x in sims])), 4) if sims else cost, "curve": _curve(ctx, nav, s0)})
    sbl = G.filled(ctx.fs, "sbl_ratio", F["sbl_ratio"].values)
    for tag, uni in (("全部上市櫃", listed), ("日均成交 3,000 萬以上", ctx.extra["buy"])):
        top = _top(dist, uni & (sbl <= 0.0005), 50)
        sims = [S.simulate(ctx, S.schedule(ctx.cal, "M", a), top, top, dist, 50, start=G.START, slip=slip) for a in (1, 11, 21)]
        s0 = max(x.start for x in sims)
        rare = np.mean([(R["value20"].values[t, h] < S.MIN_VALUE["tw"]).mean() for x in sims for t, h in x.holdings.items() if len(h)])
        add(f"沒有借券賣出餘額＋接近一年高點，前 50 檔（{tag}）", "TEJ 台灣經濟新報", "2013–2025 年化 21.7%（同期大盤 13.6%）",
            f"平均選到 {np.mean([x.n_avg for x in sims]):.0f} 檔" + (f"，其中 {rare * 100:.0f}% 日均成交不到 3,000 萬元，不容易買到" if rare > 0.05 else ""), np.nanmean([x.nav / x.nav[s0] for x in sims], axis=0), s0, sims)
    if "foreign_share_20" in F and np.isfinite(F["foreign_share_20"].values[split:]).any():
        large = ctx.extra["buy"] & (S.pct_rank(R["mcap"].values, listed) >= 0.7)
        ff, tf = _z(F["foreign_flow_20"].values, large), _z(F["trust_flow_20"].values, large)
        sc = _z(F["foreign_share_20"].values, large) - 0.5 * _z(np.abs(ff - tf), large)
        first = int(np.argmax(np.isfinite(sc).sum(axis=1) > 60))
        top = _top(sc, large, 50)
        sims = [S.simulate(ctx, S.schedule(ctx.cal, "Q", 1, p), top, top, sc, 50, start=max(first, G.START), value_weight=R["mcap"].values, slip=slip) for p in (0, 1, 2)]
        s0 = max(x.start for x in sims)
        add("外資成交占比高、內外資不分歧的大型股，前 50 檔，按市值加權", "TEJ 台灣經濟新報", "2020/12–2026/05 年化 30.1%（同期大盤 25.8%）",
            "每季換股", np.nanmean([x.nav / x.nav[s0] for x in sims], axis=0), s0, sims, freq="Q")
    public_tw(ctx, slip, add)
    amt = np.nan_to_num(R["trust_amt"].values)
    hold = 11
    top = _top(amt, listed & (amt > 0), 5)
    first = int(np.argmax(top.sum(axis=1) >= 5))
    w = top / np.maximum(top.sum(axis=1, keepdims=True), 1) / hold
    W = pd.DataFrame(w).rolling(hold, min_periods=1).sum().shift(2).fillna(0).values
    gross = (W * ctx.ret).sum(axis=1)
    cb, cs = S.COSTS["tw"]
    live = top.any(axis=1)
    cost = (np.roll(live, 1) * cb + np.roll(live, 1 + hold) * cs) / hold
    add("每天買投信買超金額前 5 名，抱 11 天", "政治大學碩士論文（2025）", "2015–2025 扣成本後仍優於 0050", "扣成本前年化 "
        + f"{S.perf(ctx, np.cumprod(1 + gross), first + hold + 2, len(ctx.cal) - 1)['ann'] * 100:.0f}%，交易成本吃掉大部分",
        np.cumprod(1 + gross - cost), first + hold + 2, cost=round((cb + cs) / hold * S.per_year(ctx.cal), 4))
    return out


def public_tw(ctx: S.Ctx, slip, add) -> None:
    """The three strongest strategies of the same kind whose rules are public, on what an investor could buy: the list is taken anew on
    every adjustment day, equal parts, average of the nine days."""
    F, R, buy = ctx.fs.factors, ctx.fs.raw, ctx.extra["buy"] if ctx.extra.get("block") is None else ctx.extra["buy"] & ~ctx.extra["block"]
    if "rev_trend" not in F:
        return
    px = pd.DataFrame(ctx.px).ffill(limit=5)
    x = px.values
    val = lambda k: F[k].values
    with np.errstate(all="ignore"):
        above = np.all([x > (R[k].values if k in R else px.rolling(n, min_periods=int(n * .8)).mean().values) for k, n in (("ma20", 20), ("ma60", 60), ("ma120", 120))], axis=0)
        week = pd.DataFrame(np.nan_to_num(ctx.ret)).rolling(5).mean().values
        shares = (R["trust_amt"] / px.set_axis(R["trust_amt"].index).set_axis(R["trust_amt"].columns, axis=1)).fillna(0).rolling(10).sum().values
        pool = buy & (val("rev_yoy") > 10) & (val("rev_yoy") < 150)
        rank = lambda a: S.pct_rank(np.where(pool & np.isfinite(a), a, np.nan), pool)
        four = rank(val("rev_yoy")) + rank((px / px.shift(60) - 1).values) + rank(-val("vol_60"))
        plans = [("月營收動能：近 3 個月營收高於 12 個月平均、站上月線季線半年線，漲最多的 10 檔", "FinLab", "2015–2026 年化 45.5%", "原版常選到隔天漲停、買不到的股票，也沒有成交量條件。加上原版的 10% 停損是 10.8%", buy & above & (val("rev_trend") > 0), week, 10),
                 ("投信買超＋營收動能：營收創一年新高、年增 20% 以上，投信買最多的 10 檔", "FinLab", "2015–2026 年化 33.9%", "", buy & (shares > 15000) & (val("rev_high") > 0) & (val("rev_yoy") > 20), shares, 10),
                 ("多因子：營收、動能、低波動，前 40 檔", "FinLab", "2018–2026 年化 29.5%", "原版還看 ROE，補上以後是 18.1%，和 0050 差不多", pool, four, 40)]
    for name, src, claim, note, ok, score, n in plans:
        top = _top(score, ok & np.isfinite(score), n)
        sims = []
        for f, a, p in G.phases(ctx.market, "M"):
            sc = S.schedule(ctx.cal, f, a, p)
            sims.append(S.simulate(ctx, sc, top, top, score, n, start=G.START, slip=slip))
        s0 = max(q.start for q in sims)
        add(name, src, claim, note, np.nanmean([q.nav / q.nav[s0] for q in sims], axis=0), s0, sims, each=True)


def funds_us(ctx: S.Ctx, extra: dict[str, pd.Series], split: int) -> list[dict]:
    """Funds an investor can really buy that follow the same idea (total return after their own fees)."""
    names = {"GVIP": ("高盛避險基金 VIP ETF", "買進避險基金最重倉的 50 檔（同樣來自 13F）"), "GURU": ("Global X Guru ETF", "跟隨避險基金前幾大持股（13F）"),
             "MTUM": ("iShares 動能 ETF", "只看股價動能，不看籌碼")}
    out = []
    for k, (nm, why) in names.items():
        s = extra.get(k)
        if s is None or s.empty:
            continue
        v = s.reindex(s.index.union(ctx.cal)).sort_index().ffill().reindex(ctx.cal).values.astype("float64")
        s0 = max(G.START, int(np.argmax(np.isfinite(v))))
        nav = np.where(np.arange(len(v)) >= s0, v / v[s0], np.nan)
        out.append({"name": f"{nm}（{k}）", "src": "可以直接買的基金", "claim": why, "note": "", "full": G._short(S.perf(ctx, nav, s0, len(v) - 1)),
                    "oos": G._short(S.perf(ctx, nav, max(s0, split), len(v) - 1)), "cost": None, "curve": _curve(ctx, nav, s0)})
    return out


# ---------------------------------------------------------------- looking only once a month
def catch_up(ctx: S.Ctx, sims: list, n: int, slip) -> list:
    """What somebody earns who only opens the page on the adjustment days and then trades until the holdings are the model's. The model
    itself looks every day; what it bought and sold in between is made up for late."""
    cw, out = ctx.extra.get("core"), []
    for (f, a, p), x in zip(G.phases(ctx.market, "M"), sims):
        days = [int(t) for t in S.schedule(ctx.cal, f, a, p) if t >= x.start]
        none = np.zeros_like(ctx.ok)
        out.append(S.simulate(ctx, np.array(days), none, none, np.zeros(ctx.ok.shape, "float32"), n, start=x.start, slip=slip, forced={t: list(x.holdings[t]) for t in days},
                              core=(*cw, np.array(days)) if cw else None, grow=G.GROW))
    return out


def look(ctx: S.Ctx, Gp: dict, V: dict, slip) -> dict:
    """Points a year that are lost by opening the page only on the adjustment days ({version: {"10": x, "20": y}}, monthly adjustment).
    The page says it next to the results, which assume that every order is carried out on its day."""
    T, out = len(ctx.cal) - 1, {}
    for n in G.SIZES:
        done = {}
        for vk, (_, keys) in G.VERSIONS[ctx.market].items():
            tot, buy, way = G.total(ctx, Gp, keys, V), G.all_pass(ctx, Gp, keys), G.how(ctx, V, keys, vk)
            daily = G.run(ctx, tot, buy, "M", n, slip, **way)[0]
            done[vk] = [daily, catch_up(ctx, daily, n, slip)]
        for vk, (_, two) in G.PAIRS.get(ctx.market, {}).items():
            done[vk] = [[S.Sim(G.halves(ctx, a, b)[0], max(a.start, b.start), a.invested, 0, 0, [], {}, 0.0) for a, b in zip(done[two[0]][i], done[two[1]][i])] for i in (0, 1)]
        for vk, (daily, rare) in done.items():
            a, b = (np.mean([S.perf(ctx, x.nav, max(y.start for y in s), T)["ann"] for x in s]) for s in (daily, rare))
            out.setdefault(vk, {})[str(n)] = round(float(a - b) * 100, 2)
    return out


# ---------------------------------------------------------------- all of it
def compute(fs, bench, extra: dict | None = None) -> tuple[dict, tuple]:
    """(study.json, input of walk_nav.json)"""
    ctx = G.context(fs, bench)
    if fs.market == "tw":
        fs.factors["issue_250"] = issuance(ctx)
    split = int(np.searchsorted(ctx.cal, pd.Timestamp(G.OOS_FROM)))
    V = G.facts(ctx)
    Gp = G.gate_percentiles(ctx, V)
    slip = G.slippage(ctx)
    res = {"market": fs.market, "asof": str(ctx.cal[-1].date()), "oos_from": G.OOS_FROM, "facts": facts_table(ctx, V, split), "v": {}}
    log.info("study %s: %d single facts", fs.market, len(res["facts"]))
    for vk, (_, keys) in G.VERSIONS[fs.market].items():
        tot, buy = G.total(ctx, Gp, keys, V), G.all_pass(ctx, Gp, keys)
        way = G.how(ctx, V, keys, vk)
        v = {"states": G.state_table(ctx, tot, buy if way["bad"] is None else buy & ~way["bad"], split),
             "size": {"30": {f: _perf(ctx, *G.run(ctx, tot, buy, f, 30, slip, **way), split, f) for f in ("M", "Q")}}, "drop": {}}
        if ctx.extra.get("core"):
            v["alone"] = {f: _perf(ctx, *G.run(ctx, tot, buy, f, slip=slip, core=False, **way), split, f) for f in ("M", "Q")}
        for k in keys:
            rest = [x for x in keys if x != k]
            v["drop"][k] = {f: _perf(ctx, *G.run(ctx, G.total(ctx, Gp, rest, V), G.all_pass(ctx, Gp, rest), f, slip=slip, **G.how(ctx, V, rest, vk)), split, f) for f in ("M", "Q")}
        v["tried"] = tried(ctx, Gp, V, keys, slip, split, vk)
        res["v"][vk] = v
        log.info("study %s/%s: %d variants", fs.market, vk, len(v["tried"]))
    res["look"] = look(ctx, Gp, V, slip)
    res["walk"], value = walk(ctx, Gp, V, slip, split)
    log.info("study %s: gate combinations %s", fs.market, {k: v["sets"] for k, v in res["walk"]["v"].items()})
    if fs.market == "tw":
        res["published"] = published_tw(ctx, split, slip)
    if fs.market == "us" and extra:
        res["published"] = funds_us(ctx, extra, split)
    return res, (value, ctx.bench)
