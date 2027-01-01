"""個股最佳化: which variables suit each stock, whether that would have worked, and what they say today.

One stock has some 130 months of history. Trying dozens of variables and thresholds on it always finds something that fitted
the past, so nothing here is believed because it fitted. Every year from 2019 on is scored with what was known on its first
day, and a stock only gets a buy or sell when its own scores did better than chance on years they had not seen.

  level   where a variable stands: against the stock's own last three years (O) and against the market that day (C), 0 to 1
  slope   within one stock, how much more the next 20 sessions brought (beyond the average stock) when the level was higher
  peers   the slope of the whole market, moved towards the stock's industry and size
  shrunk  the stock's own slope counts for as much as stocks really differ from each other (empirical Bayes)
  score   the eight variables with the strongest shrunk slopes, added up; as a percentile of the day
  advice  buy when the score and the market's gate total are both in the best 30%, sell when both are weak, and
          neither when the same advice was wrong on this stock before (`honest`)

Tested since 2019 (see `lesson`, measured again every week): choosing for each stock from its own history alone did not carry over to the next year in any
market, and stocks did not differ in a lasting way. The market's rule stayed the better guide, which is why it has to agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import strategy as S
from .factors import snap
from .gates import filled
from .common import log

H = 20                   # sessions that are predicted
TOP = 8                  # variables in a stock's score
FIRST = 2019             # first year that is scored without having been seen
MIN_WEEKS = 104          # history a slope needs
RECORD = 52              # scored weeks a stock's record needs
SAID = 8                 # weeks of the same advice before it is judged
PASS_T = 1.0             # the record passes from this t value on
BUY, SELL_OWN, SELL_RULE = 0.70, 0.50, 0.40
WIN, WIN_MIN = 156, 52   # weeks of "its own last three years"

# key: (label, group). Everything else a market has is a sum of these or has too little history.
VARS = {
    "foreign_net_20": ("外資 20 日買賣超", "chip"), "trust_net_20": ("投信 20 日買賣超", "chip"), "foreign_net_60": ("外資 60 日買賣超", "chip"), "trust_net_60": ("投信 60 日買賣超", "chip"),
    "dealer_net_20": ("自營商 20 日買賣超", "chip"), "foreign_streak": ("外資連續買賣天數", "chip"), "trust_streak": ("投信連續買賣天數", "chip"), "foreign_ratio": ("外資持股比率", "chip"),
    "foreign_ratio_chg_60": ("外資持股比率 60 日變化", "chip"), "margin_ratio": ("融資餘額占股本", "chip"), "margin_chg_20": ("融資餘額 20 日變化", "chip"), "margin_chg_5": ("融資餘額 5 日變化", "chip"),
    "margin_use": ("融資使用率", "chip"), "short_margin_ratio": ("券資比", "chip"), "sbl_ratio": ("借券賣出餘額占股本", "chip"), "sbl_chg_20": ("借券賣出餘額 20 日變化", "chip"),
    "sbl_sell_20": ("借券賣出占成交量", "chip"), "sbl_dtc": ("借券賣出回補天數", "chip"), "short_dtc": ("融券回補天數", "chip"), "daytrade_ratio_20": ("當沖占成交量", "chip"),
    "le10_pct": ("10 張以下持股比例", "chip"), "m100_400_pct": ("100–400 張持股比例", "chip"), "big400_pct": ("400 張以上大戶持股", "chip"), "small_chg_13w": ("10 張以下持股一季變化", "chip"),
    "mid_chg_13w": ("100–400 張持股一季變化", "chip"), "big1000_chg_13w": ("千張大戶持股一季變化", "chip"), "holders_chg_13w": ("股東人數一季變化", "chip"), "big400_chg_4w": ("400 張大戶持股 4 週變化", "chip"),
    "big_flow_20": ("法人 20 日買賣超占成交量", "chip"), "big_flow_60": ("法人 60 日買賣超占成交量", "chip"), "foreign_flow_20": ("外資 20 日買賣超占成交量", "chip"), "trust_flow_20": ("投信 20 日買賣超占成交量", "chip"),
    "foreign_share_20": ("外資成交比重", "chip"),
    "short_vol_ratio_20": ("放空量占成交量", "chip"), "short_interest_pct": ("空單占流通股數", "chip"), "short_interest_chg": ("空單變化", "chip"), "short_interest_dtc": ("空單回補天數", "chip"),
    "ftd_pct_20": ("交割失敗占股本", "chip"), "insider_net_buy_90": ("內部人 90 日淨買", "chip"), "insider_buyers_90": ("90 日內買進的內部人數", "chip"), "inst_own_pct": ("機構持股比例", "chip"),
    "f13_breadth_chg": ("機構持有家數變化", "chip"), "f13_act_chg": ("集中型經理人家數變化", "chip"), "f13_top_chg": ("列入前十大的家數變化", "chip"), "f13_w_chg": ("集中型經理人配置變化", "chip"), "f13_act_share": ("集中型經理人持有比例", "chip"),
    "margin_amt_ratio": ("融資餘額是日均成交額的倍數", "chip"), "short_qty_chg_20": ("融券餘量 20 日變化", "chip"), "north_pct": ("陸股通持股", "chip"), "lhb_inst_60": ("龍虎榜機構 60 日淨買", "chip"),
    "holders_chg_q": ("股東戶數和上次公布比的變化", "chip"), "insider_net_chg": ("大股東與董監半年增減持", "chip"),
    "rev_yoy_3m": ("近 3 個月營收年增率", "fund"), "rev_yoy": ("單月營收年增率", "fund"), "rev_accel": ("營收加速", "fund"),
    "x_cost": ("高於一年平均成本", "tech"), "ret_20": ("近 20 日漲跌", "tech"), "vol_60": ("近 60 日波動", "tech"), "turnover_20": ("20 日周轉率", "tech"),
    "t_ret5": ("近 5 日漲跌", "tech"), "t_ret60": ("近 60 日漲跌", "tech"), "t_ret120": ("近半年漲跌", "tech"), "t_ret250": ("近一年漲跌", "tech"), "t_ret250x20": ("近一年漲跌（不含最近一個月）", "tech"),
    "t_bias22": ("月線乖離", "tech"), "t_bias50": ("50 日線乖離", "tech"), "t_bias120": ("半年線乖離", "tech"), "t_bias240": ("年線乖離", "tech"), "t_align": ("均線多頭排列", "tech"),
    "t_rsi": ("RSI（14 日）", "tech"), "t_high": ("距一年高點", "tech"), "t_low": ("高於一年低點", "tech"), "t_vol": ("成交值放大", "tech"),
}
# Whether a stock's own history is used alone or together with its peers was chosen from tests on 2019-2026; `lesson` measures both
# again every week, so the page shows today's figures and not those of the day the choice was made.
ALONE = ("us",)


def technical(px: np.ndarray, value20: np.ndarray):
    """(name, days x codes), one after the other: all of them at once would need gigabytes."""
    p = pd.DataFrame(px).ffill(limit=5)
    for n in (5, 60, 120, 250):
        yield f"t_ret{n}", p / p.shift(n) - 1
    yield "t_ret250x20", p.shift(20) / p.shift(250) - 1
    mean = lambda n: p.rolling(n, min_periods=int(n * .8)).mean()
    m10, m22, m50 = mean(10), mean(22), mean(50)
    bias = p / m50 - 1
    yield "t_bias22", p / m22 - 1
    yield "t_bias50", bias
    yield "t_align", ((m10 / m22 - 1 > 1e-9).astype("float32") + (m22 / m50 - 1 > 1e-9)).where(m50.notna()) + 0.001 * snap(bias.clip(-1, 1), 6)        # equal averages are equal
    del m10, m22, m50, bias
    for n in (120, 240):
        yield f"t_bias{n}", p / mean(n) - 1
    r = p.pct_change(fill_method=None)
    up, dn = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
    del r
    yield "t_rsi", up / (up + dn)
    del up, dn
    yield "t_high", p / p.rolling(250, min_periods=120).max() - 1
    yield "t_low", p / p.rolling(250, min_periods=120).min() - 1
    v = pd.DataFrame(value20)
    yield "t_vol", v / v.shift(20).rolling(100, min_periods=60).mean() - 1


def weeks(cal: pd.DatetimeIndex) -> np.ndarray:
    """Position of the last session of every calendar week. The last one is today."""
    k = cal.to_period("W-SUN").asi8
    return np.flatnonzero(np.r_[k[1:] != k[:-1], True])


def own_level(x: np.ndarray) -> np.ndarray:
    """Share of the stock's own last three years that was lower than now. Only looks back."""
    out = np.full(x.shape, np.nan, "float32")
    for t in range(WIN_MIN, len(x)):
        w = x[max(0, t - WIN + 1):t + 1]
        n = np.isfinite(w).sum(axis=0)
        with np.errstate(all="ignore"):
            q = ((w < x[t]).sum(axis=0) + 0.5 * (w == x[t]).sum(axis=0)) / np.maximum(n, 1)
        out[t] = np.where((n >= WIN_MIN) & np.isfinite(x[t]), q, np.nan)
    return out


def slopes(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple:
    """Within every column: slope of y on x, its squared error (neighbouring weeks share most of their outcome) and the weeks used."""
    ok = np.isfinite(x) & np.isfinite(y) & mask
    n = ok.sum(axis=0).astype("float64")
    a, b = np.where(ok, x, 0).astype("float64"), np.where(ok, y, 0).astype("float64")
    n1 = np.maximum(n, 1)
    ma, mb = a.sum(axis=0) / n1, b.sum(axis=0) / n1
    sxx = (a * a).sum(axis=0) - n * ma * ma
    sxy = (a * b).sum(axis=0) - n * ma * mb
    syy = (b * b).sum(axis=0) - n * mb * mb
    good = sxx > np.maximum(n, 1) * 0.005
    beta = np.where(good, sxy / np.maximum(sxx, 1e-9), np.nan)
    rss = np.maximum(syy - np.nan_to_num(beta) * sxy, 1e-12)
    se2 = np.where(good, rss / np.maximum(n - 2, 1) * (H / 5) / np.maximum(sxx, 1e-9), np.nan)
    return beta, se2, n


class Data:
    """Everything on weekly rows: w positions, levels {(kind, key): weeks x codes}, y the outcome beyond the average stock."""

    def __init__(self, ctx, factors: dict, value20: np.ndarray, size: np.ndarray | None, rule: np.ndarray):
        self.w = w = weeks(ctx.cal)
        self.alone = ctx.market in ALONE
        self.year = ctx.cal[w].year.values
        self.ok, self.buy, self.ind = ctx.ok[w], ctx.extra["buy"][w], np.asarray(ctx.ind)
        self.rule = rule[w]
        self.level = {}
        for src in (factors.items(), technical(np.asarray(ctx.px, "float64"), value20)):
            for k, v in src:
                if k not in VARS:
                    continue
                v = np.asarray(v)[self.w]                                     # weekly rows only
                x = np.asarray(filled(getattr(ctx, "fs", None), k, np.asarray(v, "float32"), self.w), "float32")
                x = np.where(np.isfinite(x), x, np.nan)
                if (np.isfinite(x) & self.ok).sum() < 0.05 * self.ok.sum():
                    continue
                self.level["O", k], self.level["C", k] = own_level(x), S.pct_rank(x, self.ok)
        self.size = S.pct_rank(np.asarray(size if size is not None else value20, "float32")[w], self.ok)
        self.y = {h: self.outcome(ctx, h) for h in (H, 60)}

    def outcome(self, ctx, h: int) -> np.ndarray:
        """Return from the close after the row to h sessions later, minus the average stock. Not known yet = NaN."""
        T, avg = len(ctx.px), np.cumprod(1 + ctx.ew)
        y = np.full(self.ok.shape, np.nan, "float32")
        for i, t in enumerate(self.w):
            if t + 1 + h < T:
                with np.errstate(all="ignore"):
                    r = ctx.ex[t + 1 + h] / ctx.ex[t + 1] - 1
                y[i] = np.where(np.isfinite(ctx.px[t]) & np.isfinite(r), r - (avg[t + 1 + h] / avg[t + 1] - 1), np.nan)
        return y

    def known(self, row: int, h: int = H) -> int:
        """How many rows have an outcome that was complete before `row`."""
        return int(np.searchsorted(self.w + 1 + h, self.w[row], side="left"))


def fit(D: Data, row: int) -> list[dict]:
    """Slopes of every variable from what was known at `row`: the stock's own, its peers' and the shrunk one."""
    n0 = D.known(row)
    y, mask = np.clip(D.y[H][:n0], -.6, .6), D.ok[:n0]
    N = y.shape[1]
    with np.errstate(all="ignore"):
        s = np.where(mask[-52:], D.size[:n0][-52:], np.nan)
        cnt = np.isfinite(s).sum(axis=0)
        third = np.digitize(np.where(cnt > 0, np.nansum(s, axis=0) / np.maximum(cnt, 1), .5), [1 / 3, 2 / 3])
    groups = [np.flatnonzero(D.ind == g) for g in np.unique(D.ind) if g >= 0] + [np.flatnonzero(third == g) for g in range(3)]
    out = []
    for (kind, k), x in D.level.items():
        b, se2, n = slopes(x[:n0], y, mask)
        good = (n >= MIN_WEEKS) & np.isfinite(b) & np.isfinite(se2)
        if good.sum() < 50:
            continue
        b, se2, b0, e0 = np.where(good, b, np.nan), np.where(good, se2, np.nan), np.where(good, b, 0.0), np.where(good, se2, 0.0)
        wt = np.where(good, 1 / (e0 + np.nanmedian(se2)), 0.0)
        g = (wt * b0).sum() / wt.sum()
        tau2 = max((wt * (b0 - g) ** 2).sum() / wt.sum() - (wt * e0).sum() / wt.sum(), 0.0)       # how much stocks differ beyond chance
        peers = np.full(N, g)
        for q in groups:
            m = q[good[q]]
            if len(m) >= 8:
                gv = 4 / (1 / np.maximum(se2[m], 1e-12)).sum()       # stocks of a group move together: four times the naive error
                peers[q] += ((wt[m] * b0[m]).sum() / wt[m].sum() - g) * (tau2 / (tau2 + gv))
        own = np.where(good, tau2 / (tau2 + np.where(good, se2, 1.0)), 0.0) if tau2 else np.zeros(N)
        t = b / np.sqrt(se2)
        use = b0 if D.alone else own * b0 + (1 - own) * peers
        out.append({"kind": kind, "k": k, "b": b, "t": t, "peers": peers, "use": use, "rank": np.abs(np.nan_to_num(t) if D.alone else use), "own": 1.0 if D.alone else float(own[good].mean())})
    return out


def best(res: list[dict]) -> np.ndarray:
    """Indices of the variables that count most, per stock (TOP x codes): the strongest shrunk slope, or the surest own slope where peers are left out."""
    return np.argsort(-np.stack([r["rank"] for r in res]), axis=0, kind="stable")[:TOP]


def score(D: Data, res: list[dict], rows: np.ndarray) -> np.ndarray:
    top, use = best(res), np.stack([r["use"] for r in res])
    N = use.shape[1]
    J, out, cnt = np.arange(N), np.zeros((len(rows), N)), np.zeros((len(rows), N))
    for q in top:
        for i in np.unique(q):
            s = J[q == i]
            x = D.level[res[i]["kind"], res[i]["k"]][np.ix_(rows, s)] - .5
            ok = np.isfinite(x)
            out[:, s] += np.where(ok, x * use[i, s], 0)
            cnt[:, s] += ok
    return np.where(cnt >= TOP // 2, out / np.maximum(cnt, 1), np.nan).astype("float32")


def walk(D: Data) -> tuple[np.ndarray, list[dict]]:
    """Scores of every year from FIRST on as percentiles of the day, each from slopes known on the year's first row; and the last year's slopes."""
    sc, res = np.full(D.ok.shape, np.nan, "float32"), []
    for y in range(FIRST, int(D.year[-1]) + 1):
        rows = np.flatnonzero(D.year == y)
        if len(rows) and D.known(rows[0]) >= MIN_WEEKS:
            res = fit(D, rows[0]) or res
            if res:
                sc[rows] = score(D, res, rows)
    return S.pct_rank(sc, D.ok), res


def signals(sc: np.ndarray, rule: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(all="ignore"):
        return (sc >= BUY) & (rule >= BUY), (sc < SELL_OWN) & (rule < SELL_RULE)


def honest(D: Data, sig: np.ndarray, sign: int) -> np.ndarray:
    """A stock on which the same advice was wrong on average so far (after at least SAID weeks of it) does not get it again.
    Every row only counts advice whose outcome was known by then."""
    v = np.clip(D.y[H], -1, 3)
    m = sig & D.buy & np.isfinite(v)
    n = np.vstack([np.zeros((1, m.shape[1])), np.cumsum(m, axis=0)])
    s = np.vstack([np.zeros((1, m.shape[1])), np.cumsum(np.where(m, v, 0), axis=0)])
    k = np.array([D.known(i) for i in range(len(D.w))])
    return ~((n[k] >= SAID) & (s[k] * sign <= 0))


def passed(D: Data, sc: np.ndarray, y: int) -> tuple[np.ndarray, np.ndarray]:
    """On the first day of year y: which stocks have a record, and for which of them their own score had worked."""
    row = int(np.flatnonzero(D.year == y)[0])
    n = D.known(row)
    b, se2, cnt = slopes(sc[:n], np.clip(D.y[H][:n], -1, 3), D.buy[:n])
    with np.errstate(all="ignore"):
        t = np.where(cnt >= RECORD, b / np.sqrt(se2), np.nan)
    return np.isfinite(t), np.nan_to_num(t, nan=-9) > PASS_T


def evidence(D: Data, sc: np.ndarray) -> dict:
    """What followed the advice in years the scores had not seen, for stocks that had passed by then and for the others."""
    ys = [y for y in range(FIRST + 3, int(D.year[-1]) + 1) if (D.year == y).any()]
    if not ys:
        return {}
    has, ok = np.zeros(D.ok.shape, bool), np.zeros(D.ok.shape, bool)
    for y in ys:
        a, b = passed(D, sc, y)
        has[D.year == y], ok[D.year == y] = a, b
    up, dn = signals(sc, D.rule)
    up, dn = up & honest(D, up, 1), dn & honest(D, dn, -1)
    has &= D.buy
    out = {"from": ys[0], "to": ys[-1], "share": round(float((ok & has).sum() / max(has.sum(), 1)), 3)}
    for nm, m in (("pass", has & ok), ("fail", has & ~ok)):
        for h in (H, 60):
            v = np.clip(D.y[h], -1, 3)
            r = {}
            for s, sig in (("buy", up), ("sell", dn)):
                by = [float(np.nanmean(a)) for y in ys if np.isfinite(a := week_mean(v, sig & m, D.year == y)).any()]
                r[s] = round(float(np.mean(by)), 4) if by else None
                r["_" + s] = by
            r["years"] = [sum(a > b for a, b in zip(r["_buy"], r["_sell"])), min(len(r["_buy"]), len(r["_sell"]))]
            out.setdefault(nm, {})[str(h)] = {k: x for k, x in r.items() if k[0] != "_"}
    return out


def week_mean(v: np.ndarray, m: np.ndarray, rows: np.ndarray) -> np.ndarray:
    m = m[rows] & np.isfinite(v[rows])
    n = m.sum(axis=1)
    return np.where(n > 0, np.where(m, v[rows], 0).sum(axis=1) / np.maximum(n, 1), np.nan)


def agreement(D: Data, sc: np.ndarray) -> float | None:
    """Rank correlation between the score of a week and the next 20 sessions across stocks, averaged over the weeks."""
    y = np.where(D.ok & np.isfinite(sc), D.y[H], np.nan)
    a = S.pct_rank(np.where(np.isfinite(y), sc, np.nan), D.ok)
    b = S.pct_rank(y, D.ok)
    with np.errstate(all="ignore"):
        a, b = a - np.nanmean(a, axis=1, keepdims=True), b - np.nanmean(b, axis=1, keepdims=True)
        ic = np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    ic = ic[np.isfinite(ic)]
    return round(float(ic.mean()), 3) if len(ic) else None


def held(go: np.ndarray, out: np.ndarray, can: np.ndarray) -> np.ndarray:
    """In from a week with `go` until one with `out`, weeks x codes."""
    pos, p = np.zeros(go.shape, bool), np.zeros(go.shape[1], bool)
    for t in range(len(go)):
        p = (p & ~out[t]) | (go[t] & can[t])
        pos[t] = p
    return pos


def lesson(ctx, factors: dict, value20: np.ndarray, size: np.ndarray | None, rule: np.ndarray) -> dict:
    """What "find the best rule for every stock" would have earned. For every stock each variable, both directions and two levels; each
    January the rule with the best past record is taken and followed for that year, in the index fund while out of the stock. Points a year
    beyond the fund, after costs. Also how well the two ways of choosing agree with what came next, and whether the slopes of the first half
    (before 2021) are found again in the second."""
    D = Data(ctx, factors, value20, size, rule)
    T, n = len(ctx.px), len(D.w)
    at = np.minimum(D.w + 1, T - 1)                                                        # orders fill at the close after the weekly row
    fund = np.cumprod(1 + np.nan_to_num(ctx.bench))
    x = np.zeros(D.ok.shape)
    with np.errstate(all="ignore"):
        x[:-1] = np.clip(np.nan_to_num(ctx.ex[at[1:]] / ctx.ex[at[:-1]] - 1), -.7, 1.5) - (fund[at[1:]] / fund[at[:-1]] - 1)[:, None]
    cb, cs = S.COSTS[ctx.market]
    years = [int(y) for y in np.unique(D.year)]
    rows = [np.flatnonzero(D.year == y) for y in years]
    sums, squares = [], []
    for lv in D.level.values():
        for up in (1, -1):
            z = np.asarray(lv, "float32") if up > 0 else 1 - np.asarray(lv, "float32")
            for q in (.6, .8):
                with np.errstate(all="ignore"):
                    pos = held(z >= np.float32(q), z < .5, D.buy)
                ch = np.diff(np.vstack([np.zeros((1, pos.shape[1]), bool), pos]).astype("int8"), axis=0)
                g = np.where(pos, x, 0) - np.where(ch > 0, cb, 0) - np.where(ch < 0, cs, 0)
                sums.append([g[r].sum(axis=0) for r in rows]), squares.append([(g[r] ** 2).sum(axis=0) for r in rows])
    A, B = np.array(sums), np.array(squares)                                               # rules x years x codes
    weeks_, can = np.array([len(r) for r in rows]), np.array([D.buy[r].mean(axis=0) for r in rows])
    past, later, plus, used = [], [], [], []
    J = np.arange(A.shape[2])
    for i, y in enumerate(years):
        if y < FIRST or weeks_[i] < 26:
            continue
        w = weeks_[:i].sum()
        mu = A[:, :i].sum(axis=1) / w
        ir = S.snap(mu / np.sqrt(np.maximum(B[:, :i].sum(axis=1) / w - mu ** 2, 1e-9)), 7)
        best_, use = ir.argmax(axis=0), (can[:i].sum(axis=0) >= 2) & (can[i] > .5)
        if not use.any():
            continue
        past.append(mu[best_, J][use].mean() * 50), later.append((A[best_, i, J][use] / weeks_[i] * 50).mean()), plus.append((A[best_, i, J][use] > 0).mean())
        used.append(y)
    mid, luck = int(np.searchsorted(D.year, 2021)), []
    y_ = np.clip(D.y[H], -.6, .6)
    for lv in (D.level.values() if mid > MIN_WEEKS else ()):                                 # the record has to reach back before 2021
        a, b = slopes(lv[:mid - 5], y_[:mid - 5], D.ok[:mid - 5]), slopes(lv[mid:], y_[mid:], D.ok[mid:])
        g = np.isfinite(a[0]) & np.isfinite(b[0]) & (a[2] >= MIN_WEEKS) & (b[2] >= MIN_WEEKS)
        if g.sum() > 50:
            c = np.corrcoef(pd.Series(S.snap(a[0][g], 9)).rank(), pd.Series(S.snap(b[0][g], 9)).rank())[0, 1]
            luck.append(c)
    ic = {}
    for name, alone in (("ic_own", True), ("ic_peers", False)):
        D.alone = alone
        ic[name] = agreement(D, walk(D)[0])
    f = lambda v: round(float(np.mean(v)) * 100, 1) if len(v) else None
    return {"on": str(ctx.cal[-1].date()), "from": used[0] if used else None, "to": used[-1] if used else None, "rules": len(A), "past": f(past), "next": f(later),
            "plus": round(float(np.mean(plus)) * 100) if plus else None, "luck": round(float(np.mean(luck)), 2) if luck else None, **ic}


def compute(ctx, factors: dict, value20: np.ndarray, size: np.ndarray | None, rule: np.ndarray, block: np.ndarray | None = None, tested: dict | None = None) -> dict | None:
    """`rule`: percentile of the market's gate total (days x codes). `tested`: what `lesson` found (weekly). Returns what the page shows."""
    D = Data(ctx, factors, value20, size, rule)
    sc, res = walk(D)
    if not res:
        return None
    y = int(D.year[-1])
    has, good = passed(D, sc, y)
    up, dn = signals(sc, D.rule)
    top, i = best(res), len(D.w) - 1
    hu, hd = honest(D, up, 1)[i], honest(D, dn, -1)[i]
    T = np.stack([np.abs(np.nan_to_num(r["t"])) for r in res])
    mine = np.argsort(-T, axis=0, kind="stable")
    pt = lambda x: None if not np.isfinite(x) else min(99, int(float(x) * 100 + 1e-6))
    eff = lambda b: None if not np.isfinite(b) else round(float(b) * 50, 2)                 # points a month between a level of 75 and one of 25
    names = sorted({r["k"] for r in res})
    vi = {k: n for n, k in enumerate(names)}
    v20 = np.clip(D.y[H], -1, 3)
    rows = {}
    for j in np.flatnonzero(D.ok[i] & np.isfinite(sc[i])):
        lv = lambda r: pt(D.level[r["kind"], r["k"]][i, j])
        used = [[vi[(r := res[q])["k"]], int(r["kind"] == "O"), eff(r["use"][j]), lv(r)] for q in top[:, j][:5]]
        seen, own = set(), []
        for q in mine[:, j]:                                                                # the three that fitted this stock best, each fact once
            r = res[q]
            if r["k"] in seen or not np.isfinite(r["b"][j]):
                continue
            seen.add(r["k"])
            own.append([vi[r["k"]], int(r["kind"] == "O"), eff(r["b"][j]), lv(r), eff(r["peers"][j])])
            if len(own) == 3:
                break
        rec = []
        for sig in (up, dn):
            m = sig[:, j] & D.buy[:, j] & np.isfinite(v20[:, j])
            rec += [int(m.sum()), round(float(v20[m, j].mean()), 4) if m.any() else None]
        bl = bool(block is not None and block[-1, j])
        can = bool(D.buy[i, j]) and not bl
        st = "none" if not has[j] else "fail" if not good[j] else ("sell" if hd[j] else "doubt") if dn[i, j] else ("buy" if hu[j] else "doubt") if up[i, j] and can else "hold"
        rows[str(ctx.codes[j])] = [st, pt(sc[i, j]), pt(D.rule[i, j]), rec, used, own]
    ev = evidence(D, sc)
    log.info("own %s: %d stocks, %d variables, %d passed, %d buy, %d sell", ctx.market, len(rows), len(names), sum(r[0] in ("buy", "sell", "hold", "doubt") for r in rows.values()),
             sum(r[0] == "buy" for r in rows.values()), sum(r[0] == "sell" for r in rows.values()))
    return {"asof": str(ctx.cal[-1].date()), "year": y, "alone": D.alone, "vars": [[VARS[k][0], VARS[k][1]] for k in names], "own": round(float(np.mean([r["own"] for r in res])), 3),
            "tested": tested, "evidence": ev, "rows": rows}
