"""Invented markets with every awkward case in them: python acceptance/fake.py <folder> [market ...]

No real figure is in here. The stores have the layout of the real ones, so the real program can build a page from them, and the
second program (recalc/) can check it. Cases: a halt with a reduction of capital, a day no source has, days on which the exchange was closed or the source has no volumes, a stock that came from the
emerging board, a fresh listing, delistings, splits both ways, skipped and zero sales, a company without margin trading, a table
that did not come out, counts that became public on the same day, many equal figures, prices at the daily limit, thin and cheap stocks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

START, END = "2022-11-01", "2026-09-30"


def save(root: Path, market: str, name: str, df: pd.DataFrame) -> None:
    d = root / market
    d.mkdir(parents=True, exist_ok=True)
    df = df.assign(date=pd.to_datetime(df["date"]))
    for y, g in df.groupby(df["date"].dt.year):
        g.reset_index(drop=True).to_parquet(d / f"{name}_{y}.parquet", index=False)


def long(w: pd.DataFrame, **cols) -> pd.DataFrame:
    """several wide frames -> one long one; rows where the first is missing are left out"""
    first = next(iter(cols))
    out = {k: v.stack(future_stack=True) for k, v in cols.items()}
    x = pd.DataFrame(out).dropna(subset=[first]).reset_index()
    x.columns = ["date", "code", *cols]
    return x


def walk(rng, cal, n, start, vol=.018, drift=.0004):
    """Prices that move in groups: every third stock follows one of four themes."""
    T = len(cal)
    theme = rng.normal(0, .012, (T, 4))
    g = rng.integers(0, 4, n)
    r = rng.normal(drift, vol, (T, n)) * rng.uniform(.5, 1.6, n) + theme[:, g] * (np.arange(n) % 3 == 0) + rng.normal(0, .006, (T, 1))
    r = np.clip(r, -.09, .09)
    return start * np.exp(np.cumsum(r, axis=0))


def taiwan(root: Path, seed: int = 1, n: int = 110) -> None:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(START, END)
    every, cal = cal, cal[rng.random(len(cal)) > .02]
    codes = ["2330"] + [str(c) for c in sorted(rng.choice(np.arange(1101, 9959), n - 1, replace=False)) if c != 2330]
    n, T = len(codes), len(cal)
    F = lambda a: pd.DataFrame(a, index=cal, columns=codes)
    tick = lambda p: np.where(p >= 1000, np.round(p / 5) * 5, np.where(p >= 100, np.round(p * 2) / 2, np.where(p >= 50, np.round(p * 10) / 10, np.round(p * 20) / 20)))
    p = walk(rng, cal, n, rng.uniform(15, 400, n))
    shares = np.round(rng.lognormal(18.6, .9, n) / 1000) * 1000
    shares[0], p[:, 0] = 2.5e10, p[:, 0] / p[0, 0] * 500
    S = np.repeat(shares[None, :], T, 0)
    close, event = tick(p), np.ones((T, n))                     # event: what one old share became on that day, in price terms
    vol = np.round(rng.lognormal(0, .5, (T, n)) * S * .006 * rng.uniform(.3, 2, n))
    vol[:, 1:] = np.maximum(vol[:, 1:], np.round(3e7 * rng.uniform(.2, 8, n)[1:] / p[:, 1:] * rng.lognormal(0, .4, (T, n - 1))))
    halt = np.zeros((T, n), bool)
    ex = []
    for j in range(1, n):
        for t in rng.choice(np.arange(20, T - 5), 3, replace=False):                                # dividends
            d = round(close[t - 1, j] * rng.uniform(.01, .05), 2)
            ref = round(close[t - 1, j] - d, 2)
            close[t:, j] = tick(close[t:, j] * ref / close[t - 1, j])
            ex.append({"date": cal[t], "code": codes[j], "pre_close": close[t - 1, j], "ref_price": ref, "mkt": "TWSE" if j % 2 else "TPEx", "j": j, "t": t})
    official, tref = [e for e in ex if e["mkt"] == "TWSE"], [e for e in ex if e["mkt"] == "TPEx"]
    adj = np.ones((T, n))
    for e in ex:
        adj[:e["t"], e["j"]] *= e["ref_price"] / e["pre_close"]
    ycl, yad = close.copy(), close * adj
    for k, j in enumerate((5, 6, 7, 8)):                                                            # halts with fewer shares afterwards
        a, b, f = 300 + 110 * k, 308 + 110 * k, (2.0, 1.25, 1.6, .5)[k]
        halt[a:b, j] = True
        close[b:, j] = tick(close[b:, j] * f)
        ycl[:b, j] *= f                                           # the other source carries the price over the halt
        yad[:b, j] *= f
        yad[b:, j], ycl[b:, j] = yad[b:, j] * f, close[b:, j]
        ycl[a:b, j], yad[a:b, j] = ycl[a - 1, j], yad[a - 1, j]
        S[b:, j] = np.round(S[b:, j] / f)
    for j in range(9, 24):                                                                          # days without a single trade
        for t in rng.choice(np.arange(30, T), 6, replace=False):
            if not any(e["j"] == j and abs(e["t"] - t) < 2 for e in ex):
                halt[t, j] = True
                ycl[t, j], yad[t, j] = ycl[t - 1, j], yad[t - 1, j]
    lost = np.zeros((T, n), bool)
    for j in range(24, 34):                                                                         # and one day before them that no source has
        t = int(rng.integers(T - 200, T - 3))
        halt[t:t + 2, j] = True
        lost[t:t + 2, j] = True
    first = np.zeros(n, int)
    first[34:38] = (T - 420, T - 330, T - 200, T - 60)                                               # came from the emerging board: the other source knows them longer
    first[38:40] = (T - 300, T - 120)                                                                # fresh listings
    last = np.full(n, T)
    last[40:43] = (T - 250, T - 90, T - 20)                                                          # gone
    t = np.arange(T)[:, None]
    there = (t >= first) & (t < last) & ~halt
    yhave = (t >= np.where((np.arange(n) >= 34) & (np.arange(n) < 38), 0, first)) & (t < last) & ~lost
    close[:, 43], ycl[:, 43], yad[:, 43] = close[:, 43] / 40, ycl[:, 43] / 40, yad[:, 43] / 40         # below ten dollars
    vol[:, 44:47] /= 200                                                                            # hardly traded
    for j in range(47, 52):                                                                          # locked at the limit
        q = int(rng.integers(280, T - 2))
        for x in (close, ycl, yad):
            x[q:, j] *= close[q - 1, j] * 1.1 / close[q, j] if x is close else ycl[q - 1, j] * 1.1 / ycl[q, j] if x is ycl else yad[q - 1, j] * 1.1 / yad[q, j]
        close[q:, j] = np.round(close[q:, j], 2)
        ycl[q:, j] = close[q:, j]
    C = F(np.where(there, close, np.nan))
    V = F(np.where(there, vol, np.nan))
    mk = pd.Series(["TWSE" if j % 2 else "TPEx" for j in range(n)], index=codes)
    put = lambda name, df: save(root, "tw", name, df)
    withm = lambda df: df.assign(mkt=df["code"].map(mk))
    put("quote", withm(long(C, close=C, volume=V, value=C * V)).assign(name=lambda d: "股" + d["code"]))
    y = long(C, close=F(np.where(yhave, ycl, np.nan)), adj_close=F(np.where(yhave, yad, np.nan)), volume=F(np.where(yhave, np.where(halt, 0, vol), np.nan)))
    shut = [d for d in every if d not in cal and d > cal[280]][-4:]                                 # typhoons: the exchange is closed, the other source repeats the day before
    put("price", pd.concat([y, *(y[y["date"] == cal[cal < d][-1]].assign(date=d, volume=0) for d in shut)], ignore_index=True).sort_values(["date", "code"], ignore_index=True))
    put("exright", pd.DataFrame(official).drop(columns=["j", "t"]))
    nr = C.copy()
    for e in tref:
        if np.isfinite(C.iat[e["t"] - 1, e["j"]]):
            nr.iat[e["t"] - 1, e["j"]] = e["ref_price"]
    put("tpex_ref", long(C, close=C.loc[:, mk == "TPEx"], next_ref=nr.loc[:, mk == "TPEx"], shares=F(S).loc[:, mk == "TPEx"]))
    flow = lambda s: F(np.where(there, np.round(rng.normal(0, 1, (T, n)) * vol * s), np.nan))
    fo, fd, tr, ds, dh = flow(.12), flow(.005), flow(.04), flow(.02), flow(.02)
    tr = tr.where(rng.random((T, n)) > .3, 0)
    put("inst", withm(long(C, inst_total=fo + fd + tr + ds + dh, foreign=fo, foreign_dealer=fd, trust=tr, dealer_self=ds, dealer_hedge=dh, foreign_gross=fo.abs() * 3, trust_gross=tr.abs() * 2)))
    lv = lambda lo, hi, s: np.exp(np.cumsum(rng.normal(0, s, (T, n)), axis=0)) * rng.uniform(lo, hi, n)
    mb = F(np.where(there, np.round(S / 1000 * lv(.002, .03, .02)), np.nan))
    sb = F(np.where(there, np.round(mb.fillna(0) * lv(.0, .1, .03)), np.nan))
    sl = F(np.where(there, np.round(S * lv(.0, .01, .03)), np.nan))
    mb.iloc[:, 52:55], sb.iloc[:, 52:55] = np.nan, np.nan           # no margin trading in these
    mb.iloc[:, 55], sb.iloc[:, 55] = 0, 0                          # allowed, but nobody does it
    mb.iloc[-40:, 56], sb.iloc[-40:, 56] = 0, 25                   # only short sellers
    sl.iloc[:, 57:60] = np.nan                                     # cannot be borrowed
    gap = T - 90
    for x in (mb, sb, sl):
        x.iloc[gap:gap + 6, [j for j in range(n) if j % 2 == 0]] = np.nan                            # one exchange's table stayed away for six days
    put("margin", withm(long(mb, margin_bal=mb, short_bal=sb, margin_limit=F(np.round(S / 4000)), margin_buy=mb, margin_sell=mb, short_sell=sb, offset=sb)))
    put("sbl", withm(long(sl, sbl_bal=sl, sbl_sell=(sl * .1).round(), sbl_return=(sl * .1).round())))
    fr = F(np.where(there, np.round(np.clip(lv(5, 60, .004), 0, 90), 2), np.nan))
    put("qfii", withm(long(fr, foreign_ratio=fr, shares=F(S), foreign_shares=(F(S) * fr / 100).round(), foreign_cap=F(np.full((T, n), 100.)))))
    put("daytrade", withm(long(C, daytrade_shares=(V * rng.uniform(.1, .6, (T, n))).round())))
    fri = cal[[i for i in range(T) if i == T - 1 or cal[i].week != cal[i + 1].week]]
    W = len(fri)
    wk = lambda lo, hi, s, nd: pd.DataFrame(np.round(np.clip(rng.uniform(lo, hi, n) + np.cumsum(rng.normal(0, s, (W, n)), axis=0), .5, 95), nd), index=fri, columns=codes)
    t10, t100 = wk(5, 40, .15, 2), wk(2, 15, .12, 2)
    for x in (t10, t100):
        x.iloc[:, 60:80] = np.round(x.iloc[:, 60:80] * 5) / 5       # many equal changes
        x.iloc[:, 80] = np.nan                                     # never in the table
        x.iloc[30:34] = np.nan                                     # four weeks missing
        x.iloc[-14:-12, 81] = np.nan
    hd = pd.DataFrame(np.round(rng.uniform(3e3, 2e5, n) * np.exp(np.cumsum(rng.normal(0, .008, (W, n)), axis=0))), index=fri, columns=codes)
    put("tdcc", long(t10, le10_pct=t10, m100_400_pct=t100, holders=hd, big400_pct=wk(20, 70, .2, 2), big1000_pct=wk(10, 60, .2, 2), retail_pct=t10 + 5, mid_pct=t100 + 3, big1000_holders=(hd / 100).round(), retail_holders=(hd * .9).round(), avg_lots_per_holder=hd / 10))
    mon = pd.period_range("2021-06", "2026-08", freq="M")
    rows, rv = [], rng.uniform(1e5, 5e7, n) * np.exp(np.cumsum(rng.normal(.008, .09, (len(mon), n)), axis=0))
    rv[:, 82] = 0                                                 # no sales at all
    rv[20:23, 83] = 0
    for i, m in enumerate(mon):
        q = m + 1
        for j, c in enumerate(codes):
            if (j == 84 and i % 7 == 3) or (j == 85 and i == len(mon) - 2) or (j == 86 and i < len(mon) - 5):      # skipped reports, a young company
                continue
            rows.append({"code": c, "rev": float(round(rv[i, j])), "rev_ly": float(round(rv[i - 12, j])) if i >= 12 else float(round(rv[i, j] * .9)), "ym": m.year * 100 + m.month, "date": pd.Timestamp(q.year, q.month, 11)})
    put("revenue", pd.DataFrame(rows))
    put("insider", pd.DataFrame([{"code": c, "mkt": mk[c], "insider_shares": 1e6, "insider_pledge": float(j % 50) * 1e4, "date": d} for d in pd.date_range("2026-04-01", "2026-08-01", freq="MS") for j, c in enumerate(codes)]))
    put("punish", pd.DataFrame([{"date": cal[t], "code": codes[j], "start": cal[t + 1], "end": cal[min(T - 1, t + 11)], "mkt": mk[codes[j]]} for j in range(1, n, 4) for t in rng.choice(np.arange(262, T - 2), 3, replace=False)]))
    ind = ["半導體", "光電", "鋼鐵", "航運", "", "食品", "通信網路", "金融保險"]
    put("universe", pd.DataFrame({"code": codes, "name": ["股" + c for c in codes], "industry": [ind[int(x)] for x in rng.integers(0, 8, n)], "mkt": mk.values, "date": cal[-1]}))
    bench(root, "tw", cal, rng)
    put("fx", pd.concat([pd.DataFrame({"date": cal, "code": c, "rate": v * np.exp(np.cumsum(np.random.default_rng(len(c) + int(v)).normal(0, .004, len(cal)))), "src": "official"}) for c, v in (("USDTWD", 31.5), ("USDCNY", 7.1))]))


def bench(root: Path, market: str, cal, rng) -> None:
    save(root, market, "bench", pd.DataFrame({"date": cal, "code": "x", "adj_close": 100 * np.exp(np.cumsum(rng.normal(.0004, .01, len(cal))))}))


def prices(root: Path, market: str, rng, cal, codes, *, lo, hi, value, cut=(), flat=(), half=(), shut=()) -> tuple:
    """Adjusted and split-adjusted prices of one source, with suspended days that carry the old price and no volume."""
    n, T = len(codes), len(cal)
    F = lambda a: pd.DataFrame(a, index=cal, columns=codes)
    p = np.round(walk(rng, cal, n, rng.uniform(lo, hi, n)), 2)
    v = np.round(value * rng.uniform(.3, 6, n) / p * rng.lognormal(0, .4, (T, n)))
    adj = np.ones((T, n))
    for j in range(n):
        for t in rng.choice(np.arange(20, T - 5), 2, replace=False):
            adj[:t, j] *= 1 - rng.uniform(.005, .03)
    for j in flat:
        t = int(rng.integers(280, T - 30))
        for a, b in ((t, t + 12), (T - 26, T - 20)):
            p[a:b, j], v[a:b, j] = p[a - 1, j], 0
    have = np.ones((T, n), bool)
    for j, (a, b) in dict(cut).items():
        have[:a, j], have[b:, j] = False, False
    c, a = np.where(have, p, np.nan), p * adj
    for t in half:                                                                                  # a half day: the source has the prices but no volumes
        v[t] = 0
    for t in shut:                                                                                  # a holiday: it repeats the day before
        p[t], v[t], a[t], c[t] = p[t - 1], 0, a[t - 1], c[t - 1]
    save(root, market, "price", long(F(p), close=F(c), adj_close=F(a), volume=F(v)))
    bench(root, market, cal, rng)
    return F(np.where(have, p, np.nan)), F(v)


def america(root: Path, seed: int = 2, n: int = 130) -> None:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(START, END)
    T = len(cal)
    AZ = [chr(65 + i) for i in range(26)]
    codes = sorted({"".join(rng.choice(AZ, int(rng.integers(2, 5)))) for _ in range(n)} | {"QQ-B", "QQ", "ETFX", "NOTE"})
    n = len(codes)
    P, V = prices(root, "us", rng, cal, codes, lo=8, hi=300, value=2e7, flat=(3, 4, 5), cut={6: (T - 300, T), 7: (T - 120, T), 8: (0, T - 200), 9: (0, T - 30), **{60 + i: (0, T - 90 - 12 * i) for i in range(24)}, **{100 + i: (0, T - 60 - 20 * i) for i in range(0, 20, 2)}, **{101 + i: (T - 68 - 20 * i, T) for i in range(0, 20, 2)}})      # many are bought by others while somebody holds them
    put = lambda name, df: save(root, "us", name, df)
    cik = {c: 1000 + i for i, c in enumerate(codes)}
    cik["QQ-B"] = cik["QQ"]
    cik["NOTE"] = 312070
    new = {codes[101 + i]: (codes[100 + i], cal[T - 62 - 20 * i]) for i in range(0, 20, 2)}                     # ten companies change their ticker: same company, same security number
    for c, (o, _) in new.items():
        cik[c] = cik[o]
    put("universe", pd.DataFrame({"code": codes, "cik": [cik[c] for c in codes], "name": [c + " Inc" for c in codes], "mkt": "NYSE", "date": cal[-1]}))
    put("funds", pd.DataFrame({"code": ["ETFX"], "reason": "ETF", "date": cal[-5]}))
    put("sic", pd.DataFrame({"cik": list(dict.fromkeys(cik.values())), "date": cal[-9]}).assign(sic=lambda d: rng.choice([3674, 2834, 7372, 6021, 1311, 4911, 5411, 9999], len(d))))
    sp = pd.DataFrame([{"date": cal[int(rng.integers(300, T - 20))], "code": codes[j], "ratio": r} for j, r in ((10, 4.), (11, .1), (12, 2.), (12, 3.), (13, .05))])
    put("splits", sp)
    later = pd.DataFrame(1., index=cal, columns=codes)
    for r in sp.itertuples():
        later.loc[later.index < r.date, r.code] *= r.ratio
    base = pd.Series(np.round(rng.lognormal(18.5, 1, n)), index=codes)
    qs = pd.date_range("2022-03-31", END, freq="QE")
    hist = [{"date": q + pd.Timedelta(days=30), "cik": cik[c], "shares": round(base[c] * (1 + .01 * i) / later[c].asof(max(q + pd.Timedelta(days=30), cal[0])))} for i, q in enumerate(qs) for j, c in enumerate(codes) if c != "QQ-B" and j not in (14, 15, 16) and not (j in (17, 18) and i > 2) and not (20 <= j < 60 and i < 11) and not (20 <= j < 30 and i % 4)]
    hist += [{"date": pd.Timestamp("2022-02-01") + pd.Timedelta(days=int(d)), "cik": 900000 + int(d), "shares": 1e6} for d in rng.integers(0, 1700, 1500)]       # companies that are not traded report on every other day
    put("shares_hist", pd.DataFrame(hist))                         # three companies never reported, two stopped three years ago, forty only report since the end of 2024, ten of them once a year
    put("shares", pd.DataFrame([{"cik": cik[c], "shares": base[c], "end": "2026-07-28", "date": cal[-1]} for j, c in enumerate(codes) if j not in (14, 15, 16, 17, 18) and c != "QQ-B"]))
    cusip = {c: f"{i:08d}{i % 10}" for i, c in enumerate(codes)}
    cusip.update({c: cusip[o] for c, (o, _) in new.items()})
    rows = []
    act = pd.Series(rng.integers(5, 300, n), index=codes).astype(float)
    for i, q in enumerate(qs):
        act = (act * np.exp(rng.normal(0, .12, n))).round().clip(1)
        act["QQ"], act["QQ-B"] = (90. + i, 110. + i) if i < 12 else (230. + i, 120. + i)       # the class that institutions prefer changes
        for c in codes:
            if c not in new and not (c == codes[19] and i % 5 == 0):
                rows.append({"cusip": cusip[c], "inst_shares": int(base[c] * rng.uniform(.3, .8) / later[c].asof(max(q, cal[0]))), "n_mgr": int(act[c] * 3), "n_act": act[c], "n_top": round(act[c] * .3), "w_act": act[c] * rng.uniform(.005, .03), "n_all": 5000 + 40 * i, "n_act_all": 2000 + 10 * i, "date": q, "seen": q + pd.Timedelta(days=75) if i == len(qs) - 3 else pd.NaT})
    f13 = pd.DataFrame(rows)
    f13["seen"] = pd.to_datetime(f13["seen"])
    put("f13", f13)
    days = pd.bdate_range("2022-11-15", END)[::3]
    put("ftd", pd.DataFrame([{"date": d, "code": c if c != "QQ-B" else "QQB", "cusip": cusip[c], "fails": float(rng.integers(0, 50000))} for d in days for c in codes if not (c in new and d < new[c][1]) and not any(c == o and d >= t for o, t in new.values())]))
    sv = (V * .4).round()
    s = long(sv, short_vol=(sv * rng.uniform(.3, .6, (T, n))).round(), short_exempt=sv * 0, total_vol=sv)
    put("shortvol", s.assign(code=s["code"].replace("QQ-B", "QQ/B")))
    semi = [d for d in pd.date_range("2022-11-15", END, freq="SME")]
    put("si", pd.DataFrame([{"code": c, "si": int(base[c] * rng.uniform(.005, .1)), "si_prev": 0, "adv": 1, "dtc": 1., "date": d - pd.offsets.BDay(0) if d.weekday() < 5 else d - pd.offsets.BDay(1)} for d in semi for c in codes]))
    k = rng.integers(0, n, 3000)
    put("insider", pd.DataFrame({"date": rng.choice(cal, 3000), "code": [codes[i] for i in k], "ins_buy_value": rng.lognormal(12, 1.5, 3000) * (rng.random(3000) > .5), "ins_sell_value": rng.lognormal(13, 1.5, 3000), "ins_buyers": rng.integers(0, 4, 3000), "ins_tx": 1}).assign(ins_sell_value=lambda d: np.where(np.arange(3000) % 500 == 0, 1e15, d["ins_sell_value"])).drop_duplicates(["date", "code"]))


def china(root: Path, seed: int = 3, n: int = 150) -> None:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(START, END)
    cal = cal[rng.random(len(cal)) > .03]
    T = len(cal)
    codes = sorted({f"60{rng.integers(0, 9999):04d}" for _ in range(n // 2)} | {f"00{rng.integers(1, 9999):04d}" for _ in range(n // 2)})
    n = len(codes)
    P, V = prices(root, "cn", rng, cal, codes, lo=4, hi=120, value=2e8, flat=range(3, 14), cut={14: (T - 300, T), 15: (T - 100, T), 16: (0, T - 150), 17: (0, T - 15)})
    put = lambda name, df: save(root, "cn", name, df)
    F = lambda a: pd.DataFrame(a, index=cal, columns=codes)
    m = F(np.round(P.fillna(1).values * V.values * 3 * np.exp(np.cumsum(rng.normal(0, .02, (T, n)), axis=0)))).where(P.notna())
    q = F(np.round(V.values * .05)).where(P.notna())
    for x in (m, q):
        x.iloc[:, 20:50] = np.nan                                  # a fifth cannot be bought on margin
        x.iloc[:T - 30, 50:54] = np.nan                            # allowed since a month ago
        x.loc[x.index[T - 70:T - 62], [c for c in codes if c[0] == "6"]] = np.nan                     # Shanghai's file stayed away for eight days
    put("margin", long(m, margin_bal=m, margin_buy=(m * .1).round(), short_qty=q))
    rows = []
    for j, c in enumerate(codes):
        if j in (54, 55):
            continue                                               # never said how many shareholders it has
        h = float(rng.integers(8000, 200000))
        for d in pd.date_range("2022-06-30", END, freq="QE"):
            chg = round(float(rng.normal(0, 8)), 1 if j % 3 else 0)
            h = round(h * (1 + chg / 100))
            late = pd.Timestamp(d.year, d.month, 1) + pd.offsets.MonthEnd(1) + pd.Timedelta(days=int(rng.integers(3, 27)))
            rows.append({"code": c, "holders": int(h), "holders_chg_pct": chg, "date": d, "ann": late if j % 4 == 0 else pd.NaT})
            if j % 10 == 1:
                rows.append({"code": c, "holders": int(h), "holders_chg_pct": round(chg / 3, 2), "date": d - pd.Timedelta(days=20), "ann": pd.NaT})
    put("gdhs", pd.DataFrame(rows))
    k = rng.integers(0, n, 1500)
    put("lhb", pd.DataFrame({"date": rng.choice(cal, 1500), "code": [codes[i] for i in k], "lhb_inst_net": rng.normal(0, 3e7, 1500)}).drop_duplicates(["date", "code"]))
    put("ggcg", pd.DataFrame({"date": rng.choice(cal, 1500), "code": [codes[i] for i in k], "holder_net_pct": rng.normal(0, .5, 1500).round(2)}).drop_duplicates(["date", "code"]))
    nb = F(np.round(rng.uniform(0, 8, n) + np.cumsum(rng.normal(0, .02, (T, n)), axis=0), 2)).iloc[-200:]
    put("north", long(nb, north_pct=nb, north_shares=nb * 1e6))
    put("universe", pd.DataFrame({"code": codes, "name": ["企" + c for c in codes], "mkt": ["SSE" if c[0] == "6" else "SZSE" for c in codes], "industry": "", "date": cal[-1]}))
    put("industry", pd.DataFrame({"code": codes, "industry": rng.choice(["銀行", "電力", "醫藥", "汽車", "化學原料", "食品"], n), "date": cal[-10]}))


def hongkong(root: Path, seed: int = 4, n: int = 90) -> None:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(START, END)
    T, codes = len(cal), [f"{i:05d}" for i in sorted(rng.choice(np.arange(1, 4000), n, replace=False))]
    P, V = prices(root, "hk", rng, cal, codes, lo=2, hi=90, value=3e7, flat=(2, 3), cut={4: (T - 100, T), 5: (0, T - 60)}, half=(T - 1, T - 6), shut=(T - 30, 300))
    put = lambda name, df: save(root, "hk", name, df)
    F = lambda a: pd.DataFrame(a, index=cal, columns=codes)
    s = F(np.round(rng.uniform(0, 20, n) + np.cumsum(rng.normal(0, .03, (T, n)), axis=0).clip(-5, 5) + 5, 2)).iloc[-150:, :70]
    put("southbound", long(s, sb_pct=s, sb_shares=s * 1e6))
    x = (V * rng.uniform(.05, .3, (T, n))).round().iloc[-60:].drop(index=cal[-20])
    put("shortsell", long(x, ss_shares=x, ss_value=x * 10))
    fr = [d for d in cal if d.weekday() == 4]
    y = pd.DataFrame(np.round(rng.lognormal(14, .6, (len(fr), 60))), index=fr, columns=codes[:60])
    put("shortpos", long(y, sp_shares=y, sp_value=y * 12))
    q = T - 1                                                                                       # the last half day is in the exchange's file, the one before is not
    put("official", pd.DataFrame({"date": cal[q], "code": codes, "close": np.round(P.iloc[q].values * np.where(np.arange(n) == 9, .5, rng.choice([1, 1.01, .985], n)), 3), "volume": np.where(np.arange(n) % 17 == 3, 0, 1e6)}).dropna().drop(index=[11]))
    put("universe", pd.DataFrame({"code": codes, "name": ["港" + c for c in codes], "name_en": codes, "mkt": "Main", "industry": "", "date": cal[-1]}))


def japan(root: Path, seed: int = 5, n: int = 90) -> None:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(START, END)
    T, codes = len(cal), [str(i) for i in sorted(rng.choice(np.arange(1301, 9990), n, replace=False))]
    P, V = prices(root, "jp", rng, cal, codes, lo=400, hi=9000, value=4e8, flat=(2, 3), cut={4: (T - 100, T), 5: (0, T - 60)}, half=(T - 9,), shut=(T - 31, T - 32))
    put = lambda name, df: save(root, "jp", name, df)
    d = [x for x in cal[-120:]]
    k = [(x, c) for x in d for j, c in enumerate(codes[:40]) if (j + x.day) % 7]
    put("short_pos", pd.DataFrame({"date": [a for a, _ in k], "code": [b for _, b in k], "short_pos_pct": rng.uniform(.5, 4, len(k)).round(2), "short_reporters": rng.integers(1, 6, len(k)), "short_pos_qty": 1000}))
    F = pd.DataFrame(np.round(rng.lognormal(12, .5, (120, n))), index=cal[-120:], columns=codes)
    G = (F * rng.uniform(.05, .9, (120, n))).round()
    G.iloc[:, 7] = 0
    put("mtall", long(F, margin_buy_bal=F, margin_sell_bal=G, margin_buy_pct=(F / 1e6).round(2), margin_sell_pct=(G / 1e6).round(2)))
    put("invtype", pd.DataFrame([{"code": c, "net": float(rng.normal(0, 1e7)), "date": x} for x in cal[-60::5] for c in ("foreign", "individual", "trust_bank")]))
    put("universe", pd.DataFrame({"code": codes, "name": ["日" + c for c in codes], "mkt": "プライム", "industry": "電気機器", "date": cal[-1]}))


MAKE = {"tw": taiwan, "us": america, "cn": china, "hk": hongkong, "jp": japan}

if __name__ == "__main__":
    for m in sys.argv[2:] or MAKE:
        MAKE[m](Path(sys.argv[1]))
