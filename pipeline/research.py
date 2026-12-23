"""One-off research tasks, run by the `research` workflow on the private data store.

  python -m pipeline.research <task> <market> [args]

Rule of this public repo: the log only shows field names and counts. Numbers (returns, prices, holdings)
are written to dist/_research/, which is published to the PRIVATE data repo.
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import http_bytes, http_json, log, ymd

OUT = Path("dist/_research")
OOS_FROM = "2021-01-01"


def save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    def plain(o):
        return o.item() if hasattr(o, "item") else str(o)
    txt = json.dumps(obj, ensure_ascii=False, default=plain)
    if "NaN" in txt or "Infinity" in txt:
        txt = json.dumps(json.loads(txt, parse_constant=lambda _: None), ensure_ascii=False)
    (OUT / name).write_text(txt)
    log.info("saved %s", name)


# ---------------------------------------------------------------- probe: which sources answer, and with which columns
def probe(market: str, *args) -> None:
    from .markets import tw
    for d in (dt.date(2014, 3, 5), dt.date(2015, 6, 3), dt.date(2017, 5, 10), dt.date(2018, 3, 7), dt.date(2026, 12, 1)):
        try:
            j = http_json(f"{tw.TWSE}/fund/T86", {"date": ymd(d), "selectType": "ALLBUT0999", "response": "json"})
            log.info("T86 %s: stat=%s cols=%d rows=%d %s", d, (j or {}).get("stat"), len((j or {}).get("fields") or []),
                     len((j or {}).get("data") or []), (j or {}).get("fields"))
        except Exception as e:
            log.warning("T86 %s failed: %s", d, type(e).__name__)
        try:
            j = http_json(f"{tw.TPEX}/insti/dailyTrade", {"type": "Daily", "sect": "EW", "date": tw._tpex_date(d), "response": "json"})
            t = max((j or {}).get("tables") or [{}], key=lambda x: len(x.get("data") or []))
            log.info("TPEx insti %s: cols=%d rows=%d %s", d, len(t.get("fields") or []), len(t.get("data") or []), t.get("fields"))
        except Exception as e:
            log.warning("TPEx insti %s failed: %s", d, type(e).__name__)
        try:
            j = http_json(f"{tw.TPEX}/intraday/stat", {"type": "Daily", "date": tw._tpex_date(d), "response": "json"})
            t = max((j or {}).get("tables") or [{}], key=lambda x: len(x.get("data") or []))
            log.info("TPEx daytrade %s: cols=%d rows=%d %s", d, len(t.get("fields") or []), len(t.get("data") or []), t.get("fields"))
        except Exception as e:
            log.warning("TPEx daytrade %s failed: %s", d, str(e)[:120])
    urls = {
        "mopsov sii csv": tw.MOPS_REV.format(mkt="sii", roc=113, m=5),
        "mopsov otc csv": tw.MOPS_REV.format(mkt="otc", roc=113, m=5),
        "mopsov sii csv 2014": tw.MOPS_REV.format(mkt="sii", roc=103, m=5),
        "mopsov sii html": "https://mopsov.twse.com.tw/nas/t21/sii/t21sc03_113_5_0.html",
        "mops sii html": "https://mops.twse.com.tw/nas/t21/sii/t21sc03_113_5_0.html",
        "twse openapi t187ap05_L": "https://openapi.twse.com.tw/v1/opendata/t187ap05_L",
        "tpex openapi t187ap05_O": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O",
        "finmind month revenue": "https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockMonthRevenue&data_id=2330&start_date=2014-01-01",
    }
    for name, u in urls.items():
        try:
            b = http_bytes(u, retries=2, timeout=60)
            head = ""
            if "csv" in name:
                head = b[:600].decode("utf-8-sig", errors="replace").splitlines()[0]
            elif "openapi" in name:
                j = json.loads(b)
                head = f"rows={len(j)} keys={list(j[0].keys()) if j else []}"
            elif "finmind" in name:
                j = json.loads(b)
                head = f"rows={len(j.get('data') or [])} keys={list((j.get('data') or [{}])[0].keys())}"
            log.info("%s: %d bytes %s", name, len(b), head)
        except Exception as e:
            log.warning("%s failed: %s", name, str(e)[:160].replace("\n", " "))


def yahoo(market: str, *args) -> None:
    """How many closes Yahoo returns for each of the last days, by three ways of asking (counts only)."""
    import yfinance as yf
    from .run import mod
    from .store import Store
    log.info("yfinance %s", yf.__version__)
    for mk in ("us", "hk", "jp", "cn"):
        st = Store(mk)
        st.pull()
        sym = list(mod(mk).symbols(st).values())
        step = max(1, len(sym) // 60)
        sym = sym[::step][:60]
        start = (dt.date.today() - dt.timedelta(days=9)).isoformat()
        for nm, kw in (("start", dict(start=start)), ("period", dict(period="5d")), ("start+end", dict(start=start, end=(dt.date.today() + dt.timedelta(days=2)).isoformat()))):
            df = yf.download(sym, auto_adjust=False, group_by="ticker", threads=True, progress=False, **kw)
            c = df.xs("Close", axis=1, level=1)
            a = df.xs("Adj Close", axis=1, level=1)
            v = df.xs("Volume", axis=1, level=1)
            log.info("%s %s: %s", mk, nm, {str(d.date()): (int(c.loc[d].notna().sum()), int(a.loc[d].notna().sum()), int(v.loc[d].notna().sum())) for d in c.index[-5:]})
        n = {}
        for t in sym[:12]:
            try:
                h = yf.Ticker(t).history(period="5d", auto_adjust=False)
                for d in h.index[h["Close"].notna()]:
                    n[str(d.date())] = n.get(str(d.date()), 0) + 1
            except Exception as e:
                n["err " + type(e).__name__] = n.get("err " + type(e).__name__, 0) + 1
        log.info("%s Ticker.history (12): %s", mk, n)


def yahoo2(market: str, *args) -> None:
    """When the daily bar of the last session has no close yet: do hourly bars or the quote in the chart answer have it?"""
    import yfinance as yf
    from .run import mod
    from .store import Store
    st = Store(market)
    st.pull()
    sym = list(mod(market).symbols(st).values())
    sym = sym[::max(1, len(sym) // 80)][:80]
    d = yf.download(sym, period="5d", auto_adjust=False, group_by="ticker", threads=True, progress=False)
    c = d.xs("Close", axis=1, level=1)
    last, prev = c.index[-1], c.index[-2]
    log.info("%s daily: last %s has %d closes, previous day %d", market, last.date(), int(c.loc[last].notna().sum()), int(c.loc[prev].notna().sum()))
    for iv in ("60m", "15m"):
        h = yf.download(sym, period="5d", interval=iv, auto_adjust=False, group_by="ticker", threads=True, progress=False, prepost=False)
        hc = h.xs("Close", axis=1, level=1)
        hc.index = hc.index.tz_convert(None) if hc.index.tz is not None else hc.index
        day = (hc.index + pd.Timedelta(hours=mod(market).TZ)).normalize()
        for dd in (last, prev):
            g = hc[day == pd.Timestamp(dd.date())].ffill()
            if len(g):
                x = (g.iloc[-1] / c.loc[dd] - 1).abs().dropna()
                log.info("  %s bars on %s: %d closes; gap to the daily close (n=%d): median %.4f%%, 90th pct %.4f%%", iv, dd.date(),
                         int(g.iloc[-1].notna().sum()), len(x), x.median() * 100 if len(x) else -1, x.quantile(.9) * 100 if len(x) else -1)
    ok = same = n = 0
    for t in sym[:30]:
        try:
            tk = yf.Ticker(t)
            tk.history(period="5d", auto_adjust=False)
            m = tk.history_metadata or {}
            n += 1
            if m.get("regularMarketPrice"):
                ok += 1
                tm = pd.Timestamp(m["regularMarketTime"], unit="s") if not isinstance(m.get("regularMarketTime"), pd.Timestamp) else m["regularMarketTime"]
                same += int((tm.tz_localize(None) if tm.tzinfo else tm).date() == last.date())
        except Exception as e:
            log.warning("meta: %s", type(e).__name__)
    log.info("  chart quote: %d of %d have a price, %d stamped with the last session", ok, n, same)


# ---------------------------------------------------------------- fill: one-time history for the new datasets
def fill(market: str, *args) -> None:
    """tw: monthly revenue since 2013. us: shares outstanding as reported each quarter. Every market: benchmark fund."""
    from . import prices
    from .run import mod
    from .store import Store
    st = Store(market)
    st.pull()
    prices.update_bench(st)
    st.push()
    if market == "us":
        us = mod("us")
        st.append("shares_hist", us.fetch_shares_history(2013), keys=("date", "cik"))
        st.push()
    if market == "tw":
        mod("tw").update_revenue(st)
        st.push()


def inst(market: str, *args) -> None:
    """tw: 三大法人 with the gross (buy + sell) columns for the years y0..y1, newest first; run again to continue."""
    from .run import mod
    from .store import Store
    y0, y1 = int(args[0]), int(args[1])
    minutes = float(args[2]) if len(args) > 2 else 330
    st = Store(market)
    st.pull()
    tw = mod("tw")
    q = st.load("quote")
    days = sorted({d.date() for d in pd.to_datetime(q["date"].unique()) if y0 <= d.year <= y1}, reverse=True)
    have = st.load("inst")
    done = set()
    if not have.empty and "foreign_gross" in have:
        g = have[have["foreign_gross"].notna()].groupby("date").size()
        done = {d.date() for d in pd.to_datetime(g[g > 500].index)}
    todo = [d for d in days if d not in done]
    log.info("inst %d-%d: %d days to fetch (of %d)", y0, y1, len(todo), len(days))
    t0, buf, n = time.time(), [], 0
    for d in todo:
        if (time.time() - t0) / 60 > minutes:
            log.info("time budget reached; run again to continue")
            break
        try:
            df = tw.fetch_inst(d)
        except Exception as e:
            log.warning("inst %s: %s", d, type(e).__name__)
            continue
        if not df.empty:
            buf.append(df)
            n += 1
        if len(buf) >= 120:
            st.append("inst", pd.concat(buf, ignore_index=True))
            buf = []
            st.push()
    if buf:
        st.append("inst", pd.concat(buf, ignore_index=True))
    st.push()
    log.info("inst %d-%d: %d days stored", y0, y1, n)


def f13(market: str, *args) -> None:
    """us: 13F reports of every quarter y0..y1 with the concentrated-manager columns (dataset f13)."""
    from .run import mod
    from .store import Store
    y0, y1 = int(args[0]), int(args[1])
    st = Store(market)
    st.pull()
    us = mod("us")
    for y in range(y0, y1 + 1):
        for q in (1, 2, 3, 4):
            qend = pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0)
            if qend < pd.Timestamp(2013, 6, 30) or qend + pd.Timedelta(days=50) > pd.Timestamp.now():
                continue
            try:
                df = us.fetch_13f(y, q)
                if not df.empty:
                    st.append("f13", df, keys=("date", "cusip"))
            except Exception as e:
                log.warning("13F %dQ%d: %s %s", y, q, type(e).__name__, str(e)[:120])
        st.push()


def ftd(market: str, *args) -> None:
    """us: SEC fails-to-deliver files of the years y0..y1. Besides the fails they say which ticker a CUSIP had,
    which the 13F reports need (without the old files, companies that disappeared before 2017 cannot be matched)."""
    from .run import mod
    from .store import Store
    y0, y1 = int(args[0]), int(args[1])
    st = Store(market)
    st.pull()
    us = mod("us")
    have = {(d.year, d.month, d.day <= 15) for d in pd.to_datetime(st.load("ftd")["date"].unique())} if not st.load("ftd").empty else set()
    n = 0
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            for half in ("a", "b"):
                if (y, m, half == "a") in have:
                    continue
                df = us.fetch_ftd(y, m, half)
                if not df.empty:
                    st.append("ftd", df)
                    n += 1
        st.push()
    log.info("fails-to-deliver: %d half-month files added", n)


# ---------------------------------------------------------------- loading
def liquid_codes(st, min_value: float) -> set:
    """Codes whose 20-day average traded value ever reached the minimum. The others can never be picked, so leaving
    them out changes no result and saves memory (a stock still only counts on the days it is liquid enough)."""
    import glob
    keep: set = set()
    files = sorted(glob.glob(str(st.dir / "price_*.parquet"))) + sorted(glob.glob(str(st.dir / "quote_*.parquet")))
    for f in files:
        d = pd.read_parquet(f)
        if not {"close", "volume"} <= set(d.columns):
            continue
        v = (d["close"] * d["volume"]).fillna(0)
        g = v.groupby(d["code"])
        top = g.max()
        maybe = top[top >= min_value * 0.8].index
        d = d.assign(v=v)[d["code"].isin(maybe)].sort_values(["code", "date"])
        m = d.groupby("code")["v"].rolling(20, min_periods=8).mean().groupby(level=0).max()
        keep |= set(m[m >= min_value * 0.8].index)
    return keep


def load(market: str):
    from . import strategy as S
    from .prices import bench_series
    from .run import last_complete_day, mod
    from .store import Store
    m, st = mod(market), Store(market)
    st.pull()
    st.only = liquid_codes(st, S.MIN_VALUE[market])
    log.info("%s: %d codes were liquid enough at some point", market, len(st.only))
    cut = last_complete_day(market, m.TZ)
    px = st.load("price")
    st._cache["price"] = px[pd.to_datetime(px["date"]) <= pd.Timestamp(cut)]
    fs = m.build_factors(st)
    bench = bench_series(st)
    st._cache.clear()
    fs.factors = {k: v.astype("float32") for k, v in fs.factors.items()}
    ctx = S.make_ctx(fs, bench)
    log.info("%s: %d days x %d codes, %d tradable on the last day", market, len(ctx.cal), len(ctx.codes), int(ctx.ok[-1].sum()))
    return S, st, fs, ctx


def pos_of(ctx, date: str) -> int:
    return int(np.searchsorted(ctx.cal, pd.Timestamp(date)))


# ---------------------------------------------------------------- candidate gates
def candidates(S, ctx) -> dict[str, np.ndarray]:
    """Every rule that is a serious candidate for one of the gates (bool, days x codes)."""
    fs, F, R, ok = ctx.fs, ctx.fs.factors, ctx.fs.raw, ctx.ok
    v = lambda n: F[n].values if n in F else None
    out = {}
    rk = {}

    def rank(n):
        if n not in rk and v(n) is not None:
            rk[n] = S.pct_rank(v(n), ok)
        return rk.get(n)

    def add(name, cond):
        if cond is not None:
            out[name] = np.asarray(cond, bool) & ok
    px = np.where(np.isfinite(ctx.px), ctx.px, np.nan)
    hi, ma20, ma60, ma120, cost = (R[k].values for k in ("high250", "ma20", "ma60", "ma120", "cost250"))
    with np.errstate(all="ignore"):
        d = px / hi
        for t in (0.95, 0.9, 0.85, 0.8, 0.7):
            add(f"T high>={t}", d >= t)
        add("T >ma60", px > ma60)
        add("T >ma120", px > ma120)
        add("T ma20>ma60", (px > ma20) & (ma20 > ma60))
        add("T ma20>60>120", (ma20 > ma60) & (ma60 > ma120) & (px > ma20))
        add("T >cost250", px > cost)
        add("T >cost250*1.1", px > cost * 1.1)
    out.update({k: np.asarray(x, bool) & ok for k, x in market_candidates(S, ctx, v, rank).items()})
    return out


def market_candidates(S, ctx, v, rank) -> dict:
    out = {}
    with np.errstate(all="ignore"):
        if ctx.market == "tw":
            sb, sc = np.nan_to_num(v("sbl_ratio")), np.nan_to_num(v("sbl_chg_20"))
            rs = S.pct_rank(np.where(np.isfinite(ctx.px), sb, np.nan), ctx.ok)
            crowd = S.nanmean_stack([rank("margin_use"), rank("margin_ratio"), rank("daytrade_ratio_20")])
            rc = S.pct_rank(crowd, ctx.ok)
            ctx.extra["crowd"] = rc
            out.update({"S sbl=0": sb <= 0.0005, "S sbl low50": rs <= 0.5, "S sbl low70": rs <= 0.7, "S sbl low80": rs <= 0.8,
                        "S sbl not rising": sc <= 0.1, "S sbl low70+not rising": (rs <= 0.7) & (sc <= 0.1),
                        "S sbl falling": sc < 0,
                        "R crowd low30": rc <= 0.3, "R crowd low50": rc <= 0.5, "R crowd low70": rc <= 0.7, "R crowd low80": rc <= 0.8,
                        "R margin use low50": rank("margin_use") <= 0.5, "R daytrade low50": rank("daytrade_ratio_20") <= 0.5,
                        "R margin chg<=0": np.nan_to_num(v("margin_chg_20")) <= 0, "R margin chg<=10": np.nan_to_num(v("margin_chg_20")) <= 10,
                        "R crowd low70+margin chg<=10": (rc <= 0.7) & (np.nan_to_num(v("margin_chg_20")) <= 10)})
            bf = v("big_flow_20")
            out.update({"B flow20>0": bf > 0, "B flow20>3": bf > 3, "B flow20>5": bf > 5, "B flow60>0": v("big_flow_60") > 0,
                        "B flow60>3": v("big_flow_60") > 3, "B foreign>0": v("foreign_flow_20") > 0, "B trust>0": v("trust_flow_20") > 0,
                        "B trust>2": v("trust_flow_20") > 2, "B both>0": (v("foreign_flow_20") > 0) & (v("trust_flow_20") > 0),
                        "B flow20 top30": rank("big_flow_20") >= 0.7})
            if v("foreign_share_20") is not None:
                out["B foreign share top30"] = rank("foreign_share_20") >= 0.7
            if v("big400_chg_4w") is not None:
                out.update({"B big400 4w>0": v("big400_chg_4w") > 0, "R retail 4w<0": v("retail_chg_4w") < 0,
                            "R holders 4w<0": v("holders_chg_4w") < 0})
            if v("rev_yoy_3m") is not None:
                y, a, h = v("rev_yoy_3m"), v("rev_accel"), v("rev_high")
                out.update({"V rev3m>0": y > 0, "V rev3m>10": y > 10, "V rev3m>20": y > 20, "V rev accel>0": a > 0,
                            "V rev high": h == 1, "V rev3m>10+accel": (y > 10) & (a > 0), "V rev3m>10+high": (y > 10) & (h == 1),
                            "V rev3m>0+high": (y > 0) & (h == 1)})
        elif ctx.market == "us":
            si, dtc, ftd, svr = rank("short_interest_pct"), rank("short_interest_dtc"), rank("ftd_pct_20"), rank("short_vol_ratio_20")
            sq = S.nanmean_stack([si, dtc, ftd])
            rq = S.pct_rank(sq, ctx.ok)
            ctx.extra["crowd"] = rq
            chg = np.nan_to_num(v("short_interest_chg"))
            out.update({"S si low50": si <= 0.5, "S si low70": si <= 0.7, "S dtc low50": dtc <= 0.5, "S dtc low70": dtc <= 0.7,
                        "S ftd low50": ftd <= 0.5, "S ftd low70": ftd <= 0.7, "S svr low50": svr <= 0.5, "S svr low70": svr <= 0.7,
                        "S combo low50": rq <= 0.5, "S combo low70": rq <= 0.7, "S combo low80": rq <= 0.8, "S si not rising": chg <= 5,
                        "S combo low70+not rising": (rq <= 0.7) & (chg <= 10)})
            buy, net = np.nan_to_num(v("insider_buyers_90")), np.nan_to_num(v("insider_net_buy_90"))
            out.update({"B insider>=1": buy >= 1, "B insider>=2": buy >= 2, "B insider>=3": buy >= 3, "B insider net>0": net > 0,
                        "B insider not net seller": net >= 0})
            if v("inst_own_chg_q") is not None:
                out.update({"B 13f shares>0": v("inst_own_chg_q") > 0, "B 13f holders>0": v("inst_holders_chg_q") > 0,
                            "B 13f holders>5": v("inst_holders_chg_q") > 5})
        elif ctx.market == "cn":
            mc, sc = np.nan_to_num(v("margin_chg_20")), np.nan_to_num(v("short_qty_chg_20"))
            rm = rank("margin_chg_20")
            crowd = S.nanmean_stack([rm, rank("holders_chg_q")])
            rc = S.pct_rank(crowd, ctx.ok)
            ctx.extra["crowd"] = rc
            out.update({"R margin chg<=0": mc <= 0, "R margin chg<=5": mc <= 5, "R margin chg low50": rm <= 0.5, "R margin chg low70": rm <= 0.7,
                        "S short chg<=0": sc <= 0, "S short chg low70": rank("short_qty_chg_20") <= 0.7,
                        "R holders<0": v("holders_chg_q") < 0, "R holders<-3": v("holders_chg_q") < -3, "R holders low50": rank("holders_chg_q") <= 0.5,
                        "R crowd low50": rc <= 0.5, "R crowd low70": rc <= 0.7, "R crowd low80": rc <= 0.8,
                        "R margin/amt high50": rank("margin_amt_ratio") >= 0.5})
            if v("lhb_inst_60") is not None:
                out["B lhb>0"] = np.nan_to_num(v("lhb_inst_60")) > 0
            if v("insider_net_chg") is not None:
                out["B insider>=0"] = np.nan_to_num(v("insider_net_chg")) >= 0
    return out


# ---------------------------------------------------------------- gates: what passing one rule was worth
def gates(market: str, *args) -> None:
    S, st, fs, ctx = load(market)
    split = pos_of(ctx, OOS_FROM)
    C = candidates(S, ctx)
    size = fs.raw.get("mcap")
    size = fs.raw["value20"] if size is None else size
    big = S.pct_rank(size.values, ctx.ok) >= 0.7
    res = {"market": market, "days": len(ctx.cal), "from": str(ctx.cal[0].date()), "to": str(ctx.cal[-1].date()), "oos_from": OOS_FROM,
           "tradable_now": int(ctx.ok[-1].sum()), "h": {}}
    for h in (20, 60, 120):
        days, x = S.forward_excess(ctx, h)
        tab = {}
        for name, g in C.items():
            data = g.any(axis=1)
            first = int(np.argmax(data)) if data.any() else 0
            fail = ctx.ok & ~g
            row = {"share": float(g[first:].sum() / max(1, ctx.ok[first:].sum()))}
            for tag, lo, hi in (("is", first, split - 1), ("oos", max(first, split), None)):
                a, b = S.group_value(ctx, days, x, g, lo, hi), S.group_value(ctx, days, x, fail, lo, hi)
                row[tag] = {"pass": a, "fail": b}
            row["big"] = S.group_value(ctx, days, x, g & big, first)
            row["small"] = S.group_value(ctx, days, x, g & ~big, first)
            tab[name] = row
        res["h"][str(h)] = tab
        log.info("gates %s: horizon %d, %d rules", market, h, len(tab))
    save(f"gates_{market}.json", res)


# ---------------------------------------------------------------- the three published strategies, on our data and costs
def _z(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    x = np.where(m, a, np.nan)
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(x, [1, 99], axis=1, keepdims=True)
        x = np.clip(x, lo, hi)
        return (x - np.nanmean(x, axis=1, keepdims=True)) / np.nanstd(x, axis=1, keepdims=True)


def _top(score: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    s = np.where(mask & np.isfinite(score), score, -np.inf)
    kth = -np.sort(-s, axis=1)[:, n - 1:n]
    return (s >= kth) & np.isfinite(s) & (s > -np.inf)


def _summary(S, ctx, nav, start, split, sims=None) -> dict:
    T = len(ctx.cal) - 1
    out = {"full": S.perf(ctx, nav, start, T), "is": S.perf(ctx, nav, start, split - 1), "oos": S.perf(ctx, nav, max(start, split), T),
           "years": S.by_year(ctx, nav, start)}
    if sims:
        out.update({"turnover": float(np.mean([x.turnover for x in sims])), "cost": float(np.mean([x.cost for x in sims])),
                    "n_avg": float(np.mean([x.n_avg for x in sims])), "invested": float(np.mean([x.invested[x.start + 1:].mean() for x in sims])),
                    "trades_is": S.trade_stats(ctx, sims[0], start, split - 1), "trades_oos": S.trade_stats(ctx, sims[0], split, T)})
    w = np.arange(start, T + 1, 5)
    out["curve"] = {"d": [str(ctx.cal[i].date()) for i in w], "v": [round(float(nav[i] / nav[start]), 4) for i in w]}
    return out


def published(market: str, *args) -> None:
    """tw: 借券過濾＋一年高點 (monthly 50), 外資集中度＋共識 (quarterly 50, large caps), 投信前 5 名抱 11 天."""
    S, st, fs, ctx = load(market)
    F, R, split = fs.factors, fs.raw, pos_of(ctx, OOS_FROM)
    res = {"market": market, "oos_from": OOS_FROM}
    with np.errstate(all="ignore"):
        dist = np.where(np.isfinite(ctx.px), ctx.px, np.nan) / R["high250"].values
    listed = np.isfinite(ctx.px) & (np.cumsum(np.isfinite(ctx.px), axis=0) >= S.MIN_AGE)
    if market == "tw":
        sbl = np.nan_to_num(F["sbl_ratio"].values)
        for uname, uni in (("tradable", ctx.ok), ("all listed", listed)):
            for nm, m in (("momentum only", uni), ("no short balance", uni & (sbl <= 0.0005))):
                top = _top(dist, m, 50)
                navs, sims = [], []
                for a in (1, 8, 15, 22):
                    sim = S.simulate(ctx, S.schedule(ctx.cal, "M", a), top, top, dist, 50, start=260)
                    sims.append(sim)
                    navs.append(sim.nav / sim.nav[sim.start])
                start = max(x.start for x in sims)
                nav = np.nanmean([n / n[start] for n in navs], axis=0)
                res[f"A {nm} / {uname}"] = _summary(S, ctx, nav, start, split, sims)
        # B: large caps by size, value weighted, once a quarter
        cap = R["mcap"].values
        large = ctx.ok & (S.pct_rank(cap, listed) >= 0.7)
        ff, tf = _z(F["foreign_flow_20"].values, large), _z(F["trust_flow_20"].values, large)
        dis = _z(np.abs(ff - tf), large)
        variants = {"net foreign": ff, "net foreign - disagreement": ff - 0.5 * dis, "net foreign + trust": ff + tf}
        if "foreign_share_20" in F:
            fc = _z(F["foreign_share_20"].values, large)
            variants.update({"foreign share": fc, "foreign share - disagreement": fc - 0.5 * dis})
        for nm, sc in variants.items():
            first = int(np.argmax(np.isfinite(sc).sum(axis=1) > 60))
            top = _top(sc, large, 50)
            for vw in (True, False):
                navs, sims = [], []
                for ph in (0, 1, 2):
                    sim = S.simulate(ctx, S.schedule(ctx.cal, "Q", 1, ph), top, top, sc, 50, start=max(first, 260),
                                     value_weight=cap if vw else None)
                    sims.append(sim)
                    navs.append(sim.nav)
                start = max(x.start for x in sims)
                nav = np.nanmean([n / n[start] for n in navs], axis=0)
                res[f"B {nm} / {'value' if vw else 'equal'} weight"] = _summary(S, ctx, nav, start, split, sims)
        # C: every day a new tranche of the 5 stocks the trusts bought most (NT$) the day before, held 11 days
        amt = R["trust_amt"].values
        for uname, uni in (("tradable", ctx.ok), ("all listed", listed)):
            for k, hold in ((5, 11), (10, 11), (5, 20)):
                m = uni & (np.nan_to_num(amt) > 0)
                top = _top(np.nan_to_num(amt), m, k)
                first = int(np.argmax(top.sum(axis=1) >= k))
                w = top / np.maximum(top.sum(axis=1, keepdims=True), 1) / hold
                W = pd.DataFrame(w).rolling(hold, min_periods=1).sum().shift(2).fillna(0).values      # bought at the next close
                gross = (W * ctx.ret).sum(axis=1)
                live = top.any(axis=1)
                cb, cs = S.COSTS[market]
                cost = (np.roll(live, 1) * cb + np.roll(live, 1 + hold) * cs) / hold
                nav = np.cumprod(1 + gross - cost)
                nav0 = np.cumprod(1 + gross)
                start = first + hold + 2
                key = f"C trust top {k}, {hold} days / {uname}"
                res[key] = _summary(S, ctx, nav, start, split)
                res[key]["before_cost"] = S.perf(ctx, nav0, start, len(ctx.cal) - 1)
                res[key]["cost"] = float((cb + cs) / hold * S.TRADING_DAYS)
    save(f"published_{market}.json", res)


# ---------------------------------------------------------------- grid: gates added one at a time, after costs
def _build(S, ctx, C, D, cfg):
    """(can_buy, keep, score) for one configuration; D holds the shared continuous inputs."""
    buy = ctx.ok & (D["dist"] >= cfg["trend"])
    keep = np.isfinite(D["dist"]) & (D["dist"] >= cfg["trend_keep"])
    for g, (gb, gk) in cfg["gates"].items():
        buy = buy & C[gb]
        if gk is not None:
            keep = keep & (C[gk] | ~ctx.ok)
    return buy, keep, D[cfg["rank"]]


def run_cfg(S, ctx, C, D, cfg, start, split, stop=None):
    buy, keep, score = _build(S, ctx, C, D, cfg)
    phases = [("M", a, 0) for a in (1, 11, 21)] if cfg["freq"] == "M" else [("Q", 11, p) for p in (0, 1, 2)]
    sims = [S.simulate(ctx, S.schedule(ctx.cal, f, a, p), buy, keep, score, cfg["n"], start=start, ind_cap=cfg.get("cap"), stop=stop)
            for f, a, p in phases]
    s0 = max(x.start for x in sims)
    nav = np.nanmean([x.nav / x.nav[s0] for x in sims], axis=0)
    out = _summary(S, ctx, nav, s0, split, sims)
    out["phase_ann"] = [S.perf(ctx, x.nav, s0, len(ctx.cal) - 1)["ann"] for x in sims]
    return out


def shared(S, ctx):
    fs, F, R = ctx.fs, ctx.fs.factors, ctx.fs.raw
    with np.errstate(all="ignore"):
        dist = np.where(np.isfinite(ctx.px), ctx.px, np.nan) / R["high250"].values
    D = {"dist": dist, "r_high": S.pct_rank(dist, ctx.ok)}
    calm = S.pct_rank(-F["vol_60"].values, ctx.ok)
    D["r_calm"] = calm
    if "crowd" in ctx.extra:
        lc = 1 - ctx.extra["crowd"]
        D["r_lowcrowd"] = lc
        D["r_high_crowd"] = S.nanmean_stack([D["r_high"], lc])
        D["r_high_crowd_calm"] = S.nanmean_stack([D["r_high"], lc, calm])
    mom = S.pct_rank(F["ret_250"].values - F["ret_20"].values, ctx.ok)
    D["r_mom"] = mom
    D["r_high_calm"] = S.nanmean_stack([D["r_high"], calm])
    if ctx.market == "tw":
        fl = S.pct_rank(F["big_flow_20"].values, ctx.ok)
        D["r_flow"] = fl
        D["r_high_crowd_flow"] = S.nanmean_stack([D["r_high"], D["r_lowcrowd"], fl])
        if "rev_yoy_3m" in F:
            rv = S.pct_rank(F["rev_yoy_3m"].values, ctx.ok)
            D["r_rev"] = rv
            D["r_high_crowd_rev"] = S.nanmean_stack([D["r_high"], D["r_lowcrowd"], rv])
            D["r_high_rev"] = S.nanmean_stack([D["r_high"], rv])
    return D


GATE_SETS = {
    "tw": {"S": ("S sbl low70+not rising", "S sbl low80"), "R": ("R crowd low50", "R crowd low70"), "B": ("B flow20>0", None)},
    "us": {"S": ("S combo low50", "S combo low70"), "R": ("S si not rising", None), "B": ("B insider not net seller", None)},
    "cn": {"S": ("S short chg low70", None), "R": ("R margin chg low50", "R margin chg low70"), "B": ("R holders<0", None)},
}


def grid(market: str, *args) -> None:
    S, st, fs, ctx = load(market)
    split = pos_of(ctx, OOS_FROM)
    C, D = candidates(S, ctx), None
    D = shared(S, ctx)
    gs = GATE_SETS[market]
    ranks = [r for r in ("r_high", "r_high_crowd", "r_high_calm", "r_high_crowd_calm", "r_mom", "r_high_crowd_flow", "r_high_rev", "r_high_crowd_rev") if r in D]
    subsets = [c for k in range(len(gs) + 1) for c in itertools.combinations(gs, k)]
    # a gate only helps where its data exists: start when every gate has data
    first = max([int(np.argmax(C[g[0]].any(axis=1))) for g in gs.values()] + [260])
    res = {"market": market, "oos_from": OOS_FROM, "from": str(ctx.cal[first].date()), "rows": []}
    rev = [None] + (["V rev3m>10"] if "V rev3m>10" in C else [])
    for freq, n, sub, rv, rk in itertools.product(("M", "Q"), (10, 20, 30), subsets, rev, ranks):
        g = {k: gs[k] for k in sub}
        if rv:
            g["V"] = (rv, "V rev3m>0")
        cfg = {"freq": freq, "n": n, "gates": g, "rank": rk, "trend": 0.85, "trend_keep": 0.75, "cap": 0.3}
        r = run_cfg(S, ctx, C, D, cfg, first, split)
        r.pop("curve")
        res["rows"].append({"cfg": {**cfg, "gates": "".join(sub) + ("V" if rv else "")}, **r})
    log.info("grid %s: %d configurations", market, len(res["rows"]))
    save(f"grid_{market}.json", res)


# ---------------------------------------------------------------- does a learned ranking beat the simple one?
def ml_scores(S, ctx, D, h: int = 60, first_year: int = 2018) -> np.ndarray:
    """Walk-forward LightGBM: every January the model is refitted on everything whose outcome was already known
    (the label window ends before the test year starts), then it ranks the following year."""
    import lightgbm as lgb
    F, R = ctx.fs.factors, ctx.fs.raw
    names = [n for n in F if np.isfinite(F[n].values[-260:]).mean() > 0.2 and not n.startswith(("big400_pct", "holders"))]
    T = len(ctx.cal)
    days, x = S.forward_excess(ctx, h, 5)
    lab = {int(d): i for i, d in enumerate(days)}
    alld = np.arange(S.MIN_AGE, T, 5)
    feats = {}
    for n in names:
        feats[n] = S.pct_rank(F[n].values[alld], ctx.ok[alld])
    for n in ("r_high", "r_calm", "r_mom"):
        feats[n] = D[n][alld]
    keys = list(feats)
    out = np.full((T, len(ctx.codes)), np.nan, "float32")
    yrs = ctx.cal.year.values
    par = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=400, subsample=0.7, subsample_freq=1,
               colsample_bytree=0.6, reg_lambda=5.0, n_estimators=300, verbose=-1, n_jobs=4, random_state=1)
    for y in range(first_year, int(yrs[-1]) + 1):
        t0 = int(np.argmax(yrs == y))
        tr = [i for i, d in enumerate(alld) if int(d) in lab and d + h + 1 < t0]
        te = [i for i, d in enumerate(alld) if yrs[d] == y]
        if len(tr) < 100 or not te:
            continue
        Xs, ys = [], []
        for i in tr:
            ok = ctx.ok[alld[i]] & np.isfinite(x[lab[int(alld[i])]])
            Xs.append(np.column_stack([feats[k][i, ok] for k in keys]))
            e = x[lab[int(alld[i])], ok]
            ys.append(pd.Series(e).rank(pct=True).values - 0.5)
        m = lgb.LGBMRegressor(**par).fit(np.vstack(Xs), np.concatenate(ys))
        for i in te:
            ok = np.flatnonzero(ctx.ok[alld[i]])
            if len(ok):
                out[alld[i], ok] = m.predict(np.column_stack([feats[k][i, ok] for k in keys]))
        log.info("ml %d: %d training weeks, %d test weeks, %d inputs", y, len(tr), len(te), len(keys))
    df = pd.DataFrame(out).ffill(limit=4)
    return df.values


def ml(market: str, *args) -> None:
    S, st, fs, ctx = load(market)
    split = pos_of(ctx, OOS_FROM)
    C = candidates(S, ctx)
    D = shared(S, ctx)
    gs = GATE_SETS[market]
    res = {"market": market, "oos_from": OOS_FROM, "rows": []}
    for h in (60, 120):
        D["ml"] = ml_scores(S, ctx, D, h)
        first = int(np.argmax(np.isfinite(D["ml"]).sum(axis=1) > 100))
        for freq, n, sub, tr in itertools.product(("M", "Q"), (20, 30), [(), tuple(gs)], (0.0, 0.85)):
            cfg = {"freq": freq, "n": n, "gates": {k: gs[k] for k in sub}, "rank": "ml", "trend": tr,
                   "trend_keep": 0.75 if tr else 0.0, "cap": 0.3}
            # without gates a stock is kept while the model still ranks it in the upper 40%
            base = run_cfg(S, ctx, C, {**D, "dist": np.where(S.pct_rank(D["ml"], ctx.ok) >= 0.6, D["dist"], np.nan) if not sub else D["dist"]},
                           cfg, first, split)
            base.pop("curve")
            res["rows"].append({"cfg": {**cfg, "gates": "".join(sub), "h": h}, **base})
        cfg0 = {"freq": "M", "n": 20, "gates": {k: gs[k] for k in gs}, "rank": "r_high_crowd" if "r_high_crowd" in D else "r_high",
                "trend": 0.85, "trend_keep": 0.75, "cap": 0.3}
        b = run_cfg(S, ctx, C, D, cfg0, first, split)
        b.pop("curve")
        res["rows"].append({"cfg": {**cfg0, "gates": "".join(gs), "h": h, "note": "simple rule, same period"}, **b})
    save(f"ml_{market}.json", res)


# ---------------------------------------------------------------- selling between adjustment days
def stops(market: str, *args) -> None:
    """The same rule with different ways out between two adjustment days."""
    S, st, fs, ctx = load(market)
    split = pos_of(ctx, OOS_FROM)
    C, R = candidates(S, ctx), fs.raw
    D = shared(S, ctx)
    gs = GATE_SETS[market]
    with np.errstate(all="ignore"):
        px = np.where(np.isfinite(ctx.px), ctx.px, np.nan)
        ma60, ma120, cost = R["ma60"].values, R["ma120"].values, R["cost250"].values
        hi60 = pd.DataFrame(ctx.ex).rolling(60, min_periods=20).max().values
        opts = {"none": None, "20% below 1y high": D["dist"] < 0.80, "25% below 1y high": D["dist"] < 0.75, "15% below 60d high": px / hi60 < 0.85,
                "20% below 60d high": px / hi60 < 0.80, "below ma60": px < ma60, "3% below ma60": px < ma60 * 0.97, "below ma120": px < ma120,
                "below cost250": px < cost}
        for g, (gb, gk) in gs.items():
            if gk:
                opts[f"gate {g} breaks"] = ctx.ok & ~C[gk]
    first = max([int(np.argmax(C[g[0]].any(axis=1))) for g in gs.values()] + [260])
    res = {"market": market, "oos_from": OOS_FROM, "rows": []}
    rk = "r_high_crowd" if "r_high_crowd" in D else "r_high"
    for freq, keep in itertools.product(("M", "Q"), (0.75, 0.8, 0.85)):
        for nm, sp in opts.items():
            cfg = {"freq": freq, "n": 20, "gates": gs, "rank": rk, "trend": 0.85 if keep < 0.85 else 0.9, "trend_keep": keep, "cap": 0.3}
            r = run_cfg(S, ctx, C, D, cfg, first, split, stop=None if sp is None else np.asarray(sp, bool))
            r.pop("curve")
            res["rows"].append({"cfg": {"freq": freq, "keep": keep, "stop": nm}, **r})
    save(f"stops_{market}.json", res)


def study(market: str, *args) -> None:
    """The weekly evidence (pipeline/study.py), written next to the other research results."""
    from . import output, run
    from pathlib import Path as P
    real = output.dump
    output.dump = lambda path, obj: real(P("dist/_research") / f"study_{market}.json", obj)
    run.cmd_study(type("A", (), {"market": market})())


TASKS = {"study": study, "probe": probe, "yahoo": yahoo, "yahoo2": yahoo2, "fill": fill, "inst": inst, "f13": f13, "ftd": ftd, "gates": gates, "published": published, "grid": grid, "ml": ml, "stops": stops}


def main() -> None:
    task, market, *args = sys.argv[1:]
    TASKS[task](market, *args)


if __name__ == "__main__":
    main()
