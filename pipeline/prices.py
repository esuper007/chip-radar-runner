"""Adjusted daily prices for any market via Yahoo Finance (yfinance), in batches.

Stored as dataset `price`: date, code, adj_close, close, volume.
"""
from __future__ import annotations

import datetime as dt
import time

import numpy as np
import pandas as pd

from .common import log
from .store import Store

import logging as _logging
_logging.getLogger("yfinance").setLevel(_logging.CRITICAL)   # delisted-ticker noise is expected, not an error


def download(symbols: dict[str, str], start: dt.date, end: dt.date | None = None,
             batch: int = 150, splits: list | None = None) -> pd.DataFrame:
    """symbols: {code: yahoo_symbol}. Returns long frame. When `splits` is a list, stock splits in the
    period are appended to it as {date, code, ratio} (Yahoo's ratio: 10 = 10-for-1, 0.1 = 1-for-10)."""
    import yfinance as yf

    inv = {v: k for k, v in symbols.items()}
    tickers = list(symbols.values())
    out = []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        for attempt in range(3):
            try:
                df = yf.download(chunk, start=start.isoformat(),
                                 end=(end + dt.timedelta(days=1)).isoformat() if end else None,
                                 auto_adjust=False, actions=splits is not None, group_by="ticker",
                                 threads=True, progress=False)
                break
            except Exception as e:  # rate limit / network
                log.warning("yfinance batch %d failed (%s), retrying", i, e)
                time.sleep(30 * (attempt + 1))
        else:
            continue
        if df is None or df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):  # single ticker
            df.columns = pd.MultiIndex.from_product([[chunk[0]], df.columns])
        for t in chunk:
            if t not in df.columns.get_level_values(0):
                continue
            s = df[t].dropna(subset=["Close"])
            if s.empty:
                continue
            if splits is not None and "Stock Splits" in s.columns:
                sp = s["Stock Splits"].fillna(0)
                sp = sp[(sp > 0) & (sp != 1)]
                for d, v in sp.items():
                    splits.append({"date": pd.Timestamp(d).tz_localize(None) if pd.Timestamp(d).tz is not None else pd.Timestamp(d),
                                   "code": inv[t], "ratio": float(v)})
            out.append(pd.DataFrame({
                "date": s.index.tz_localize(None) if s.index.tz is not None else s.index,
                "code": inv[t],
                "adj_close": s["Adj Close"].astype("float64").values,
                "close": s["Close"].astype("float64").values,
                "volume": s["Volume"].astype("float64").values,
            }))
        time.sleep(2)
    if not out:
        return pd.DataFrame(columns=["date", "code", "adj_close", "close", "volume"])
    res = pd.concat(out, ignore_index=True)
    log.info("prices: %d rows for %d symbols", len(res), res["code"].nunique())
    return res


def update(store: Store, symbols: dict[str, str], years_back: int = 12, last_day: dt.date | None = None,
           track_splits: bool = False) -> None:
    """Incremental: refetch last 10 days (adjustments) for known codes, full history for new ones.
    Bars after `last_day` (a session that has not closed yet) are intraday snapshots and are dropped.
    track_splits: also keep the dataset `splits` (needed to recover the price a stock really traded at,
    because Yahoo's closes are split-adjusted)."""
    def done(df):
        return df if last_day is None or df.empty else df[pd.to_datetime(df["date"]) <= pd.Timestamp(last_day)]
    have = store.load("price")
    today = dt.date.today()
    known = set(have["code"].unique()) if not have.empty else set()
    new = {c: s for c, s in symbols.items() if c not in known}
    old = {c: s for c, s in symbols.items() if c in known}
    sp = [] if track_splits else None
    start_full = today.replace(year=today.year - years_back)
    if track_splits and not store.load_meta("splits_backfilled") and old:
        # one-time: split history of every known code (prices themselves are kept)
        hist = []
        download(old, start_full, splits=hist)
        _save_splits(store, hist)
        store.save_meta("splits_backfilled", {"date": str(today), "codes": len(old), "splits": len(hist)})
        log.info("splits: history for %d codes, %d splits", len(old), len(hist))
    if new:
        store.append("price", done(download(new, start_full, splits=sp)))
    if old:
        recent = done(download(old, today - dt.timedelta(days=10), splits=sp))
        if last_day is not None and not recent.empty:
            extra = last_closes(old, recent, last_day)
            if not extra.empty:
                extra["date"] = pd.to_datetime(extra["date"]).astype(recent["date"].dtype)
                recent = pd.concat([recent, extra], ignore_index=True)
        store.append("price", recent)
        # Dividends/splits change the whole adjusted history: rescale stored prices
        # when the overlapping day moved (cheap fix, avoids full re-download).
        if not have.empty and not recent.empty:
            _rescale(store, have, recent)
    if sp:
        _save_splits(store, sp)


# The fund an investor could simply buy instead (total return: Yahoo's adjusted close includes dividends).
BENCH = {"tw": ("0050", "0050.TW", "元大台灣50"), "us": ("SPY", "SPY", "S&P 500 ETF"),
         "cn": ("510300", "510300.SS", "滬深300 ETF"), "hk": ("2800", "2800.HK", "盈富基金"),
         "jp": ("1306", "1306.T", "TOPIX ETF")}


def update_bench(store: Store, years_back: int = 14) -> None:
    """Whole history every time: one symbol, and dividends change the entire adjusted series."""
    code, sym, _ = BENCH[store.market]
    today = dt.date.today()
    df = download({code: sym}, today.replace(year=today.year - years_back, day=1))
    if df.empty:
        log.warning("benchmark %s: no data", code)
        return
    df = df.sort_values("date").drop_duplicates("date", keep="last")
    jump = df["adj_close"].pct_change().abs()
    old = store.load("bench")
    if not old.empty and len(df) < 0.9 * len(old):
        log.warning("benchmark %s: only %d rows (had %d), keeping the stored series", code, len(df), len(old))
        return
    log.info("benchmark %s: %d days, %d daily moves above 15%%", code, len(df), int((jump > 0.15).sum()))
    store.rewrite("bench", df[["date", "code", "adj_close"]])


FX = {"USDTWD": "TWD=X", "USDCNY": "CNY=X"}


def update_fx(store: Store, years_back: int = 14) -> None:
    """Daily exchange rates for the portfolio of three markets (pipeline/mix.py). Whole history every time."""
    today = dt.date.today()
    df = download(FX, today.replace(year=today.year - years_back, day=1), today - dt.timedelta(days=1))
    out = []
    for c, g in df.groupby("code"):
        x = g.assign(date=pd.to_datetime(g["date"])).drop_duplicates("date", keep="last").set_index("date")["close"].sort_index()
        near = x.rolling(11, center=True, min_periods=3).median()
        x = x[(x / near - 1).abs() < 0.03]                       # Yahoo's currency series has stray quotes
        out.append(pd.DataFrame({"date": x.index, "code": c, "rate": x.values}))
        log.info("exchange rate %s: %d days, %d stray quotes left out", c, len(x), len(near) - len(x))
    new = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    old = store.load("fx")
    if new.empty or new["code"].nunique() < len(FX) or (not old.empty and len(new) < 0.9 * len(old)):
        log.warning("exchange rates: only %d rows (had %d), keeping the stored series", len(new), len(old))
        return
    store.rewrite("fx", new)


def fx_series(store: Store) -> dict | None:
    """{"d": days, "usd": Taiwan dollars per US dollar, "cny": Taiwan dollars per yuan}"""
    df = store.load("fx")
    if df.empty:
        return None
    x = df.assign(date=pd.to_datetime(df["date"])).pivot_table(index="date", columns="code", values="rate").sort_index().ffill().dropna()
    return {"d": [str(d.date()) for d in x.index], "usd": [round(v, 4) for v in x["USDTWD"]], "cny": [round(v, 4) for v in x["USDTWD"] / x["USDCNY"]]}


def fund_series(symbols: list[str], years_back: int = 13) -> dict[str, pd.Series]:
    """Total-return history of a few funds (comparison only, not stored)."""
    today = dt.date.today()
    got: dict[str, pd.Series] = {}
    for k in range(5):                                    # one fund at a time gets refused now and then
        left = [s for s in symbols if s not in got]
        if not left:
            break
        time.sleep(20 * (k > 0))
        try:
            df = download({s: s for s in left}, today.replace(year=today.year - years_back, day=1))
        except Exception as e:
            log.warning("fund prices: %s", type(e).__name__)
            continue
        got.update({c: g.assign(date=pd.to_datetime(g["date"])).set_index("date")["adj_close"].sort_index() for c, g in df.groupby("code")})
    return got


def bench_series(store: Store) -> pd.Series | None:
    df = store.load("bench")
    if df.empty:
        return None
    s = df.assign(date=pd.to_datetime(df["date"])).set_index("date")["adj_close"].sort_index()
    return s[~s.index.duplicated(keep="last")]


def last_closes(symbols: dict[str, str], recent: pd.DataFrame, last_day: dt.date, workers: int = 8,
                budget: float = 900) -> pd.DataFrame:
    """Closes of the last session that Yahoo's daily bars do not have yet.

    For hours after a session Yahoo often returns its bar without a close (volume only), so a job would see only part
    of the stocks on the latest day. The quote that comes with each chart answer (regularMarketPrice and its time) is
    that session's official close; when the next session has already opened, the last hourly bar of the wanted day is
    used. Both are replaced by the daily bar as soon as it is complete."""
    cols = ["date", "code", "adj_close", "close", "volume"]
    d = pd.to_datetime(recent["date"])
    day = pd.Timestamp(last_day)
    if last_day.weekday() >= 5:
        return pd.DataFrame(columns=cols)
    before = d[d < day]
    if before.empty:
        return pd.DataFrame(columns=cols)
    prev = set(recent.loc[d == before.max(), "code"])
    got = set(recent.loc[d == day, "code"])
    todo = [c for c in symbols if c in prev and c not in got]
    if len(todo) < 0.03 * max(1, len(prev)):              # a normal day: a few stocks simply did not trade
        return pd.DataFrame(columns=cols)
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()

    def quote(c):
        """The row, None when the stock did not trade that day, False when the request failed."""
        if time.time() - t0 > budget:
            return None
        try:
            tk = yf.Ticker(symbols[c])
            tk.history(period="1d", auto_adjust=False)
            m = tk.history_metadata or {}
            px, tm = m.get("regularMarketPrice"), m.get("regularMarketTime")
            if not px or tm is None:
                return False
            ts = pd.Timestamp(tm, unit="s") if isinstance(tm, (int, float)) else pd.Timestamp(tm)
            if ts.tzinfo is None:
                ts = ts + pd.Timedelta(seconds=int(m.get("gmtoffset") or 0))
            else:
                ts = ts.tz_convert(m.get("exchangeTimezoneName") or "UTC").tz_localize(None)
            if ts.normalize() < day:
                return None
            if ts.normalize() == day:
                return day, c, float(px), float(px), float(m.get("regularMarketVolume") or np.nan)
            h = tk.history(start=str(day.date()), end=str((day + pd.Timedelta(days=1)).date()), interval="60m", auto_adjust=False)
            h = h.dropna(subset=["Close"]) if h is not None and len(h) else h
            return (day, c, float(h["Close"].iloc[-1]), float(h["Close"].iloc[-1]), float(h["Volume"].sum())) if h is not None and len(h) else None
        except Exception:
            return False
    probe = [quote(c) for c in todo[::max(1, len(todo) // 25)][:25]]
    if sum(bool(x) for x in probe) < 5:                   # a holiday: nobody has a price stamped with that day
        log.info("last session %s: no quotes for that day (holiday?), %d codes without a bar", last_day, len(todo))
        return pd.DataFrame(columns=cols)
    rows, left = [], todo
    for k in range(8):                                    # Yahoo refuses some requests when it is busy: ask again, more slowly
        with ThreadPoolExecutor(workers if k == 0 else 3) as ex:
            res = list(ex.map(quote, left))
        rows += [x for x in res if x]
        left = [c for c, x in zip(left, res) if x is False]
        if len(left) < 0.01 * len(prev) or time.time() - t0 > budget:
            break
        time.sleep(30)
    log.info("last session %s: daily bars missing for %d of %d codes, %d closes taken from quotes, %d requests failed", last_day,
             len(todo), len(prev), len(rows), len(left))
    return pd.DataFrame(rows, columns=cols)


def covered_day(df: pd.DataFrame, cut: dt.date, share: float = 0.95) -> dt.date:
    """The last day (<= cut) with a price for at least `share` of the stocks that normally trade every day.
    A day whose prices are only partly in must not become the page's "today": stocks without a price would drop
    out of every list. Stocks that rarely trade are not counted, some markets report those a day later."""
    d = pd.to_datetime(df["date"])
    w = df[(d <= pd.Timestamp(cut)) & (d > pd.Timestamp(cut) - pd.Timedelta(days=75))]
    w = w.assign(date=pd.to_datetime(w["date"]))
    n = w["date"].value_counts().sort_index()
    if len(n) < 25:
        return cut
    traded = w[w["volume"].fillna(0) > 0] if "volume" in w.columns else w
    days = n.index[(n >= 0.5 * n.median()).values]                     # without holidays that have a stray quote
    for i in range(len(days) - 1, len(days) - 6, -1):
        hist = traded[traded["date"].isin(days[i - 20:i])]
        c = hist.groupby("code")["date"].nunique()
        usual = c.index[c >= 16]
        ok = len(set(usual) & set(w.loc[w["date"] == days[i], "code"])) / max(1, len(usual))
        if ok >= share:
            return cut if days[i] == n.index[-1] else days[i].date()
        log.warning("%s has prices for only %.0f%% of the %d stocks that trade every day; using the day before", days[i].date(), ok * 100, len(usual))
    return cut


def real_sessions(df: pd.DataFrame, share: float = 0.5) -> pd.DataFrame:
    """Drop the days on which only a few stocks have a price: a holiday with a stray quote is not a session, and on a
    day the source lost almost everything a list would be built from the few stocks left."""
    d = pd.to_datetime(df["date"])
    n = d.value_counts().sort_index()
    usual = n.rolling(41, center=True, min_periods=5).median()
    thin = n.index[(n < share * usual).values]
    if len(thin):
        log.warning("%d days with prices for only a few stocks are ignored", len(thin))
        df = df[~d.isin(thin)]
    return df


def _save_splits(store: Store, rows: list) -> None:
    if rows:
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        store.append("splits", df, keys=("date", "code"))


def _rescale(store: Store, have: pd.DataFrame, recent: pd.DataFrame) -> None:
    """On the first refetched day of each code, compare with the stored row. A dividend changes only
    adj_close; a split changes close, adj_close and volume (Yahoo adjusts all three). Older rows are
    rescaled by the same factors so the stored history stays continuous."""
    first = recent.sort_values("date").groupby("code").first().reset_index()
    m = first.merge(have[["date", "code", "adj_close", "close"]], on=["date", "code"], suffixes=("", "_old"))
    m["k_adj"] = m["adj_close"] / m["adj_close_old"]
    m["k_close"] = m["close"] / m["close_old"]
    bad = m[((m["k_adj"] - 1).abs() > 1e-4) | ((m["k_close"] - 1).abs() > 1e-4)]
    bad = bad[bad["k_adj"].between(1e-4, 1e4) & bad["k_close"].between(1e-4, 1e4)]
    if bad.empty:
        return
    log.info("rescaling adjusted history for %d codes (dividends/splits)", len(bad))
    k_adj, k_close = dict(zip(bad["code"], bad["k_adj"])), dict(zip(bad["code"], bad["k_close"]))
    full = store.load("price").copy()
    cut = dict(zip(bad["code"], bad["date"]))
    mask = full["code"].isin(k_adj) & (full["date"] < full["code"].map(cut))
    codes = full.loc[mask, "code"]
    full.loc[mask, "adj_close"] *= codes.map(k_adj)
    full.loc[mask, "close"] *= codes.map(k_close)
    full.loc[mask, "volume"] /= codes.map(k_close)
    for y, part in full.groupby(full["date"].dt.year):
        p = store._path("price", int(y))
        part.sort_values(["date", "code"]).to_parquet(p, index=False, compression="zstd")
        store.dirty.add(p)
        store.replaced.add(p)
    store._cache.pop("price", None)


def later_splits(cal: pd.DatetimeIndex, codes: pd.Index, splits: pd.DataFrame | None) -> pd.DataFrame | None:
    """Product of every split ratio that comes AFTER each day (date x code), None when there are no splits.
    as-traded price = split-adjusted price x this; a share count of that day x this = today's share basis."""
    if splits is None or splits.empty:
        return None
    s = splits.copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s[s["code"].isin(codes) & (s["ratio"] > 0)]
    if s.empty:
        return None
    lr = np.zeros((len(cal), len(codes)))
    col = {c: j for j, c in enumerate(codes)}
    pos = cal.searchsorted(s["date"].values)                   # first trading day on/after the split date
    for p, c, r in zip(pos, s["code"], s["ratio"]):
        if p < len(cal):
            lr[p, col[c]] += np.log(r)
    later = lr[::-1].cumsum(axis=0)[::-1] - lr                 # splits strictly after each day
    return pd.DataFrame(np.exp(later), index=cal, columns=codes)


def traded_close(close: pd.DataFrame, splits: pd.DataFrame | None) -> pd.DataFrame:
    """The price a stock actually traded at on each day: Yahoo's split-adjusted close times every split
    that happened later (a 1-for-10 reverse split has ratio 0.1, so earlier prices come back down).
    Without this, a stock that later did reverse splits looks expensive in the past - a look-ahead."""
    k = later_splits(close.index, close.columns, splits)
    return close if k is None else close * k


def today_shares(df: pd.DataFrame, col: str, k: pd.DataFrame | None) -> pd.DataFrame:
    """Restate share counts reported on `date` (short interest, fails, shares outstanding) in today's share basis,
    so they can be compared with Yahoo's split-adjusted volume. Without it a stock that split later looks lightly
    shorted in the past, and one that later did a reverse split looks heavily shorted - both are look-aheads."""
    if k is None or df is None or df.empty:
        return df
    d = pd.to_datetime(df["date"])
    i = np.clip(k.index.searchsorted(d.values, side="right") - 1, 0, len(k.index) - 1)
    j = k.columns.get_indexer(df["code"])
    v = np.where(j >= 0, k.values[i, np.maximum(j, 0)], 1.0)
    out = df.copy()
    out[col] = out[col].astype("float64") * v
    return out
