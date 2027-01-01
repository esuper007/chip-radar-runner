"""CLI entry point.

  python -m pipeline.run daily    <market> [--date YYYY-MM-DD]
  python -m pipeline.run backfill <market> --start YYYY-MM-DD [--end ...] [--max-minutes 330]
  python -m pipeline.run prices   <market> [--years 12]
  python -m pipeline.run build    <market>      results -> dist/<market>/ (nothing is sent anywhere yet)
  python -m pipeline.run keep     <market>      after the acceptance: store the lists and orders that are about to be published
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import time
from pathlib import Path

import pandas as pd

from .common import drain_checks, log, parse_date, today_in, weekdays
from .store import Store

MARKETS = ["tw", "us", "jp", "hk", "cn"]


# Local closing time (+30 min buffer) per market; a bar dated today before this is an intraday snapshot.
CLOSE_LOCAL = {"tw": 14.0, "jp": 16.0, "hk": 16.75, "cn": 15.5, "us": 17.0}


def last_complete_day(market: str, tz: int) -> dt.date:
    """The latest date whose session has closed in the market's local time."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(hours=tz)
    closed = now.hour + now.minute / 60 >= CLOSE_LOCAL.get(market, 17.0)
    return now.date() if closed else now.date() - dt.timedelta(days=1)


def mod(market: str):
    return importlib.import_module(f"pipeline.markets.{market}")


def cmd_daily(a):
    from . import closed
    m, st = mod(a.market), Store(a.market)
    st.pull()
    d = parse_date(a.date) if a.date else today_in(m.TZ)
    try:
        res = m.daily(st, d)
        try:
            closed.update(st, d)
        except Exception as e:             # what was read before stays
            log.error("closed days %s: %s", a.market, type(e).__name__)
    finally:
        st.append("_checks", drain_checks())
        st.push()                          # keep whatever was fetched even if a later step fails
    log.info("daily done: %s", json.dumps(res, default=str)[:2000])


def cmd_backfill(a):
    m, st = mod(a.market), Store(a.market)
    st.pull()
    start = parse_date(a.start)
    end = parse_date(a.end) if a.end else today_in(m.TZ)
    t0 = time.time()
    days = list(weekdays(start, end))
    days.reverse()                         # newest first: most useful data arrives first
    for i, d in enumerate(days):
        if (time.time() - t0) / 60 > a.max_minutes:
            log.info("time budget reached at %s; re-run to continue", d)
            break
        m.backfill_day(st, d)
        if i % 40 == 39:
            st.append("_checks", drain_checks())
            st.push()                      # checkpoint
    st.append("_checks", drain_checks())
    st.push()


def cmd_prices(a):
    from . import prices
    m, st = mod(a.market), Store(a.market)
    st.pull()
    prices.update(st, m.symbols(st), years_back=a.years, last_day=last_complete_day(a.market, m.TZ),
                  track_splits=getattr(m, "TRACK_SPLITS", False))
    try:
        prices.update_bench(st, last_day=last_complete_day(a.market, m.TZ))
    except Exception:
        log.exception("benchmark prices failed")
    if a.market == "tw":
        try:
            prices.update_fx(st)
        except Exception:
            log.exception("exchange rates failed")
    if hasattr(m, "official_closes"):
        try:
            m.official_closes(st)
        except Exception:
            log.exception("official closes failed")
    if hasattr(m, "delisted_prices"):            # survivorship bias: add stocks that no longer trade
        try:
            m.delisted_prices(st)
        except Exception:
            log.exception("delisted prices failed")
    st.push()


# files that come out hours after the close and that the rule needs: before they are all in, a day is not complete
SAME_DAY = {"tw": ("inst", "margin", "sbl")}


def _factor_set(a, m, st):
    """Factors up to the last day with prices for (nearly) every stock and with the day's chip files."""
    from .prices import covered_day, real_sessions
    st.lean = True
    cut = last_complete_day(a.market, m.TZ)
    ref = st.load("quote" if a.market == "tw" else "price")       # Taiwan's closes come from the exchanges
    if not ref.empty:
        cut = covered_day(ref, cut)
    for name in SAME_DAY.get(a.market, ()):
        df = st.load(name)
        last = None if df.empty else pd.to_datetime(df["date"]).max().date()
        if last and dt.timedelta(0) < cut - last <= dt.timedelta(days=5):       # a source that is dead for longer does not stop the page
            log.info("%s is only in up to %s", name, last)
            cut = last
    for name in ("price", "quote", "inst") if a.market == "tw" else ("price",):
        df = st.load(name)
        if not df.empty and (pd.to_datetime(df["date"]) > pd.Timestamp(cut)).any():
            log.info("%s: rows after %s are left out (that day is not complete yet)", name, cut)
            st._cache[name] = df[pd.to_datetime(df["date"]) <= pd.Timestamp(cut)]
        del df
    if not ref.empty:
        p = st.load("price")
        if hasattr(m, "with_official"):
            p = m.with_official(p, st.load("official"))
        st._cache["price"] = real_sessions(p)
        del p
    del ref
    fs = m.build_factors(st)
    log.info("factors: %d days x %d codes, %d factors", len(fs.calendar), len(fs.codes), len(fs.factors))
    return fs


def own_inputs(fs, ctx, V: dict, rank) -> tuple:
    """What the page 個股最佳化 is made of: variables, traded value, size, percentile of the market's rule (its first version)."""
    from . import own
    f = {k: v.values for k, v in fs.factors.items() if k in own.VARS and v.shape == ctx.px.shape}
    if "x_cost" in V:
        f["x_cost"] = V["x_cost"]
    return ctx, f, fs.raw["value20"].values, fs.raw["mcap"].values if "mcap" in fs.raw else None, rank


def own_variables(fs, res, study: dict | None) -> dict | None:
    """The page 個股最佳化: every stock against its own history (pipeline/own.py)."""
    from . import own
    ctx = res["ctx"]
    return own.compute(*own_inputs(fs, ctx, res["V"], next(iter(res["versions"].values()))["rank"]), ctx.extra.get("block"), (study or {}).get("own_test"))


def own_lesson(fs, bench) -> dict:
    """Weekly: what choosing a rule for every stock would have earned."""
    from . import gates as G, own, strategy as S
    ctx = G.context(fs, bench)
    V = G.facts(ctx)
    keys = next(iter(G.VERSIONS[fs.market].values()))[1]
    return own.lesson(*own_inputs(fs, ctx, V, S.pct_rank(G.total(ctx, G.gate_percentiles(ctx, V), keys, V), ctx.ok)))


def cmd_build(a):
    """Today's gates, buy list, model portfolio and results -> dist/<market>/."""
    from . import closed, gates, live, output, quality
    from .prices import bench_series, fx_series
    m, st = mod(a.market), Store(a.market)
    st.pull()
    fs = _factor_set(a, m, st)
    out_dir = Path("dist") / a.market
    freshness = {}
    for name in getattr(m, "FRESHNESS_DATASETS", ["price"]):
        df = st.load(name)
        d = pd.to_datetime(df["date"]) if not df.empty else pd.Series(dtype="datetime64[ns]")
        d = d[d <= fs.calendar[-1] + pd.Timedelta(days=45)]                 # typing errors in filings carry dates years ahead
        freshness[name] = str(d.max().date()) if len(d) else None
    if a.market in gates.GATES:
        fs.closed = closed.known(st, fs.calendar[-1])
        fs.quality.append(closed.check(fs.closed, fs.calendar[-1]))
    qrep = quality.report(st, fs, list(getattr(m, "FRESHNESS_DATASETS", ["price"])), getattr(m, "SOURCES", {}))
    if a.market == "tw":
        qrep["tdcc_progress"] = st.load_meta("tdcc_progress")
    log.info("data quality: %d of %d checks need attention", qrep["n_fail"], qrep["n"])
    st._cache.clear()                                # the raw tables are not needed any more, the arrays below are large
    res = gates.compute(fs, bench_series(st), live.load_orders(st))
    lv = None
    if res:
        try:
            alone = {k: v for k, v in res["versions"].items() if not v.get("pair")}         # a pair follows the orders of its two versions
            live.record(st, fs.calendar[-1], alone, fs.codes)
            live.record_orders(st, fs.calendar[-1], alone)
            lv = live.evaluate(st, res["ctx"])          # stored by `keep`, once the results are accepted: what never appears binds nobody
        except Exception:
            log.exception("live record failed")
    p = out_dir / "study.json"
    study = json.loads(p.read_text()) if p.exists() else None
    ow = None
    if res:
        try:
            ow = own_variables(fs, res, study)
        except Exception:                  # the lists do not depend on it
            log.exception("own variables failed")
    log.info("build done: %s", output.write(fs, res, freshness, qrep, lv, study, fx_series(st) if a.market == "tw" else None, ow))


def cmd_keep(a):
    """Lists and orders that `build` wrote next to the raw data become part of the store. Only called for accepted results."""
    from . import live
    st = Store(a.market)
    note = st.dir / ".seen"
    if note.exists():
        st.dirty |= {Path(f) for ds in (live.DATASET, live.ORDERS) for f in st.files(ds) if Path(f).stat().st_mtime > note.stat().st_mtime}
        st.seen = json.loads(note.read_text())
    st.push()


def cmd_study(a):
    """Weekly evidence: every gate, every alternative, the published strategies -> dist/<market>/study.json."""
    from . import gates, output, prices, study
    if a.market not in gates.GATES:
        log.info("%s only shows chip data; nothing to study", a.market)
        return
    m, st = mod(a.market), Store(a.market)
    st.pull()
    extra = prices.fund_series(["GVIP", "GURU", "MTUM"]) if a.market == "us" else None
    fs = _factor_set(a, m, st)
    test = own_lesson(fs, prices.bench_series(st))
    r, walked = study.compute(fs, prices.bench_series(st), extra)
    r["own_test"] = test
    output.dump(Path("dist") / a.market / "study.json", r)
    output.write_nav(Path("dist") / a.market / "walk_nav.json", fs.calendar, *walked)
    log.info("study done: %s", a.market)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("daily", "backfill", "prices", "build", "keep", "study"):
        s = sub.add_parser(name)
        s.add_argument("market", choices=MARKETS)
        if name == "daily":
            s.add_argument("--date")
        if name == "backfill":
            s.add_argument("--start", required=True)
            s.add_argument("--end")
            s.add_argument("--max-minutes", type=float, default=330)
        if name == "prices":
            s.add_argument("--years", type=int, default=12)
    a = p.parse_args()
    try:
        globals()[f"cmd_{a.cmd}"](a)
    except Exception:
        log.exception("%s %s failed", a.cmd, a.market)
        raise


if __name__ == "__main__":
    main()
