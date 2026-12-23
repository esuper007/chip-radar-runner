"""CLI entry point.

  python -m pipeline.run daily    <market> [--date YYYY-MM-DD]
  python -m pipeline.run backfill <market> --start YYYY-MM-DD [--end ...] [--max-minutes 330]
  python -m pipeline.run prices   <market> [--years 12]
  python -m pipeline.run build    <market> [--backtest]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import time
from pathlib import Path

import numpy as np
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
    m, st = mod(a.market), Store(a.market)
    st.pull()
    d = parse_date(a.date) if a.date else today_in(m.TZ)
    try:
        res = m.daily(st, d)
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
        prices.update_bench(st)
    except Exception:
        log.exception("benchmark prices failed")
    if hasattr(m, "delisted_prices"):            # survivorship bias: add stocks that no longer trade
        try:
            m.delisted_prices(st)
        except Exception:
            log.exception("delisted prices failed")
    st.push()


def cmd_build(a):
    from . import output, predict
    from .factors import compute_scores
    m, st = mod(a.market), Store(a.market)
    st.pull()
    cut = last_complete_day(a.market, m.TZ)
    px = st.load("price")
    ref = st.load("quote") if a.market == "tw" else px           # Taiwan's closes come from the exchanges
    if not ref.empty:
        from .prices import covered_day
        cut = covered_day(ref, cut)
    if not px.empty and (pd.to_datetime(px["date"]) > pd.Timestamp(cut)).any():
        log.warning("ignoring price rows after %s (session not closed, or too few stocks)", cut)
        st._cache["price"] = px[pd.to_datetime(px["date"]) <= pd.Timestamp(cut)]
    fs = m.build_factors(st)
    log.info("factors: %d days x %d codes, %d factors", len(fs.calendar), len(fs.codes), len(fs.factors))
    scores = compute_scores(fs)
    from . import health
    hres = None
    contrib = {}
    try:
        # factor health + composite from industry/size-neutral ranks with quarterly IC weights (no look-ahead)
        hres = health.compute(fs, st, scores["score"])
        scores["score"] = health.weighted_score(fs, hres, scores["score"])
        contrib = health.contributions(fs, hres)
    except Exception:
        log.exception("factor health failed; keeping the equal-weight score")

    size = None
    try:
        size = health._size(fs, st)          # log 60-day traded value, for the portfolio size checks
    except Exception:
        log.exception("size proxy failed")

    out_dir = Path("dist") / a.market
    metrics_path = out_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    from . import track
    expect = st.load_meta("track_expect") or {}
    if a.backtest:
        old_blend = metrics.get("blend")
        # blend weights are re-chosen once per quarter (kept fixed in between)
        keep = bool(old_blend and old_blend.get("quarter") == str(pd.Timestamp.today().to_period("Q")) and old_blend.get("weights")
                    and old_blend.get("label") == predict.LABEL)
        X, Y = predict.training_frame(fs, scores)
        metrics = predict.backtest(X, Y, fs.calendar, blend_fixed=old_blend if keep else None)
        del X, Y
        if keep:
            metrics["blend"] = old_blend
        picks = metrics.pop("_picks", None) or {}
        picks.update(track.shadow_picks(fs))
        for name, pk in picks.items():
            expect[name] = {"step": "week", **track.expect_series(fs, pk)}
        try:
            from . import portfolio
            metrics["portfolio"] = portfolio.simulate(fs, picks, size)
        except Exception:
            log.exception("portfolio backtest failed")
        try:
            st.save_meta("track_expect", {k: v for k, v in expect.items() if not k.startswith(("bo", "sig:", "exit:"))})
        except Exception as e:
            log.warning("could not save track expectations: %s", e)
        metrics["computed_at"] = str(dt.date.today())
        metrics["label"] = predict.LABEL
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    bundle = None if a.train else st.load_models()
    age = (dt.date.today() - dt.date.fromisoformat(bundle["info"]["trained_at"])).days if bundle else None
    stale_label = bundle is not None and bundle["info"].get("label") != predict.LABEL
    if bundle is None or age > 8 or stale_label:
        log.info("training models (%s)", "requested" if a.train else "no saved models" if bundle is None else
                 "prediction target changed" if stale_label else f"{age} days old")
        bundle = predict.train_models(fs, scores)
        st.save_models(bundle)
    else:
        log.info("using models trained %s", bundle["info"]["trained_at"])
    # a calibration fitted for another prediction target must not be applied
    fc, info = predict.forecast(fs, scores, bundle, calib=metrics.get("calib") if metrics.get("label") == predict.LABEL else None)
    # horizons where the chip score beat the models out of sample show the score's forecast instead
    for hk, v in (metrics.get("model_vs_score") or {}).items():
        smap = (metrics.get("score_map") or {}).get(hk)
        if v.get("use_score") and smap and metrics.get("label") == predict.LABEL:
            sf = predict.score_forecast(scores["score"].iloc[-1], smap)
            for stat in sf.columns:
                fc[f"sc_{hk}_{stat}"] = sf[stat].reindex(fc.index)
            log.info("forecast %s: using the chip score (it beat the models out of sample)", hk)
    if info.get("is_oos"):
        for hk, m_ in info["is_oos"].items():
            metrics.setdefault(hk, {})["is"] = m_

    freshness = {}
    for name in getattr(m, "FRESHNESS_DATASETS", ["price"]):
        df = st.load(name)
        freshness[name] = str(pd.to_datetime(df["date"]).max().date()) if not df.empty else None
    from . import quality
    daily_sets = [d for d in getattr(m, "FRESHNESS_DATASETS", ["price"])]
    qrep = quality.report(st, fs, daily_sets, getattr(m, "SOURCES", {}))
    if a.market == "tw":
        qrep["tdcc_progress"] = st.load_meta("tdcc_progress")
    log.info("data quality: %d of %d checks need attention", qrep["n_fail"], qrep["n"])
    from . import signals
    ev = None
    try:
        ev = signals.compute(fs, scores)
        sig = {"stats": signals.evaluate(fs, ev), "recent": signals.recent(ev)}
    except Exception:
        log.exception("signals failed")
        sig = None
    from . import exits
    ex = None
    try:
        ex = exits.compute(fs, scores)
    except Exception:
        log.exception("exit warnings failed")
    sg = None      # 飆股相似度 retired 2026-10 (never passed validation); replaced by breakout analysis
    from . import breakout
    try:
        bo = breakout.compute(fs, scores, st)
    except Exception:
        log.exception("breakout analysis failed")
        bo = None
    trk = None
    try:
        for name, pk in ((bo or {}).pop("_expect_picks", None) or {}).items():
            expect[name] = {"step": "event", **track.expect_series(fs, pk)}
        for k, e in (ev or {}).items():
            st_k = ((sig or {}).get("stats") or {}).get(k) or {}
            if st_k.get("oos_from"):
                ee = e.loc[e.index >= pd.Timestamp(st_k["oos_from"])]
                r, c = np.where(ee.values)
                if len(r):
                    expect[f"sig:{k}"] = {"step": "event", **track.expect_series(
                        fs, pd.DataFrame({"date": ee.index[r], "code": ee.columns[c]}), horizons=(20, 63))}
        for k, pk in ((ex or {}).pop("_events", None) or {}).items():
            expect[f"exit:{k}"] = {"step": "event", **track.expect_series(fs, pk, horizons=(20, 63))}
        bw = (metrics.get("blend") or {}).get("weights")
        track.record(st, fs, fc, sig, bo, bw, ex=ex)
        trk = track.evaluate(st, fs, {k: v.get("name") for k, v in ((sig or {}).get("stats") or {}).items()}, expect,
                             {k: v[0] for k, v in ((ex or {}).get("triggers") or {}).items()})
        trk["weights"] = bw or track.W_PCT
        trk["gain_new"] = track.new_entries(st, "gain_1q")
        try:
            from . import portfolio
            trk["conc"] = portfolio.today(fs, st.load(track.DATASET), size)
        except Exception:
            log.exception("list concentration failed")
        st.push()                      # keep the day's picks even if publishing fails later
    except Exception:
        log.exception("track record failed")
    hsum = None
    if hres:
        wts = hres["weights"].dropna(how="all")
        hsum = {"factors": hres["factors"], "neutralized_by": hres["neutralized_by"],
                "weights_from": str(wts.index.min().date()) if len(wts) else None,
                **{k: hres.get(k) for k in ("clusters", "corr", "composite", "sbl_split", "regime_share", "fdr_q", "min_weeks", "method", "decay")}}
    res = output.write(fs, scores, fc, info, metrics, freshness, m.KEY_FACTORS, qrep, sig, sg, bo, trk, hsum,
                       contrib=contrib, exits=ex)
    log.info("build done: %s", res)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("daily", "backfill", "prices", "build"):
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
        if name == "build":
            s.add_argument("--backtest", action="store_true")
            s.add_argument("--train", action="store_true", help="retrain models instead of reusing the saved ones")
    a = p.parse_args()
    try:
        globals()[f"cmd_{a.cmd}"](a)
    except Exception:
        log.exception("%s %s failed", a.cmd, a.market)
        raise


if __name__ == "__main__":
    main()
