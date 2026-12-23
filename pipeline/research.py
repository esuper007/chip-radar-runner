"""One-off tasks on the private data store, run by hand through the `research` workflow.

  python -m pipeline.research <task> <market> [args]
  fill   monthly revenue (tw), shares outstanding (us), benchmark fund prices (every market)
  inst   tw: 三大法人 history          f13  us: 13F history          ftd  us: fails-to-deliver history (CUSIP -> ticker)
  study  the weekly evidence, written to dist/_research/ instead of the page's folder

Rule of this public repo: the log only shows field names and counts. Results go to the PRIVATE data repo.
"""
from __future__ import annotations

import sys
import time

import pandas as pd

from .common import log


# ---------------------------------------------------------------- filling history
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


# ---------------------------------------------------------------- evidence on demand
def study(market: str, *args) -> None:
    """The weekly evidence (pipeline/study.py), written next to the other research results."""
    from . import output, run
    from pathlib import Path as P
    real = output.dump
    output.dump = lambda path, obj: real(P("dist/_research") / f"study_{market}.json", obj)
    run.cmd_study(type("A", (), {"market": market})())


def layout(market: str, *args) -> None:
    """Structure of a source whose format is not known yet, saved to the private repo (the log only has counts)."""
    import datetime as dt
    import io
    import json
    import re
    from pathlib import Path as P

    from .common import http_bytes, http_get
    out = {}
    if market == "jp":
        page = "https://www.jpx.co.jp/markets/statistics-equities/investor-type/index.html"
        html = http_get(page, retries=2).text
        link = next(h for h in re.findall(r'href="([^"]+\.xlsx)"', html) if "stock_1_w_20" in h)
        b = http_bytes("https://www.jpx.co.jp" + link if link.startswith("/") else link, retries=2)
        for nm, raw in pd.read_excel(io.BytesIO(b), sheet_name=None, header=None).items():
            out[nm] = raw.head(90).astype(str).values.tolist()
            log.info("sheet: %d rows x %d columns", *raw.shape)
        out["links"] = re.findall(r'href="([^"]+)"', html)
    if market == "hk":
        for back in (1, 2, 8, 15, 30, 60, 120):
            d = dt.date.today() - dt.timedelta(days=back)
            while d.weekday() > 4:
                d -= dt.timedelta(days=1)
            try:
                t = http_get(f"https://www.hkex.com.hk/eng/stat/smstat/dayquot/d{d:%y%m%d}e.htm", retries=1).text
                t = re.sub(r"<[^>]+>", "", t)
                i = [m.start() for m in re.finditer("SHORT SELLING TURNOVER", t)]
                out[str(d)] = {"len": len(t), "at": i, "text": [t[j:j + 1800] for j in i[-3:]]}
                log.info("%s: %d characters, %d sections", d, len(t), len(i))
            except Exception as e:
                out[str(d)] = type(e).__name__
                log.info("%s: %s", d, type(e).__name__)
    p = P("dist/_research") / f"layout_{market}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False))


TASKS = {"layout": layout, "study": study, "fill": fill, "inst": inst, "f13": f13, "ftd": ftd}


def main() -> None:
    task, market, *args = sys.argv[1:]
    TASKS[task](market, *args)


if __name__ == "__main__":
    main()
