"""One-off tasks on the private data store, run by hand through the `research` workflow.

  python -m pipeline.research <task> <market> [args]
  fill   monthly revenue (tw), shares outstanding or, with the argument `industry`, industry codes (us), industries (cn),
         benchmark fund prices (every market)
  inst   tw: 三大法人 history          f13  us: 13F history          ftd  us: fails-to-deliver history (CUSIP -> ticker)
  f13check  us: one quarter read from the filings themselves against SEC's data set
  holders tw: the holder tables (集保股權分散) since 2014 from the owner's own download become part of the store
  refs   what the results are compared with, read again: the index fund (tw, us, cn) and the exchange rates (tw)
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
    today = pd.Timestamp.today().normalize()
    if market == "us" and "industry" in args:
        st.append("sic", mod("us").fetch_sic(today.date(), 4), keys=("date", "cik"))
        st.push()
    elif market == "us":
        st.append("shares_hist", mod("us").fetch_shares_history(2013), keys=("date", "cik"))
        st.push()
    if market == "cn":
        st.append("industry", mod("cn").fetch_industry().assign(date=today))
        st.push()
    if market == "tw":
        mod("tw").update_revenue(st)
        st.push()


def refs(market: str, *args) -> None:
    from . import prices
    from .run import last_complete_day, mod
    from .store import Store
    st = Store(market)
    st.pull()
    prices.update_bench(st, last_day=last_complete_day(market, mod(market).TZ))
    if market == "tw":
        prices.update_fx(st)
    st.push()


def merge_holders(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """The owner's download laid under the official tables: official values stay, the file fills the rest. Refuses a file that
    disagrees with the official tables where both have the same stock and week."""
    from .markets.tw import STOCK_RE
    k, same = ["date", "code"], ["big400_pct", "big1000_pct", "holders"]
    new = new[new["code"].astype(str).str.match(STOCK_RE)]
    old, new = (d.assign(date=pd.to_datetime(d["date"]), code=d["code"].astype(str)).drop_duplicates(k, keep="last").set_index(k) for d in (old, new))
    both = old[same].join(new[same], rsuffix="_new", how="inner")
    bad = ((both["big400_pct"] - both["big400_pct_new"]).abs() > 0.03) | ((both["big1000_pct"] - both["big1000_pct_new"]).abs() > 0.03) | (both["holders"] != both["holders_new"])
    log.info("holder tables: %d rows in the store, %d in the file, %d in both, %d of them different", len(old), len(new), len(both), int(bad.sum()))
    if len(both) < 10_000 or bad.mean() > 0.001:
        raise SystemExit("the file does not agree with the official data")
    out = old.combine_first(new).reset_index()
    log.info("holder tables: now %d rows, %d weeks from %s to %s, size classes known for %.1f%%", len(out), out["date"].nunique(), out["date"].min().date(), out["date"].max().date(), 100 * out["m100_400_pct"].notna().mean())
    return out


def holders(market: str, *args) -> None:
    """tw: the holder tables since 2014 become part of the store. The official open data only has the latest week and the query
    page one year, so the owner downloaded the history himself (holders.parquet on the branch `seed` of the data repository)."""
    import os
    import subprocess
    import tempfile

    from .store import Store
    st = Store("tw")
    st.pull()
    with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
        subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/{os.environ['GH_REPO']}/contents/holders.parquet?ref=seed"], stdout=f, check=True)
        f.flush()
        new = pd.read_parquet(f.name)
    st.rewrite("tdcc", merge_holders(st.load("tdcc"), new))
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
    """us: 13F reports of every quarter y0..y1 with the concentrated-manager columns (dataset f13). From 2013 on = all: the dataset is replaced."""
    from .run import mod
    from .store import Store
    y0, y1 = int(args[0]), int(args[1])
    st = Store(market)
    st.pull()
    us = mod("us")
    got, bad = [], 0
    for y in range(y0, y1 + 1):
        for q in (1, 2, 3, 4):
            qend = pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0)
            if qend < pd.Timestamp(2013, 6, 30) or qend + pd.Timedelta(days=50) > pd.Timestamp.now():
                continue
            try:
                df = us.fetch_13f(y, q)
                if not df.empty:
                    got.append(df)
            except Exception as e:
                bad += 1
                log.warning("13F %dQ%d: %s %s", y, q, type(e).__name__, str(e)[:120])
    if y0 <= 2013 and not bad:
        st.rewrite("f13", pd.concat(got, ignore_index=True))
    else:
        for df in got:
            st.append("f13", df, keys=("date", "cusip"))
    st.push()
    log.info("13F: %d quarters stored, %d failed", len(got), bad)


def f13check(market: str, *args) -> None:
    """us: read one quarter from the filings and compare it with SEC's own data set (year, quarter)."""
    from .run import mod
    from .store import Store
    y, q = int(args[0]), int(args[1])
    us = mod("us")
    st = Store(market)
    st.pull()
    qend = pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0)
    a = st.load("f13")
    a = a[pd.to_datetime(a["date"]) == qend].set_index("cusip")
    b = us.fetch_13f_filings(y, q, (qend + pd.Timedelta(days=us.F13_DAYS)).date()).set_index("cusip")
    j = a.join(b.add_suffix("_b"), how="inner")
    log.info("13F check: %d / %d managers, %d / %d concentrated, %d / %d securities, %d in both", a["n_all"].iloc[0], b["n_all"].iloc[0],
             a["n_act_all"].iloc[0], b["n_act_all"].iloc[0], len(a), len(b), len(j))
    for c in ("n_mgr", "n_act", "n_top", "w_act", "inst_shares"):
        log.info("  %s: rank correlation %.4f, same value %.1f%%", c, j[c].rank().corr(j[c + "_b"].rank()),
                 100 * ((j[c] - j[c + "_b"]).abs() <= 1e-6 * j[c].abs().clip(lower=1)).mean())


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


def probe(market: str, *args) -> None:
    """tw: which free official sources reach how far back. Logs field names and counts only."""
    import datetime as dt
    from .common import http_get
    taifex, twse, tpex = "https://www.taifex.com.tw/cht/3/", "https://www.twse.com.tw/rwd/zh/", "https://www.tpex.org.tw/www/zh-tw/"

    def show(name, url, params, enc="cp950", js=False):
        try:
            r = http_get(url, params=params, retries=2)
            if js:
                x = r.json()
                t = x.get("tables") or [x]
                log.info("%s %s: fields %s, %d rows, keys %s", name, sorted(params.values()), (t[0].get("fields") or [])[:20], len(t[0].get("data") or []), list(x)[:12])
                return
            rows = [ln.split(",") for ln in r.content.decode(enc, errors="replace").strip().splitlines()]
            body = [ln for ln in rows[1:] if len(ln) > 5]
            log.info("%s %s: fields %s, %d rows, %d products, %d days, type %s", name, sorted(params.values()), rows[0][:14], len(body), len({ln[1].strip() for ln in body}), len({ln[0].strip() for ln in body}), r.headers.get("content-type"))
        except Exception as e:
            log.info("%s %s: %s", name, sorted(params.values()), str(e)[:160])
    for y in (2014, 2017, 2020, 2022, 2023, 2024, 2026):
        d = dt.date(y, 3, 3)
        show("large traders", taifex + "largeTraderFutDown", {"queryStartDate": d.strftime("%Y/%m/%d"), "queryEndDate": (d + dt.timedelta(days=7)).strftime("%Y/%m/%d")})
    for y in (2014, 2018, 2022, 2026):
        d = dt.date(y, 3, 3)
        a, b = d.strftime("%Y%m%d"), (d + dt.timedelta(days=4)).strftime("%Y%m%d")
        show("lending fees", twse + "lending/t13sa710", {"startDate": a, "endDate": b, "response": "json"}, js=True)
        show("lending fees (old address)", "https://www.twse.com.tw/SBL/t13sa710", {"startDate": a, "endDate": b, "response": "json"}, js=True)
        show("disposition twse", twse + "announcement/punish", {"startDate": a, "endDate": dt.date(y, 6, 30).strftime("%Y%m%d"), "response": "json"}, js=True)
        show("disposition tpex", tpex + "bulletin/disposal", {"startDate": d.strftime("%Y/%m/%d"), "endDate": dt.date(y, 6, 30).strftime("%Y/%m/%d"), "response": "json"}, js=True)


TASKS = {"probe": probe, "study": study, "fill": fill, "refs": refs, "holders": holders, "inst": inst, "f13": f13, "f13check": f13check, "ftd": ftd}


def main() -> None:
    task, market, *args = sys.argv[1:]
    TASKS[task](market, *args)


if __name__ == "__main__":
    main()
