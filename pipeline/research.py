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


# ---------------------------------------------------------------- free official data that may become a new fact (tw)
def _months(first: str):
    import datetime as dt
    m, today = dt.date.fromisoformat(first), dt.date.today()
    while m <= today:
        end = (m + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
        yield m, min(end, today)
        m = (m + dt.timedelta(days=32)).replace(day=1)


def _save(name: str, df: pd.DataFrame) -> None:
    from pathlib import Path as P
    P("dist/_research").mkdir(parents=True, exist_ok=True)
    df.to_parquet(f"dist/_research/{name}.parquet", index=False, compression="zstd")
    log.info("%s: %d rows, %d days, columns %s", name, len(df), df["date"].nunique(), list(df.columns))


def largetraders(market: str, *args) -> None:
    """期交所 期貨大額交易人未沖銷部位 of every product since 2014, all contract months together: contracts held long and short by the
    five and ten biggest traders (kind 0) and by the institutions among them (kind 1)."""
    from .common import http_get
    out = []
    for a, b in _months(args[0] if args else "2013-12-01"):
        try:
            r = http_get("https://www.taifex.com.tw/cht/3/largeTraderFutDown", params={"queryStartDate": a.strftime("%Y/%m/%d"), "queryEndDate": b.strftime("%Y/%m/%d")}, retries=3)
        except Exception as e:
            log.warning("large traders %s: %s", a, type(e).__name__)
            continue
        rows = [[c.strip() for c in ln.split(",")] for ln in r.content.decode("cp950", errors="replace").strip().splitlines()[1:]]
        rows = [x[:10] for x in rows if len(x) >= 10 and x[3] == "999999"]
        log.info("large traders %s: %d rows, %d products, %d days", a.strftime("%Y-%m"), len(rows), len({x[1] for x in rows}), len({x[0] for x in rows}))
        out += rows
    d = pd.DataFrame(out, columns=["date", "product", "name", "month", "kind", "buy5", "sell5", "buy10", "sell10", "oi"]).drop(columns="month")
    d["date"] = pd.to_datetime(d["date"])
    for c in ("buy5", "sell5", "buy10", "sell10", "oi"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    _save("largetraders", d.drop_duplicates(["date", "product", "kind"], keep="last"))


def lendfee(market: str, *args) -> None:
    """證交所 借券成交明細: shares lent and the fee paid, per stock and day since 2014."""
    from .common import http_get, num
    out = []

    def get(a, b):
        r = http_get("https://www.twse.com.tw/rwd/zh/lending/t13sa710", params={"startDate": a.strftime("%Y%m%d"), "endDate": b.strftime("%Y%m%d"), "response": "json"}, retries=4, timeout=180)
        return r.json().get("data") or []
    for a, b in _months(args[0] if args else "2013-12-01"):
        rows = []
        for x, y in zip([a, a.replace(day=9), a.replace(day=17), a.replace(day=25)], [a.replace(day=8), a.replace(day=16), a.replace(day=24), b]):
            if x > b:
                break
            try:
                rows += get(x, min(y, b))
            except Exception as e:
                log.warning("lending fees %s: %s", x, type(e).__name__)
        d = pd.DataFrame([(z[0], str(z[1]).split()[0], str(z[2]).strip(), num(z[3]), num(z[4])) for z in rows if len(z) >= 5], columns=["date", "code", "way", "qty", "fee"]).dropna()
        d["qf"] = d["qty"] * d["fee"]
        g = d.groupby(["date", "code"]).agg(qty=("qty", "sum"), qf=("qf", "sum"), top=("fee", "max"), n=("fee", "size")).reset_index()
        log.info("lending fees %s: %d rows, %d stock days, %d days", a.strftime("%Y-%m"), len(rows), len(g), g["date"].nunique())
        out.append(g)
    d = pd.concat(out, ignore_index=True)
    y = d["date"].str.extract(r"(\d+)\D+(\d+)\D+(\d+)").astype(int)
    d["date"] = pd.to_datetime(dict(year=y[0] + 1911 * (y[0] < 1911), month=y[1], day=y[2]))
    _save("lendfee", d)


def disposition(market: str, *args) -> None:
    """處置有價證券: from when to when a stock was matched only every few minutes (both exchanges), since 2014."""
    from .common import http_json
    out = []
    for q in pd.date_range("2013-10-01", pd.Timestamp.today(), freq="QS"):
        e = q + pd.offsets.QuarterEnd(0)
        for mk, url, f in (("TWSE", "https://www.twse.com.tw/rwd/zh/announcement/punish", "%Y%m%d"), ("TPEx", "https://www.tpex.org.tw/www/zh-tw/bulletin/disposal", "%Y/%m/%d")):
            try:
                x = http_json(url, {"startDate": q.strftime(f), "endDate": e.strftime(f), "response": "json"}, retries=3) or {}
            except Exception as err:
                log.warning("disposition %s %s: %s", mk, q.date(), type(err).__name__)
                continue
            t = (x.get("tables") or [x])[0]
            i = 6 if mk == "TWSE" else 5
            rows = [(str(z[1]), str(z[2]).strip(), str(z[i]), mk) for z in t.get("data") or []]
            log.info("disposition %s %s: %d rows", mk, q.date(), len(rows))
            out += rows
    d = pd.DataFrame(out, columns=["date", "code", "period", "market"])
    _save("disposition", d)


def cnhold(market: str, *args) -> None:
    """陸股：機構持股。`free` = the ten largest holders of the free float at every quarter end, added up by kind of holder (with the
    announcement day); `inst` = number of funds, QFII and social security portfolios holding a stock at every quarter end."""
    from .common import http_json
    ends = [q for q in pd.date_range("2013-12-31", pd.Timestamp.today(), freq="QE")]
    out = []
    if args[0] == "free":
        names = (("north", "香港中央结算"), ("nssf", "社保基金"), ("pension", "基本养老"), ("team", "中央汇金"), ("team", "中国证券金融"), ("team", "国新投资"))
        for q in ends:
            rows, page, pages = [], 1, 1
            while page <= pages:
                try:
                    x = (http_json("https://datacenter-web.eastmoney.com/api/data/v1/get", {"sortColumns": "UPDATE_DATE,SECURITY_CODE,HOLDER_RANK", "sortTypes": "-1,1,1", "pageSize": "2000",
                                   "pageNumber": str(page), "reportName": "RPT_F10_EH_FREEHOLDERS", "columns": "ALL", "source": "WEB", "client": "WEB", "filter": f"(END_DATE='{q.date()}')"}, retries=4) or {}).get("result") or {}
                except Exception as e:
                    log.warning("free holders %s page %d: %s", q.date(), page, type(e).__name__)
                    page += 1
                    continue
                pages = int(x.get("pages") or 0)
                rows += x.get("data") or []
                page += 1
            if not rows:
                log.info("free holders %s: nothing", q.date())
                continue
            d = pd.DataFrame(rows)
            if q == ends[0]:
                log.info("free holders fields: %s", list(d.columns))
            kind = next((c for c in ("HOLDER_NEWTYPE", "HOLDER_TYPE") if c in d), None)
            d["grp"] = ""
            for g, word in names:
                d.loc[d["HOLDER_NAME"].astype(str).str.contains(word), "grp"] = g
            d["kind"] = d[kind].astype(str) if kind else ""
            for c in ("FREE_HOLDNUM_RATIO", "HOLD_NUM", "HOLDER_MARKET_CAP"):
                d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else None
            g = d.groupby(["SECURITY_CODE", "kind", "grp"]).agg(n=("HOLDER_NAME", "nunique"), ratio=("FREE_HOLDNUM_RATIO", "sum"), num=("HOLD_NUM", "sum"), cap=("HOLDER_MARKET_CAP", "sum"), upd=("UPDATE_DATE", "max")).reset_index()
            g.insert(0, "date", q)
            log.info("free holders %s: %d pages, %d rows, %d stocks", q.date(), pages, len(d), g["SECURITY_CODE"].nunique())
            out.append(g)
        _save("cn_freeholders", pd.concat(out, ignore_index=True))
        return
    import akshare as ak
    for q in ends:
        for sym in ("基金持仓", "QFII持仓", "社保持仓"):
            try:
                d = ak.stock_report_fund_hold(symbol=sym, date=q.strftime("%Y%m%d"))
            except Exception as e:
                log.warning("institutions %s: %s", q.date(), type(e).__name__)
                continue
            log.info("institutions %s: %d rows", q.date(), len(d))
            if len(d):
                out.append(pd.DataFrame({"date": q, "kind": sym[:2], "code": d["股票代码"].astype(str), "n": d["持有基金家数"], "num": d["持股总数"], "cap": d["持股市值"], "chg": d["持股变动数值"], "chg_pct": d["持股变动比例"]}))
    _save("cn_inst", pd.concat(out, ignore_index=True))


TASKS = {"cnhold": cnhold, "largetraders": largetraders, "lendfee": lendfee, "disposition": disposition, "study": study, "fill": fill, "refs": refs, "holders": holders, "inst": inst, "f13": f13, "f13check": f13check, "ftd": ftd}


def main() -> None:
    task, market, *args = sys.argv[1:]
    TASKS[task](market, *args)


if __name__ == "__main__":
    main()
