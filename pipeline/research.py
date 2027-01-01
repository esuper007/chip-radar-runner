"""One-off tasks on the private data store, run by hand through the `research` workflow.

  python -m pipeline.research <task> <market> [args]
  fill   monthly revenue (tw), shares outstanding or, with the argument `industry`, industry codes (us), industries (cn),
         benchmark fund prices (every market)
  inst   tw: 三大法人 history          f13  us: 13F history          ftd  us: fails-to-deliver history (CUSIP -> ticker)
  f13check  us: one quarter read from the filings themselves against SEC's data set
  holders tw: the holder tables (集保股權分散) since 2014 from the owner's own download become part of the store
  refs   what the results are compared with, read again: the index fund (tw, us, cn) and the exchange rates (tw)
  study  the weekly evidence, written to dist/_research/ instead of the page's folder
  quarterly  tw: income statement and balance sheet of every company, for tests of earnings quality
  accept a full build and the acceptance (acceptance/check.py), written to dist/_research/accept/; `study`: the weekly evidence too, a date: going back to that day
  opens  the model's trades priced at the open of the day instead of its close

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


def opens(market: str, *args) -> None:
    """The rule trades at the close of the next session. Who cannot be there at that hour (05:00 in Taiwan for New York) trades
    earlier the same day: the trades of the model portfolios priced at that day's open instead."""
    import numpy as np
    import yfinance as yf
    from pathlib import Path as P
    from . import gates as G, output, prices, run
    from .store import Store
    st = Store(market)
    st.pull()
    m = run.mod(market)
    sym = m.symbols(st)
    fs = run._factor_set(type("A", (), {"market": market})(), m, st)
    ctx = G.context(fs, prices.bench_series(st))
    V = G.facts(ctx)
    gp, slip = G.gate_percentiles(ctx, V), G.slippage(ctx)
    keys = next(iter(G.VERSIONS[market].values()))[1]
    sims, _, s0 = G.run(ctx, G.total(ctx, gp, keys, V), G.all_pass(ctx, gp, keys), "M", G.N, slip=slip, **G.how(ctx, G.facts(ctx), keys, next(iter(G.VERSIONS[market]))))
    cj = ctx.extra["core"][0] if ctx.extra.get("core") else -1
    slot = (1 - ctx.extra["core"][1]) / G.N if ctx.extra.get("core") else np.full(len(ctx.cal), 1 / G.N)
    tr = pd.DataFrame([(i, d, str(ctx.codes[j]), side, slot[d - 1]) for i, x in enumerate(sims) for a, b, j, _ in x.trades if j != cj
                       for d, side in ((a, 1), (b, -1)) if d > 0], columns=["sim", "t", "code", "side", "w"])
    tr["date"] = pd.DatetimeIndex(ctx.cal)[tr["t"]]
    codes = sorted(c for c in tr["code"].unique() if c in sym)
    out = []
    for i in range(0, len(codes), 100):
        part = codes[i:i + 100]
        df = yf.download([sym[c] for c in part], start="2014-12-01", auto_adjust=False, group_by="ticker", threads=True, progress=False)
        for c in part:
            if sym[c] in df.columns.get_level_values(0):
                x = df[sym[c]][["Open", "Close"]].dropna()
                out.append(pd.DataFrame({"code": c, "date": pd.DatetimeIndex(x.index).tz_localize(None), "gap": (x["Open"] / x["Close"] - 1).values}))
    px = pd.concat(out, ignore_index=True)
    q = tr.merge(px, on=["code", "date"], how="left")
    ok = q[q["gap"].abs() < .3]
    yrs = (ctx.cal[-1] - ctx.cal[s0]).days / 365.25
    res = {"trades": len(q), "priced": len(ok), "years": round(yrs, 1)}
    for name, x in (("buy", ok[ok["side"] > 0]), ("sell", ok[ok["side"] < 0])):
        g = x.groupby(x["date"].dt.to_period("M"))["gap"].mean()
        res[name] = {"n": len(x), "open_over_close": round(float(x["gap"].mean()), 5), "median": round(float(x["gap"].median()), 5), "t": round(float(g.mean() / g.std() * np.sqrt(len(g))), 2)}
    res["per_year"] = round(float((-ok["side"] * ok["gap"] * ok["w"]).sum() / len(sims) / yrs * len(q) / max(1, len(ok))), 5)      # + = the open would have been better
    output.dump(P("dist/_research") / f"opens_{market}.json", res)
    log.info("opens %s: %d trades, %d with an open price", market, len(q), len(ok))


def probe(market: str, *args) -> None:
    """How the quarterly statement summary of MOPS can be read by a program: status, size and the page itself (kept in the private repo)."""
    from pathlib import Path as P
    from . import output
    from .common import UA
    import requests
    out, form = [], {"encodeURIComponent": 1, "step": 1, "firstin": 1, "off": 1, "isQuery": "Y", "TYPEK": "sii", "year": 114, "season": "01"}
    tries = [("POST", "https://mopsov.twse.com.tw/mops/web/ajax_t163sb04", form), ("GET", "https://mopsov.twse.com.tw/mops/web/ajax_t163sb04", form),
             ("POST", "https://mopsov.twse.com.tw/mops/web/t163sb04", form), ("GET", "https://openapi.twse.com.tw/v1/opendata/t187ap06_L_ci", None),
             ("POST", "https://mopsov.twse.com.tw/mops/web/ajax_t163sb04", {**form, "year": 102, "season": "02"})]
    for how, u, f in tries:
        try:
            r = requests.request(how, u, headers={"User-Agent": UA}, timeout=60, **({"data": f} if how == "POST" else {"params": f}))
            r.encoding = "utf-8"
            out.append({"how": how, "u": u, "s": r.status_code, "t": r.headers.get("content-type"), "n": len(r.content), "x": r.text[:4000], "code": "公司代號" in r.text})
        except Exception as e:
            out.append({"how": how, "u": u, "s": type(e).__name__})
        time.sleep(8)
        log.info("%s %s: %s, %s bytes, table %s", how, u.split("/")[-1], out[-1]["s"], out[-1].get("n"), out[-1].get("code"))
    output.dump(P("dist/_research") / "mops.json", out)


def quarterly(market: str, *args) -> None:
    """tw: every company's income statement and balance sheet summary, quarter by quarter since 2013 (MOPS). Amounts are NT$ thousand
    and the income statement adds up within the year. `date`: the day after the legal deadline, when everybody had to have reported."""
    import io
    from pathlib import Path as P
    import requests
    from .common import UA, num
    first = int(args[0]) if args else 2013
    want = {"t163sb04": {"rev": ("營業收入", "收益", "淨收益"), "cost": ("營業成本",), "gross": ("營業毛利（毛損）淨額", "營業毛利（毛損）"), "op": ("營業利益（損失）", "營業利益"), "net": ("淨利（淨損）歸屬於母公司業主", "淨利（損）歸屬於母公司業主", "本期淨利（淨損）", "本期稅後淨利（淨損）"), "eps": ("基本每股盈餘（元）",)},
            "t163sb05": {"assets": ("資產總額", "資產總計"), "liab": ("負債總額", "負債總計"), "equity": ("歸屬於母公司業主之權益合計", "歸屬於母公司業主之權益", "權益總額", "權益總計")}}
    done: set = set()
    norm = lambda x: "".join(str(x).split()).replace("(", "（").replace(")", "）")
    today, parts, fail = pd.Timestamp.today().normalize(), [], 0
    old = P("dist/_research") / "tw_quarterly.parquet"
    old = pd.read_parquet(old) if "gaps" in args and old.exists() else None             # only ask again for what came back empty
    def enough(form, y, q):
        x = old[(old["y"] == y) & (old["q"] == q)]
        return x["rev" if form == "t163sb04" else "assets"].notna().sum() >= 0.93 * len(old[(old["y"] == y)]["code"].unique())
    for y in range(first, today.year + 1):
        for q in (1, 2, 3, 4):
            day = pd.Timestamp({1: f"{y}-05-16", 2: f"{y}-08-15", 3: f"{y}-11-15", 4: f"{y + 1}-04-01"}[q])
            if day > today:
                continue
            for form, cols in want.items():
                if old is not None and enough(form, y, q):
                    continue
                for mkt, again in (("sii", 0), ("otc", 0), ("sii", 1), ("otc", 1), ("sii", 2), ("otc", 2)):
                    n = 0
                    if again and (mkt, form, y, q) in done:
                        continue
                    try:
                        r = requests.post(f"https://mopsov.twse.com.tw/mops/web/ajax_{form}", headers={"User-Agent": UA}, timeout=90,
                                          data={"encodeURIComponent": 1, "step": 1, "firstin": 1, "off": 1, "isQuery": "Y", "TYPEK": mkt, "year": y - 1911, "season": f"{q:02d}"})
                        r.encoding = "utf-8"
                        for t in pd.read_html(io.StringIO(r.text), dtype_backend="numpy_nullable"):
                            names = {norm(c[-1] if isinstance(c, tuple) else c): c for c in t.columns}
                            if "公司代號" not in names:
                                continue
                            d = pd.DataFrame({"code": t[names["公司代號"]].astype(str).str.strip()})
                            for k, alts in cols.items():
                                a = next((names[norm(x)] for x in alts if norm(x) in names), None)
                                d[k] = t[a].map(lambda v: None if pd.isna(v) else num(v)) if a is not None else None
                            d = d[d["code"].str.match(r"^\d{4}$")]
                            parts.append(d.melt("code", var_name="k", value_name="v").dropna().assign(y=y, q=q, date=day))
                            n += len(d)
                    except Exception as e:
                        log.warning("%s %s %d Q%d: %s", form, mkt, y, q, type(e).__name__)
                    fail += n == 0
                    if n:
                        done.add((mkt, form, y, q))
                    log.info("%s %s %d Q%d: %d companies", form, mkt, y, q, n)
                    if fail >= 8 and not parts:
                        raise SystemExit("the source does not answer")
                    time.sleep(3)
    a = pd.concat(parts, ignore_index=True)
    a["v"] = a["v"].astype(float)
    a = a.pivot_table(index=["code", "y", "q", "date"], columns="k", values="v", aggfunc="last").reset_index()
    if old is not None:
        k = ["code", "y", "q", "date"]
        a = a.set_index(k).combine_first(old.assign(date=pd.to_datetime(old["date"])).set_index(k)).reset_index()
    out = P("dist/_research")
    out.mkdir(parents=True, exist_ok=True)
    a.to_parquet(out / "tw_quarterly.parquet", index=False)
    log.info("quarterly: %d rows, %d companies, %d empty answers, columns %s", len(a), a["code"].nunique(), fail, list(a.columns))


def accept(market: str, *args) -> None:
    """What the daily job would do with this branch, without publishing it."""
    import shutil
    import subprocess
    from pathlib import Path as P
    from .store import ROOT
    py = lambda *a: subprocess.run([sys.executable, *a]).returncode
    if "study" in args and py("-m", "pipeline.run", "study", market) or py("-m", "pipeline.run", "build", market):
        raise SystemExit("the build failed")
    bad = py("acceptance/check.py", str(ROOT), "dist", market, *(["--study"] if "study" in args else []))
    for day in [a for a in args if a[:2] == "20"]:                                  # the results as they would have been on that day
        bad = py("acceptance/rewind.py", str(ROOT), "dist", market, day) or bad
    out = P("dist/_research/accept")
    shutil.rmtree(out / market, ignore_errors=True)
    shutil.copytree(P("dist") / market, out / market)
    for f in (P("dist/_accept") / f"{market}.json", P("/tmp") / f"recalc_{market}.json"):
        if f.exists():
            shutil.copy(f, out / f"{market}_{'check' if '_accept' in str(f) else 'details'}.json")
    if bad:
        log.error("acceptance of %s: not passed", market)


TASKS = {"accept": accept, "study": study, "quarterly": quarterly, "fill": fill, "refs": refs, "holders": holders, "inst": inst, "f13": f13, "f13check": f13check, "ftd": ftd, "opens": opens, "probe": probe}


def main() -> None:
    task, market, *args = sys.argv[1:]
    TASKS[task](market, *args)


if __name__ == "__main__":
    main()
