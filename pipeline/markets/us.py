"""United States: SEC + FINRA public data, full market.

Datasets:
  universe   SEC company_tickers_exchange.json (ticker, cik, name, exchange)
  shares     SEC XBRL frames dei:EntityCommonStockSharesOutstanding (latest per company)
  shortvol   FINRA Reg SHO daily short-sale volume (CNMS consolidated)           daily
  si         FINRA consolidated short interest (twice a month)                    semi-monthly
  insider    SEC Form 4 open-market buys (P) / sells (S), aggregated per ticker/day daily
  activist   SEC SC 13D / 13G filings per subject company                          daily
  ftd        SEC fails-to-deliver (also gives CUSIP->ticker map)                  semi-monthly
  f13        SEC Form 13F holdings aggregated per CUSIP (shares, #managers)        quarterly
  funds      tickers that are funds, excluded from the stock universe:              monthly
             CIKs filing N-CSR / N-CSRS / N-CEN / NPORT-P (closed-end funds, ETFs, other
             registered investment companies) + Nasdaq Trader symbol directory ETF flag
"""
from __future__ import annotations

import datetime as dt
import io
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from ..common import http_bytes, http_get, http_json, log, num, ymd
from ..store import Store

MARKET = "us"
TZ = -5
SEC = "https://www.sec.gov"
TICKER_RE = re.compile(r"^[A-Z]{1,5}$")
LISTED_RE = re.compile(r"^([A-Z]{1,5}|[A-Z]{1,4}-[AB])$")     # with the class shares that are written with a dash (BRK-B, BF-B)


# ---------------------------------------------------------------- universe & shares
def fetch_universe() -> pd.DataFrame:
    j = http_json(f"{SEC}/files/company_tickers_exchange.json")
    df = pd.DataFrame(j["data"], columns=j["fields"])
    df = df.rename(columns={"ticker": "code", "exchange": "mkt"})
    df = df[df["mkt"].isin(["NYSE", "Nasdaq", "NYSE American", "CBOE"])]
    df = df[df["code"].astype(str).str.match(LISTED_RE)]
    return df[["code", "cik", "name", "mkt"]].drop_duplicates("code")


def fetch_shares() -> pd.DataFrame:
    today = dt.date.today()
    frames = []
    for back in range(1, 6):
        y, q = today.year, (today.month - 1) // 3 + 1 - back
        while q <= 0:
            y, q = y - 1, q + 4
        try:
            j = http_json(f"https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json")
            frames.append(pd.DataFrame(j["data"]))
        except Exception as e:
            log.warning("shares frame CY%dQ%dI: %s", y, q, e)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df = df.sort_values("end", kind="stable").drop_duplicates("cik", keep="last")
    return df[["cik", "val", "end"]].rename(columns={"val": "shares"})


def fetch_shares_history(start_year: int = 2013) -> pd.DataFrame:
    """Cover-page shares outstanding of every 10-Q / 10-K quarter: what each company reported at the time."""
    today, frames = dt.date.today(), []
    for y in range(start_year, today.year + 1):
        for q in range(1, 5):
            if (y, q) >= (today.year, (today.month - 1) // 3 + 1):
                break
            try:
                j = http_json(f"https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json",
                              retries=2)
                frames.append(pd.DataFrame(j["data"])[["cik", "end", "val"]])
            except Exception as e:
                log.warning("shares frame CY%dQ%dI: %s", y, q, type(e).__name__)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).rename(columns={"val": "shares"})
    df["date"] = pd.to_datetime(df["end"], errors="coerce")
    df = df[(df["shares"] > 0) & df["date"].notna()].drop_duplicates(["date", "cik"], keep="last")
    log.info("shares history: %d company-quarters", len(df))
    return df[["date", "cik", "shares"]]


SHARES_LAG = 10           # the cover-page date is a few days before the filing reaches the public


# N-2 is left out on purpose: business development companies (e.g. ARCC) file it but report like
# operating companies (10-K/10-Q) and trade as stocks.
FUND_FORMS = {"N-CSR", "N-CSRS", "N-CSR/A", "N-CSRS/A", "N-CEN", "N-CEN/A", "NPORT-P", "NPORT-P/A", "N-30D"}


def fetch_funds(today: dt.date | None = None) -> pd.DataFrame:
    """Codes to exclude: registered investment companies (closed-end funds, ETFs, interval funds).

    Source 1 (SEC, official): every CIK that filed a fund report (N-CSR, N-CEN, NPORT-P, ...) in the
    last four quarters of the EDGAR master index. Source 2 (Nasdaq Trader symbol directory): ETF flag,
    which also catches grantor-trust ETFs (e.g. gold trusts) that file 10-K instead."""
    import gzip
    today = today or dt.date.today()
    fund_ciks: set[int] = set()
    y, q = today.year, (today.month - 1) // 3 + 1
    for _ in range(5):
        base = f"{SEC}/Archives/edgar/full-index/{y}/QTR{q}/master"
        txt = None
        try:
            txt = gzip.decompress(http_bytes(base + ".gz", retries=2)).decode("latin-1")
        except Exception:
            try:
                txt = http_bytes(base + ".idx", retries=2).decode("latin-1")
            except Exception as e:
                log.warning("EDGAR master index %d Q%d: %s", y, q, e)
        if txt:
            for line in txt.splitlines():
                parts = line.split("|")
                if len(parts) == 5 and parts[2] in FUND_FORMS and parts[0].isdigit():
                    fund_ciks.add(int(parts[0]))
        q -= 1
        if q == 0:
            y, q = y - 1, 4
    uni = fetch_universe()
    rows = []
    if fund_ciks and not uni.empty:
        hit = uni[uni["cik"].astype(int).isin(fund_ciks)]
        rows += [dict(code=c, reason="SEC 基金申報") for c in hit["code"]]
    try:
        raw = http_bytes("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt", retries=2).decode("latin-1")
        df = pd.read_csv(io.StringIO(raw), sep="|", dtype=str)
        log_fields = list(df.columns)
        log.info("FIELDS nasdaqtraded: %s", log_fields)
        etf = df[(df.get("ETF") == "Y")]["Symbol"].dropna().str.replace(".", "-", regex=False)
        rows += [dict(code=c, reason="ETF") for c in etf]
    except Exception as e:
        log.warning("Nasdaq Trader symbol directory: %s", e)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).drop_duplicates("code")
    out["date"] = pd.Timestamp(today)
    log.info("funds: %d SEC fund CIKs -> %d excluded tickers", len(fund_ciks), len(out))
    return out


def fund_codes(store: Store) -> set:
    f = store.load("funds")
    if f.empty:
        return set()
    last = f["date"].max()
    return set(f.loc[f["date"] == last, "code"])


# ---------------------------------------------------------------- FINRA daily short volume
def fetch_shortvol(d: dt.date) -> pd.DataFrame:
    try:
        b = http_bytes(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd(d)}.txt", retries=2)
    except Exception:
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(b), sep="|", dtype={"Symbol": str})
    df = df[df["Date"].astype(str).str.match(r"^\d{8}$")]
    df = df.rename(columns={"Symbol": "code", "ShortVolume": "short_vol", "TotalVolume": "total_vol",
                            "ShortExemptVolume": "short_exempt"})
    df["date"] = pd.Timestamp(d)
    return df[["date", "code", "short_vol", "short_exempt", "total_vol"]]


# ---------------------------------------------------------------- FINRA short interest
def fetch_si(settle: dt.date) -> pd.DataFrame:
    url = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
    rows, offset = [], 0
    while True:
        body = {"limit": 5000, "offset": offset,
                "compareFilters": [{"compareType": "EQUAL", "fieldName": "settlementDate",
                                    "fieldValue": settle.isoformat()}]}
        import requests
        r = requests.post(url, json=body, headers={"Accept": "application/json"}, timeout=90)
        if r.status_code != 200:
            log.warning("FINRA SI %s -> HTTP %s %s", settle, r.status_code, r.text[:200])
            break
        chunk = r.json() if r.text.strip() else []
        rows += chunk
        if len(chunk) < 5000:
            break
        offset += 5000
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    pick = lambda *keys: next((c for c in df.columns if all(k.lower() in c.lower() for k in keys)), None)
    out = pd.DataFrame({
        "code": df[pick("symbol")],
        "si": pd.to_numeric(df[pick("current", "short")], errors="coerce"),
        "si_prev": pd.to_numeric(df[pick("previous", "short")], errors="coerce"),
        "adv": pd.to_numeric(df[pick("average", "volume")], errors="coerce") if pick("average", "volume") else None,
        "dtc": pd.to_numeric(df[pick("days", "cover")], errors="coerce") if pick("days", "cover") else None,
    })
    out["date"] = pd.Timestamp(settle)
    return out[out["code"].astype(str).str.match(TICKER_RE)]


def si_settlement_dates(start: dt.date, end: dt.date) -> list[dt.date]:
    """FINRA settlement dates: 15th and last business day of each month (approx; empty ones skipped)."""
    out, d = [], dt.date(start.year, start.month, 1)
    while d <= end:
        mid = d.replace(day=15)
        while mid.weekday() >= 5:
            mid -= dt.timedelta(days=1)
        nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        last = nxt - dt.timedelta(days=1)
        while last.weekday() >= 5:
            last -= dt.timedelta(days=1)
        out += [x for x in (mid, last) if start <= x <= end]
        d = nxt
    return out


# ---------------------------------------------------------------- SEC daily index (Form 4, 13D/G)
def _daily_index(d: dt.date) -> pd.DataFrame:
    q = (d.month - 1) // 3 + 1
    try:
        txt = http_get(f"{SEC}/Archives/edgar/daily-index/{d.year}/QTR{q}/form.{ymd(d)}.idx", retries=2).text
    except Exception as e:
        log.warning("SEC daily index %s: %s", d, e)
        return pd.DataFrame()
    lines = txt.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith("----")), None)
    if start is None:
        return pd.DataFrame()
    rows = []
    for l in lines[start + 1:]:
        m = re.match(r"^(\S+(?: \S+)*?)\s{2,}(.+?)\s{2,}(\d+)\s+(\d{8})\s+(\S+)\s*$", l)
        if m:
            rows.append(dict(form=m.group(1), company=m.group(2), cik=int(m.group(3)), path=m.group(5)))
    return pd.DataFrame(rows)


def _form4_rows(path: str) -> list[dict]:
    # path like edgar/data/320193/0000320193-26-000101.txt -> full submission text containing the XML
    txt = http_get(f"{SEC}/Archives/{path}", retries=2).text
    m = re.search(r"<ownershipDocument>.*?</ownershipDocument>", txt, re.S)
    if not m:
        return []
    root = ET.fromstring(m.group(0))
    sym = (root.findtext("issuer/issuerTradingSymbol") or "").strip().upper()
    if not TICKER_RE.match(sym):
        return []
    owner = root.findtext("reportingOwner/reportingOwnerId/rptOwnerCik") or ""
    rel = root.find("reportingOwner/reportingOwnerRelationship")
    is_officer = rel is not None and (rel.findtext("isOfficer") in ("1", "true") or rel.findtext("isDirector") in ("1", "true"))
    out = []
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = t.findtext("transactionCoding/transactionCode")
        if code not in ("P", "S"):
            continue
        sh = num(t.findtext("transactionAmounts/transactionShares/value")) or 0
        px = num(t.findtext("transactionAmounts/transactionPricePerShare/value")) or 0
        out.append(dict(code=sym, owner=owner, buy=code == "P", shares=sh, value=sh * px, officer=is_officer))
    return out


def fetch_filings(d: dt.date, max_form4: int = 4000) -> dict[str, pd.DataFrame]:
    idx = _daily_index(d)
    res = {"insider": pd.DataFrame(), "activist": pd.DataFrame()}
    if idx.empty:
        return res
    f4 = idx[idx["form"] == "4"].drop_duplicates("path").head(max_form4)
    tx = []
    for p in f4["path"]:
        try:
            tx += _form4_rows(p)
        except Exception as e:
            log.debug("form4 %s: %s", p, e)
    if tx:
        t = pd.DataFrame(tx)
        t["buy_value"] = t["value"].where(t["buy"], 0)
        t["sell_value"] = t["value"].where(~t["buy"], 0)
        t["buyer"] = t["owner"].where(t["buy"])
        g = t.groupby("code").agg(ins_buy_value=("buy_value", "sum"), ins_sell_value=("sell_value", "sum"),
                                  ins_buyers=("buyer", "nunique"), ins_tx=("value", "size")).reset_index()
        g["date"] = pd.Timestamp(d)
        res["insider"] = g
    act = idx[idx["form"].str.contains(r"13D|13G", regex=True)]
    if not act.empty:
        a = act.assign(d13=act["form"].str.contains("13D")).groupby("cik").agg(
            n_13d=("d13", "sum"), n_13g=("d13", lambda s: (~s).sum())).reset_index()
        a["date"] = pd.Timestamp(d)
        res["activist"] = a      # keyed by filer/subject CIK; mapped to tickers in factors
    return res


# ---------------------------------------------------------------- FTD & 13F
_ftd_links: dict = {}


def fetch_ftd(year: int, month: int, half: str) -> pd.DataFrame:
    url = f"{SEC}/files/data/fails-deliver-data/cnsfails{year}{month:02d}{half}.zip"
    if (year, month) < (2017, 7):                    # the older files sit in other folders: use the page's own links
        if not _ftd_links:
            try:
                page = http_get(f"{SEC}/data-research/sec-markets-data/fails-deliver-data").text
                for l in re.findall(r'href="([^"]*cnsfails\d{6}[ab][^"]*\.zip)"', page, re.I):
                    _ftd_links[re.search(r"cnsfails(\d{6}[ab])", l, re.I).group(1).lower()] = l if l.startswith("http") else SEC + l
                log.info("fails-to-deliver page: %d files listed", len(_ftd_links))
            except Exception as e:
                log.warning("fails-to-deliver page: %s", type(e).__name__)
        url = _ftd_links.get(f"{year}{month:02d}{half}", url)
    try:
        b = http_bytes(url, retries=2)
    except Exception:
        return pd.DataFrame()
    z = zipfile.ZipFile(io.BytesIO(b))
    df = pd.read_csv(z.open(z.namelist()[0]), sep="|", dtype=str, encoding="latin-1", on_bad_lines="skip")
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns={"SETTLEMENT DATE": "date", "SYMBOL": "code", "QUANTITY (FAILS)": "fails", "CUSIP": "cusip"})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df["fails"] = pd.to_numeric(df["fails"], errors="coerce")
    return df.dropna(subset=["date"])[["date", "code", "cusip", "fails"]]


def _available(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Re-date rows to when the data became public (avoids look-ahead in backtests and models).
    si:      FINRA short interest is published ~7 business days after the settlement date -> +8 business days.
    ftd:     SEC fails-to-deliver: days 1-15 are published at month end, days 16-end around the 15th of the
             next month; rows are summed per release.
    insider: bulk Form 4 data is stamped with the transaction date; filings are due within 2 business days."""
    if df is None or df.empty:
        return df
    df = df.copy()
    d = pd.to_datetime(df["date"])
    if kind == "si":
        df["date"] = d + pd.offsets.BDay(8)
    elif kind == "insider":
        df["date"] = d + pd.offsets.BDay(2)
    elif kind == "ftd":
        me = d + pd.offsets.MonthEnd(0)
        avail = me + pd.Timedelta(days=1)
        avail = avail.where(d.dt.day <= 15, me + pd.Timedelta(days=16))
        df["date"] = avail
        df = df.groupby(["date", "code"], as_index=False)["fails"].sum()
    return df


def _13f_link(year: int, quarter: int) -> str | None:
    """Download address of the data set that holds the reports for one quarter end. SEC packs 13F filings by the
    window they were filed in: calendar quarters until 2023 (2023q4 = filed Oct-Dec = Q3 reports), then
    Jan-Feb 2024, and since March 2024 Mar-May (Q1 reports), Jun-Aug, Sep-Nov, Dec-Feb."""
    page = http_get(f"{SEC}/data-research/sec-markets-data/form-13f-data-sets").text
    links = re.findall(r'href="([^"]+_form13f[^"]*\.zip)"', page, re.I)
    ny, nq = (year, quarter + 1) if quarter < 4 else (year + 1, 1)
    if (year, quarter) <= (2023, 3):
        keys = [f"{ny}q{nq}_form13f"]
    elif (year, quarter) == (2023, 4):
        keys = ["01jan2024"]
    else:
        keys = [{1: f"01mar{year}", 2: f"01jun{year}", 3: f"01sep{year}", 4: f"01dec{year}"}[quarter]]
    want = [l for l in links if any(k in l.lower() for k in keys)]
    if not want:
        return None
    return want[0] if want[0].startswith("http") else SEC + want[0]


# a "concentrated" manager runs a real stock-picking portfolio: 5-100 stocks and at least US$100m of them
ACT_MIN, ACT_MAX, ACT_VALUE = 5, 100, 100e6
# reports are due 45 days after the quarter end (up to 48 when weekends and a holiday follow); used from this day on
F13_DAYS = 48


def fetch_13f(year: int, quarter: int) -> pd.DataFrame:
    """One report quarter of SEC Form 13F -> per CUSIP: shares held, number of managers, and what the
    concentrated managers do: n_act = how many hold it, n_top = how many have it among their 10 biggest
    positions, w_act = sum of its weights in their portfolios. n_all / n_act_all = managers in total."""
    url = _13f_link(year, quarter)
    if url is None:
        log.warning("13F data set for %dQ%d not published yet", year, quarter)
        return pd.DataFrame()
    z = zipfile.ZipFile(io.BytesIO(http_bytes(url, timeout=900)))
    pick = lambda key: next(n for n in z.namelist() if key in n.upper())
    qend = (pd.Timestamp(year, 3 * quarter, 1) + pd.offsets.MonthEnd(0))
    sub = pd.read_csv(z.open(pick("SUBMISSION")), sep="\t", dtype=str,
                      usecols=lambda c: c.upper() in ("ACCESSION_NUMBER", "PERIODOFREPORT", "CIK", "FILING_DATE", "SUBMISSIONTYPE"))
    sub.columns = [c.upper() for c in sub.columns]
    sub = sub[pd.to_datetime(sub["PERIODOFREPORT"], format="%d-%b-%Y", errors="coerce") == qend]
    if "FILING_DATE" in sub:                          # what was filed later was not public when the data is first used
        fd = pd.to_datetime(sub["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
        sub = sub[fd.isna() | (fd <= qend + pd.Timedelta(days=F13_DAYS))]
    if {"CIK", "SUBMISSIONTYPE"} <= set(sub.columns):  # one report per manager: the original filing
        sub = sub[sub["SUBMISSIONTYPE"].str.upper().str.startswith("13F-HR")]
        sub = sub.assign(am=sub["SUBMISSIONTYPE"].str.contains("/A")).sort_values(["CIK", "am"]).drop_duplicates("CIK")
    it = pd.read_csv(z.open(pick("INFOTABLE")), sep="\t", dtype=str,
                     usecols=lambda c: c.upper() in ("ACCESSION_NUMBER", "CUSIP", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL", "VALUE"))
    it.columns = [c.upper() for c in it.columns]
    it = it[it["ACCESSION_NUMBER"].isin(sub["ACCESSION_NUMBER"])]
    it = it[(it["SSHPRNAMTTYPE"] == "SH") & it["PUTCALL"].isna()]
    it["CUSIP"] = it["CUSIP"].str.upper().str.zfill(9)
    it["SSHPRNAMT"] = pd.to_numeric(it["SSHPRNAMT"], errors="coerce")
    it["VALUE"] = pd.to_numeric(it["VALUE"], errors="coerce") * (1 if qend >= pd.Timestamp(2022, 12, 31) else 1000)
    g = _13f_table(it.groupby(["ACCESSION_NUMBER", "CUSIP"], as_index=False)[["SSHPRNAMT", "VALUE"]].sum(), qend)
    log.info("13F %dQ%d: %d managers (%d concentrated), %d securities", year, quarter, g["n_all"].iloc[0], g["n_act_all"].iloc[0], len(g))
    return g


def _13f_table(pos: pd.DataFrame, qend: pd.Timestamp) -> pd.DataFrame:
    """One row per manager and CUSIP -> what all of them, and the concentrated ones, do with every CUSIP."""
    g = pos.groupby("CUSIP").agg(inst_shares=("SSHPRNAMT", "sum"), n_mgr=("ACCESSION_NUMBER", "nunique"))
    m = pos.groupby("ACCESSION_NUMBER")["VALUE"].agg(["size", "sum"])
    act = m[m["size"].between(ACT_MIN, ACT_MAX) & (m["sum"] >= ACT_VALUE)]
    p = pos[pos["ACCESSION_NUMBER"].isin(act.index)].copy()
    p["w"] = p["VALUE"] / p["ACCESSION_NUMBER"].map(act["sum"])
    p["top"] = p.groupby("ACCESSION_NUMBER")["VALUE"].rank(ascending=False, method="first") <= 10
    a = p.groupby("CUSIP").agg(n_act=("w", "size"), n_top=("top", "sum"), w_act=("w", "sum"))
    g = g.join(a).fillna({"n_act": 0, "n_top": 0, "w_act": 0}).reset_index()
    g["n_all"], g["n_act_all"], g["date"] = len(m), len(act), qend
    return g.rename(columns={"CUSIP": "cusip"})


_ROW = re.compile(r"<(?:\w+:)?infoTable\b[^>]*>(.*?)</(?:\w+:)?infoTable>", re.S | re.I)
_CELL = {k: re.compile(rf"<(?:\w+:)?{k}\b[^>]*>\s*([^<]*?)\s*</", re.I) for k in ("cusip", "value", "sshPrnamt", "sshPrnamtType", "putCall")}


def parse_13f(text: str) -> tuple[str, dict]:
    """One complete 13F submission -> (report date YYYYMMDD, {cusip: [shares, value]}); options and bonds are left out."""
    m = re.search(r"CONFORMED PERIOD OF REPORT:\s*(\d{8})", text)
    out: dict[str, list] = {}
    for r in _ROW.finditer(text):
        c = {k: (x.group(1) if (x := p.search(r.group(1))) else "") for k, p in _CELL.items()}
        if c["sshPrnamtType"].upper() != "SH" or c["putCall"] or not c["cusip"]:
            continue
        a = out.setdefault(c["cusip"].upper().zfill(9), [0.0, 0.0])
        a[0] += num(c["sshPrnamt"]) or 0.0
        a[1] += num(c["value"]) or 0.0
    return (m.group(1) if m else ""), out


def fetch_13f_filings(year: int, quarter: int, until: dt.date, workers: int = 8) -> pd.DataFrame:
    """The table of `fetch_13f` from the filings themselves. SEC packs its data set only weeks after the deadline, too
    late for the adjustment day; until then every manager's report is read one by one (about 9,000 files, half an hour)."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import requests

    from ..common import SEC_UA
    qend = pd.Timestamp(year, 3 * quarter, 1) + pd.offsets.MonthEnd(0)
    ny, nq = (year, quarter + 1) if quarter < 4 else (year + 1, 1)
    idx = http_get(f"{SEC}/Archives/edgar/full-index/{ny}/QTR{nq}/master.idx", timeout=300).text
    f = pd.DataFrame([x.split("|") for x in idx.splitlines() if "|13F-HR" in x], columns=["cik", "name", "type", "filed", "file"])
    f = f[pd.to_datetime(f["filed"]) <= min(pd.Timestamp(until), qend + pd.Timedelta(days=F13_DAYS))]
    f = f.assign(am=f["type"].str.contains("/A")).sort_values(["cik", "am", "filed"])
    lock, slot, local = threading.Lock(), [time.time()], threading.local()

    def read(path):
        """SEC allows ten requests a second: the threads share one clock."""
        s = getattr(local, "s", None) or requests.Session()
        local.s = s
        for k in range(4):
            with lock:
                slot[0] = max(slot[0] + 0.13, time.time())
                pause = slot[0] - time.time()
            time.sleep(max(0.0, pause))
            try:
                r = s.get(f"{SEC}/Archives/{path}", headers={"User-Agent": SEC_UA}, timeout=180)
                if r.status_code == 200:
                    return parse_13f(r.text)
                time.sleep(30 * (k + 1) if r.status_code in (403, 429) else 2)
            except requests.RequestException:
                time.sleep(3 * (k + 1))
        return None
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(read, f["file"]))
    failed = sum(x is None for x in got)
    want, seen, parts = qend.strftime("%Y%m%d"), set(), []
    for cik, x in zip(f["cik"], got):                  # originals come first, an amendment counts only without one
        if x is None or x[0] != want or cik in seen or not x[1]:
            continue
        seen.add(cik)
        parts.append(pd.DataFrame({"ACCESSION_NUMBER": len(seen), "CUSIP": list(x[1]), "SSHPRNAMT": [v[0] for v in x[1].values()],
                                   "VALUE": [v[1] for v in x[1].values()]}))
    log.info("13F %dQ%d from the filings: %d files, %d not readable, %d managers", year, quarter, len(f), failed, len(seen))
    if not parts or failed > 0.02 * len(f):
        raise RuntimeError("13F filings incomplete, trying again with the next run")
    return _13f_table(pd.concat(parts, ignore_index=True), qend)


def cusip_codes(ftd: pd.DataFrame, codes: pd.Index) -> pd.Series:
    """CUSIP -> ticker from the fails-to-deliver files: the last ticker used for it that we have prices for. (The very last
    one can be a temporary symbol; taking it would drop the company from the whole history.)"""
    m = ftd.dropna(subset=["cusip", "code"])
    m = m[m["code"].isin(codes)]
    return m.assign(cusip=m["cusip"].str.upper().str.zfill(9)).sort_values("date", kind="stable").drop_duplicates("cusip", keep="last").set_index("cusip")["code"]


def filed_codes(f13: pd.DataFrame, ftd: pd.DataFrame, traded: pd.DataFrame) -> pd.Series:
    """The ticker of every row of the 13F table. A company that changes its ticker keeps its security number for a while, and our prices
    before and after are under two tickers. Each quarter belongs to the one that had a price when the quarter became known; otherwise a
    new ticker would take the whole past with it. `traded`: days x codes, is there a price."""
    cal, codes = traded.index, traded.columns
    num = f13["cusip"].astype(str)
    out = num.map(cusip_codes(ftd, codes))
    m = ftd.dropna(subset=["cusip", "code"])
    m = m[m["code"].isin(codes)]
    m = pd.DataFrame({"cusip": m["cusip"].str.upper().str.zfill(9), "code": m["code"], "date": pd.to_datetime(m["date"])})
    many = m.groupby("cusip")["code"].nunique()
    m = m[m["cusip"].isin(many.index[many > 1])]
    days = {k: {c: np.sort(d["date"].values) for c, d in g.groupby("code")} for k, g in m.groupby("cusip")}
    rows = num.isin(days)
    for i, k, d in zip(f13.index[rows], num[rows], pd.to_datetime(f13.loc[rows, "date"])):
        known = min(int(cal.searchsorted(d + pd.Timedelta(days=48))), len(cal) - 1)
        live = [c for c in days[k] if traded[c].values[max(0, known - 10):known + 1].any()]
        if not live:
            continue
        now = cal[known].to_datetime64()
        before = {c: days[k][c][days[k][c] <= now] for c in live}
        used = [c for c in live if len(before[c])]
        # the ticker used last by then; when none had been used yet, the one that came into use first
        out[i] = max(used, key=lambda c: (before[c][-1], c)) if used else min(live, key=lambda c: (days[k][c][0], c))
    return out


def f13_factors(f13: pd.DataFrame, cal: pd.DatetimeIndex, codes: pd.Index) -> dict:
    """What the institutions did in the last reported quarter, usable from 48 days after the quarter end (a quarter that
    our own system received later, column `seen`: from that day).
      f13_breadth_chg  share of all managers that hold the stock, change in percentage points
      f13_act_chg      the same among concentrated managers (5-100 stocks, US$100m or more)
      f13_top_chg      share of concentrated managers with the stock among their ten biggest positions, change
      f13_w_chg        its average weight in the concentrated managers' portfolios, change in basis points
    A change needs two comparable quarters. A stock nobody reports, or whose holders become four times as many or as few
    in one quarter, was listed, renamed or given a new security number in between: its change is unknown, not huge."""
    from ..factors import snap
    g = f13.assign(date=pd.to_datetime(f13["date"])).dropna(subset=["code"])           # `code`: see filed_codes
    g = g[g["code"].isin(codes)]
    if g.empty:
        return {}
    g = g.groupby(["date", "code"], as_index=False)[["n_mgr", "n_act", "n_top", "w_act", "n_all", "n_act_all"]].max()
    qs = sorted(g["date"].unique())
    P = lambda col: g.pivot(index="date", columns="code", values=col).reindex(index=qs, columns=codes).fillna(0.0)
    n_all, n_act = (g.groupby("date")[c].max().reindex(qs) for c in ("n_all", "n_act_all"))
    act, top, w, br = P("n_act").div(n_act, axis=0), P("n_top").div(n_act, axis=0), P("w_act").div(n_act, axis=0), P("n_mgr")
    x = {"f13_breadth_chg": (br - br.shift(1)).div(n_all.shift(1), axis=0) * 100, "f13_act_chg": (act - act.shift(1)) * 100,
         "f13_top_chg": (top - top.shift(1)) * 100, "f13_w_chg": (w - w.shift(1)) * 1e4, "f13_act_share": act * 100}
    hi, lo = np.maximum(br, br.shift(1)), np.minimum(br, br.shift(1))
    known = (hi > 0) & ((hi < 30) | (lo * 4 >= hi))
    x = {k: snap(v, 7).where(br > 0 if k == "f13_act_share" else known) for k, v in x.items()}          # equal changes have to tie
    use = pd.DatetimeIndex(qs) + pd.Timedelta(days=F13_DAYS)
    if "seen" in f13:
        late = pd.to_datetime(f13.groupby(pd.to_datetime(f13["date"]))["seen"].max()).reindex(qs)
        use = pd.DatetimeIndex([max(a, b) if pd.notna(b) else a for a, b in zip(use, late)])
    pos = cal.searchsorted(use)
    out = {}
    for name, d in x.items():
        a = np.full((len(cal), len(codes)), np.nan, "float32")
        for i, p0 in enumerate(pos):
            if i == 0 or p0 >= len(cal):
                continue
            p1 = min(pos[i + 1] if i + 1 < len(pos) else len(cal), p0 + 80)        # one quarter, plus a late data set
            a[p0:p1] = d.values[i]
        out[name] = pd.DataFrame(a, index=cal, columns=codes)
    return out


def update_day(store: Store, d: dt.date) -> dict:
    fl = store.load("_fetchlog")
    seen = set(zip(pd.to_datetime(fl["date"]).dt.date, fl["code"])) if not fl.empty else set()
    res, logrows = {}, []
    if (d, "shortvol") not in seen:
        sv = fetch_shortvol(d)
        store.append("shortvol", sv)
        res["shortvol"] = len(sv)
        if len(sv) or d < dt.date.today() - dt.timedelta(days=4):
            logrows.append(dict(date=pd.Timestamp(d), code="shortvol", rows=len(sv)))
    if (d, "filings") not in seen:
        fl_ = fetch_filings(d)
        store.append("insider", fl_["insider"])
        store.append("activist", fl_["activist"], keys=("date", "cik"))
        res["insider"] = len(fl_["insider"])
        if len(fl_["insider"]) or d < dt.date.today() - dt.timedelta(days=4):
            logrows.append(dict(date=pd.Timestamp(d), code="filings", rows=len(fl_["insider"])))
    store.append("_fetchlog", pd.DataFrame(logrows))
    log.info("US %s -> %s", d, res)
    return res


def update_periodic(store: Store, d: dt.date, lookback_days: int = 45) -> None:
    for name, fn in (("universe/shares", _periodic_universe), ("short interest", _periodic_si),
                     ("fails-to-deliver", _periodic_ftd), ("13F", _periodic_13f)):
        try:
            fn(store, d, lookback_days)
        except Exception:
            log.exception("US periodic %s failed", name)


# SEC industry codes (SIC) -> the sector names shown on the page; the first range that fits wins
SECTORS = (
    ("半導體", ((3674, 3674), (3559, 3559))),
    ("醫療", ((2830, 2836), (3693, 3693), (3821, 3821), (3826, 3826), (3829, 3829), (3840, 3851), (5047, 5047), (5122, 5122), (6324, 6324), (8000, 8099), (8731, 8731))),
    ("軟體與網路", ((7370, 7379),)),
    ("硬體與通訊設備", ((3570, 3579), (3660, 3679), (3810, 3829))),
    ("不動產", ((6500, 6599), (6798, 6798))),
    ("金融", ((6000, 6799),)),
    ("能源", ((1200, 1399), (2900, 2999), (4610, 4619), (4922, 4923))),
    ("公用事業", ((4900, 4999),)),
    ("零售與批發", ((5000, 5999),)),
    ("民生消費", ((100, 999), (2000, 2199), (2840, 2844))),
    ("原物料與化學", ((1000, 1099), (1400, 1499), (2600, 2699), (2800, 2899), (3200, 3399))),
    ("消費品與休閒", ((2200, 2599), (3000, 3199), (3630, 3659), (3711, 3711), (3714, 3716), (3750, 3751), (3900, 3999), (7000, 7099), (7800, 7999))),
    ("電信與媒體", ((2700, 2799), (4800, 4899))),
    ("運輸", ((4000, 4599), (4700, 4799))),
    ("工業", ((1500, 1799), (3400, 3799))),
    ("商業服務", ((7200, 7799), (8100, 8999))),
)


def sector(sic) -> str:
    if not sic or pd.isna(sic):
        return ""
    return next((n for n, rs in SECTORS if any(a <= int(sic) <= b for a, b in rs)), "其他")


def fetch_sic(d: dt.date, quarters: int) -> pd.DataFrame:
    """Industry code of every company from the submission list in SEC's quarterly financial statement data sets."""
    out, q = [], pd.Period(pd.Timestamp(d), "Q")
    for _ in range(quarters + 1):
        q -= 1
        try:
            b = http_bytes(f"{SEC}/files/dera/data/financial-statement-data-sets/{q.year}q{q.quarter}.zip", retries=2, timeout=300)
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                x = pd.read_csv(z.open("sub.txt"), sep="\t", usecols=["cik", "sic"], dtype=str)
            out.append(x)
            log.info("SEC industry codes %s: %d filings", q, len(x))
        except Exception as e:
            log.warning("SEC industry codes %s: %s", q, type(e).__name__)
    if not out:
        return pd.DataFrame()
    x = pd.concat(out).apply(pd.to_numeric, errors="coerce").dropna().astype("int64").drop_duplicates("cik")       # newest first
    return x.assign(date=pd.Timestamp(d))


def _periodic_universe(store: Store, d: dt.date, lookback_days: int) -> None:
    sic = store.dates("sic")
    if not sic or (d - max(sic)).days > 95:
        store.append("sic", fetch_sic(d, 4 if not sic else 1), keys=("date", "cik"))
    hist = store.dates("shares_hist")
    if not hist or (d - max(hist)).days > 100:          # one-time history, then once per quarter
        store.append("shares_hist", fetch_shares_history(2013 if not hist else d.year - 1), keys=("date", "cik"))
    uni = fetch_universe()
    if not uni.empty:
        uni["date"] = pd.Timestamp(d)
        store.append("universe", uni)
    sh = fetch_shares()
    if not sh.empty:
        sh["date"] = pd.Timestamp(d)
        store.append("shares", sh, keys=("date", "cik"))
    have = store.dates("funds")
    if not have or (d - max(have)).days >= 28:          # refresh the fund list monthly
        try:
            store.append("funds", fetch_funds(d))
        except Exception:
            log.exception("fund list failed")


def _periodic_si(store: Store, d: dt.date, lookback_days: int) -> None:
    have_si = store.dates("si")
    for s in si_settlement_dates(d - dt.timedelta(days=lookback_days), d):
        if s not in have_si:
            store.append("si", fetch_si(s))


def _periodic_ftd(store: Store, d: dt.date, lookback_days: int) -> None:
    have_ftd = {(x.year, x.month) for x in store.dates("ftd")}
    for k in range(0, 3):
        m = (pd.Timestamp(d) - pd.DateOffset(months=k))
        if (m.year, m.month) in have_ftd and k > 1:
            continue
        for half in ("a", "b"):
            store.append("ftd", fetch_ftd(m.year, m.month, half))


def _periodic_13f(store: Store, d: dt.date, lookback_days: int) -> None:
    have13 = store.dates("f13")
    for k in range(1, 3):
        qd = pd.Timestamp(d) - pd.DateOffset(months=3 * k)
        qend = (qd + pd.offsets.QuarterEnd(0)).date()
        if qend not in have13 and d >= qend + dt.timedelta(days=F13_DAYS):
            y, q = qend.year, (qend.month - 1) // 3 + 1
            try:
                df = fetch_13f(y, q)
                if df.empty:
                    df = fetch_13f_filings(y, q, d)
                store.append("f13", df.assign(seen=pd.Timestamp(d)), keys=("date", "cusip"))
            except Exception as e:
                log.warning("13F %s: %s", qend, e)


def daily(store: Store, d: dt.date) -> dict:
    res = {}
    for back in range(6, -1, -1):
        dd = d - dt.timedelta(days=back)
        if dd.weekday() < 5:
            res[str(dd)] = update_day(store, dd)
    update_periodic(store, d)
    return res


def fetch_insider_bulk(year: int, q: int) -> pd.DataFrame:
    """SEC quarterly Form 3/4/5 data set -> same shape as daily `insider` rows (open-market P/S only)."""
    url = f"{SEC}/files/structureddata/data/insider-transactions-data-sets/{year}q{q}_form345.zip"
    z = zipfile.ZipFile(io.BytesIO(http_bytes(url, timeout=600)))
    rd = lambda n, cols: pd.read_csv(z.open(next(x for x in z.namelist() if x.upper().endswith(n))), sep="\t",
                                     dtype=str, usecols=lambda c: c.upper() in cols, on_bad_lines="skip")
    sub = rd("SUBMISSION.TSV", {"ACCESSION_NUMBER", "ISSUERTRADINGSYMBOL", "DOCUMENT_TYPE"})
    tr = rd("NONDERIV_TRANS.TSV", {"ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_DATE"})
    own = rd("REPORTINGOWNER.TSV", {"ACCESSION_NUMBER", "RPTOWNERCIK"})
    for df in (sub, tr, own):
        df.columns = [c.upper() for c in df.columns]
    t = tr[tr["TRANS_CODE"].isin(["P", "S"])].merge(sub, on="ACCESSION_NUMBER").merge(
        own.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER", how="left")
    t["code"] = t["ISSUERTRADINGSYMBOL"].str.strip().str.upper()
    t = t[t["code"].fillna("").str.match(TICKER_RE)]
    t["value"] = pd.to_numeric(t["TRANS_SHARES"], errors="coerce") * pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")
    t["date"] = pd.to_datetime(t["TRANS_DATE"], format="%d-%b-%Y", errors="coerce")
    t = t.dropna(subset=["date", "value"])
    t["buy"] = t["TRANS_CODE"] == "P"
    t["buy_value"] = t["value"].where(t["buy"], 0)
    t["sell_value"] = t["value"].where(~t["buy"], 0)
    t["buyer"] = t["RPTOWNERCIK"].where(t["buy"])
    g = t.groupby(["date", "code"]).agg(ins_buy_value=("buy_value", "sum"), ins_sell_value=("sell_value", "sum"),
                                        ins_buyers=("buyer", "nunique"), ins_tx=("value", "size")).reset_index()
    return g


def backfill_day(store: Store, d: dt.date) -> dict:
    """History: daily short volume per day; insiders from quarterly bulk sets (Form 4 one-by-one is too slow)."""
    res = {}
    if d not in store.dates("shortvol"):
        sv = fetch_shortvol(d)
        store.append("shortvol", sv)
        res["shortvol"] = len(sv)
    if d.month in (3, 6, 9, 12) and d.day <= 7 and d.weekday() == 0:
        # filing window that closed ~3 months ago holds the previous quarter's 13F reports
        qend = (pd.Timestamp(d) - pd.DateOffset(months=3) + pd.offsets.QuarterEnd(0)).date()
        if qend not in store.dates("f13"):
            try:
                store.append("f13", fetch_13f(qend.year, (qend.month - 1) // 3 + 1), keys=("date", "cusip"))
            except Exception as e:
                log.warning("13F %s: %s", qend, e)
    if d.month in (1, 4, 7, 10) and d.day <= 7 and d.weekday() == 0:
        pq = pd.Timestamp(d) - pd.DateOffset(months=3)
        try:
            store.append("insider", fetch_insider_bulk(pq.year, (pq.month - 1) // 3 + 1))
        except Exception as e:
            log.warning("insider bulk %s: %s", pq, e)
    if d.day in (15, 16, 17) or d.day >= 26:          # pick up SI / FTD around their release dates
        for s in si_settlement_dates(d - dt.timedelta(days=20), d):
            if s not in store.dates("si"):
                store.append("si", fetch_si(s))
    if d.day <= 7 and d.weekday() == 0:                 # previous month's fails-to-deliver files
        m = pd.Timestamp(d) - pd.DateOffset(months=1)
        if (m.year, m.month) not in {(x.year, x.month) for x in store.dates("ftd")}:
            for half in ("a", "b"):
                store.append("ftd", fetch_ftd(m.year, m.month, half))
    return res


TRACK_SPLITS = True       # keep stock splits: the liquidity price floor needs the as-traded price


def symbols(store: Store) -> dict[str, str]:
    uni = store.load("universe")
    if uni.empty:
        return {}
    u = uni.sort_values("date", kind="stable").drop_duplicates("code", keep="last")
    funds = fund_codes(store)
    return {c: c.replace(".", "-") for c in u["code"] if c not in funds}


KEEP_CAPS = re.compile(r"^[A-Z&]{1,3}$")
WORDS = set("INC CO LTD THE NEW AIR OIL GAS ONE KEY BIO RED SUN SEA WAY LAB ICE CAR FOX CAP NET TOP BAY SKY ART PRO MAN DAY BIG ELI".split())


def nice_name(s) -> str:
    """'WATERS CORP /DE/' -> 'Waters Corp'. The SEC list writes many names in capitals and adds the state."""
    s = re.sub(r"\s*[\\/]+\s*[A-Za-z]{2,3}\s*[\\/]*\s*$", "", str(s or "")).strip()
    if not re.search(r"[A-Z]{4}", s) or re.search(r"[a-z]{3}", s):
        return s

    def word(w: str) -> str:
        k = w.strip(".,()").upper()
        if k in ("OF", "AND", "FOR"):
            return w.lower()
        if KEEP_CAPS.match(k) and k not in WORDS:
            return w
        w = "-".join(x[:1] + x[1:].lower() for x in w.split("-"))
        w = re.sub(r"^(O'|Mc)([a-z])", lambda m: m.group(1) + m.group(2).upper(), w)
        return w
    return " ".join(word(w) for w in s.split())


# ================================================================ which security stands for a company, and how big it is
NOTES_ONLY = {312070}             # Barclays Bank PLC: all it has listed are notes that track something else (VXX, DJP)
REAL_TURNOVER = 0.0007            # a company of which less than this is traded a day does not have the size its share count says


def class_codes(df: pd.DataFrame, codes: pd.Index) -> pd.DataFrame:
    """FINRA and the fails-to-deliver files write Berkshire's class B share BRK/B or BRKB, the SEC list BRK-B."""
    alias = {c.replace("-", x): c for c in codes if "-" in c for x in ("", "/")}
    alias = {a: c for a, c in alias.items() if a not in codes}
    if df is None or df.empty or not alias:
        return df
    hit = df["code"].isin(alias)
    return df.assign(code=df["code"].where(~hit, df["code"].map(alias))) if hit.any() else df


def main_security(cik: pd.Series, dollar_vol: pd.DataFrame, holders: pd.DataFrame | None) -> pd.DataFrame:
    """Days x codes: is this the one listed security of its company that is ranked that day? It is the one that most institutions have
    held on average so far, then the one traded most so far. Second share classes, notes and preferred shares of the same company
    would otherwise be ranked as companies of their own. `holders`: managers per quarter, dated by the day they were known."""
    codes, cal = dollar_vol.columns, dollar_vol.index
    k = cik.reindex(codes)
    ok = (k.notna() & ~k.isin(NOTES_ONLY)).values
    out = np.tile(ok, (len(cal), 1))
    n = None
    if holders is not None and len(holders):
        n = holders.reindex(columns=codes).sort_index().expanding().mean().round(6)
        n = n[~n.index.duplicated(keep="last")]
        n = n.reindex(n.index.union(cal)).ffill().reindex(cal).fillna(0.0)
    for _, js in pd.Series(np.flatnonzero(ok)).groupby(k.values[ok]):
        if len(js) == 1:
            continue
        js = js.values
        v = dollar_vol.iloc[:, js].expanding().mean().values
        had = np.isfinite(v) & dollar_vol.iloc[:, js].notna().rolling(20, min_periods=1).max().astype(bool).values       # only what is traded now: an old ticker ends
        v = np.where(had, v, -1.0)
        if n is not None:
            a = np.where(had, n.iloc[:, js].values, -1.0)
            v = np.where(a == a.max(axis=1, keepdims=True), v, -1.0)
        out[:, js] = (np.arange(len(js)) == v.argmax(axis=1)[:, None]) & had
    return pd.DataFrame(out, index=cal, columns=codes)


def company_value(mcap: pd.DataFrame, held: pd.DataFrame | None, value20: pd.DataFrame) -> pd.DataFrame:
    """What the whole company is worth. The SEC's share count is empty for companies with several share classes (Alphabet,
    Meta, Visa ...) and counts the ordinary shares of foreign companies, not the ones behind their US listing. Both are
    replaced by what the 13F managers hold together (`held`), scaled by the usual relation between the two that day."""
    with np.errstate(all="ignore"):
        good = mcap.where((mcap > 0) & (value20 / mcap >= REAL_TURNOVER))
        if held is None:
            return good
        held = held.where(held > 0)
        ratio = (good / held).median(axis=1).ffill()
    return good.where(good.notna(), held.mul(ratio, axis=0))


# ================================================================ factors
def build_factors(store: Store, since: str = "2014-01-01"):
    from ..factors import FactorSet, pct_chg, price_context, rsum, since_start, trading_context, wide, with_trade
    from ..prices import later_splits, today_shares

    s = pd.Timestamp(since)
    price = store.load("price", s)
    si = store.load("si", s)
    ins = store.load("insider", s)
    f13 = store.load("f13", s)
    uni = store.load("universe")
    shr, shr_hist = store.load("shares"), store.load("shares_hist")

    cal = pd.DatetimeIndex(sorted(pd.to_datetime(price["date"].unique())))
    u = uni.sort_values("date", kind="stable").drop_duplicates("code", keep="last").set_index("code")
    funds = fund_codes(store)          # closed-end funds / ETFs are not stocks: keep them out entirely
    codes = pd.Index(sorted((set(price["code"].unique()) & set(u.index)) - funds), name="code")
    # --- share counts restated in today's share basis (Yahoo's prices and volumes already are) ---
    k = later_splits(cal, codes, store.load("splits"))
    ours = lambda x: x[x["code"].isin(codes)] if len(x) else x      # the files name every security in the country; only ours are kept
    si = ours(class_codes(si, codes))
    ftd = pd.concat([ours(class_codes(x, codes)) for x in store.each("ftd", s)] or [pd.DataFrame()], ignore_index=True)
    si = today_shares(si, "si", k)
    ftd = today_shares(ftd, "fails", k)
    # --- point-in-time: data only counts from the day it was actually public ---
    si = _available(si, "si")
    ftd_pub = _available(ftd, "ftd")      # ftd itself is kept for the CUSIP -> ticker map
    ins = _available(ins, "insider")
    if funds:
        log.info("excluding %d fund/ETF tickers", len(funds & set(u.index)))
    W = lambda df, col, lim=0, dtype="float32": wide(df, col, cal, codes, lim, dtype)

    px = W(price, "adj_close", 0, "float64")
    vol, close = W(price, "volume", 0, "float64"), W(price, "close", 0, "float64")
    px = with_trade(px, close, vol)
    del price                                                       # the large tables go as soon as their columns are laid out
    dollar_vol = close * vol

    # 13F: shares held by all reporting managers and their number, by ticker (CUSIP -> ticker via the fails-to-deliver files)
    q = None
    if not f13.empty and not ftd.empty:
        f13 = f13.assign(code=filed_codes(f13, ftd, px.notna()))
        q = f13.dropna(subset=["code"])
        q = q.groupby(["date", "code"]).agg(inst_shares=("inst_shares", "sum"), n_mgr=("n_mgr", "sum")).reset_index()
    seen = None
    if q is not None:                                               # a quarter is known 32 sessions after its end, as for `held` below
        seen = q.pivot(index="date", columns="code", values="n_mgr")
        at = cal.searchsorted(pd.to_datetime(seen.index)) + 32
        seen = seen[at < len(cal)].set_axis(cal[at[at < len(cal)]])
    one = main_security(u["cik"], dollar_vol, seen)

    # shares outstanding: what each company's own filings said at the time (SEC cover pages, CIK -> ticker), known from a few days
    # after the cover date on. Before a company's first filing nobody knew the number, and one that is two years old is not used.
    parts = [x for x in (shr_hist[["date", "cik", "shares"]] if len(shr_hist) else shr_hist,
                         shr.assign(date=pd.to_datetime(shr["end"], errors="coerce"))[["date", "cik", "shares"]].dropna() if len(shr) else shr) if len(x)]
    shares = pd.DataFrame(np.nan, index=cal, columns=codes, dtype="float32")
    if parts:
        h = pd.concat(parts, ignore_index=True).drop_duplicates(["date", "cik"], keep="last")
        h = h.merge(u["cik"].reindex(codes).rename_axis("code").reset_index(), on="cik")           # every security of the company, used while it is the main one
        h = today_shares(h, "shares", k)
        h = h.sort_values("date", kind="stable")
        at = cal.searchsorted(pd.to_datetime(h["date"]) + pd.Timedelta(days=SHARES_LAG))          # the first session on which it is known: 400 are then 400 sessions
        h = h.assign(date=at)[at < len(cal)]
        h["date"] = cal[h["date"]]
        shares = W(h, "shares", 400, "float64")
    sh = shares = shares.where((shares > 0) & one)

    f: dict[str, pd.DataFrame] = {}
    # FINRA short volume ratio (off-exchange short selling share)
    sv, day, ms = [], [], {}
    for x in store.each("shortvol", s):                            # the largest table: every security in the country, every day
        day.append(x.groupby("date")[["short_vol", "total_vol"]].sum())
        sv.append(ours(class_codes(x, codes)))
    if sv:
        day = pd.concat(day).groupby(level=0).sum()
        ms["全市場放空量比%"] = day["short_vol"] / day["total_vol"] * 100
    sv = pd.concat(sv, ignore_index=True) if sv else pd.DataFrame()
    shv, tot = W(sv, "short_vol", 0, "float64"), W(sv, "total_vol", 0, "float64")      # a figure that stays the same has to stay equal: rounded once, at the end
    del sv
    f["short_vol_ratio_20"] = (rsum(shv, 20, dtype="float64") / rsum(tot, 20, dtype="float64").where(lambda x: x > 0) * 100).astype("float32")
    del shv, tot
    # short interest
    if not si.empty:
        si_w = W(si, "si", 15, "float64")
        f["short_interest_pct"] = (si_w / sh * 100).astype("float32")
        f["short_interest_chg"] = pct_chg(W(si, "si", 15, "float64"), 15)
        f["short_interest_dtc"] = (si_w / (rsum(vol, 20, dtype="float64") / 20).where(lambda x: x > 0)).astype("float32")
    # fails to deliver
    if not ftd.empty:
        # one value per SEC release (half-month total), carried until the next release
        f["ftd_pct_20"] = (W(ftd_pub, "fails", 12, "float64") / sh * 100).astype("float32")
    # insiders (90-day window)
    if not ins.empty:
        mcap = close * sh
        # typing errors in the forms (a total in the price field) give values larger than the company: leave them out
        real = lambda c: since_start(W(ins, c).fillna(0), ins).where(lambda x: (x <= mcap * 0.1) | (x == 0) | x.isna(), 0)
        bv, sv_ = real("ins_buy_value"), real("ins_sell_value")
        net = (bv - sv_).sum(axis=1)
        f["insider_net_buy_90"] = ((rsum(bv, 63, 0) - rsum(sv_, 63, 0)) / mcap.where(mcap > 0) * 1e4).astype("float32")
        f["insider_buyers_90"] = rsum(since_start(W(ins, "ins_buyers").fillna(0), ins), 63, 0)
    # 13F institutional ownership (quarterly)
    held = None
    if q is not None:
        q = today_shares(q.sort_values("date", kind="stable"), "inst_shares", k)
        lag = 70  # 13F appears ~45 days after quarter end; ffill a full quarter
        held = W(q, "inst_shares", lag, "float64").shift(32)
        f["inst_own_pct"] = (held / sh * 100).astype("float32")
    if not f13.empty and not ftd.empty and "w_act" in f13:
        f.update(f13_factors(f13, cal, codes))
    del f13, ftd, ftd_pub, si, q
    f.update(price_context(px, vol, shares))

    # the $3 floor uses the price the stock really traded at that day (Yahoo closes are split-adjusted,
    # so a stock that later did reverse splits would otherwise look expensive in the past)
    raw_close = close if k is None else close * k
    liquid = (rsum(dollar_vol, 20) / 20 >= 2_000_000) & (raw_close >= 3)
    del dollar_vol
    meta = u.reindex(codes)[["name", "mkt"]].assign(industry="")
    sic = store.load("sic")
    if not sic.empty:
        last_sic = sic.sort_values("date", kind="stable").drop_duplicates("cik", keep="last").set_index("cik")["sic"]
        meta["industry"] = u["cik"].reindex(codes).map(last_sic).map(sector).fillna("")
    meta["name"] = meta["name"].map(nice_name, na_action="ignore")
    if not ins.empty:
        ms["內部人淨買(百萬美元)"] = net / 1e6

    fs_ = FactorSet(MARKET, cal, codes, f, px, meta, liquid, ms)
    fs_.raw = trading_context(px, vol, close)
    size = company_value(close * sh, None if held is None else close * held, fs_.raw["value20"])
    size = size.where(one)
    fs_.raw["mcap"] = size.astype("float64")
    fs_.raw["traded"] = raw_close.iloc[-300:]                         # closes as traded, to see what a holder was paid
    log.info("company sizes: %d known, %d of them from what funds hold", int(fs_.raw["mcap"].iloc[-1].notna().sum()),
             int((fs_.raw["mcap"].iloc[-1].notna() & ~(sh.iloc[-1] > 0)).sum()))
    return fs_


FRESHNESS_DATASETS = ["price", "f13", "si", "shortvol", "insider", "ftd"]


SOURCES = {
    "price": ("Yahoo Finance（美股無免費的官方全市場收盤資料）", False),
    "shortvol": ("FINRA Reg SHO 每日放空量", True),
    "si": ("FINRA 空單餘額（半月）", True),
    "insider": ("SEC EDGAR Form 4／內部人交易資料集", True),
    "ftd": ("SEC 交割失敗資料", True),
    "f13": ("SEC Form 13F 資料集", True),
    "shares": ("SEC XBRL 流通股數", True),
    "funds": ("SEC EDGAR 基金申報索引（排除封閉式基金、ETF）＋Nasdaq Trader ETF 標記", True),
}
