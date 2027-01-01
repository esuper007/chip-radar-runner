"""Taiwan (TWSE listed + TPEx OTC) chip data: full-market, by date.

Datasets written to the store (all keyed by date+code):
  inst      三大法人買賣超 (shares)       daily   TWSE T86 / TPEx dailyTrade
  margin    融資融券餘額 (lots)           daily   TWSE MI_MARGN / TPEx margin balance
  sbl       借券賣出餘額 (shares)         daily   TWSE TWT93U / TPEx sbl
  qfii      外資持股比率 & 發行股數       daily   TWSE MI_QFIIS / TPEx qfii
  daytrade  現股當沖成交股數              daily   TWSE TWTB4U / TPEx
  quote     收盤價/成交量 (unadjusted)     daily   TWSE MI_INDEX / TPEx dailyQuotes
  tdcc      集保股權分散 (derived ratios) weekly  TDCC opendata 1-5
  insider   董監持股/質押 (monthly)        monthly TWSE/TPEx openapi t187ap11
Adjusted prices for returns come from pipeline.prices (Yahoo) as `price`.
"""
from __future__ import annotations

import datetime as dt
import os
import re

import numpy as np
import pandas as pd
import requests

from ..common import http_get, http_json, http_bytes, log, log_fields_once, num, read_csv_bytes, record_check, roc_to_date, ymd
from ..store import Store

MARKET = "tw"
TZ = 8
STOCK_RE = re.compile(r"^[1-9]\d{3}$")  # common stocks only (excludes ETFs/warrants)

TWSE = "https://www.twse.com.tw/rwd/zh"
TPEX = "https://www.tpex.org.tw/www/zh-tw"


# ---------------------------------------------------------------- helpers
def _ok_twse(j) -> bool:
    return bool(j) and str(j.get("stat", "")).upper() == "OK"


def _tpex_table(j) -> tuple[list[str], list[list]]:
    """TPEx new-site JSON: {'tables':[{'fields':[...],'data':[...]}], 'stat':'ok'}"""
    if not j:
        return [], []
    tables = j.get("tables") or []
    best = max(tables, key=lambda t: len(t.get("data") or []), default=None)
    if not best:
        return [], []
    log_fields_once(str(j.get("reportTitle") or best.get("title") or "tpex"), best.get("fields") or [])
    if best.get("data"):
        log_fields_once("widths:" + str(best.get("title") or "tpex"), [f"{len(best.get('fields') or [])} names", f"{len(best['data'][0])} values a row"])
    return best.get("fields") or [], best.get("data") or []


def _col(fields: list[str], *must: str, exclude: tuple[str, ...] = (), nth: int = 0) -> int | None:
    hits = [i for i, f in enumerate(fields)
            if all(m in f for m in must) and not any(e in f for e in exclude)]
    return hits[nth] if len(hits) > nth else None


def _frame(rows: list[dict], d: dt.date) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["code"] = df["code"].astype(str).str.strip()
    df = df[df["code"].str.match(STOCK_RE)]
    df.insert(0, "date", pd.Timestamp(d))
    return df


def _tpex_date(d: dt.date) -> str:
    return d.strftime("%Y/%m/%d")


# ---------------------------------------------------------------- 三大法人
# T86 changed its columns twice: 12 columns until 2014-11 (自營商 not split), 16 until 2017-12-15 (自行買賣 / 避險
# split), 19 since (外資自營商 on its own). TPEx has the same three generations (24+ columns today).
_INST_POS = {
    "twse": {12: dict(fb=2, fs=3, foreign=4, tb=5, ts=6, trust=7, dealer_self=8, inst_total=11),     # 淨額在買賣之前
             16: dict(fb=2, fs=3, foreign=4, tb=5, ts=6, trust=7, dealer_self=11, dealer_hedge=14, inst_total=15),
             19: dict(fb=2, fs=3, foreign=4, foreign_dealer=7, tb=8, ts=9, trust=10, dealer_self=14, dealer_hedge=17,
                      inst_total=18)},
    "tpex": {12: dict(fb=2, fs=3, foreign=4, tb=5, ts=6, trust=7, dealer_self=10, inst_total=11),
             16: dict(fb=2, fs=3, foreign=4, tb=5, ts=6, trust=7, dealer_self=11, dealer_hedge=14, inst_total=15),
             24: dict(fb=2, fs=3, foreign=4, foreign_dealer=7, tb=11, ts=12, trust=13, dealer_self=16,
                      dealer_hedge=19, inst_total=23)},
}


def _inst_rows(fields: list, data: list, mkt: str) -> list[dict]:
    """Rows of one 三大法人 table; the column positions depend on how many columns that year's table has."""
    n = len(fields)
    pos = _INST_POS[mkt]
    key = n if n in pos else 24 if mkt == "tpex" and n > 19 else None
    if key is None:
        log.warning("%s inst: %d columns not recognised: %s", mkt, n, fields)
        return []
    ix = dict(pos[key])
    if key == 24:
        ix["inst_total"] = n - 1
    out = []
    for r in data:
        x = {k: num(r[i]) for k, i in ix.items()}
        gross = lambda a, b: (x.get(a) or 0) + (x.get(b) or 0) if x.get(a) is not None else None
        out.append(dict(code=r[0], foreign=x["foreign"], foreign_dealer=x.get("foreign_dealer", 0.0), trust=x["trust"],
                        dealer_self=x.get("dealer_self"), dealer_hedge=x.get("dealer_hedge", 0.0),
                        inst_total=x["inst_total"], foreign_gross=gross("fb", "fs"), trust_gross=gross("tb", "ts"),
                        mkt="TWSE" if mkt == "twse" else "TPEx"))
    return out


def _inst_mismatch(rows: list[dict]) -> int:
    parts = ("foreign", "foreign_dealer", "trust", "dealer_self", "dealer_hedge")
    return sum(1 for x in rows if None not in [x[k] for k in parts] + [x["inst_total"]]
               and abs(sum(x[k] for k in parts) - x["inst_total"]) > 1)


def fetch_inst(d: dt.date) -> pd.DataFrame:
    rows = []
    j = http_json(f"{TWSE}/fund/T86", {"date": ymd(d), "selectType": "ALLBUT0999", "response": "json"})
    if _ok_twse(j):
        rows = _inst_rows(j.get("fields") or [], j["data"], "twse")
        bad = _inst_mismatch(rows)
        record_check("tw_inst_components", d, bad == 0, f"三大法人合計 = 各法人加總（不符 {bad} 檔）", 0, bad)
    try:
        j = http_json(f"{TPEX}/insti/dailyTrade",
                      {"type": "Daily", "sect": "EW", "date": _tpex_date(d), "response": "json"})
        f, data = _tpex_table(j)
        if data:
            tp = _inst_rows(f, data, "tpex")
            rows += tp
            bad = _inst_mismatch(tp)
            miss = sum(1 for x in tp if x["foreign"] is None)
            record_check("tpex_inst_components", d, bool(tp) and bad == 0 and miss == 0,
                         f"櫃買三大法人合計 = 各法人加總（不符 {bad} 檔，欄位缺漏 {miss} 檔）", 0, bad + miss)
    except Exception as e:  # TPEx outage must not kill TWSE data
        log.warning("TPEx inst %s failed: %s", d, e)
    return _frame(rows, d)


# ---------------------------------------------------------------- 融資融券
def fetch_margin(d: dt.date) -> pd.DataFrame:
    rows = []
    j = http_json(f"{TWSE}/marginTrading/MI_MARGN", {"date": ymd(d), "selectType": "ALL", "response": "json"})
    if _ok_twse(j):
        tbl = next((t for t in j.get("tables", []) if t.get("fields") and t["fields"][0] == "代號"), None)
        for r in (tbl or {}).get("data", []):
            rows.append(dict(code=r[0], margin_buy=num(r[2]), margin_sell=num(r[3]), margin_bal=num(r[6]),
                             margin_limit=num(r[7]), short_sell=num(r[9]), short_bal=num(r[12]),
                             offset=num(r[14]), mkt="TWSE"))
        # official market total (交易單位) must equal the sum of every listed row (stocks + ETFs)
        tot = next((t for t in j.get("tables", []) if t.get("fields") and t["fields"][0] == "項目"), None)
        if tot and rows:
            for item, col in (("融資(交易單位)", "margin_bal"), ("融券(交易單位)", "short_bal")):
                row = next((r for r in tot["data"] if str(r[0]).startswith(item)), None)
                if row:
                    exp, act = num(row[5]), sum(x[col] or 0 for x in rows)
                    record_check(f"tw_{col}_total", d, exp is not None and abs(act - exp) <= max(1, exp * 1e-6),
                                 f"證交所{item}今日餘額 vs 個股加總", exp, act)
    try:
        j = http_json(f"{TPEX}/margin/balance", {"date": _tpex_date(d), "response": "json"})
        f, data = _tpex_table(j)
        if data:
            bal = [i for i, x in enumerate(f) if "餘額" in x and "前" not in x]
            lim = [i for i, x in enumerate(f) if "限額" in x]
            if len(bal) >= 2:
                for r in data:
                    rows.append(dict(code=r[0], margin_bal=num(r[bal[0]]), short_bal=num(r[bal[1]]),
                                     margin_limit=num(r[lim[0]]) if lim else None, mkt="TPEx"))
            else:
                log.warning("TPEx margin fields not recognised: %s", f)
    except Exception as e:
        log.warning("TPEx margin %s failed: %s", d, e)
    return _frame(rows, d)


# ---------------------------------------------------------------- 借券賣出
def fetch_sbl(d: dt.date) -> pd.DataFrame:
    rows = []
    j = http_json(f"{TWSE}/marginTrading/TWT93U", {"date": ymd(d), "response": "json"})
    if _ok_twse(j):
        for r in j["data"]:
            rows.append(dict(code=r[0], sbl_sell=num(r[9]), sbl_return=num(r[10]), sbl_bal=num(r[12]),
                             mkt="TWSE"))
    try:
        j = http_json(f"{TPEX}/margin/sbl", {"date": _tpex_date(d), "response": "json"})
        f, data = _tpex_table(j)
        if data and len(f) >= 13:
            for r in data:
                rows.append(dict(code=r[0], sbl_sell=num(r[9]), sbl_return=num(r[10]), sbl_bal=num(r[12]),
                                 mkt="TPEx"))
    except Exception as e:
        log.warning("TPEx sbl %s failed: %s", d, e)
    return _frame(rows, d)


# ---------------------------------------------------------------- 外資持股
def fetch_qfii(d: dt.date) -> pd.DataFrame:
    rows = []
    j = http_json(f"{TWSE}/fund/MI_QFIIS", {"date": ymd(d), "selectType": "ALLBUT0999", "response": "json"})
    if _ok_twse(j):
        for r in j["data"]:
            rows.append(dict(code=r[0], shares=num(r[3]), foreign_shares=num(r[5]),
                             foreign_ratio=num(r[7]), foreign_cap=num(r[8]), mkt="TWSE"))
    try:
        j = http_json(f"{TPEX}/insti/qfii", {"type": "Daily", "date": _tpex_date(d), "response": "json"})
        f, data = _tpex_table(j)
        if data:
            ix = dict(shares=_col(f, "發行股數"), foreign_shares=_col(f, "持有股數"),
                      foreign_ratio=_col(f, "持股比率", exclude=("尚可", "上限")),
                      foreign_cap=_col(f, "上限"))
            for r in data:
                rows.append(dict(code=r[1] if not STOCK_RE.match(str(r[0]).strip()) else r[0], mkt="TPEx",
                                 **{k: (num(r[i]) if i is not None else None) for k, i in ix.items()}))
    except Exception as e:
        log.warning("TPEx qfii %s failed: %s", d, e)
    return _frame(rows, d)


# ---------------------------------------------------------------- 當沖
def fetch_daytrade(d: dt.date) -> pd.DataFrame:
    rows = []
    j = http_json(f"{TWSE}/dayTrading/TWTB4U", {"date": ymd(d), "selectType": "All", "response": "json"})
    if _ok_twse(j):
        for t in j.get("tables", []):
            f = t.get("fields") or []
            if f and f[0] == "證券代號":
                log_fields_once("TWTB4U", f)
                iv = _col(f, "成交股數")
                if iv is None:
                    iv = _col(f, "股數")
                if iv is None:
                    continue
                for r in t.get("data", []):
                    rows.append(dict(code=r[0], daytrade_shares=num(r[iv]), mkt="TWSE"))
    return _frame(rows, d)


# ---------------------------------------------------------------- 收盤行情 (unadjusted; also gives turnover)
def fetch_quote(d: dt.date) -> pd.DataFrame:
    rows = []
    j = http_json(f"{TWSE}/afterTrading/MI_INDEX", {"date": ymd(d), "type": "ALLBUT0999", "response": "json"})
    if _ok_twse(j):
        for t in j.get("tables", []):
            f = t.get("fields") or []
            if f and f[0] == "證券代號":
                for r in t.get("data", []):
                    rows.append(dict(code=r[0], name=str(r[1]).strip(), volume=num(r[2]), value=num(r[4]),
                                     close=num(r[8]), mkt="TWSE"))
    try:
        j = http_json(f"{TPEX}/afterTrading/dailyQuotes", {"date": _tpex_date(d), "type": "EW", "response": "json"})
        f, data = _tpex_table(j)
        if data:
            ic, iv, ival = _col(f, "收盤"), _col(f, "成交股數"), _col(f, "成交金額")
            for r in data:
                rows.append(dict(code=r[0], name=str(r[1]).strip(), close=num(r[ic]) if ic is not None else None,
                                 volume=num(r[iv]) if iv is not None else None,
                                 value=num(r[ival]) if ival is not None else None, mkt="TPEx"))
    except Exception as e:
        log.warning("TPEx quote %s failed: %s", d, e)
    return _frame(rows, d)


# ---------------------------------------------------------------- 櫃買 次日參考價 (official ex-rights/capital-change reference)
def fetch_tpex_ref(d: dt.date) -> pd.DataFrame:
    """TPEx daily quotes carry the NEXT day's official reference price; on an ex-date the
    previous day's 次日參考價 is the ex-rights reference, so adjustment = close / next_ref."""
    j = http_json(f"{TPEX}/afterTrading/dailyQuotes", {"date": _tpex_date(d), "type": "EW", "response": "json"})
    f, data = _tpex_table(j)
    if not data:
        return pd.DataFrame()
    ic, ir, ish = _col(f, "收盤"), _col(f, "參考價"), _col(f, "發行股數")
    rows = [dict(code=r[0], close=num(r[ic]), next_ref=num(r[ir]) if ir is not None else None,
                 shares=num(r[ish]) if ish is not None else None) for r in data]
    return _frame(rows, d)


# ---------------------------------------------------------------- 集保股權分散 (weekly, latest week only)
# Levels: 1:1-999 2:1-5張 3:5-10 4:10-15 5:15-20 6:20-30 7:30-40 8:40-50 9:50-100 10:100-200
#         11:200-400 12:400-600 13:600-800 14:800-1000 15:>1000 16:差異調整 17:合計
def fetch_tdcc() -> pd.DataFrame:
    raw = read_csv_bytes(http_bytes("https://opendata.tdcc.com.tw/getOD.ashx", {"id": "1-5"}), dtype=str)
    raw.columns = ["date", "code", "level", "holders", "shares", "pct"]
    raw["code"] = raw["code"].str.strip()
    raw = raw[raw["code"].str.match(STOCK_RE)]
    for c in ("level", "holders", "shares", "pct"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    return tdcc_derive(raw)


def tdcc_derive(raw: pd.DataFrame) -> pd.DataFrame:
    p = raw.pivot_table(index=["date", "code"], columns="level", values=["holders", "pct", "shares"], aggfunc="sum")
    tot = p["pct"][[l for l in range(1, 17) if l in p["pct"].columns]].sum(axis=1)
    off = int(((tot - 100).abs() > 0.5).sum())
    for dd in p.index.get_level_values("date").unique():
        record_check("tdcc_pct_sum", dd, off <= len(tot) * 0.01, f"集保各級距持股比例加總 ≈ 100%（偏離 {off} 檔）", 0, off)
    out = pd.DataFrame(index=p.index)

    def s(kind, levels):
        return p[kind][[l for l in levels if l in p[kind].columns]].sum(axis=1)
    out["holders"] = s("holders", range(1, 16))
    out["le10_pct"] = s("pct", range(1, 4))              # ≤10張
    out["m100_400_pct"] = s("pct", (10, 11))             # 100-400張
    out["retail_pct"] = s("pct", range(1, 9))            # ≤50張
    out["mid_pct"] = s("pct", range(9, 12))              # 50-400張
    out["big400_pct"] = s("pct", range(12, 16))          # >400張
    out["big1000_pct"] = s("pct", [15])                  # >1000張
    out["big1000_holders"] = s("holders", [15])
    out["retail_holders"] = s("holders", range(1, 9))
    total_sh = s("shares", range(1, 16))
    out["avg_lots_per_holder"] = total_sh / out["holders"].replace(0, pd.NA) / 1000
    out = out.reset_index()
    out["date"] = pd.to_datetime(out["date"].astype(str), format="%Y%m%d")
    return out


# what the rule and the page use of the weekly holder table: (column, weeks of the change, per cent instead of points, name)
HOLDER_CHANGES = (("le10_pct", 13, False, "small_chg_13w"), ("m100_400_pct", 13, False, "mid_chg_13w"), ("big1000_pct", 13, False, "big1000_chg_13w"),
                  ("holders", 13, True, "holders_chg_13w"), ("big400_pct", 4, False, "big400_chg_4w"))
HOLDER_DELAY = pd.Timedelta(days=3)     # the table of a Friday is published on the Saturday: it counts from the Monday
HOLDER_STALE = 15                       # sessions after which an old table is no longer used


def holder_factors(tdcc: pd.DataFrame, shares: pd.DataFrame, cal: pd.DatetimeIndex, codes: pd.Index) -> dict[str, pd.DataFrame]:
    """Who holds the shares: levels and changes of the weekly table, on the days they were public.

    A change compares with the table that many weeks earlier (up to five weeks older where one is missing: the tables were
    monthly until April 2015). It is left out when the number of shares changed by more than 3% in between, because a split,
    a reduction or new shares move holders into another size class without anyone buying."""
    from ..factors import snap
    t = tdcc.assign(date=pd.to_datetime(tdcc["date"])).drop_duplicates(["date", "code"], keep="last")
    days = pd.DatetimeIndex(np.sort(t["date"].unique()))
    first = cal.searchsorted(days + HOLDER_DELAY)                  # first session on which each table may be used
    src = np.searchsorted(first, np.arange(len(cal)), side="right") - 1
    use = (src >= 0) & (np.arange(len(cal)) - first[np.maximum(src, 0)] <= HOLDER_STALE)
    n = shares.reindex(shares.index.union(days)).sort_index().ffill().bfill().reindex(index=days, columns=codes).values

    def table(col):
        return t.pivot(index="date", columns="code", values=col).reindex(index=days, columns=codes).values.astype("float64")

    def daily(a):
        out = np.full((len(cal), len(codes)), np.nan, "float32")
        out[use] = a[src[use]]
        return pd.DataFrame(out, index=cal, columns=codes)
    f, tab = {}, {c: table(c) for c in ("le10_pct", "m100_400_pct", "big400_pct", "big1000_pct", "holders") if c in t.columns}
    for c in ("le10_pct", "m100_400_pct", "big400_pct"):
        if c in tab:
            f[c] = daily(tab[c])
    for c, weeks, pct, name in HOLDER_CHANGES:
        if c not in tab:
            continue
        want = days - pd.Timedelta(days=7 * weeks - 3)
        i = days.searchsorted(want, side="right") - 1
        ok = (i >= 0) & ((want - days[np.maximum(i, 0)]).days <= 35)
        i = np.maximum(i, 0)
        with np.errstate(all="ignore"):
            d = snap((tab[c] / tab[c][i] - 1) * 100 if pct else tab[c] - tab[c][i], 7)      # no change is exactly 0, not 2e-15
            same = np.abs(n / n[i] - 1) <= 0.03 + 1e-9          # a stock dividend of exactly 3% is common, and is not more than 3%
        f[name] = daily(np.where(ok[:, None] & same, d, np.nan))
    return f


# ---------------------------------------------------------------- 集保股權分散: one year of history
# The open-data file only has the latest week, but TDCC's official query page keeps one year of weekly data per
# stock. It is filled a little at a time (newest weeks first, most traded stocks first) so the holder factors
# reach two years of history about a year sooner.
TDCC_QRY = "https://www.tdcc.com.tw/portal/zh/smWeb/qryStock"
TDCC_MINUTES = float(__import__("os").environ.get("TDCC_BACKFILL_MINUTES", "25"))


def _tdcc_form(html: str) -> tuple[dict, str | None, list[str]]:
    """Hidden inputs (incl. the anti-forgery token), the date field name and the available dates."""
    hidden = {}
    for tag in re.findall(r"<input[^>]+>", html, re.I):
        n = re.search(r'name="([^"]+)"', tag)
        if n and re.search(r'type="hidden"', tag, re.I):
            v = re.search(r'value="([^"]*)"', tag)
            hidden[n.group(1)] = v.group(1) if v else ""
    date_field, dates = None, []
    for sel in re.findall(r"<select[^>]*>.*?</select>", html, re.I | re.S):
        opts = re.findall(r'<option[^>]*value="(\d{8})"', sel)
        if opts:
            nm = re.search(r'name="([^"]+)"', sel)
            date_field, dates = (nm.group(1) if nm else "scaDate"), opts
            break
    return hidden, date_field, dates


def _tdcc_parse(html: str, code: str, date: str) -> pd.DataFrame:
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.I | re.S):
        cells = [re.sub(r"<[^>]+>|&nbsp;|,|\s", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.I | re.S)]
        if len(cells) >= 5 and cells[0].isdigit() and 1 <= int(cells[0]) <= 17:
            # the query page numbers 差異數調整 / 合計 differently from the open-data file: go by the label
            lv = 17 if "合計" in cells[1] else 16 if "差異" in cells[1] else int(cells[0])
            rows.append(dict(date=date, code=code, level=lv, holders=num(cells[2]),
                             shares=num(cells[3]), pct=num(cells[4])))
    return pd.DataFrame(rows)


def backfill_tdcc(store: Store, minutes: float = TDCC_MINUTES) -> int:
    import time
    from ..common import UA, _throttle
    if minutes <= 0:
        return 0
    t0 = time.time()
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA, "Referer": TDCC_QRY})
    try:
        _throttle(TDCC_QRY)
        html = sess.get(TDCC_QRY, timeout=60).text
    except Exception as e:
        log.warning("tdcc history: page unavailable (%s)", type(e).__name__)
        return 0
    hidden, date_field, dates = _tdcc_form(html)
    stock_fields = sorted(set(re.findall(r'<input[^>]+name="([^"]*[Ss]tock[^"]*)"', html)) - set(hidden))
    log_fields_once("tdcc-query-form", list(hidden) + [date_field or "-"] + stock_fields)
    if not dates:
        log.warning("tdcc history: no dates on the query page")
        return 0
    have = store.load("tdcc")
    done = set()
    if not have.empty:
        done = set(zip(pd.to_datetime(have["date"]).dt.strftime("%Y%m%d"), have["code"].astype(str)))
    tried = set(tuple(x) for x in (store.load_meta("tdcc_tried") or []))
    q = store.load("quote")
    q = q[pd.to_datetime(q["date"]) >= pd.to_datetime(q["date"]).max() - pd.Timedelta(days=40)]
    vol = q[q["code"].astype(str).str.match(STOCK_RE)].groupby("code")["volume"].mean().sort_values(ascending=False)
    codes = [c for c in vol.index if vol[c] >= 200_000] or list(vol.index[:1000])     # liquid stocks first
    got, n_req, fails, buf = 0, 0, 0, []
    for d in sorted(dates, reverse=True):
        todo = [c for c in codes if (d, c) not in done and (d, c) not in tried]
        for c in todo:
            if (time.time() - t0) / 60 > minutes or fails >= 8:
                break
            form = dict(hidden)
            form.update({date_field: d, "sqlMethod": "StockNo", "stockNo": c, "stockName": ""})
            for nm in stock_fields:                      # use the page's own field names when they differ
                form[nm] = "" if "name" in nm.lower() else c
            try:
                _throttle(TDCC_QRY)
                r = sess.post(TDCC_QRY, data=form, timeout=60)
                n_req += 1
                if r.status_code != 200:
                    fails += 1
                    if r.status_code in (403, 429):
                        time.sleep(30)
                    continue
                h2, _, _ = _tdcc_form(r.text)
                hidden.update(h2)                        # the token can change after every request
                df = _tdcc_parse(r.text, c, d)
                if df.empty:
                    tried.add((d, c))
                    continue
                buf.append(df)
                fails = 0
            except Exception:
                fails += 1
                continue
            if len(buf) >= 200:
                got += _tdcc_flush(store, buf)
                buf = []
        else:
            continue
        break
    got += _tdcc_flush(store, buf)
    store.save_meta("tdcc_tried", sorted(tried))
    try:        # progress of the history fill (counts only), shown on the dashboard and in the daily alert
        have = store.load("tdcc")
        done = set(zip(pd.to_datetime(have["date"]).dt.strftime("%Y%m%d"), have["code"].astype(str))) if not have.empty else set()
        total = len(dates) * len(codes)
        left = sum(1 for d in dates for c in codes if (d, c) not in done and (d, c) not in tried)
        store.save_meta("tdcc_progress", {"date": str(dt.date.today()), "added": int(got), "requests": int(n_req),
                                          "left": int(left), "total": int(total),
                                          "done_pct": round(100 * (1 - left / total), 1) if total else None})
    except Exception as e:
        log.warning("tdcc history: progress not saved (%s)", type(e).__name__)
    # re-check every week touched, on the complete data now stored (the last record per date wins)
    t = store.load("tdcc")
    if not t.empty:
        t = t.copy()
        t["date"] = pd.to_datetime(t["date"])
        tot = t["retail_pct"] + t["mid_pct"] + t["big400_pct"]
        for dd, g in t.assign(off=(tot - 100).abs() > 0.5).groupby("date"):
            if dd.strftime("%Y%m%d") in dates:
                record_check("tdcc_pct_sum", dd.strftime("%Y%m%d"), int(g["off"].sum()) <= len(g) * 0.01,
                             f"集保各級距持股比例加總 ≈ 100%（偏離 {int(g['off'].sum())} 檔）", 0, int(g["off"].sum()))
    log.info("tdcc history: %d requests, %d stock-weeks added, %.0f min", n_req, got, (time.time() - t0) / 60)
    return got


def _tdcc_flush(store: Store, buf: list) -> int:
    if not buf:
        return 0
    raw = pd.concat(buf, ignore_index=True)
    out = tdcc_derive(raw)
    store.append("tdcc", out)
    return len(out)


# ---------------------------------------------------------------- 董監持股 / 質押 (monthly)
def fetch_insider() -> pd.DataFrame:
    rows = []
    for url, mkt in (("https://openapi.twse.com.tw/v1/opendata/t187ap11_L", "TWSE"),
                     ("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap11_O", "TPEx")):
        try:
            data = http_json(url) or []
        except Exception as e:
            log.warning("insider %s failed: %s", mkt, e)
            continue
        if not data:
            continue
        keys = list(data[0].keys())
        log_fields_once(f"insider-{mkt}", data[0].items())
        k_code = next((k for k in keys if "代號" in k or "Code" in k), None)
        k_date = next((k for k in keys if "資料年月" in k), None) or next((k for k in keys if "年月" in k or "日期" in k), None)
        k_hold = (next((k for k in keys if "目前持股" in k and "關係人" not in k), None)
                  or next((k for k in keys if "持股" in k and "質" not in k and "比" not in k and "選任" not in k), None))
        k_pledge = next((k for k in keys if "質" in k and "股" in k and "比" not in k and "關係人" not in k), None)
        k_title = next((k for k in keys if "職稱" in k), None)
        if not (k_code and k_hold):
            log.warning("insider %s keys not recognised: %s", mkt, keys)
            continue
        for r in data:
            rows.append(dict(code=str(r[k_code]).strip(), asof=r.get(k_date), title=r.get(k_title),
                             hold=num(r.get(k_hold)), pledge=num(r.get(k_pledge)) if k_pledge else None, mkt=mkt))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[df["code"].str.match(STOCK_RE)]
    agg = df.groupby(["code", "mkt"]).agg(insider_shares=("hold", "sum"), insider_pledge=("pledge", "sum"),
                                          asof=("asof", "first")).reset_index()

    def to_date(x):
        s = re.sub(r"\D", "", str(x or ""))
        try:
            if len(s) == 5:   # ROC yyy mm
                return dt.date(int(s[:3]) + 1911, int(s[3:5]), 1)
            if len(s) == 7:   # ROC yyy mm dd
                return roc_to_date(f"{s[:3]}/{s[3:5]}/{s[5:]}")
            if len(s) == 8:
                return dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
        except ValueError:
            pass
        return dt.date.today().replace(day=1)
    agg["date"] = pd.to_datetime(agg["asof"].map(to_date))
    return agg.drop(columns=["asof"])


# ---------------------------------------------------------------- 月營收 (monthly revenue, 公開資訊觀測站)
REVENUE_DAY = 11          # companies must report by the 10th: the figure counts from the 11th of the next month
MOPS_REV = "https://mopsov.twse.com.tw/nas/t21/{mkt}/t21sc03_{roc}_{m}.csv"


def revenue_public(y: int, m: int) -> pd.Timestamp:
    """First day the revenue of month (y, m) is treated as known."""
    return pd.Timestamp(y + (m == 12), m % 12 + 1, REVENUE_DAY)


def _revenue_frame(df: pd.DataFrame, y: int, m: int) -> pd.DataFrame:
    """Columns are found by name: MOPS files and the open-data API use the same Chinese labels."""
    cols = {c: re.sub(r"\s", "", str(c)) for c in df.columns}
    pick = lambda *must: next((c for c, n in cols.items() if all(x in n for x in must)), None)
    c_code, c_rev, c_ly = pick("公司代號"), pick("當月營收"), pick("去年當月")
    if not (c_code and c_rev and c_ly):
        log.warning("revenue %d-%02d: columns not recognised: %s", y, m, list(cols.values()))
        return pd.DataFrame()
    out = pd.DataFrame({"code": df[c_code].astype(str).str.strip(), "rev": df[c_rev].map(num), "rev_ly": df[c_ly].map(num)})
    out = out[out["code"].str.match(STOCK_RE) & out["rev"].notna()]
    out["ym"] = y * 100 + m
    out["date"] = revenue_public(y, m)
    return out.drop_duplicates("code", keep="last")


def fetch_revenue(y: int, m: int) -> pd.DataFrame:
    """Monthly revenue of every listed and OTC company for one month (NT$ thousand)."""
    parts = []
    for mkt in ("sii", "otc"):
        try:
            b = http_bytes(MOPS_REV.format(mkt=mkt, roc=y - 1911, m=m), retries=3, timeout=60)
            df = read_csv_bytes(b, dtype=str)
            log_fields_once(f"revenue-{mkt}", df.columns)
            parts.append(_revenue_frame(df, y, m))
        except Exception as e:
            log.warning("revenue %s %d-%02d: %s", mkt, y, m, type(e).__name__)
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fetch_revenue_latest() -> pd.DataFrame:
    """Official open-data API: the latest month only (used when the MOPS file is not reachable)."""
    parts = []
    for url in ("https://openapi.twse.com.tw/v1/opendata/t187ap05_L", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"):
        try:
            data = http_json(url) or []
            if not data:
                continue
            log_fields_once("revenue-openapi", data[0].items())
            df = pd.DataFrame(data)
            c = next((c for c in df.columns if "資料年月" in c), None)
            ym = re.sub(r"\D", "", str(df[c].iloc[0])) if c else ""
            if len(ym) == 5:
                parts.append(_revenue_frame(df, int(ym[:3]) + 1911, int(ym[3:])))
        except Exception as e:
            log.warning("revenue open data: %s", type(e).__name__)
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def update_revenue(store: Store, start: tuple[int, int] = (2013, 1), max_months: int = 200) -> int:
    """Fill missing months (newest first). The last two months are always refreshed: late and corrected reports."""
    have = store.load("revenue")
    cnt = have.groupby("ym").size().to_dict() if not have.empty else {}
    today = dt.date.today()
    y, m = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    todo, k = [], 0
    while (y, m) >= start:
        if k < 2 or cnt.get(y * 100 + m, 0) < 1200:
            todo.append((y, m))
        k += 1
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    n = 0
    for y, m in todo[:max_months]:
        df = fetch_revenue(y, m)
        if df.empty and (y, m) == todo[0]:
            df = fetch_revenue_latest()
        if not df.empty:
            store.append("revenue", df)
            n += len(df)
    log.info("revenue: %d months checked, %d rows", min(len(todo), max_months), n)
    return n


def revenue_factors(rev: pd.DataFrame, W) -> dict:
    """rev_yoy_3m   last three months together versus the same months a year ago (%)
    rev_accel    how much that growth improved versus three months earlier (pp)
    rev_high     1 when the three-month average is the highest of the last twelve months
    rev_trend    three-month average versus the average of the last twelve months (%); below zero sales are fading"""
    r = rev.drop_duplicates(["code", "ym"], keep="last").copy()
    # one row for every calendar month between a company's first and last report: three rows are three months, also when one was skipped
    r["m"] = r["ym"] // 100 * 12 + r["ym"] % 100 - 1
    a = r.groupby("code")["m"].agg(["min", "max"])
    every = pd.DataFrame({"code": np.repeat(a.index.values, a["max"] - a["min"] + 1), "m": np.concatenate([np.arange(x, y + 1) for x, y in a.values])}) if len(a) else r[["code", "m"]]
    r = every.merge(r, on=["code", "m"], how="left").sort_values(["code", "m"]).reset_index(drop=True)
    g = r.groupby("code")
    r3 = g["rev"].transform(lambda x: x.rolling(3, min_periods=3).sum())
    l3 = g["rev_ly"].transform(lambda x: x.rolling(3, min_periods=3).sum())
    r["rev_yoy_3m"] = ((r3 / l3.where(l3 > 0) - 1) * 100).clip(-100, 500)
    r["rev_yoy"] = ((r["rev"] / r["rev_ly"].where(r["rev_ly"] > 0) - 1) * 100).clip(-100, 500)
    r["_r3"] = r3
    g = r.groupby("code")
    r["rev_accel"] = r["rev_yoy_3m"] - g["rev_yoy_3m"].shift(3)
    hi = g["_r3"].transform(lambda x: x.rolling(12, min_periods=10).max())
    r["rev_high"] = (r["_r3"] >= hi * 0.9999).astype("float32").where(hi.notna())
    r12 = g["rev"].transform(lambda x: x.rolling(12, min_periods=10).mean())
    r["rev_trend"] = ((r["_r3"] / 3 / r12.where(r12 > 0) - 1) * 100).clip(-100, 500)
    r = r[r["rev"].notna()]                                        # not the months that were only put in between
    return {k: W(r, k, 45) for k in ("rev_yoy_3m", "rev_yoy", "rev_accel", "rev_high", "rev_trend")}


# ---------------------------------------------------------------- 除權除息 (official adjustment events)
def _roc_or_iso(x) -> dt.date | None:
    s_ = re.sub(r"[^0-9/]", "/", str(x)).strip("/")
    parts = [p for p in s_.split("/") if p]
    try:
        if len(parts) == 3:
            y = int(parts[0])
            return dt.date(y + 1911 if y < 1911 else y, int(parts[1]), int(parts[2]))
        digits = re.sub(r"\D", "", str(x))
        if len(digits) == 7:
            return dt.date(int(digits[:3]) + 1911, int(digits[3:5]), int(digits[5:]))
        if len(digits) == 8:
            return dt.date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
    except ValueError:
        return None
    return None


def fetch_exright(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Ex-rights / ex-dividend reference prices: TWSE TWT49U (history) + TPEx openapi (latest)."""
    rows = []
    j = http_json(f"{TWSE}/exRight/TWT49U", {"startDate": ymd(start), "endDate": ymd(end), "response": "json"})
    if _ok_twse(j):
        f = j.get("fields") or []
        log_fields_once("TWT49U", f)
        i_d, i_c = _col(f, "日期"), _col(f, "代號")
        i_pre, i_ref = _col(f, "前收盤"), _col(f, "參考價", exclude=("減除",))
        for r in j.get("data", []):
            d_ = _roc_or_iso(r[i_d])
            if d_:
                rows.append(dict(date=pd.Timestamp(d_), code=str(r[i_c]).strip(), pre_close=num(r[i_pre]),
                                 ref_price=num(r[i_ref]), mkt="TWSE"))
    try:
        data = http_json("https://www.tpex.org.tw/openapi/v1/tpex_exright_daily") or []
        if data:
            log_fields_once("tpex_exright_daily", data[0].items())
        for r in data:
            ks = list(r.keys())
            k_d = next((k for k in ks if "日期" in k or "Date" in k), None)
            k_c = next((k for k in ks if "代號" in k or "Code" in k), None)
            k_pre = next((k for k in ks if "前收盤" in k or k.startswith("ClosePriceBefore")), None)
            k_ref = next((k for k in ks if k in ("ExRightsDiviendQuote", "除權息參考價")), None) or \
                next((k for k in ks if "參考價" in k and "開盤" not in k), None)
            d_ = _roc_or_iso(r.get(k_d)) if k_d else None
            if d_ and k_c and k_pre and k_ref:
                rows.append(dict(date=pd.Timestamp(d_), code=str(r[k_c]).strip(), pre_close=num(r[k_pre]),
                                 ref_price=num(r[k_ref]), mkt="TPEx"))
    except Exception as e:
        log.warning("TPEx exright: %s", e)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[df["code"].str.match(STOCK_RE) & (df["pre_close"] > 0) & (df["ref_price"] > 0)]
    return df


# ---------------------------------------------------------------- 處置有價證券
def fetch_punish(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Stocks put under disposition by either exchange, by the day of the announcement: from `start` to `end` they are only
    matched every few minutes and the money has to be paid in advance."""
    rows = []
    for mkt, url, f, i in (("TWSE", f"{TWSE}/announcement/punish", "%Y%m%d", 6), ("TPEx", f"{TPEX}/bulletin/disposal", "%Y/%m/%d", 5)):
        j = http_json(url, {"startDate": start.strftime(f), "endDate": end.strftime(f), "response": "json"}, retries=3) or {}
        t = (j.get("tables") or [j])[0]
        log_fields_once(f"punish-{mkt}", t.get("fields") or [])
        for r in t.get("data") or []:
            days = re.findall(r"(\d{2,3})/(\d{1,2})/(\d{1,2})", f"{r[1]} {r[i]}")
            if len(days) >= 3:                       # announced, first day, last day
                a, b, c = (dt.date(int(y) + 1911, int(m), int(d)) for y, m, d in days[:3])
                rows.append(dict(date=a, code=str(r[2]).strip(), start=pd.Timestamp(b), end=pd.Timestamp(c), mkt=mkt))
    df = pd.DataFrame(rows)
    return df if df.empty else df[df["code"].str.match(STOCK_RE)]


def update_punish(store: Store) -> None:
    """The last two months every day; everything since the autumn of 2013 the first time."""
    have, today = store.load("punish"), dt.date.today()
    whole = have.empty or pd.to_datetime(have["date"]).min() > pd.Timestamp("2014-03-01")
    a, parts = dt.date(2013, 10, 1) if whole else today - dt.timedelta(days=60), []
    while a <= today:
        b = min(today, a + dt.timedelta(days=89))
        parts.append(fetch_punish(a, b))
        a = b + dt.timedelta(days=1)
    df = pd.concat(parts, ignore_index=True)
    store.append("punish", df)
    log.info("disposition list: %d rows read", len(df))


def under_disposition(df: pd.DataFrame, cal: pd.DatetimeIndex, codes: pd.Index) -> pd.DataFrame:
    """True on the days on whose evening it was known that the stock is under disposition in the next session."""
    out = np.zeros((len(cal), len(codes)), bool)
    if not df.empty:
        col = codes.get_indexer(df["code"].astype(str))
        first, last = cal.searchsorted(pd.to_datetime(df["date"])), cal.searchsorted(pd.to_datetime(df["end"]))
        for j, a, b in zip(col, first, last):
            if j >= 0:
                out[a:b, j] = True
    return pd.DataFrame(out, index=cal, columns=codes)


# ---------------------------------------------------------------- universe
def fetch_universe() -> pd.DataFrame:
    rows = []
    for url, mkt in (("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", "TWSE"),
                     ("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", "TPEx")):
        try:
            data = http_json(url) or []
        except Exception as e:
            log.warning("universe %s failed: %s", mkt, e)
            continue
        if data:
            log_fields_once(f"universe-{mkt}", data[0].items())
        for r in data:
            ks = list(r.keys())
            code = r.get(next((k for k in ks if "代號" in k or k == "SecuritiesCompanyCode"), ""), "")
            name = (r.get(next((k for k in ks if "簡稱" in k or k == "CompanyAbbreviation"), ""), "")
                    or r.get(next((k for k in ks if "名稱" in k), ""), ""))
            ind = r.get(next((k for k in ks if "產業" in k or k == "SecuritiesIndustryCode"), ""), "")
            ind = str(ind).strip()
            ind = INDUSTRY.get(ind.zfill(2), ind) if ind.isdigit() else ind
            rows.append(dict(code=str(code).strip(), name=str(name).strip(), industry=ind, mkt=mkt))
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[df["code"].str.match(STOCK_RE)].drop_duplicates("code")
    return df


INDUSTRY = {"01": "水泥", "02": "食品", "03": "塑膠", "04": "紡織纖維", "05": "電機機械", "06": "電器電纜",
            "08": "玻璃陶瓷", "09": "造紙", "10": "鋼鐵", "11": "橡膠", "12": "汽車", "14": "建材營造",
            "15": "航運", "16": "觀光餐旅", "17": "金融保險", "18": "貿易百貨", "19": "綜合", "20": "其他",
            "21": "化學", "22": "生技醫療", "23": "油電燃氣", "24": "半導體", "25": "電腦週邊", "26": "光電",
            "27": "通信網路", "28": "電子零組件", "29": "電子通路", "30": "資訊服務", "31": "其他電子",
            "32": "文化創意", "33": "農業科技", "34": "電子商務", "35": "綠能環保", "36": "數位雲端",
            "37": "運動休閒", "38": "居家生活", "80": "管理股票", "91": "存託憑證"}


def yahoo_symbol(code: str, mkt: str) -> str:
    return f"{code}.TW" if mkt == "TWSE" else f"{code}.TWO"


# ---------------------------------------------------------------- orchestration
DAILY = {
    "inst": fetch_inst,
    "margin": fetch_margin,
    "sbl": fetch_sbl,
    "qfii": fetch_qfii,
    "daytrade": fetch_daytrade,
    "quote": fetch_quote,
    "tpex_ref": fetch_tpex_ref,
}


def update_day(store: Store, d: dt.date, datasets=None, skip_existing=True) -> dict:
    """Fetch every daily dataset for one date. Returns {dataset: rows}."""
    fetched = store.load("_fetchlog")
    seen = set()
    if not fetched.empty:
        fl = fetched.assign(date=pd.to_datetime(fetched["date"]).dt.date)
        # recent days logged with too few rows (partial publication) are fetched again
        med = fl[fl["rows"] > 0].groupby("code")["rows"].median()
        recent = fl["date"] >= dt.date.today() - dt.timedelta(days=7)
        thin = recent & (fl["rows"] > 0) & (fl["rows"] < 0.8 * fl["code"].map(med))
        seen = set(zip(fl.loc[~thin, "date"], fl.loc[~thin, "code"]))
    res, logrows = {}, []
    for name, fn in DAILY.items():
        if datasets and name not in datasets:
            continue
        force = name in os.environ.get("FORCE_DATASETS", "").split(",")
        if skip_existing and not force and (d, name) in seen:
            res[name] = "cached"
            continue
        try:
            df = fn(d)
        except Exception as e:
            log.error("%s %s failed: %s", name, d, e)
            res[name] = f"error: {e}"
            continue
        store.append(name, df)
        res[name] = len(df)
        # A partial day (e.g. TPEx published, TWSE not yet) must be re-fetched on the next run,
        # so recent days with far fewer rows than usual are not marked as done.
        partial = False
        if len(df) > 0 and not fetched.empty and d >= dt.date.today() - dt.timedelta(days=7):
            prev = fetched[(fetched["code"] == name) & (fetched["rows"] > 0)].sort_values("date")["rows"].tail(10)
            if len(prev) >= 3 and len(df) < 0.8 * prev.median():
                partial = True
                res[name] = f"{len(df)} (partial, will retry)"
                log.warning("%s %s: only %d rows vs usual %d - will retry", name, d, len(df), int(prev.median()))
        # 0 rows today may just mean "not published yet": only remember empty days once they are old
        if not partial and (len(df) > 0 or d < dt.date.today() - dt.timedelta(days=3)):
            logrows.append(dict(date=pd.Timestamp(d), code=name, rows=len(df)))
    # remember fetched dates (holidays give 0 rows) so backfills never re-request them
    store.append("_fetchlog", pd.DataFrame(logrows))
    log.info("TW %s -> %s", d, res)
    return res


TAIFEX = "https://www.taifex.com.tw/cht/3/"


def _taifex_rows(path: str, start: dt.date, end: dt.date, product: str) -> list[list[str]]:
    r = http_get(TAIFEX + path, params={"queryStartDate": start.strftime("%Y/%m/%d"),
                                        "queryEndDate": end.strftime("%Y/%m/%d"), "commodityId": product}, retries=3)
    txt = r.content.decode("cp950", errors="replace")
    rows = [ln.split(",") for ln in txt.strip().splitlines()[1:] if ln.count(",") >= 10]
    return rows


def fetch_taifex(start: dt.date, end: dt.date) -> pd.DataFrame:
    """期交所三大法人: foreign net open interest in TAIEX futures (TXF, contracts) and TAIEX options
    (TXO calls / puts, contracts and NT$ thousand). One row per date, code 'TAIEX'."""
    out: dict[str, dict] = {}
    for ln in _taifex_rows("futContractsDateDown", start, end, "TXF"):
        if len(ln) >= 15 and "外資" in ln[2]:
            out.setdefault(ln[0], {})["fut_foreign_oi"] = float(ln[13])
    for ln in _taifex_rows("callsAndPutsDateDown", start, end, "TXO"):
        if len(ln) >= 16 and "外資" in ln[3]:
            side = "call" if ("CALL" in ln[2].upper() or "買權" in ln[2]) else "put"
            out.setdefault(ln[0], {})[f"opt_foreign_{side}_oi"] = float(ln[14])
            out[ln[0]][f"opt_foreign_{side}_amt"] = float(ln[15])
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame([{"date": pd.Timestamp(k.replace("/", "-")), "code": "TAIEX", **v} for k, v in out.items()])
    return df.sort_values("date")


def update_taifex(store: Store, max_months: int = 6) -> None:
    """Fill any month in the last ~3 years that has no data yet (the site rate-limits, so at most
    `max_months` per run, oldest gaps first, with a pause between requests); the current month is
    always refreshed."""
    import time
    have: dict[tuple[int, int], int] = {}
    for d in store.dates("taifex"):
        have[(d.year, d.month)] = have.get((d.year, d.month), 0) + 1
    today = dt.date.today()
    first = (today - dt.timedelta(days=3 * 365)).replace(day=1)
    months, m = [], first
    while m <= today:
        months.append(m)
        m = (m + dt.timedelta(days=32)).replace(day=1)
    cur = (today.year, today.month)
    todo = [m for m in months if (m.year, m.month) != cur and have.get((m.year, m.month), 0) < 12][:max_months]
    todo.append(today.replace(day=1))
    n = 0
    for k, m in enumerate(todo):
        end = min(today, (m + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1))
        if k:
            time.sleep(8)
        try:
            df = fetch_taifex(m, end)
            if not df.empty:
                store.append("taifex", df)
                n += len(df)
        except Exception as e:
            log.warning("taifex %s: %s", m.strftime("%Y-%m"), e)
            if "429" in str(e):
                break
    missing = sum(1 for m in months if (m.year, m.month) != cur and have.get((m.year, m.month), 0) < 12) - len(todo) + 1
    log.info("taifex: %d new days; %d older months still to fill", n, max(0, missing))


def update_weekly_monthly(store: Store) -> None:
    try:
        update_taifex(store)
    except Exception as e:
        log.error("taifex failed: %s", e)
    try:
        today = dt.date.today()
        store.append("exright", fetch_exright(today - dt.timedelta(days=20), today))
    except Exception as e:
        log.error("exright failed: %s", e)
    try:
        update_punish(store)
    except Exception as e:
        log.error("disposition list failed: %s", e)
    try:
        store.append("tdcc", fetch_tdcc())
    except Exception as e:
        log.error("tdcc failed: %s", e)
    try:
        store.append("insider", fetch_insider(), keys=("date", "code"))
    except Exception as e:
        log.error("insider failed: %s", e)
    try:
        update_revenue(store, max_months=24)
    except Exception as e:
        log.error("revenue failed: %s", e)
    uni = fetch_universe()
    if not uni.empty:
        uni["date"] = pd.Timestamp(dt.date.today())
        store.append("universe", uni)


# ================================================================ factors
def build_factors(store: Store, since: str = "2012-01-01"):
    from ..factors import Facts, FactorSet, cap_day, chg, listed, pct_chg, price_context, rsum, streak, trading_context, wide

    s = pd.Timestamp(since)
    price = store.load("price", s)
    quote = store.load("quote", s)
    inst = store.load("inst", s)
    margin = store.load("margin", s)
    sbl = store.load("sbl", s)
    qfii = store.load("qfii", s)
    dtr = store.load("daytrade", s)
    tdcc = store.load("tdcc", s)
    ins = store.load("insider", s)
    uni = store.load("universe")

    totals = {}                                                     # market-level series
    if not inst.empty:
        g = inst.groupby("date")
        totals["外資買賣超(億股)"] = (g["foreign"].sum() + g["foreign_dealer"].sum()) / 1e8
        totals["投信買賣超(億股)"] = g["trust"].sum() / 1e8
    if not margin.empty:
        totals["融資餘額(萬張)"] = margin.groupby("date")["margin_bal"].sum() / 1e4
        totals["融券餘額(萬張)"] = margin.groupby("date")["short_bal"].sum() / 1e4
    if not sbl.empty:
        totals["借券賣出餘額(億股)"] = sbl.groupby("date")["sbl_bal"].sum() / 1e8

    days = set()
    for d in (price, quote, inst):
        if not d.empty:
            days |= set(pd.to_datetime(d["date"].unique()))
    cal = pd.DatetimeIndex(sorted(days))
    codes = set()
    for d in (price, inst, quote):
        if not d.empty:
            codes |= set(d["code"].unique())
    if not uni.empty:
        # keep today's listings, anything with 法人 data, and every common stock that ever had an official
        # close - stocks delisted before 2018 must stay in, or the backtests only see survivors
        codes &= set(uni["code"]) | set(inst["code"].unique() if not inst.empty else []) | \
            {c for c in (quote["code"].unique() if not quote.empty else []) if STOCK_RE.match(str(c))}
    codes = pd.Index(sorted(codes), name="code")

    W = lambda df, col, lim=0, dtype="float32": wide(df, col, cal, codes, lim, dtype)
    exr = store.load("exright", s)
    tref = store.load("tpex_ref", s)
    if not tref.empty:
        # turn TPEx 次日參考價 into ex-rights events: on day t, factor = close(t-1) / next_ref(t-1)
        tr = tref.dropna(subset=["close", "next_ref"]).sort_values(["code", "date"])
        tr = tr[(tr["next_ref"] > 0) & ((tr["close"] / tr["next_ref"] - 1).abs() > 0.001)]
        pos = cal.searchsorted(pd.to_datetime(tr["date"]), side="right")
        tr = tr[pos < len(cal)]
        pos = pos[pos < len(cal)]
        ev = pd.DataFrame({"date": cal[pos], "code": tr["code"].values, "pre_close": tr["close"].values,
                           "ref_price": tr["next_ref"].values, "mkt": "TPEx"})
        exr = pd.concat([exr, ev], ignore_index=True) if not exr.empty else ev
    official = W(quote, "close", 0, "float64")
    px, qual = official_adjusted(official, W(price, "close", 0, "float64"), W(price, "adj_close", 0, "float64"), exr, cal, codes)
    # A price is a close of one of the two exchanges. The other source repeats the last price while a stock is halted and knows
    # stocks from the emerging board; neither can be bought or sold at a close.
    px = px.where(official.notna())
    vol = W(quote, "volume", 0, "float64")
    vol = vol.where(vol.notna(), W(price, "volume", 0, "float64"))
    del price, tref                                                # large tables go as soon as their columns are laid out
    shares = W(qfii, "shares", 260, "float64")
    shares = shares.ffill().bfill()

    f = Facts(("sbl_dtc", "short_margin_ratio", "dealer_net_20"))
    sh = shares.where(shares > 0)
    bps = lambda x: x / sh * 1e4  # basis points of shares outstanding

    # --- 法人
    fo = W(inst, "foreign").fillna(0) + W(inst, "foreign_dealer").fillna(0)
    tr = W(inst, "trust")
    ds = W(inst, "dealer_self", 0, "float64")
    has_inst = W(inst, "inst_total").notna()
    fo = fo.where(has_inst)
    day = (rsum(vol, 20) / 20).shift(1)
    for n in (20, 60):
        f[f"foreign_net_{n}"] = bps(rsum(cap_day(fo, day), n))
        f[f"trust_net_{n}"] = bps(rsum(cap_day(tr, day), n))
    f["dealer_net_20"] = bps(rsum(ds, 20, dtype="float64"))
    f["foreign_streak"] = streak(fo)
    f["trust_streak"] = streak(tr)
    fr = W(qfii, "foreign_ratio", 5)
    f["foreign_ratio"] = fr
    f["foreign_ratio_chg_60"] = chg(fr, 60)

    # --- 信用 (margin balances are in lots of 1000 shares)
    mb = W(margin, "margin_bal", 3, "float64")      # margin is published at night: carry last value
    sb = W(margin, "short_bal", 3, "float64")
    f["margin_ratio"] = mb * 1000 / sh * 100
    f["margin_chg_20"] = pct_chg(mb, 20)
    f["margin_use"] = mb / W(margin, "margin_limit", 3).where(lambda x: x > 0) * 100
    f["short_margin_ratio"] = sb / mb.where(mb > 0) * 100
    # a stock that is not in a list that did come out has no margin trading or cannot be borrowed: nobody is short in it
    at = pd.Series("TWSE", index=codes)
    for d in (uni, quote):
        if not d.empty:
            at.update(d.sort_values("date", kind="stable").drop_duplicates("code", keep="last").set_index("code")["mkt"])
    none = lambda df, x: (listed(df, df["mkt"], at, cal, codes) & x.isna() & official.notna()) if not df.empty else x.isna() & False
    no_margin = none(margin, mb)
    del margin
    zero = lambda m: pd.DataFrame(np.where(m, 0.0, np.nan), index=cal, columns=codes).astype("float32")
    fill = {"short_dtc": zero(no_margin)}
    fill["short_margin_ratio"] = zero(no_margin | ((mb == 0) & (sb == 0))).where(~((mb == 0) & (sb > 0)), np.inf)       # short sellers and not one buyer on margin: no ratio is more extreme

    # --- 借券
    sbl_bal = W(sbl, "sbl_bal", 3, "float64")
    f["sbl_ratio"] = sbl_bal / sh * 100
    fill.update(dict.fromkeys(("sbl_dtc", "sbl_ratio", "sbl_chg_20", "sbl_sell_20"), zero(none(sbl, sbl_bal))))
    f["sbl_sell_20"] = rsum(W(sbl, "sbl_sell"), 20) / rsum(vol, 20).where(lambda x: x > 0) * 100
    del sbl
    f["sbl_chg_20"] = chg(f["sbl_ratio"], 20)
    adv = (rsum(vol, 20, dtype="float64") / 20).where(lambda x: x > 0)
    f["sbl_dtc"] = sbl_bal / adv                         # 借券賣出餘額 / 日均量 = 回補天數
    f["short_dtc"] = sb * 1000 / adv                     # 融券餘額 / 日均量

    # --- 當沖
    f["daytrade_ratio_20"] = rsum(W(dtr, "daytrade_shares"), 20) / rsum(vol, 20).where(lambda x: x > 0) * 100

    # --- 集保 (weekly)
    if not tdcc.empty:
        f.update(holder_factors(tdcc, shares, cal, codes))

    # --- 董監 (monthly)
    if not ins.empty:
        ins = ins[pd.to_datetime(ins["date"]).dt.day == 1]      # valid snapshots are monthly (資料年月)
        # the month's table is published around the 15th-20th of the next month: it counts from the 21st
        ins = ins.assign(date=pd.to_datetime(ins["date"]) + pd.DateOffset(months=1, days=20)).sort_values("date")
        f["insider_pledge_ratio"] = W(ins, "insider_pledge", 70) / W(ins, "insider_shares", 70).where(lambda x: x > 0) * 100

    # --- 法人買超佔成交量, 外資成交比重
    v20, v60 = rsum(vol, 20).where(lambda x: x > 0), rsum(vol, 60).where(lambda x: x > 0)
    big = fo.fillna(0) + tr.fillna(0)
    big = big.where(has_inst)
    f["big_flow_20"] = rsum(big, 20) / v20 * 100
    f["big_flow_60"] = rsum(big, 60) / v60 * 100
    f["foreign_flow_20"] = rsum(fo, 20) / v20 * 100
    f["trust_flow_20"] = rsum(tr, 20) / v20 * 100
    if "foreign_gross" in inst:
        f["foreign_share_20"] = rsum(W(inst, "foreign_gross"), 20) / (2 * v20) * 100

    # --- 月營收
    rev = store.load("revenue")
    if not rev.empty:
        f.update(revenue_factors(rev, W))

    del inst, dtr
    # --- 價格背景
    f.update(price_context(px, vol, shares))

    # shown and ranked: price of NT$10 or more and an average of NT$10m a day (the rule itself asks for more)
    # Closes of the two exchanges only. A stock that still trades on the emerging board has none: it cannot be bought at a closing
    # price, and standing in with the adjusted price of another source would change with every later dividend.
    qc = W(quote, "close", 5)
    liquid = (rsum(qc * vol, 20) / 20 >= 10_000_000) & (qc >= 10)

    meta = pd.DataFrame(index=codes)
    if not uni.empty:
        u = uni.sort_values("date", kind="stable").drop_duplicates("code", keep="last").set_index("code")
        meta = meta.join(u[["name", "industry", "mkt"]])
    if not quote.empty:
        qn = quote.sort_values("date", kind="stable").drop_duplicates("code", keep="last").set_index("code")
        meta["name"] = meta.get("name", pd.Series(dtype=str)).fillna(qn["name"]) if "name" in meta else qn["name"]
        meta["mkt"] = meta["mkt"].fillna(qn["mkt"]) if "mkt" in meta else qn["mkt"]

    # market-level series
    ms = {}
    tx = store.load("taifex", s)
    if not tx.empty:
        tx = tx.assign(date=pd.to_datetime(tx["date"])).set_index("date").sort_index()
        if "fut_foreign_oi" in tx:
            ms["外資台指期淨未平倉(口)"] = tx["fut_foreign_oi"]
        if {"opt_foreign_call_amt", "opt_foreign_put_amt"} <= set(tx.columns):
            ms["外資選擇權淨未平倉(億元)"] = (tx["opt_foreign_call_amt"] - tx["opt_foreign_put_amt"]) / 1e5
    ms.update(totals)

    qual += foreign_flow_check(W(qfii, "foreign_shares", 0), fo, sh)
    fs_ = FactorSet(MARKET, cal, codes, f, px, meta, liquid, ms)
    fs_.quality = qual
    close = qc
    fs_.raw = trading_context(px, vol, close)
    fs_.raw["age"] = official.notna().cumsum()                      # sessions since the listing on one of the two exchanges
    fs_.raw.update({f"fill_{k}": v for k, v in fill.items()})
    fs_.raw["mcap"] = (close * sh).astype("float64")
    fs_.raw["traded"] = W(quote, "close").iloc[-300:]                 # closes as traded, to see what a holder was paid
    fs_.raw["trust_amt"] = (tr * close).astype("float32")           # 投信當日買賣超金額
    fs_.raw["punish"] = under_disposition(store.load("punish"), cal, codes)
    return fs_


def official_adjusted(C, yc, ya, exr, cal, codes):
    """Dividend/split-adjusted prices built from OFFICIAL exchange closes.

    Daily return = official close / previous official close, times the official ex-rights factor
    (除權息前收盤價 / 參考價) on ex-dates. Where no official event exists but Yahoo's adjustment
    changes (e.g. capital reductions, TPEx history), Yahoo's factor is used. Before official quotes
    start, Yahoo's adjusted returns fill the gap. Prices are scaled to today's official close.
    Returns (adjusted prices, quality checks).
    """
    checks = []
    F = pd.DataFrame(1.0, index=cal, columns=codes)
    n_off = 0
    if exr is not None and not exr.empty:
        e = exr.drop_duplicates(["date", "code"], keep="last")
        e = e[e["code"].isin(codes) & e["date"].isin(cal)]
        for r in e.itertuples():
            F.at[r.date, r.code] = r.pre_close / r.ref_price
        n_off = len(e)
    yk = (ya / yc)                                   # Yahoo cumulative adjustment ratio
    yf = (yk / yk.shift(1))                          # Yahoo per-day adjustment factor
    use_y = (F == 1.0) & ((yf - 1).abs() > 0.005)    # events Yahoo knows that the official table lacks
    F = F.where(~use_y, yf)
    # official vs Yahoo factor on official ex-dates
    both = (F != 1.0) & ~use_y & yf.notna()
    if both.values.any():
        diff = ((((F / yf) - 1).abs() > 0.01) & both).values.sum()
        dm = ((((F / yf) - 1).abs() > 0.01) & both).stack()
        ex = ", ".join(f"{c} {d.date()}" for d, c in dm[dm].index[-5:])
        checks.append(dict(name="除權息調整：官方參考價 vs Yahoo", ok=True,
                           detail=f"官方除權息事件 {int(both.values.sum())} 筆，與 Yahoo 調整差異超過 1% 的有 {int(diff)} 筆"
                                  + (f"（如 {ex}）；一律採用官方參考價" if diff else "")))
    ro = (C / C.shift(1)) * F
    have = C.notna() | ya.notna()
    # After days without a close (a halt, or a day the other source lacks too) the last known price counts, or the move over those
    # days would be lost. Over a halt only the other source carries the price: fewer shares change it without a trade.
    last_y = ya.where(ya.notna(), np.where(have, np.inf, np.nan)).ffill().shift(1)      # of the last day with any price; inf = not from this source
    ry = (ya / last_y).where(last_y < np.inf)
    G = np.log(F).cumsum()
    Gc = G.where(C.notna()).ffill().shift(1)
    rc = C / C.ffill().shift(1) * np.exp(G - Gc)
    r = ro.where(ro.notna(), ry).where(lambda x: x.notna(), rc)
    idx = r.fillna(1.0).where(have.cumsum() > 0).cumprod()
    idx = idx.where(have)
    last_px = C.ffill().iloc[-1].fillna(yc.ffill().iloc[-1])
    px = (idx / idx.ffill().iloc[-1] * last_px)
    # jumps beyond the ±10% daily limit (after adjustment) usually mean bad data or a missing event
    # New listings (first 5 trading days) and resumptions after capital reduction have no price limit.
    traded = C.notna().astype(int)
    age = traded.cumsum()
    gap = traded.rolling(6, min_periods=1).sum() < 6          # a halt in the last 5 days (e.g. 減資停止買賣)
    nolimit = (age <= 5) | gap
    jump = (((ro > 1.105) | (ro < 0.895)) & ~nolimit).iloc[-60:]
    nj = int(jump.values.sum())
    js = jump.stack()
    ex = ", ".join(f"{c} {d.date()} {ro.at[d, c] - 1:+.0%}" for d, c in js[js].index[-6:])
    checks.append(dict(name="漲跌幅合理性（官方收盤，近 60 日）", ok=nj <= 5,
                       detail=f"排除新上市前 5 日與停止買賣後恢復交易，還原後單日漲跌超過 ±10.5% 的有 {nj} 筆"
                              + (f"（如 {ex}）" if nj else "")))
    # official vs Yahoo closes, last 20 days
    rec = (C.iloc[-20:], yc.iloc[-20:])
    both_px = rec[0].notna() & rec[1].notna()
    if both_px.values.any():
        mism = ((((rec[0] - rec[1]).abs() / rec[0]) > 0.01) & both_px)
        rate = float(mism.values.sum()) / both_px.values.sum()
        checks.append(dict(name="收盤價：證交所/櫃買 vs Yahoo（近 20 日）", ok=rate < 0.01,
                           detail=f"比對 {int(both_px.values.sum())} 筆，差異超過 1% 的比例 {rate:.2%}；模型一律使用官方收盤價"))
    checks.append(dict(name="除權息資料來源", ok=True,
                       detail=f"官方除權息事件 {n_off} 筆；官方表未列、改用 Yahoo 調整的事件 {int(use_y.values.sum())} 筆"))
    return px, checks


def foreign_flow_check(fshares, fo, sh):
    """外資持股變化應與外資(含外資自營商)買賣超大致相同。"""
    d_hold = (fshares - fshares.shift(1)).iloc[-20:]
    flow = fo.iloc[-20:]
    ok = d_hold.notna() & flow.notna() & (flow != 0)
    if not ok.values.any():
        return []
    tol = (sh.iloc[-20:] * 0.001).clip(lower=2000)       # 0.1% of shares or 2 lots
    match = (((d_hold - flow).abs() <= tol) & ok)
    rate = float(match.values.sum()) / ok.values.sum()
    return [dict(name="外資持股變化 vs 外資買賣超（近 20 日）", ok=rate >= 0.85,
                 detail=f"比對 {int(ok.values.sum())} 筆，一致比例 {rate:.1%}（容許股本 0.1%；除權、轉換公司債等會造成少量差異）")]


# ================================================================ market interface
def symbols(store: Store) -> dict[str, str]:
    uni = store.load("universe")
    if uni.empty:
        q = store.load("quote")
        uni = q.drop_duplicates("code", keep="last")[["code", "mkt"]] if not q.empty else uni
    return {r.code: yahoo_symbol(r.code, r.mkt) for r in uni.drop_duplicates("code", keep="last").itertuples()}


def daily(store: Store, d: dt.date) -> dict:
    """Run after the evening publication (margin ~21:30 TPE). Also heals the last few days."""
    res = {}
    for back in range(6, -1, -1):
        dd = d - dt.timedelta(days=back)
        if dd.weekday() < 5:
            res[str(dd)] = update_day(store, dd)
    update_weekly_monthly(store)
    try:
        res["tdcc_history"] = backfill_tdcc(store)
    except Exception as e:
        log.error("tdcc history failed: %s", type(e).__name__)
    return res


def backfill_day(store: Store, d: dt.date) -> dict:
    res = update_day(store, d)
    # official ex-rights history, one request per calendar month
    first = d.replace(day=1)
    if d.weekday() < 5 and d - first < dt.timedelta(days=7) and \
            not any(x.year == d.year and x.month == d.month for x in store.dates("_exright_months")):
        nxt = (first + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
        try:
            store.append("exright", fetch_exright(first, nxt))
            store.append("_exright_months", pd.DataFrame([dict(date=pd.Timestamp(first), code="done")]))
        except Exception as e:
            log.warning("exright %s: %s", first, e)
    return res
FRESHNESS_DATASETS = ["quote", "inst", "margin", "sbl", "qfii", "revenue", "daytrade", "tdcc", "punish", "insider", "exright", "tpex_ref"]


SOURCES = {
    "price": ("證交所／櫃買中心官方收盤價＋官方除權息參考價（Yahoo 只用於補缺與交叉比對）", True),
    "quote": ("證交所 MI_INDEX／櫃買中心每日收盤行情", True),
    "inst": ("證交所 T86／櫃買中心三大法人買賣明細", True),
    "margin": ("證交所 MI_MARGN／櫃買中心融資融券餘額", True),
    "sbl": ("證交所 TWT93U／櫃買中心借券賣出餘額", True),
    "qfii": ("證交所 MI_QFIIS／櫃買中心外資持股", True),
    "revenue": ("公開資訊觀測站 每月營業收入", True),
    "daytrade": ("證交所 TWTB4U 當日沖銷", True),
    "tdcc": ("集保結算所 股權分散表（開放資料 1-5）", True),
    "punish": ("證交所／櫃買中心 處置有價證券公告", True),
    "insider": ("證交所／櫃買中心 OpenAPI 董監持股與質押（公開資訊觀測站）", True),
    "exright": ("證交所 TWT49U 除權除息計算結果", True),
    "tpex_ref": ("櫃買中心每日收盤行情的「次日參考價」（上櫃除權息、減資調整）", True),
    "taifex": ("期交所 三大法人 台指期／台指選擇權未平倉（大盤環境）", True),
}
