"""China A-shares (Shanghai + Shenzhen) via AKShare (East Money / exchange sites).

  margin   融资融券明细 per stock, daily (SSE + SZSE)            backfillable by date
  lhb      龙虎榜 机构买卖每日统计                                   backfillable by range
  gdhs     股东户数 (latest disclosure per stock)                    periodic
  ggcg     高管/大股东 增减持                                        periodic (history included)
"""
from __future__ import annotations

import datetime as dt
import re
import time
import unicodedata

import pandas as pd

from ..common import log, log_fields_once, ymd
from ..store import Store

MARKET = "cn"
TZ = 8
CODE_RE = re.compile(r"^(60|68|00|30)\d{4}$")


def _ak():
    import akshare as ak
    return ak


def _pick(df: pd.DataFrame, *keys: str, exclude: tuple = ()) -> str | None:
    return next((c for c in df.columns if all(k in c for k in keys) and not any(e in c for e in exclude)), None)


def _norm_code(s: pd.Series) -> pd.Series:
    return s.astype(str).str.extract(r"(\d{6})")[0]


def _ask(fn: str, d: dt.date, tries: int = 3, wait: float = 3.0) -> pd.DataFrame | None:
    """One exchange's file of a day. Shenzhen's site does not answer the first request of a run, so an empty answer is asked for again."""
    for i in range(tries):
        try:
            df = getattr(_ak(), fn)(date=ymd(d))
            if df is not None and not df.empty:
                return df
        except Exception as e:
            log.debug("%s %s: %s", fn, d, e)
        if i < tries - 1:
            time.sleep(wait)
    return None


def fetch_margin(d: dt.date) -> pd.DataFrame:
    out = []
    for fn, ex in (("stock_margin_detail_sse", "SSE"), ("stock_margin_detail_szse", "SZSE")):
        df = _ask(fn, d)
        if df is None:
            continue
        log_fields_once(fn, df.columns)
        out.append(pd.DataFrame({
            "code": _norm_code(df[_pick(df, "代码")]),
            "margin_bal": pd.to_numeric(df[_pick(df, "融资余额")], errors="coerce"),
            "margin_buy": pd.to_numeric(df[_pick(df, "融资买入额")], errors="coerce"),
            "short_qty": pd.to_numeric(df[_pick(df, "融券余量")], errors="coerce"),
        }))
    if not out:
        return pd.DataFrame()
    df = pd.concat(out)
    df = df[df["code"].fillna("").str.match(CODE_RE)]
    df["date"] = pd.Timestamp(d)
    return df


def fetch_lhb(start: dt.date, end: dt.date) -> pd.DataFrame:
    try:
        df = _ak().stock_lhb_jgmmtj_em(start_date=ymd(start), end_date=ymd(end))
    except Exception as e:
        log.warning("lhb %s-%s: %s", start, end, e)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    log_fields_once("lhb", df.columns)
    out = pd.DataFrame({"code": _norm_code(df[_pick(df, "代码")]),
                        "date": pd.to_datetime(df[_pick(df, "日期")], errors="coerce"),
                        "lhb_inst_net": pd.to_numeric(df[_pick(df, "机构", "净买", exclude=("占",))] if _pick(df, "机构", "净买", exclude=("占",)) else df[_pick(df, "净额")], errors="coerce")})
    out = out.dropna(subset=["date"])
    return out.groupby(["date", "code"], as_index=False)["lhb_inst_net"].sum()


def _gdhs_frame(df: pd.DataFrame) -> pd.DataFrame:
    """date = the day the holders were counted; ann = the day the company published it."""
    c_date = _pick(df, "统计截止日", "本次") or _pick(df, "统计截止日") or _pick(df, "截止日")
    c_ann = _pick(df, "公告日")
    out = pd.DataFrame({"code": _norm_code(df[_pick(df, "代码")]),
                        "holders": pd.to_numeric(df[_pick(df, "股东户数", "本次")], errors="coerce"),
                        "holders_chg_pct": pd.to_numeric(df[_pick(df, "增减比例")], errors="coerce"),
                        "date": pd.to_datetime(df[c_date], errors="coerce"),
                        "ann": pd.to_datetime(df[c_ann], errors="coerce") if c_ann else pd.NaT})
    return out.dropna(subset=["date"])


def fetch_gdhs() -> pd.DataFrame:
    df = _ak().stock_zh_a_gdhs(symbol="最新")
    log_fields_once("gdhs", df.columns)
    return _gdhs_frame(df)


def gdhs_public(gd: pd.DataFrame) -> pd.Series:
    """The day a holder count became public: the announcement date when known, otherwise the legal deadline of the
    report it belongs to (Q1 by 4/30, half-year by 8/31, Q3 by 10/31, annual by 4/30); other counts +20 days."""
    d = pd.to_datetime(gd["date"])
    late = d + pd.Timedelta(days=20)
    y, md = d.dt.year, d.dt.month * 100 + d.dt.day
    for key, add, mm, dd in ((331, 0, 4, 30), (630, 0, 8, 31), (930, 0, 10, 31), (1231, 1, 4, 30)):
        hit = md == key
        late = late.where(~hit, pd.to_datetime(dict(year=y + add, month=mm, day=dd)))
    if "ann" in gd:
        a = pd.to_datetime(gd["ann"])
        late = a.where(a.notna() & (a >= d), late)
    return late


def newest_count(gd: pd.DataFrame) -> pd.DataFrame:
    """Dated by the day they were public, newest count last. Annual and first-quarter counts share one deadline (4/30): the later
    count is the one that is known then. A count that is published after a newer one tells nothing new."""
    gd = gd.assign(count=pd.to_datetime(gd["date"]), date=gdhs_public(gd)).sort_values(["date", "count"], kind="stable")
    return gd[gd["count"] >= gd.groupby("code")["count"].cummax()]


def fetch_ggcg() -> pd.DataFrame:
    df = _ak().stock_ggcg_em(symbol="全部")
    log_fields_once("ggcg", df.columns)
    c_dir = _pick(df, "增减")
    c_date = _pick(df, "公告日") or _pick(df, "变动截止日") or _pick(df, "日期")
    c_pct = _pick(df, "占总股本比例") or _pick(df, "占流通股比例")
    out = pd.DataFrame({"code": _norm_code(df[_pick(df, "代码")]),
                        "date": pd.to_datetime(df[c_date], errors="coerce"),
                        "sign": df[c_dir].astype(str).map(lambda x: 1 if "增" in x else -1),
                        "pct": pd.to_numeric(df[c_pct], errors="coerce") if c_pct else 0.0})
    out["holder_net_pct"] = out["sign"] * out["pct"].fillna(0)
    out = out.dropna(subset=["date"])
    return out.groupby(["date", "code"], as_index=False)["holder_net_pct"].sum()


def fetch_north(d: dt.date | None = None) -> pd.DataFrame:
    """Northbound (陆股通) holdings per A-share, from HKEXnews (t=sh Shanghai, t=sz Shenzhen).
    With `d`, asks the page's search form for that past date (about one year is kept)."""
    import io as _io
    import requests
    from ..common import http_get, num
    frames = []
    for t in ("sh", "sz"):
        url = f"https://www3.hkexnews.hk/sdw/search/mutualmarket_c.aspx?t={t}"
        try:
            html = http_get(url, retries=2).text
            if d is not None:
                form = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]*value="([^"]*)"', html))
                form.update({"txtShareholdingDate": d.strftime("%Y/%m/%d"), "btnSearch": "搜尋"})
                html = requests.post(url, data=form, headers={"User-Agent": "Mozilla/5.0"}, timeout=60).text
            tb = max(pd.read_html(_io.StringIO(html)), key=len)
        except Exception as e:
            log.warning("north %s: %s", t, e)
            continue
        tb.columns = [re.sub(r"\s+", "", str(c)) for c in tb.columns]
        tb = tb.apply(lambda col: col.astype(str).str.split(":").str[-1].str.strip())
        m = re.search(r"(\d{4}/\d{2}/\d{2})", html)
        if d is not None and (not m or pd.Timestamp(m.group(1)).date() != d):
            continue                                   # holiday: the page shows another date
        c_pct = next((c for c in tb.columns if "%" in c or "百分比" in c), None)
        c_sh = next((c for c in tb.columns if "持股量" in c), None)
        code = tb[tb.columns[0]].astype(str).str.extract(r"(\d{5})")[0]
        # HKEX codes: SSE 9xxxx (90000→600000, 91318→601318, 98xxx→688xxx);
        #             SZSE 7xxxx (70001→000001, 72xxx→002xxx, 77xxx→300xxx, 78xxx→301xxx)
        def to_a(c):
            if not isinstance(c, str) or len(c) != 5:
                return None
            r = c[1:]
            if t == "sh" and c[0] == "9":
                return ("68" if r[0] == "8" else "60") + r
            if t == "sz" and c[0] == "7":
                return {"7": "300" + r[1:], "8": "301" + r[1:]}.get(r[0], "00" + r)
            return None
        frames.append(pd.DataFrame({"code": code.map(to_a), "north_shares": tb[c_sh].map(num) if c_sh else None,
                                    "north_pct": tb[c_pct].map(num) if c_pct else None,
                                    "date": pd.Timestamp(m.group(1)) if m else pd.Timestamp.today().normalize()}))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    log.info("north sample codes: %s", df["code"].head(5).tolist())
    return df[df["code"].fillna("").str.match(CODE_RE)]


def fetch_universe() -> pd.DataFrame:
    try:
        df = _ak().stock_info_a_code_name()          # exchange lists (SSE/SZSE/BSE)
    except Exception as e:
        log.warning("stock_info_a_code_name failed (%s); trying East Money", e)
        df = _ak().stock_zh_a_spot_em()
    log_fields_once("cn-universe", df.columns)
    out = pd.DataFrame({"code": _norm_code(df[_pick(df, "code") or _pick(df, "代码")]),
                        "name": df[_pick(df, "name") or _pick(df, "名称")].astype(str)
                                .map(lambda x: re.sub(r"\s+", "", unicodedata.normalize("NFKC", x)))})   # "万  科Ａ" -> "万科A"
    out = out[out["code"].fillna("").str.match(CODE_RE)]
    out["mkt"] = out["code"].map(lambda c: "SSE" if c.startswith("6") else "SZSE")
    out["industry"] = ""
    return out


# 證監會行業分類 -> short names in traditional Chinese
INDUSTRY = dict(x.split(" ") for x in (
    "A01 農業,A02 林業,A03 畜牧業,A04 漁業,A05 農業服務,B06 煤炭,B07 石油天然氣,B08 黑色金屬礦,B09 有色金屬礦,B10 非金屬礦,B11 採礦服務,C13 農產加工,C14 食品,"
    "C15 酒與飲料,C17 紡織,C18 服裝,C19 皮革製鞋,C20 木材加工,C21 家具,C22 造紙,C23 印刷,C24 文教用品,C25 石油加工,C26 化學原料,C27 醫藥,C28 化學纖維,C29 橡膠塑料,"
    "C30 建材,C31 鋼鐵,C32 有色金屬,C33 金屬製品,C34 通用設備,C35 專用設備,C36 汽車,C37 鐵路船舶航太,C38 電氣機械,C39 電子通信設備,C40 儀器儀表,C41 其他製造,"
    "C42 廢棄物利用,C43 設備維修,D44 電力,D45 燃氣,D46 水務,E47 房屋建築,E48 土木工程,E49 建築安裝,E50 建築裝飾,F51 批發,F52 零售,G53 鐵路,G54 公路,G55 水運,"
    "G56 航空,G57 管道運輸,G58 裝卸代理,G59 倉儲,G60 郵政快遞,H61 住宿,H62 餐飲,I63 電信廣播,I64 網路服務,I65 軟體與資訊服務,J66 銀行,J67 證券,J68 保險,J69 其他金融,"
    "K70 房地產,L71 租賃,L72 商務服務,M73 研發服務,M74 專業技術服務,M75 科技推廣,N76 水利,N77 環保,N78 公共設施,O79 居民服務,O80 維修服務,O81 其他服務,P82 教育,"
    "P83 教育,Q83 醫療服務,Q84 醫療服務,R85 新聞出版,R86 影視,R87 文化藝術,R88 體育,R89 娛樂,S90 綜合").split(","))


def fetch_industry() -> pd.DataFrame:
    import baostock as bs
    bs.login()
    rs, rows = bs.query_stock_industry(), []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    f = list(rs.fields)
    bs.logout()
    log_fields_once("baostock-industry", f)
    x = pd.DataFrame(rows, columns=f)
    out = pd.DataFrame({"code": _norm_code(x["code"]), "industry": x["industry"].str[:3].map(INDUSTRY).fillna("")})
    return out[out["code"].fillna("").str.match(CODE_RE) & (out["industry"] != "")]


def margin_done(store: Store) -> set:
    """Dates where BOTH exchanges' margin detail is stored (a day with only SSE is re-fetched)."""
    m = store.load("margin")
    if m.empty:
        return set()
    ex = m["code"].str[0].map(lambda c: "SSE" if c == "6" else "SZSE")
    g = m.assign(ex=ex).groupby("date")["ex"].nunique()
    return set(pd.to_datetime(g[g == 2].index).date)


def daily(store: Store, d: dt.date) -> dict:
    res = {}
    done, sessions = margin_done(store), set(store.dates("price"))
    for back in range(90, -1, -1):              # also the older days that still lack one of the exchanges
        dd = d - dt.timedelta(days=back)
        if dd.weekday() < 5 and dd not in done and (back <= 6 or dd in sessions):
            m = fetch_margin(dd)
            store.append("margin", m)
            res[f"margin {dd}"] = len(m)
    jobs = [("north", fetch_north), ("lhb", lambda: fetch_lhb(d - dt.timedelta(days=7), d)), ("gdhs", fetch_gdhs)]
    if str(store.load_meta("ggcg_at") or "") < str(d - dt.timedelta(days=6)):          # the whole history, 15 minutes: once a week
        jobs.append(("ggcg", fetch_ggcg))
    for name, fn in jobs:
        try:
            df = fn()
            store.append(name, df)
            res[name] = len(df)
            if name == "ggcg" and len(df):
                store.save_meta("ggcg_at", str(d))
        except Exception as e:
            log.error("cn %s failed: %s", name, type(e).__name__)
    try:
        uni = fetch_universe()
        uni["date"] = pd.Timestamp(d)
        store.append("universe", uni)
    except Exception as e:
        log.error("cn universe: %s", type(e).__name__)
    have = store.dates("industry")
    if not have or (d - max(have)).days >= 28:
        try:
            ind = fetch_industry()
            store.append("industry", ind.assign(date=pd.Timestamp(d)))
            res["industry"] = len(ind)
        except Exception as e:
            log.error("cn industry: %s", type(e).__name__)
    return res


def backfill_day(store: Store, d: dt.date) -> dict:
    res = {}
    nb_ = store.load("north")
    good = set(pd.to_datetime(nb_.loc[nb_["north_pct"].notna(), "date"]).dt.date) if not nb_.empty else set()
    if d >= dt.date.today() - dt.timedelta(days=360) and d not in good:
        nb = fetch_north(d)
        store.append("north", nb)
        res["north"] = len(nb)
    if d not in margin_done(store):
        m = fetch_margin(d)
        store.append("margin", m)
        res["margin"] = len(m)
    if d.weekday() == 4:   # one LHB call per week
        store.append("lhb", fetch_lhb(d - dt.timedelta(days=6), d))
    if d.month in (1, 4, 7, 10) and d.day <= 7 and d.weekday() == 0:
        q = (pd.Timestamp(d) - pd.DateOffset(days=10)) + pd.offsets.QuarterEnd(0)
        try:
            store.append("gdhs", _gdhs_frame(_ak().stock_zh_a_gdhs(symbol=q.strftime("%Y%m%d"))))
        except Exception as e:
            log.warning("gdhs %s: %s", q, e)
    return res


# ---------------------------------------------------------------- delisted stocks (survivorship bias)
DELISTED_META = "delisted_tried"
DELISTED_PER_RUN = 400


def fetch_delisted() -> pd.DataFrame:
    """Official lists of terminated listings from SSE and SZSE: code, name, delisting date."""
    ak, out = _ak(), []
    for fn, kw, c_code, c_name, c_date in (("stock_info_sh_delist", {"symbol": "全部"}, "公司代码", "公司简称", "暂停上市日期"),
                                           ("stock_info_sz_delist", {"symbol": "终止上市公司"}, "证券代码", "证券简称", "终止上市日期")):
        try:
            df = getattr(ak, fn)(**kw)
            log_fields_once(f"cn-{fn}", df.columns)
            out.append(pd.DataFrame({"code": _norm_code(df[c_code]), "name": df[c_name].astype(str),
                                     "date": pd.to_datetime(df[c_date], errors="coerce")}))
        except Exception as e:
            log.warning("cn %s failed: %s", fn, e)
    if not out:
        return pd.DataFrame(columns=["code", "name", "date"])
    df = pd.concat(out, ignore_index=True).dropna(subset=["code", "date"])
    return df[df["code"].str.match(CODE_RE)].drop_duplicates("code", keep="last")


class _Baostock:
    """Baostock (free, keeps delisted A-shares). East Money and Sina refuse requests from GitHub's servers."""
    def __init__(self):
        self.bs = None
        try:
            import baostock as bs
            if bs.login().error_code == "0":
                self.bs = bs
        except Exception as e:
            log.warning("baostock unavailable: %s", type(e).__name__)

    def hist(self, code: str, adjust: str) -> pd.DataFrame:
        if self.bs is None:
            return pd.DataFrame()
        sym = ("sh." if code.startswith("6") else "sz.") + code
        try:
            rs = self.bs.query_history_k_data_plus(sym, "date,close,volume", start_date="2013-01-01",
                                                   end_date=dt.date.today().isoformat(), frequency="d",
                                                   adjustflag="1" if adjust == "hfq" else "3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
        except Exception as e:
            log.warning("baostock history failed: %s", type(e).__name__)
            return pd.DataFrame()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["date", "close", "volume"])
        return pd.DataFrame({"date": pd.to_datetime(df["date"]), "close": pd.to_numeric(df["close"], errors="coerce"),
                             "volume": pd.to_numeric(df["volume"], errors="coerce")})        # shares

    def close(self):
        if self.bs is not None:
            try:
                self.bs.logout()
            except Exception:
                pass


def _hist(code: str, adjust: str, bsq: "_Baostock | None" = None) -> pd.DataFrame:
    if bsq is not None:
        df = bsq.hist(code, adjust)
        if not df.empty and df["close"].notna().sum() > 20:
            return df
    ak = _ak()
    try:
        df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date="20130101", end_date="20991231", adjust=adjust)
    except Exception as e:
        log.warning("cn delisted history (east money) failed: %s", type(e).__name__)
        df = pd.DataFrame()
    if df is None or df.empty:
        try:     # Sina keeps delisted symbols too
            sd = ak.stock_zh_a_daily(symbol=("sh" if code.startswith("6") else "sz") + code, adjust=adjust)
            return pd.DataFrame({"date": pd.to_datetime(sd["date"]), "close": pd.to_numeric(sd["close"], errors="coerce"),
                                 "volume": pd.to_numeric(sd["volume"], errors="coerce")})
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame({"date": pd.to_datetime(df["日期"]), "close": pd.to_numeric(df["收盘"], errors="coerce"),
                         "volume": pd.to_numeric(df["成交量"], errors="coerce") * 100})     # 手 -> shares


MAX_ATTEMPTS = 3


def delisted_prices(store: Store) -> None:
    """Yahoo only serves stocks that still trade, so delisted A-shares had no price at all and dropped out
    of every backtest. Fill them in a few at a time from the exchanges' official delisting lists."""
    import time
    dl = fetch_delisted()
    if dl.empty:
        return
    dl = dl[dl["date"] >= pd.Timestamp("2014-01-01")]
    store.append("delisted", dl, keys=("date", "code"))
    have = set(store.load("price")["code"].unique())
    meta = store.load_meta(DELISTED_META) or {}
    tries = {c: 1 for c in meta} if isinstance(meta, list) else dict(meta)     # old format: plain list
    todo = [c for c in dl["code"] if c not in have and tries.get(c, 0) < MAX_ATTEMPTS][:DELISTED_PER_RUN]
    log.info("cn delisted: %d listed since 2014, %d without prices, fetching %d now", len(dl),
             sum(1 for c in dl["code"] if c not in have), len(todo))
    if not todo:
        return
    bsq = _Baostock()
    rows = []
    try:
        for c in todo:
            raw, adj = _hist(c, "", bsq), _hist(c, "hfq", bsq)
            tries[c] = tries.get(c, 0) + 1
            if raw.empty or adj.empty:
                continue
            m = raw.merge(adj[["date", "close"]].rename(columns={"close": "adj_close"}), on="date", how="inner")
            m["code"] = c
            m = m[(m["volume"].fillna(0) > 0)]           # suspended days carry the old close with no trades
            rows.append(m[["date", "code", "adj_close", "close", "volume"]].dropna(subset=["close", "adj_close"]))
            time.sleep(0.3)
    finally:
        bsq.close()
    if rows:
        df = pd.concat(rows, ignore_index=True)
        store.append("price", df)
        log.info("cn delisted: added prices for %d stocks (%d rows)", df["code"].nunique(), len(df))
    store.save_meta(DELISTED_META, tries)


def symbols(store: Store) -> dict[str, str]:
    u = store.load("universe")
    if u.empty:
        return {}
    return {c: f"{c}.SS" if c.startswith("6") else f"{c}.SZ" for c in u.drop_duplicates("code", keep="last")["code"]}


# ================================================================ factors
def build_factors(store: Store, since: str = "2014-01-01"):
    from ..factors import FactorSet, listed, pct_chg, price_context, rsum, since_start, snap, trading_context, wide, with_trade
    from ..prices import traded_close

    s = pd.Timestamp(since)
    price, mg, lhb, gd, gg = (store.load(x, s) for x in ("price", "margin", "lhb", "gdhs", "ggcg"))
    nb = store.load("north", s)
    uni = store.load("universe")
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(price["date"].unique())))
    codes = pd.Index(sorted(set(price["code"].unique())), name="code")
    W = lambda df, col, lim=0, dtype="float32": wide(df, col, cal, codes, lim, dtype)
    px, vol, close = W(price, "adj_close", 0, "float64"), W(price, "volume"), W(price, "close")
    px = with_trade(px, close, vol)
    amount = close * vol
    f, known = {}, None
    if not mg.empty:
        M = lambda col: W(mg, col, 3, "float64").shift(1)      # exchanges publish margin the next morning: in the evening the day before is known
        mb = M("margin_bal")
        side = lambda c: pd.Index(c).str[0].map(lambda x: "SSE" if x == "6" else "SZSE")
        known = listed(mg, side(mg["code"]), side(codes), cal, codes).shift(1, fill_value=False)
        f["margin_amt_ratio"] = mb / (rsum(amount, 20) / 20).where(lambda x: x > 0)    # 融资余额/日均成交额
        f["margin_chg_20"] = pct_chg(mb, 20)
        f["margin_chg_5"] = pct_chg(mb, 5)
        f["short_qty_chg_20"] = pct_chg(M("short_qty"), 20)
        f["short_dtc"] = M("short_qty") / (rsum(vol, 20) / 20).where(lambda x: x > 0)   # 融券余量/日均量
    if not nb.empty:
        f["north_pct"] = W(nb, "north_pct", 5)
    if not lhb.empty:
        f["lhb_inst_60"] = rsum(since_start(W(lhb, "lhb_inst_net").fillna(0), lhb), 60, 0) / (rsum(amount, 60) / 60).where(lambda x: x > 0)
    if not gd.empty:                                      # counts from the day it was published, not the count date
        f["holders_chg_q"] = W(newest_count(gd.dropna(subset=["holders_chg_pct"])), "holders_chg_pct", 130)
    if not gg.empty:
        f["insider_net_chg"] = snap(rsum(since_start(W(gg, "holder_net_pct", 0, "float64").fillna(0), gg), 126, 0, "float64")).astype("float32")
    f.update(price_context(px, vol, None))
    liquid = (rsum(amount, 20) / 20 >= 30_000_000) & px.notna()
    u = uni.sort_values("date", kind="stable").drop_duplicates("code", keep="last").set_index("code") if not uni.empty else pd.DataFrame()
    meta = u.reindex(codes)[["name", "industry", "mkt"]] if not u.empty else pd.DataFrame(index=codes)
    ind = store.load("industry")
    if not ind.empty:
        meta["industry"] = ind.sort_values("date", kind="stable").drop_duplicates("code", keep="last").set_index("code")["industry"].reindex(codes)
    dl = store.load("delisted")
    if not dl.empty and "name" in meta:                 # delisted stocks are not in today's list: name them
        nm = dl.drop_duplicates("code", keep="last").set_index("code")["name"]
        miss = meta["name"].isna() & meta.index.isin(nm.index)
        meta.loc[miss, "name"] = nm.reindex(meta.index[miss]).values + "（已下市）"
        meta.loc[miss, "mkt"] = [("SSE" if c.startswith("6") else "SZSE") for c in meta.index[miss]]
        meta["industry"] = meta["industry"].fillna("")
    ms = {}
    if not mg.empty:
        ms["融資餘額(億人民幣)"] = mg.groupby("date")["margin_bal"].sum() / 1e8
    fs_ = FactorSet(MARKET, cal, codes, f, px, meta, liquid, ms)
    fs_.raw = trading_context(px, vol, close)
    if known is not None:
        fs_.raw["listed_margin"] = known
    fs_.raw["traded"] = traded_close(close.iloc[-300:], store.load("splits"))        # closes as traded, to see what a holder was paid
    return fs_


FRESHNESS_DATASETS = ["price", "margin", "gdhs", "north", "lhb", "ggcg"]


SOURCES = {
    "price": ("Yahoo Finance", False),
    "margin": ("上交所／深交所 融資融券明細（經 AKShare 擷取交易所網站）", True),
    "north": ("港交所 HKEXnews 陸股通持股", True),
    "lhb": ("東方財富整理之交易所龍虎榜機構席位", False),
    "gdhs": ("東方財富整理之上市公司股東戶數公告", False),
    "ggcg": ("東方財富整理之大股東／高管增減持公告", False),
}
