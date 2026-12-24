"""Data-quality report shown on the dashboard.

Three kinds of checks:
  1. fetch-time cross-checks against official totals (dataset `_checks`, written while downloading)
  2. build-time cross-source checks (FactorSet.quality, e.g. official vs Yahoo closes)
  3. generic completeness checks on every dataset (missing days, thin days, staleness)
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .store import Store


DATASET_NAMES = {
    "price": "股價", "quote": "收盤行情", "inst": "三大法人", "margin": "融資融券", "sbl": "借券賣出",
    "qfii": "外資持股", "daytrade": "當沖", "tdcc": "集保分級", "insider": "董監持股", "exright": "除權息",
    "tpex_ref": "櫃買參考價", "shortvol": "放空量", "si": "空單餘額", "activist": "13D/13G", "ftd": "交割失敗",
    "f13": "13F 機構持股", "revenue": "月營收", "short_pos": "空賣餘額報告", "mtall": "信用殘高", "invtype": "投資部門別",
    "southbound": "港股通持股", "shortsell": "沽空成交", "shortpos": "淡倉申報", "north": "陸股通持股",
    "lhb": "龍虎榜", "gdhs": "股東戶數", "ggcg": "增減持", "punish": "處置股",
}


# Event-type data: the number of rows per day varies naturally, so "thin days" are not errors.
EVENT_DATASETS = {"lhb", "ggcg", "gdhs", "activist", "exright", "ftd", "f13", "insider13", "revenue", "punish",
                  "tdcc"}     # tdcc: past weeks are being filled a few stocks at a time, so row counts vary
# Data published with a known delay (calendar days); judged by staleness instead of missing days.
EXPECTED_LAG = {"ftd": 35, "f13": 150, "revenue": 45, "si": 28, "tdcc": 10, "shortpos": 16, "short_pos": 10,
                "gdhs": 100, "invtype": 14, "insider": 85, "mtall": 4, "margin_cn": 3, "punish": 14}


# datasets the rule itself needs: only problems with these are worth a notification
CORE = {"tw": {"quote", "tdcc", "margin", "sbl", "revenue", "inst", "punish"}, "us": {"price", "f13"}, "cn": {"price", "gdhs", "margin"}}


def completeness(store: Store, datasets: list[str], calendar: pd.DatetimeIndex, lookback: int = 60) -> list[dict]:
    out = []
    names = {**DATASET_NAMES, **({"insider": "內部人買賣"} if store.market == "us" else {})}
    events = EVENT_DATASETS | ({"insider"} if store.market == "us" else set())
    core = CORE.get(store.market, {"price"})
    recent = calendar[-lookback:]
    for name in datasets:
        df = store.load(name)
        if df.empty:
            out.append(dict(name=f"{names.get(name, name)}：資料完整度", ok=False, level="warn", detail="尚無資料", core=name in core))
            continue
        d = pd.to_datetime(df["date"])
        d = d[d <= calendar[-1] + pd.Timedelta(days=7)]          # typing errors in filings can carry dates years ahead
        last = d.max().date()
        lag = (calendar[-1].date() - last).days
        max_lag = EXPECTED_LAG.get(name)
        counts = d[d >= recent[0]].value_counts().sort_index()
        if counts.empty:
            ok = max_lag is not None and lag <= max_lag
            out.append(dict(name=f"{names.get(name, name)}：資料完整度", ok=ok, lag_days=lag,
                            detail=f"最新 {last}" + (f"（此資料約每 {max_lag} 天內更新一次，屬正常）" if ok
                                                    else f"；近 {lookback} 個交易日沒有資料"), core=name in core))
            continue
        med = counts.median()
        event = name in events
        thin = counts[counts < med * 0.7] if not event else counts.iloc[:0]
        dense = len(counts) >= len(recent) * 0.5 and max_lag is None and not event   # daily dataset published without delay
        missing = [x for x in recent if x not in counts.index and x.date() <= last] if dense else []
        # a couple of thin days long ago do no harm; one in the last week does
        ok = len(thin) <= 2 and not len(thin.index.intersection(recent[-5:])) and len(missing) <= 3 and (max_lag is None or lag <= max_lag) and \
            (max_lag is not None or event or lag <= 4)
        parts = [f"最新 {last}", f"每日筆數中位數 {int(med)}" if not event else f"近 {lookback} 日 {int(counts.sum())} 筆事件"]
        if max_lag is not None:
            parts.append(f"官方公布本來就有延遲（容許 {max_lag} 天）")
        if len(thin):
            parts.append(f"筆數偏少的日期 {', '.join(str(x.date()) for x in thin.index[-3:])}")
        if missing:
            parts.append(f"缺 {len(missing)} 個交易日（如 {missing[-1].date()}）")
        out.append(dict(name=f"{names.get(name, name)}：資料完整度", ok=ok, detail="；".join(parts), lag_days=lag, core=name in core))
    return out


def fetch_checks(store: Store, days: int = 30) -> list[dict]:
    ch = store.load("_checks")
    if ch.empty:
        return []
    ch = ch[pd.to_datetime(ch["date"]) >= pd.Timestamp(dt.date.today() - dt.timedelta(days=days))]
    out = []
    for name, g in ch.groupby("code"):
        g = g.sort_values("date")
        fails = g[~g["ok"].astype(bool)]
        last = g.iloc[-1]
        detail = f"近 {days} 天檢查 {len(g)} 次，失敗 {len(fails)} 次。最近：{last['detail']}"
        if len(fails):
            detail += f"（最近失敗 {pd.Timestamp(fails.iloc[-1]['date']).date()}）"
        out.append(dict(name=CHECK_NAMES.get(name, name), ok=len(fails) == 0, detail=detail))
    return out


CHECK_NAMES = {
    "tw_margin_bal_total": "融資餘額：證交所市場合計 = 個股加總",
    "tw_short_bal_total": "融券餘額：證交所市場合計 = 個股加總",
    "tw_inst_components": "上市三大法人：合計 = 各法人加總",
    "tpex_inst_components": "上櫃三大法人：合計 = 各法人加總",
    "tdcc_pct_sum": "集保股權分散：各級距比例加總 = 100%",
}


# Survivorship check: which dataset tells us about stocks that existed but no longer trade
SURVIVOR_REF = {
    "tw": ("quote", "證交所／櫃買中心官方每日收盤行情（含已下市股票）", True),
    "cn": ("delisted", "上交所／深交所官方終止上市名單", True),
    "us": ("insider", "SEC 內部人申報（有申報、但查不到股價的公司代號）", False),
    "hk": ("shortpos", "證監會淡倉申報（有申報、但查不到股價的股票）", False),
    "jp": ("short_pos", "東證空賣餘額報告（有報告、但查不到股價的股票）", False),
}


def survivorship(store: Store, fs) -> dict:
    """How many stocks that stopped trading are inside the backtests, and an estimate of how many are missing."""
    px, cal = fs.price, fs.calendar
    last = px.apply(lambda s: s.last_valid_index())
    ended = last[last.notna() & (last < cal[max(0, len(cal) - 21)])]
    liq = fs.liquid.fillna(False) if fs.liquid is not None else None
    ever = int(liq[ended.index].any().sum()) if liq is not None and len(ended) else len(ended)
    by_year = pd.Series(pd.to_datetime(ended.values).year).value_counts().sort_index()
    out = {"included": int(len(ended)), "included_liquid": ever, "by_year": {str(k): int(v) for k, v in by_year.items()}}
    ref = SURVIVOR_REF.get(fs.market)
    if ref:
        name, desc, complete = ref
        df = store.load(name)
        missing = None
        if not df.empty and "code" in df.columns:
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"])
            lastref = d.groupby(d["code"].astype(str))["date"].max()
            codes = set(map(str, fs.codes))
            gone = lastref[(~lastref.index.isin(codes)) & ((lastref < d["date"].max() - pd.Timedelta(days=30)) | (name == "delisted"))]
            if name == "delisted":
                priced = set(map(str, ended.index)) | codes
                gone = lastref[~lastref.index.isin(priced)]
            if fs.market == "tw":
                import re
                gone = gone[[bool(re.match(r"^[1-9]\d{3}$", c)) for c in gone.index]]
            missing = int(len(gone))
        out.update({"ref": desc, "ref_complete": complete, "missing": missing})
        # only an official, complete list of delisted stocks can prove nothing is missing; elsewhere prices come
        # from today's listings, so the gap cannot be closed (the count is an estimate from other filings)
        out["status"] = ("fixed" if missing == 0 else "partial") if complete else "not_fixable"
    return out


def fund_days(store: Store, calendar: pd.DatetimeIndex) -> list[dict]:
    """The index fund needs a price on the last session, or the comparison with it is off by that day."""
    if store.market not in CORE:                # no results to compare
        return []
    from .prices import BENCH
    df = store.load("bench")
    d = pd.DatetimeIndex(pd.to_datetime(df["date"])) if not df.empty else pd.DatetimeIndex([])
    missing = [str(x.date()) for x in calendar[-20:] if x not in d]
    detail = (f"最新 {d.max().date()}" if len(d) else "沒有資料") + (f"；近 20 個交易日缺 {'、'.join(missing)}，缺的那天當成沒有漲跌" if missing else "，近 20 個交易日沒有缺漏")
    return [dict(name=f"對照的 ETF（{BENCH[store.market][2]}）", ok=calendar[-1] in d, detail=detail)]


def report(store: Store, fs, datasets: list[str], sources: dict) -> dict:
    checks = fetch_checks(store) + list(getattr(fs, "quality", []) or []) + completeness(store, datasets, fs.calendar) + fund_days(store, fs.calendar)
    n_fail = sum(1 for c in checks if not c["ok"])
    try:
        surv = survivorship(store, fs)
    except Exception as e:                      # never block the build on this report
        surv = {"error": type(e).__name__}
    return {"checks": checks, "n_fail": n_fail, "n": len(checks), "survivorship": surv,
            "sources": [{"dataset": k, "source": v[0], "official": v[1]} for k, v in sources.items()]}
