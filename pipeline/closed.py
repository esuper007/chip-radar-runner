"""Weekdays on which the exchanges of Taiwan, the US and China do not trade, as far ahead as they are known. The page needs them
for its dates: on which day to trade, on which day to come back.

  tw  the exchange's own list, one year at a time (next year's appears in the autumn)
  cn  Shenzhen's trading calendar, one month at a time (filled for the whole next year once the State Council has decided)
  us  by rule; New York itself publishes the same days three years ahead

What was read once stays in the store, so a source that is down changes nothing. A day closed at short notice (a typhoon) is in
no list: the next update moves the dates.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .common import http_json, log
from .store import Store

READ = ("tw", "cn")                             # markets whose list has to be read
MONTHS = 13


def fetch_tw(year: int) -> pd.DataFrame:
    """The list also names the first and the last session around a holiday: those days are open."""
    j = http_json("https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule", {"response": "json", "date": f"{year}0101"}) or {}
    if not str(j.get("date") or "").startswith(str(year)) or len(j.get("data") or []) < 8:       # not there yet: the site answers with another year
        return pd.DataFrame()
    shut = {r[0] for r in j["data"] if "開始交易" not in r[1] and "最後交易" not in r[1]}
    days = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
    return pd.DataFrame({"date": days, "code": "tw", "open": [str(d.date()) not in shut for d in days]})


def fetch_cn(first: dt.date) -> pd.DataFrame:
    rows = []
    for p in pd.period_range(first, periods=MONTHS, freq="M"):
        j = http_json("https://www.szse.cn/api/report/exchange/onepersistenthour/monthList", {"month": str(p)}) or {}
        got = [(x["jyrq"], x["jybz"] == "1") for x in j.get("data") or []]
        if len(got) < 28:                       # this month is not in the calendar yet
            break
        rows += got
    df = pd.DataFrame(rows, columns=["date", "open"]).assign(code="cn")
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"].dt.weekday < 5]
    # a year nobody has decided on yet has no holidays at all: such a year is not known
    decided = df[~df["open"]].groupby(df["date"].dt.year).size()
    return df[df["date"].dt.year.isin(decided[decided >= 5].index) | (df["date"].dt.year == first.year)]


def update(st: Store, d: dt.date) -> int:
    """Read the lists once a week."""
    if st.market not in READ or str(st.load_meta("closed_at") or "") > str(d - dt.timedelta(days=6)):
        return 0
    df = pd.concat([fetch_tw(d.year), fetch_tw(d.year + 1)]) if st.market == "tw" else fetch_cn(d)
    if df.empty:
        log.warning("closed: %s gave no days", st.market)
        return 0
    st.append("closed", df)
    st.save_meta("closed_at", str(d))
    log.info("closed: %s, %d days known", st.market, len(df))
    return len(df)


def new_york(year: int) -> tuple[list[str], list[str]]:
    """Days without trading, and days on which the exchange closes at 13:00."""
    from pandas.tseries import holiday as H
    rules = [H.Holiday("New Year", month=1, day=1, observance=H.sunday_to_monday), H.USMartinLutherKingJr, H.USPresidentsDay, H.GoodFriday, H.USMemorialDay,
             H.Holiday("Juneteenth", month=6, day=19, observance=H.nearest_workday), H.Holiday("Independence", month=7, day=4, observance=H.nearest_workday),
             H.USLaborDay, H.USThanksgivingDay, H.Holiday("Christmas", month=12, day=25, observance=H.nearest_workday)]
    a, b = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
    shut = sorted(str(d.date()) for r in rules for d in r.dates(a, b) if d.weekday() < 5)
    thanks = H.USThanksgivingDay.dates(a, b)[0] + pd.Timedelta(days=1)
    half = [d for d in (pd.Timestamp(year, 7, 3), thanks, pd.Timestamp(year, 12, 24)) if d.weekday() < 5 and str(d.date()) not in shut]
    return shut, [str(d.date()) for d in half]


def known(st: Store, last: pd.Timestamp) -> dict | None:
    """{to: last day the list covers, days: closed weekdays after `last`, half: short days (us)}; None = no list, the page then
    only knows weekends."""
    a, b = str(last.date()), str((last + pd.Timedelta(days=400)).date())
    if st.market == "us":
        y = [new_york(last.year + i) for i in (0, 1)]
        return {"to": f"{last.year + 1}-12-31", "days": [d for x in y for d in x[0] if a < d <= b], "half": [d for x in y for d in x[1] if a < d <= b]}
    df = st.load("closed") if st.market in READ else pd.DataFrame()
    if df.empty:
        return None
    d = pd.to_datetime(df["date"])
    off = sorted(str(x.date()) for x in d[~df["open"].astype(bool)])
    return {"to": str(d.max().date()), "days": [x for x in off if a < x <= b]}


def check(closed: dict | None, last: pd.Timestamp) -> dict:
    """The list must reach at least a month ahead, or the next adjustment day may be wrong."""
    ok = bool(closed) and closed["to"] >= str((last + pd.Timedelta(days=31)).date())
    return dict(name="交易日曆：休市日", ok=ok, detail=f"已知到 {closed['to']}，下次換股日照這份日曆算" if closed else "還沒有讀到，換股日先照平日算，可能差幾天")
