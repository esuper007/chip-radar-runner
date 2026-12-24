"""Days without trading: what the exchanges publish becomes the list the page works with."""
import datetime as dt

import pandas as pd
import pytest

from pipeline import closed
from pipeline.store import Store


def test_new_york_by_rule():
    shut, half = closed.new_york(2026)
    assert shut == ["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"]
    assert half == ["2026-11-27", "2026-12-24"]
    shut, half = closed.new_york(2027)
    assert shut == ["2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"]
    assert half == ["2027-11-26"]
    assert closed.new_york(2028) == (["2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25"],
                                     ["2028-07-03", "2028-11-24"])          # New Year's Day 2028 is a Saturday: no day off for it


LIST = [["2027-01-01", "中華民國開國紀念日", ""], ["2027-01-04", "國曆新年開始交易日", ""], ["2027-02-01", "農曆春節前最後交易日", "2月2日及2月3日市場無交易"],
        ["2027-02-02", "市場無交易，僅辦理結算交割作業。", ""], ["2027-02-03", "市場無交易，僅辦理結算交割作業。", ""], ["2027-02-04", "農曆除夕及春節", ""],
        ["2027-02-06", "農曆除夕及春節", ""], ["2027-02-11", "農曆春節後開始交易日", ""], ["2027-03-01", "和平紀念日", ""]]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.store.ROOT", tmp_path)
    return Store


def test_taiwan(store, monkeypatch):
    calls = []

    def site(url, params):
        calls.append(params["date"])
        return {"date": "20270101", "data": LIST}              # asked for a year it does not have, the site answers with another one
    monkeypatch.setattr(closed, "http_json", site)
    st = store("tw")
    assert closed.update(st, dt.date(2026, 12, 25)) == 261 and calls == ["20260101", "20270101"]
    k = closed.known(st, pd.Timestamp("2026-12-24"))
    assert k == {"to": "2027-12-31", "days": ["2027-01-01", "2027-02-02", "2027-02-03", "2027-02-04", "2027-03-01"]}      # first and last sessions are open, Saturdays do not count
    assert closed.known(st, pd.Timestamp("2027-02-03"))["days"] == ["2027-02-04", "2027-03-01"]
    assert closed.update(st, dt.date(2026, 12, 28)) == 0 and len(calls) == 2                                              # read once a week
    assert closed.check(k, pd.Timestamp("2026-12-24"))["ok"] and not closed.check(k, pd.Timestamp("2027-12-02"))["ok"]


def test_china(store, monkeypatch):
    def site(url, params):
        days = pd.period_range(params["month"], periods=1, freq="M")[0]
        days = pd.date_range(days.start_time, days.end_time.normalize())
        off = {str(x.date()) for x in pd.date_range("2027-02-05", "2027-02-14")} | {str(x.date()) for x in pd.date_range("2027-10-01", "2027-10-07")}
        return {"data": [{"jyrq": str(x.date()), "jybz": "0" if x.weekday() > 4 or str(x.date()) in off else "1"} for x in days]}
    monkeypatch.setattr(closed, "http_json", site)
    st = store("cn")
    closed.update(st, dt.date(2026, 12, 25))
    k = closed.known(st, pd.Timestamp("2026-12-24"))
    assert k["to"] == "2027-12-31" and k["days"][:3] == ["2027-02-05", "2027-02-08", "2027-02-09"] and len(k["days"]) == 6 + 5
    st = store("hk")                                            # a market without a rule
    assert closed.update(st, dt.date(2026, 12, 25)) == 0 and closed.known(st, pd.Timestamp("2026-12-24")) is None


def test_a_year_nobody_has_decided_on_is_not_known(store, monkeypatch):
    def site(url, params):
        p = pd.Period(params["month"], "M")
        days = pd.date_range(p.start_time, p.end_time.normalize())
        off = {str(x.date()) for x in pd.date_range("2027-10-01", "2027-10-07")}
        return {"data": [{"jyrq": str(x.date()), "jybz": "0" if x.weekday() > 4 or str(x.date()) in off else "1"} for x in days]}
    monkeypatch.setattr(closed, "http_json", site)
    st = store("cn")
    closed.update(st, dt.date(2027, 10, 20))                     # 2028 is all weekdays for now
    assert closed.known(st, pd.Timestamp("2027-10-20"))["to"] == "2027-12-31"


def test_nothing_read_yet(store):
    assert closed.known(store("tw"), pd.Timestamp("2026-12-24")) is None
    us = closed.known(store("us"), pd.Timestamp("2026-12-23"))
    assert us["days"][0] == "2026-12-25" and us["half"][0] == "2026-12-24" and us["to"] == "2027-12-31"
