"""Checks of small parsing helpers (run: python -m tests.test_sources)."""
import datetime as dt

from pipeline.markets.hk import parse_shortsell_day
from pipeline.markets.jp import _date_in
from pipeline.markets.us import nice_name


def test_jpx_file_dates():
    f = "https://www.jpx.co.jp/markets/public/short-selling/{}-att/20261214_Short_Positions.xls"
    assert _date_in(f.format("t13vrt000002red8")) == dt.date(2026, 12, 14)
    assert _date_in(f.format("e89ag20000002qx5")) == dt.date(2026, 12, 14)          # a folder name that looks like a date


def test_hong_kong_quotation_file():
    t = ("SHORT SELLING TURNOVER - DAILY REPORT\nSHORT SELLING TURNOVER\nQUOTATIONS\n  1 CKH HOLDINGS 1 2 3 4\n"
         "SHORT SELLING TURNOVER - DAILY REPORT\n\n  CODE  NAME OF STOCK (SH) ($) (SH) ($)\n"
         "      1 CKH HOLDINGS          1,067,000          67,556,475       4,794,381         303,051,905\n"
         "SHORT SELLING TURNOVER\n\n      1 CKH HOLDINGS            393,500          24,569,000\n")
    x = parse_shortsell_day(t, dt.date(2026, 12, 22))
    assert list(x["code"]) == ["00001"] and x["ss_shares"].iloc[0] == 1067000


def test_company_names():
    assert nice_name("WATERS CORP /DE/") == "Waters Corp"
    assert nice_name("KLA CORP") == "KLA Corp" and nice_name("Apple Inc.") == "Apple Inc." and nice_name(None) == ""


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
