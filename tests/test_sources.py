"""Checks of small parsing helpers (run: python -m tests.test_sources)."""
import datetime as dt

from pipeline.markets.jp import _date_in
from pipeline.markets.us import nice_name


def test_jpx_file_dates():
    f = "https://www.jpx.co.jp/markets/public/short-selling/{}-att/20261214_Short_Positions.xls"
    assert _date_in(f.format("t13vrt000002red8")) == dt.date(2026, 12, 14)
    assert _date_in(f.format("e89ag20000002qx5")) == dt.date(2026, 12, 14)          # a folder name that looks like a date


def test_company_names():
    assert nice_name("WATERS CORP /DE/") == "Waters Corp"
    assert nice_name("KLA CORP") == "KLA Corp" and nice_name("Apple Inc.") == "Apple Inc." and nice_name(None) == ""


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
