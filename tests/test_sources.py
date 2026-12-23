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


def test_a_day_with_part_of_the_prices_is_not_today():
    import datetime as dt

    import numpy as np
    import pandas as pd

    from pipeline.prices import covered_day
    days = pd.bdate_range("2026-01-05", periods=40)
    busy, quiet = [f"A{i}" for i in range(100)], [f"Q{i}" for i in range(60)]
    px = pd.concat([pd.DataFrame({"date": d, "code": busy + quiet, "volume": np.r_[np.full(100, 5e5), np.zeros(60)]}) for d in days])
    last = days[-1]
    cut = last.date()
    assert covered_day(px, cut) == cut
    part = px[~((px["date"] == last) & px["code"].isin(busy[:20]))]                  # a fifth of the busy stocks is missing
    assert covered_day(part, cut) == days[-2].date()
    rare = px[~((px["date"] == last) & px["code"].isin(quiet))]                      # stocks that do not trade anyway are missing
    assert covered_day(rare, cut) == cut
    stray = px[(px["date"] < last) | px["code"].isin(busy[:3])]                      # a holiday with three stray quotes
    assert covered_day(stray, cut) == days[-2].date()
    assert covered_day(px[px["date"] < last], cut + dt.timedelta(days=1)) == cut + dt.timedelta(days=1)   # a holiday without any row


def test_13f_submission_text():
    from pipeline.markets.us import _13f_table, parse_13f
    row = lambda cu, v, n, t="SH", pc="": (f"<ns1:infoTable><ns1:nameOfIssuer>X</ns1:nameOfIssuer><ns1:cusip>{cu}</ns1:cusip><ns1:value>{v}</ns1:value>"
                                         f"<ns1:shrsOrPrnAmt><ns1:sshPrnamt>{n}</ns1:sshPrnamt><ns1:sshPrnamtType>{t}</ns1:sshPrnamtType></ns1:shrsOrPrnAmt>"
                                         f"{'<ns1:putCall>' + pc + '</ns1:putCall>' if pc else ''}<ns1:votingAuthority><ns1:Sole>1</ns1:Sole></ns1:votingAuthority></ns1:infoTable>")
    text = ("<SEC-HEADER>\nCONFORMED PERIOD OF REPORT:\t20260930\n</SEC-HEADER><ns1:informationTable>" + row("037833100", "1,000", 10) + row("037833100", 500, 5)
            + row("594918104", 300, 3) + row("594918104", 900, 9, pc="Call") + row("912828XX1", 99, 99, t="PRN") + row("17275R10", 7, 7) + "</ns1:informationTable>")
    period, held = parse_13f(text)
    assert period == "20260930"
    assert held == {"037833100": [15.0, 1500.0], "594918104": [3.0, 300.0], "017275R10": [7.0, 7.0]}      # options and bonds left out, short CUSIPs padded
    import pandas as pd
    pos = pd.DataFrame([(m, f"C{i}", 1.0, 30e6 + i) for m in (1, 2) for i in range(6 if m == 1 else 3)], columns=["ACCESSION_NUMBER", "CUSIP", "SSHPRNAMT", "VALUE"])
    g = _13f_table(pos, pd.Timestamp("2026-09-30")).set_index("cusip")
    assert g.loc["C0", "n_mgr"] == 2 and g.loc["C0", "n_act"] == 1 and g["n_all"].iloc[0] == 2 and g["n_act_all"].iloc[0] == 1      # 3 stocks are too few to count
    assert abs(g["w_act"].sum() - 1) < 1e-9


def test_13f_counts_from_the_day_we_had_it():
    import numpy as np
    import pandas as pd
    from pipeline.markets.us import f13_factors
    cal = pd.bdate_range("2026-06-01", "2026-12-31")
    q = [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-09-30")]
    f = pd.DataFrame([dict(date=d, cusip="000000001", n_mgr=10 * (i + 1), n_act=i + 1, n_top=0, w_act=0.1 * (i + 1), n_all=100, n_act_all=10) for i, d in enumerate(q)])
    f["seen"] = [pd.NaT, pd.NaT, pd.Timestamp("2026-12-07")]                 # the last quarter reached us late
    ftd = pd.DataFrame({"date": cal[:1], "cusip": ["000000001"], "code": ["AAA"]})
    x = f13_factors(f, ftd, cal, pd.Index(["AAA"]))["f13_breadth_chg"]["AAA"]
    assert np.isnan(x[pd.Timestamp("2026-08-14")]) and np.isclose(x[pd.Timestamp("2026-08-17")], 10)      # 48 days after 30 June
    changed = x.index[x.notna()]
    assert np.isclose(x[pd.Timestamp("2026-11-18")], 10) and np.isclose(x[pd.Timestamp("2026-12-07")], 10) and len(changed)


def test_13f_change_is_unknown_for_a_new_listing_or_rename():
    import numpy as np
    import pandas as pd
    from pipeline.markets.us import f13_factors
    cal = pd.bdate_range("2026-06-01", "2026-12-31")
    q = [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-06-30")]
    held = {"OLD": (400, 500), "NEW": (0, 300), "RENAMED": (300, 20), "SMALL": (5, 25)}
    f = pd.DataFrame([dict(date=q[i], cusip=f"{k:09d}", n_mgr=v[i], n_act=v[i] / 10, n_top=0, w_act=v[i] / 1000, n_all=1000, n_act_all=100)
                      for k, v in enumerate(held.values(), 1) for i in (0, 1) if v[i]])
    ftd = pd.DataFrame({"date": cal[:4], "cusip": [f"{k:09d}" for k in range(1, 5)], "code": list(held)})
    x = f13_factors(f, ftd, cal, pd.Index([*held, "NOBODY"]))
    day = pd.Timestamp("2026-09-01")
    b = x["f13_breadth_chg"].loc[day]
    assert np.isclose(b["OLD"], 10) and np.isclose(b["SMALL"], 2)
    assert b[["NEW", "RENAMED", "NOBODY"]].isna().all() and x["f13_w_chg"].loc[day, ["NEW", "RENAMED", "NOBODY"]].isna().all()
    assert x["f13_act_share"].loc[day, "NEW"] > 0 and np.isnan(x["f13_act_share"].loc[day, "NOBODY"])


def test_one_block_trade_is_not_a_quarter_of_buying():
    import numpy as np
    import pandas as pd
    from pipeline.factors import cap_day, rsum
    d = pd.bdate_range("2026-01-01", periods=60)
    net = pd.DataFrame({"BLOCK": [-10.0] * 59 + [50000.0], "STEADY": [100.0] * 60, "NEW": [100.0] * 60}, index=d)
    normal = pd.DataFrame({"BLOCK": 500.0, "STEADY": 500.0, "NEW": np.nan}, index=d)
    s = rsum(cap_day(net, normal), 60).iloc[-1]
    assert s["BLOCK"] == -90 and s["STEADY"] == 6000 and s["NEW"] == 6000
