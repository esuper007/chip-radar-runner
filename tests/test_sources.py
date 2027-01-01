"""Checks of small parsing helpers (run: python -m tests.test_sources)."""
import datetime as dt

import pandas as pd

from pipeline.markets.hk import parse_quotes, parse_shortsell_day, with_official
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


def test_hong_kong_official_closes():
    t = (" QUOTATIONS\n\n CODE  NAME OF STOCK    CUR PRV.CLO./    ASK/    HIGH/      SHARES TRADED/\n                            CLOSING      BID     LOW        TURNOVER ($)\n\n"
         "     1 CKH HOLDINGS     HKD   64.85    64.60    64.65            3,919,817\n                              64.60    64.55    64.00          252,745,814\n"
         "*    5 HSBC HOLDINGS    HKD  123.20   122.30   122.50            7,404,014\n                             122.30   122.20   121.00          900,724,691\n"
         "    21 GREAT CHI HLDGS  HKD    0.048    0.048     -                      -\n                               0.048    0.045     -                      -\n"
         "    22 STOPPED LTD      HKD TRADING SUSPENDED\n 57662 JP#HSI  RC29108  HKD    0.06     0.05     0.06                  1\n  0.05 0.05 0.05 1\n")
    x = parse_quotes(t, dt.date(2026, 12, 31))
    assert list(x["code"]) == ["00001", "00005", "00021"] and list(x["close"]) == [64.6, 122.3, .048] and list(x["volume"]) == [3919817, 7404014, 0]
    import pandas as pd
    p = pd.DataFrame({"date": pd.Timestamp("2026-12-31"), "code": ["00001", "00005", "00700"], "close": [64.45, 61.15, 350.0], "adj_close": [32.225, 61.15, 350.0], "volume": 0.0})
    y = with_official(p, x)
    assert list(y["close"]) == [64.6, 61.15, 350.0] and abs(y["adj_close"][0] - 32.3) < 1e-9 and list(y["volume"]) == [3919817, 0, 0]      # the second one is in other shares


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
    from pipeline.markets.us import f13_factors as factors
    from pipeline.markets.us import filed_codes
    f13_factors = lambda f, ftd, cal, codes: factors(f.assign(code=filed_codes(f, ftd, pd.DataFrame(True, index=cal, columns=codes))), cal, codes)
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
    from pipeline.markets.us import f13_factors as factors
    from pipeline.markets.us import filed_codes
    f13_factors = lambda f, ftd, cal, codes: factors(f.assign(code=filed_codes(f, ftd, pd.DataFrame(True, index=cal, columns=codes))), cal, codes)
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


def test_us_company_sizes():
    """Companies without an SEC share count (several share classes) and foreign ones with the wrong count get their size from
    what the funds hold; only one security per company is ranked; class shares written differently are the same share."""
    import numpy as np
    import pandas as pd

    from pipeline.markets.us import class_codes, company_value, main_security
    ix = pd.bdate_range("2026-01-01", periods=2)
    cols = ["AAA", "BBB", "CCC", "META", "TM"]
    f = lambda *v: pd.DataFrame([v, v], index=ix, columns=cols, dtype="float64")
    mcap, held, value = f(100, 200, 300, np.nan, 5000), f(50, 100, 150, 400, 2), f(1, 1, 1, 9, 0.1)
    v = company_value(mcap, held, value).iloc[-1]
    assert list(v[["AAA", "BBB", "CCC"]]) == [100, 200, 300] and v["META"] == 800 and v["TM"] == 4
    assert np.isnan(company_value(mcap, None, value).iloc[-1]["META"])

    cik = pd.Series({"GOOG": 1, "GOOGL": 1, "XEL": 2, "XELLL": 2, "VXX": 312070, "ZZZ": np.nan})
    dv = pd.Series({"GOOG": 9.0, "GOOGL": 8.0, "XEL": 1.0, "XELLL": 5.0, "VXX": 50.0})
    n = pd.Series({"GOOG": 2700, "GOOGL": 2900, "XEL": 800})
    days = pd.bdate_range("2026-01-01", periods=3)
    one = main_security(cik, pd.DataFrame([dv] * 3, index=days).reindex(columns=cik.index), pd.DataFrame([n], index=days[1:2]))
    assert [list(one.columns[r]) for r in one.values] == [["GOOG", "XELLL"], ["GOOGL", "XEL"], ["GOOGL", "XEL"]]      # before the first report the one that is traded most

    x = class_codes(pd.DataFrame({"code": ["BRKB", "BRK/B", "AAPL", "BFB"], "v": 1}), pd.Index(["BRK-B", "AAPL", "BFB", "BF-B"]))
    assert list(x["code"]) == ["BRK-B", "BRK-B", "AAPL", "BFB"]                      # BFB is a listed code of its own here


def test_exchange_rates(monkeypatch):
    import pandas as pd

    from pipeline import prices
    ix = pd.bdate_range("2026-01-01", periods=40)
    usd, cny = pd.Series(32.0, index=ix), pd.Series(7.0, index=ix)
    usd.iloc[20] = 3.2                                                # a stray quote
    df = pd.concat([pd.DataFrame({"date": ix, "code": c, "close": s.values}) for c, s in (("USDTWD", usd), ("USDCNY", cny))])
    monkeypatch.setattr(prices, "download", lambda *a, **k: df)
    none = pd.DataFrame(columns=["date", "code", "rate"])

    class Fake:
        kept = pd.DataFrame()

        def load(self, _):
            return self.kept

        def rewrite(self, _, d):
            self.kept = d
    st = Fake()
    monkeypatch.setattr(prices, "official_fx", lambda since: none)     # no official source: Yahoo, without the stray quote
    prices.update_fx(st)
    r = prices.fx_series(st)
    assert set(r["usd"]) == {32.0} and abs(r["cny"][0] - 32 / 7) < 1e-3 and len(r["d"]) == 40
    off = pd.concat([pd.DataFrame({"date": ix[:30], "code": c, "rate": v}) for c, v in (("USDTWD", 31.0), ("USDCNY", 6.9))])
    monkeypatch.setattr(prices, "official_fx", lambda since: off)      # official rates, and Yahoo only after their last day
    prices.update_fx(st)
    assert prices.fx_series(st)["usd"] == [31.0] * 30 + [32.0] * 10
    monkeypatch.setattr(prices, "official_fx", lambda since: none)     # not readable today: the stored official rates stay
    prices.update_fx(st)
    assert prices.fx_series(st)["usd"] == [31.0] * 30 + [32.0] * 10


def test_every_recent_session_of_the_fund_has_a_price(monkeypatch):
    import pandas as pd

    from pipeline import prices
    ix = pd.bdate_range("2026-12-01", periods=8)
    full = pd.Series([100, 101, 102, 103, 104, 105, 106, 100.0], index=ix)
    df = pd.DataFrame({"date": ix, "code": "F", "adj_close": full.values, "close": full.values * 2})
    part = df.drop(index=[3, 6, 7])                                    # Yahoo leaves out three sessions
    old = pd.DataFrame({"date": ix[:4], "code": "F", "adj_close": full.values[:4] * 0.5})     # stored before a dividend changed the level
    asked = []

    def close(sym, d):
        asked.append(d)
        return (200.0, 1.0) if d == ix[7] else None
    monkeypatch.setattr(prices, "_session_close", close)
    s, lost = prices.fill_sessions(part, old, ix, "F")
    assert abs(s[ix[3]] - 103) < 1e-9 and s[ix[7]] == 100 and lost == [ix[6]] and asked == [ix[6], ix[7]]
    assert s.index.is_monotonic_increasing and len(s) == 7


def test_official_rate_table():
    from pipeline import prices
    names = {"USDTWD": "NTD/USD", "USDCNY": "CNY/USD"}
    txt = "期間,新台幣 NTD/USD,日圓JPY/USD,人民幣CNY/USD\n{}\n"
    for enc, day in (("utf-8-sig", "20151201"), ("cp950", "2015/12/01"), ("utf-8", "1041201"), ("cp950", "2015M12D01"), ("cp950", "104/12/1")):
        x = prices._fx_table(txt.format(f"{day},32.750,123.1,6.3973\n20151202,-,1,6.4").encode(enc), names)
        assert x["rate"].tolist() == [32.75, 6.3973, 6.4] and str(x["date"].iloc[0].date()) == "2015-12-01"
    x = prices._fx_table(b"observation_date,DEXTAUS,DEXCHUS\n2015-12-01,32.75,6.3973\n2015-12-25,.,\n", {"USDTWD": "DEXTAUS", "USDCNY": "DEXCHUS"})
    assert len(x) == 2


def test_holder_tables_count_from_the_monday_after():
    import numpy as np
    import pandas as pd

    from pipeline.markets.tw import holder_factors
    cal = pd.bdate_range("2026-01-05", "2026-12-18").drop(pd.Timestamp("2026-06-22"))      # one Monday is a holiday
    weeks = pd.date_range("2026-01-09", "2026-12-18", freq="W-FRI")
    codes = pd.Index(["1", "2"], name="code")
    rows = [dict(date=d, code=c, holders=1000 + 10 * k, le10_pct=50 - 0.5 * k, m100_400_pct=10 + 0.1 * k, big400_pct=20.0 + k, big1000_pct=15.0)
            for k, d in enumerate(weeks) for c in codes]
    shares = pd.DataFrame(1e6, index=cal, columns=codes)
    shares.loc["2026-06-10":, "2"] = 1.5e6                             # new shares: size classes of stock 2 cannot be compared across that day
    f = holder_factors(pd.DataFrame(rows), shares, cal, codes)
    a = f["small_chg_13w"]["1"]
    w13 = weeks[13]                                                    # the first table with one 13 weeks earlier
    assert a[:w13 + pd.Timedelta(days=2)].isna().all() and abs(a[w13 + pd.Timedelta(days=3)] + 6.5) < 1e-6
    level = f["le10_pct"]["1"]
    fri = pd.Timestamp("2026-06-19")
    k = weeks.get_loc(fri)
    assert level[fri] == 50 - 0.5 * (k - 1) and level[pd.Timestamp("2026-06-23")] == 50 - 0.5 * k      # Monday closed: usable on Tuesday
    b = f["mid_chg_13w"]["2"]
    assert np.isfinite(b[pd.Timestamp("2026-06-09")]) and b["2026-06-16":"2026-09-01"].isna().all() and np.isfinite(b.iloc[-1])
    assert abs(f["holders_chg_13w"]["1"][pd.Timestamp("2026-12-18")] - (1000 + 10 * 48) / (1000 + 10 * 35) * 100 + 100) < 1e-3
    old = holder_factors(pd.DataFrame([r for r in rows if r["date"] < pd.Timestamp("2026-08-01")]), shares, cal, codes)["le10_pct"]["1"]
    assert np.isfinite(old["2026-08-21"]) and old["2026-08-31":].isna().all()                          # a table that stops coming is dropped


def test_downloaded_holder_tables_only_fill_gaps():
    import pandas as pd
    import pytest

    from pipeline.research import merge_holders
    days = pd.date_range("2024-01-05", periods=30, freq="W-FRI")
    new = pd.DataFrame([dict(date=d, code=str(c), holders=c, big400_pct=40.0, big1000_pct=30.0, le10_pct=20.0, m100_400_pct=5.0) for d in days for c in range(1101, 1601)])
    new = pd.concat([new, new.head(1).assign(code="0050")])            # a fund: not a stock
    old = new[(new["date"] >= days[5]) & (new["code"] != "0050")].drop(columns=["le10_pct", "m100_400_pct"]).assign(retail_pct=25.0)
    old.loc[old.index[0], "big400_pct"] = 40.01                        # rounding
    out = merge_holders(old, new)
    assert len(out) == 15000 and out["m100_400_pct"].notna().all() and out["retail_pct"].notna().sum() == len(old)
    assert (out["big400_pct"] == 40.01).sum() == 1
    with pytest.raises(SystemExit):
        merge_holders(old.assign(holders=1), new)


def test_shenzhen_margin_is_asked_again(monkeypatch):
    from pipeline.markets import cn
    asked = []

    class Site:
        def stock_margin_detail_sse(self, date):
            return pd.DataFrame({"标的证券代码": ["600000"], "融资余额": [1.0], "融资买入额": [1.0], "融券余量": [1.0]})

        def stock_margin_detail_szse(self, date):
            asked.append(date)
            if len(asked) == 1:
                raise ValueError("empty page")
            return pd.DataFrame({"证券代码": ["000001"], "融资余额": [2.0], "融资买入额": [1.0], "融券余量": [1.0]})

        def stock_nothing(self, date):
            return pd.DataFrame()
    monkeypatch.setattr(cn, "_ak", lambda: Site())
    monkeypatch.setattr(cn.time, "sleep", lambda s: None)
    df = cn.fetch_margin(dt.date(2026, 12, 21))
    assert sorted(df["code"]) == ["000001", "600000"] and len(asked) == 2
    assert cn._ask("stock_nothing", dt.date(2026, 12, 24)) is None


def test_margin_days_without_one_exchange_are_fetched_again(monkeypatch):
    from pipeline.markets import cn
    have = pd.DataFrame({"code": ["600000", "000001", "600000"], "date": pd.to_datetime(["2026-12-10", "2026-12-10", "2026-11-12"])})
    got = []

    class Store:
        def load(self, name): return have if name == "margin" else pd.DataFrame()
        def dates(self, name): return {dt.date(2026, 11, 12), dt.date(2026, 12, 10)} if name == "price" else {dt.date(2026, 12, 20)}
        def append(self, name, df): pass
        def load_meta(self, name): return "2026-12-24"
        def save_meta(self, name, obj): pass
    monkeypatch.setattr(cn, "fetch_margin", lambda d: got.append(d) or pd.DataFrame())
    for f in ("fetch_north", "fetch_gdhs", "fetch_universe"):
        monkeypatch.setattr(cn, f, lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(cn, "fetch_lhb", lambda *a, **k: pd.DataFrame())
    cn.daily(Store(), dt.date(2026, 12, 24))
    assert got == [dt.date(2026, 11, 12), *(dt.date(2026, 12, x) for x in (18, 21, 22, 23, 24))]      # the old hole, and the last week


def test_a_new_ticker_does_not_take_the_past_with_it():
    import pandas as pd

    from pipeline.markets.us import filed_codes
    cal = pd.bdate_range("2025-01-01", "2026-12-31")
    had = pd.DataFrame({"OLD": cal < "2026-11-20", "NEW": cal >= "2026-11-09"}, index=cal)
    ftd = pd.DataFrame({"cusip": "1", "code": ["OLD"] * 2 + ["NEW"], "date": pd.to_datetime(["2025-03-03", "2026-11-05", "2026-11-17"]), "fails": 1.0})
    f = pd.DataFrame({"cusip": "000000001", "date": pd.to_datetime(["2025-03-31", "2026-06-30", "2026-09-30", "2026-10-31"])})
    assert list(filed_codes(f, ftd, had)) == ["OLD", "OLD", "NEW", "NEW"]


def test_days_without_any_volume():
    import numpy as np
    import pandas as pd
    from pipeline.prices import real_sessions
    days = pd.bdate_range("2026-09-01", periods=30)
    x = pd.DataFrame([{"date": d, "code": f"{j:04d}", "close": 10.0 + i + j, "volume": 100.0} for i, d in enumerate(days) for j in range(20)])
    at = lambda i: x["date"] == days[i]
    x.loc[at(10), "volume"] = 0                                      # prices moved: a half day, the volume is only missing
    x.loc[at(20), ["close", "volume"]] = np.c_[x.loc[at(19), "close"].values, np.zeros(20)]      # prices of the day before: closed
    x.loc[at(25) & (x["code"] < "0005"), "volume"] = 0              # a few stocks without a trade are just that
    r = real_sessions(x)
    assert set(x["date"]) - set(r["date"]) == {days[20]}
    assert r.loc[r["date"] == days[10], "volume"].isna().all() and (r.loc[r["date"] == days[25], "volume"] == 0).sum() == 5
