"""個股最佳化: nothing from the future gets into a score, chance does not pass for skill, and the advice needs both sides."""
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from pipeline import own

T, N = 2600, 90


def market(seed=0, edge=None):
    """Random walks; `edge` = columns whose next month really follows the variable foreign_net_20."""
    g = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-01", periods=T)
    x = pd.DataFrame(g.standard_normal((T, N))).rolling(20, min_periods=1).mean().values * 4
    r = g.standard_normal((T, N)) * .015
    if edge is not None:
        r[1:, edge] += .006 * x[:-1, edge]
    px = 50 * np.cumprod(1 + r, axis=0)
    ok = np.ones((T, N), bool)
    ok[:250] = False
    ctx = NS(cal=cal, codes=pd.Index([str(1000 + i) for i in range(N)]), px=px, ex=px, ok=ok, ew=r.mean(axis=1), ind=np.arange(N) % 6, extra={"buy": ok}, market="tw")
    f = {"foreign_net_20": x.astype("float32"), "margin_use": g.standard_normal((T, N)).astype("float32")}
    rule = pd.DataFrame(np.where(ok, g.random((T, N)), np.nan)).rank(axis=1, pct=True).values
    return ctx, f, np.full((T, N), 1e8), rule


def data(ctx, f, v, rule):
    return own.Data(ctx, f, v, None, rule)


def test_outcomes_after_the_first_day_of_a_year_do_not_change_its_scores():
    ctx, f, v, rule = market()
    a, _ = own.walk(data(ctx, f, v, rule))
    cut = int(np.flatnonzero(ctx.cal.year == 2023)[0])
    px = ctx.px.copy()
    px[cut + 30:] = px[cut + 29] * np.cumprod(1 + np.random.default_rng(9).standard_normal((T - cut - 30, N)) * .03, axis=0)
    r = np.vstack([np.zeros((1, N)), px[1:] / px[:-1] - 1])
    b, _ = own.walk(data(NS(**{**vars(ctx), "px": px, "ex": px, "ew": r.mean(axis=1)}), f, v, rule))
    w = own.weeks(ctx.cal)
    before = w < cut + 25
    assert np.isfinite(a[before]).any() and np.allclose(a[before], b[before], equal_nan=True)


def test_labels_used_in_january_were_complete():
    D = data(*market())
    row = int(np.flatnonzero(D.year == 2021)[0])
    n = D.known(row)
    assert D.w[n - 1] + 1 + own.H < D.w[row] <= D.w[n] + 1 + own.H


def test_chance_is_left_to_the_peers_and_a_real_edge_is_found():
    D = data(*market(1))
    res = own.fit(D, len(D.w) - 1)
    assert np.mean([r["own"] for r in res]) < .25                      # stocks that do not differ get little weight of their own
    D = data(*market(1, edge=np.arange(30)))
    r = next(q for q in own.fit(D, len(D.w) - 1) if q["k"] == "foreign_net_20" and q["kind"] == "C")
    assert r["own"] > .5 and r["use"][:30].mean() > 3 * abs(r["use"][30:].mean())


def test_only_stocks_with_a_record_get_advice():
    ctx, f, v, rule = market(2, edge=np.arange(30))
    out = own.compute(ctx, f, v, None, rule)
    st = {c: x[0] for c, x in out["rows"].items()}
    ok = [int(c) - 1000 < 30 for c, s in st.items() if s in ("buy", "sell", "hold", "doubt")]
    assert sum(ok) >= 20 and np.mean([st[str(1000 + i)] == "fail" for i in range(30, N)]) > .6
    for c, (s, k, r, rec, used, mine) in out["rows"].items():
        if s == "buy":
            assert k >= 70 and r >= 70 and not (rec[0] >= own.SAID and rec[1] <= 0)
        if s == "sell":
            assert k < 50 and r < 40 and not (rec[2] >= own.SAID and rec[3] >= 0)
        assert len(mine) <= 3 and len({m[0] for m in mine}) == len(mine)


def test_every_label_is_short_and_a_new_factor_is_ignored():
    assert all(len(a) <= 16 and b in ("chip", "tech", "fund") for a, b in own.VARS.values())
    ctx, f, v, rule = market()
    assert not any(k == "no_such" for _, k in data(ctx, {**f, "no_such": f["margin_use"]}, v, rule).level)


@pytest.mark.parametrize("t", [5, 400])
def test_level_only_looks_back(t):
    x = np.random.default_rng(3).random((420, 4)).astype("float32")
    y = x.copy()
    y[t + 1:] = 9
    assert np.allclose(own.own_level(x)[:t + 1], own.own_level(y)[:t + 1], equal_nan=True)


def test_the_us_market_looks_at_the_stock_alone():
    ctx, f, v, rule = market(2, edge=np.arange(30))
    ctx.market = "us"
    D = own.Data(ctx, f, v, None, rule)
    r = own.fit(D, len(D.w) - 1)[0]
    np.testing.assert_allclose(r["use"], np.nan_to_num(r["b"]))
    np.testing.assert_allclose(r["rank"], np.abs(np.nan_to_num(r["t"])))
    assert own.compute(ctx, f, v, None, rule)["alone"] is True
