"""Checks of the simulation engine on tiny hand-made markets (run: python -m tests.test_strategy)."""
import numpy as np
import pandas as pd

from pipeline import gates as G
from pipeline import mix
from pipeline import strategy as S
from pipeline.factors import FactorSet


def market(px, name="tw", industry=None):
    cal = pd.bdate_range("2020-01-01", periods=len(px))
    codes = pd.Index([f"c{i}" for i in range(px.shape[1])])
    p = pd.DataFrame(px, index=cal, columns=codes, dtype="float64")
    fs = FactorSet(name, cal, codes, {}, p, pd.DataFrame({"industry": industry or [""] * len(codes)}, index=codes),
                   liquid=pd.DataFrame(True, index=cal, columns=codes))
    S.MIN_AGE = 1
    return S.make_ctx(fs)


def test_costs_and_entry_day():
    T = 30
    px = np.column_stack([100 * 1.01 ** np.arange(T), 100 * np.ones(T)])
    ctx = market(px)
    buy = np.zeros((T, 2), bool); buy[:, 0] = True
    keep = np.zeros((T, 2), bool); keep[:15, 0] = True
    cb, cs = 0.01, 0.02
    sim = S.simulate(ctx, np.array([5, 15]), buy, keep, np.ones((T, 2)), 1, costs=(cb, cs))
    # signal on day 5 -> bought at the close of day 6; keep fails on day 15 and nothing else qualifies except itself
    invested = 1 / (1 + cb)
    assert np.isclose(sim.nav[6], invested)                       # only the buying cost so far
    assert np.isclose(sim.nav[10], invested * 1.01 ** 4)           # four days of +1% after day 6
    # day 15: the position fails `keep`, and a held stock is not bought again on the same day -> sold on day 16
    assert np.isclose(sim.nav[16], invested * 1.01 ** 10 * (1 - cs))
    e, x, j, r = sim.trades[0]
    assert (e, x, j) == (6, 16, 0) and np.isclose(r, 1.01 ** 10 * (1 - cs) / (1 + cb) - 1)


def test_no_look_ahead():
    rng = np.random.default_rng(0)
    T, N = 400, 40
    px = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), 0))
    cut = 250

    def run(p):
        ctx = market(p)
        hi = pd.DataFrame(p).rolling(60, min_periods=20).max().values
        dist = p / hi
        return S.simulate(ctx, S.schedule(ctx.cal, "M", 11), dist > 0.9, dist > 0.8, dist, 5)
    a = run(px)
    q = px.copy(); q[cut + 1:] = 50 * np.exp(np.cumsum(rng.normal(0, 0.05, (T - cut - 1, N)), 0))
    b = run(q)
    assert np.allclose(a.nav[a.start:cut + 1], b.nav[b.start:cut + 1])
    assert {k: v for k, v in a.holdings.items() if k <= cut} == {k: v for k, v in b.holdings.items() if k <= cut}


def test_cash_when_nothing_qualifies_and_limit_up():
    T = 20
    px = np.column_stack([100 * np.ones(T), 100 * np.ones(T)])
    px[4:, 1] = 110.0                                             # +10% on day 4 = locked limit-up
    ctx = market(px)
    buy = np.zeros((T, 2), bool); buy[3, 1] = True
    sim = S.simulate(ctx, np.array([3]), buy, buy, np.ones((T, 2)), 2)
    assert np.isclose(sim.nav[-1], 1.0) and not sim.trades          # the order on day 4 could not fill
    none = np.zeros((T, 2), bool)
    sim = S.simulate(ctx, np.array([3]), none, none, np.ones((T, 2)), 2)
    assert np.isclose(sim.nav[-1], 1.0) and sim.invested.max() == 0


def test_schedule():
    cal = pd.bdate_range("2024-01-01", "2024-12-31")
    m = S.schedule(cal, "M", 11)
    assert len(m) == 12 and all(cal[i].day >= 11 and cal[i - 1].day < 11 for i in m)
    q = S.schedule(cal, "Q", 11, 0)
    assert [cal[i].month for i in q] == [1, 4, 7, 10]


def test_next_adjustment_day():
    from pipeline.closed import new_york
    from pipeline.gates import next_day
    d, us = pd.Timestamp("2026-12-23"), new_york(2027)[0]
    assert next_day(d, "M", 18, 1, us) == "2027-01-19"                # Monday the 18th is a US holiday
    assert next_day(d, "Q", 18, 1, us) == "2027-02-18" and next_day(d, "M", 11, 0) == "2027-01-11"
    assert next_day(pd.Timestamp("2027-05-20"), "M", 18, 1, us) == "2027-06-21"
    spring = [str(x.date()) for x in pd.bdate_range("2027-02-05", "2027-02-12")]
    assert next_day(pd.Timestamp("2027-01-11"), "M", 11, 0, spring) == "2027-02-15"        # China opens again on Monday the 15th
    assert next_day(pd.Timestamp("2027-02-15"), "M", 11, 0, spring) == "2027-03-11"        # the day itself: on to the next month


def test_industry_cap():
    T, N = 10, 6
    ctx = market(np.full((T, N), 100.0), industry=["A", "A", "A", "A", "B", "C"])
    buy = np.ones((T, N), bool)
    sim = S.simulate(ctx, np.array([2]), buy, buy, np.tile(np.arange(N, 0, -1.0), (T, 1)), 4, ind_cap=0.5)
    held = sim.holdings[2]
    assert sorted(held) == [0, 1, 4, 5]


def test_halted_is_kept_delisted_is_closed():
    T = 200
    px = np.full((T, 3), 100.0)
    px[50:61, 1] = np.nan                                         # halted for two weeks
    px[100:, 2] = np.nan                                          # never trades again
    ctx = market(px)
    rank = np.where(np.isfinite(px), 0.9, np.nan)
    k = G.keep_mask(ctx, rank, np.array([20, 55]))
    assert k[:, 0].all() and k[:, 1].all() and k[:160, 2].all() and not k[160:, 2].any()           # known 60 sessions after its last one
    sim = S.simulate(ctx, np.arange(20, T), np.isfinite(px), k, np.tile([1.0, 2.0, 3.0], (T, 1)), 3, costs=(0, 0))
    out = [t for t in sim.trades if t[2] == 2]
    assert len(out) == 1 and out[0][1] == 161 and np.isclose(sim.nav[-1], 1.0)


def test_stock_at_index_weight():
    """It gets its weight on the first adjustment day, the list shares the rest, and it is only traded when it is off by
    more than two points on an adjustment day."""
    T = 60
    px = np.full((T, 4), 100.0)
    px[20:, 0] = 120.0                                            # the index-weight stock gains 20% on day 20
    ctx = market(px)
    buy = np.ones((T, 4), bool)
    score = np.tile([9.0, 3.0, 2.0, 1.0], (T, 1))                 # it has the best score, but must not take a place on the list
    w = np.full(T, 0.5)
    sim = S.simulate(ctx, np.arange(5, T), buy, buy, score, 2, start=5, costs=(0, 0), core=(0, w, [5, 30]))
    assert sorted(sim.holdings[5]) == [1, 2]
    assert np.isclose(sim.nav[19], 1.0) and np.isclose(sim.nav[21], 1.1)            # half of the money made 20%
    # 0.6 of 1.1 on day 29: trimmed to one half after the adjustment day 30, the cash stays (no free place)
    assert np.isclose(sim.weight[0], 0.5) and np.isclose(sim.weight[1], 0.25 / 1.1) and np.isclose(sim.invested[-1], (0.55 + 0.5) / 1.1)
    near = S.simulate(ctx, np.arange(5, T), buy, buy, score, 2, start=5, costs=(0, 0), core=(0, np.where(np.arange(T) < 20, 0.5, 0.53), [5, 30]))
    assert np.isclose(near.weight[0], 0.6 / 1.1)                                     # 54.5% against 53%: left alone


def test_yearly_return_counts_calendar_years():
    cal = pd.DatetimeIndex([d for d in pd.bdate_range("2020-01-01", "2022-01-01") if d.day != 15])          # a market with fewer sessions than 252
    px = pd.DataFrame(100 * 1.21 ** ((cal - cal[0]).days.values[:, None] / (cal[-1] - cal[0]).days), index=cal, columns=["a"])
    fs = FactorSet("tw", cal, px.columns, {}, px, pd.DataFrame({"industry": [""]}, index=px.columns), liquid=pd.DataFrame(True, index=cal, columns=px.columns))
    S.MIN_AGE = 1
    p = S.perf(S.make_ctx(fs), px["a"].values, 0, len(cal) - 1)
    assert abs(p["ann"] - 0.10) < 0.001 and 240 < S.per_year(cal) < 255


def test_three_markets_move_money_only_when_far_off():
    cal = pd.bdate_range("2020-01-01", periods=80)
    flat = np.ones(80)
    up = np.where(np.arange(80) < 10, 1.0, 1.5)
    st: dict = {}
    v = mix.combine(cal, {"tw": up, "us": flat, "cn": flat}, (0.5, 0.3, 0.2), cost=False, state=st)
    assert np.isclose(v[15], 1.25) and np.isclose(v[-1], 1.25) and st["moves"] == 1 and st["w"] == {"tw": 0.5, "us": 0.3, "cn": 0.2}
    assert mix.combine(cal, {"tw": up, "us": flat, "cn": flat}, (0.5, 0.3, 0.2))[-1] < 1.25                  # moving money costs
    st = {}
    mix.combine(cal, {"tw": np.where(np.arange(80) < 10, 1.0, 1.1), "us": flat, "cn": flat}, (0.5, 0.3, 0.2), state=st)
    assert st["moves"] == 0                                                          # 52.4% against 50%


def test_position_cap_and_trim_instruction():
    """A place that has grown to more than two shares is cut back to one and a half at the next close, on any day."""
    T = 40
    px = np.full((T, 4), 100.0)
    px[10:, 0] = 260.0                                            # stock 0 of four equal places: 25% -> 46%, still below 50%
    px[20:, 0] = 400.0                                            # -> 57% of the whole
    ctx = market(np.minimum(px, 1e9))
    buy = np.ones((T, 4), bool)
    score = np.tile([4.0, 3.0, 2.0, 1.0], (T, 1))
    sim = S.simulate(ctx, np.arange(5, T), buy, buy, score, 4, start=5, costs=(0, 0), grow=(2.0, 1.5))
    free = S.simulate(ctx, np.arange(5, T), buy, buy, score, 4, start=5, costs=(0, 0))
    assert free.weight[0] > 0.57 and np.isclose(sim.weight[0], 0.375) and np.isclose(sim.nav[-1], free.nav[-1])
    last = S.simulate(ctx, np.arange(5, 21), buy, buy, score, 4, start=5, costs=(0, 0), grow=(2.0, 1.5))
    assert last.trims == {}                                       # instructions are only given for the last day of the data
    short = market(px[:21])
    today = S.simulate(short, np.arange(5, 21), buy[:21], buy[:21], score[:21], 4, start=5, costs=(0, 0), grow=(2.0, 1.5))
    assert list(today.trims) == [0] and np.isclose(today.trims[0], 0.375)


def test_theme_cap():
    """Stocks that move together count as one theme even when their industry codes differ."""
    rng = np.random.default_rng(3)
    T = 200
    wave = rng.normal(0, 0.03, T)
    own = rng.normal(0, 0.01, (T, 6))
    r = own + np.where(np.arange(6) < 4, wave[:, None], 0.0)      # stocks 0-3 share one driver, 4 and 5 do not
    ctx = market(100 * np.exp(np.cumsum(r, axis=0)), industry=list("ABCDEF"))
    ctx.ew = np.zeros(T)
    assert S.kin(ctx, T - 1, 0, [1, 2]) == 2 and S.kin(ctx, T - 1, 4, [0, 1]) == 0 and S.kin(ctx, T - 1, 0, []) == 0
    buy = np.ones((T, 6), bool)
    score = np.tile(np.arange(6, 0, -1.0), (T, 1))
    sim = S.simulate(ctx, np.array([150]), buy, buy, score, 4, ind_cap=0.5, kin_cap=0.5)
    assert sim.holdings[150] == [0, 1, 4, 5]


def test_disposition_blocks_buying_only():
    from pipeline.markets.tw import under_disposition
    cal = pd.bdate_range("2024-01-01", periods=10)
    d = pd.DataFrame([dict(date=cal[2], code="2330", start=cal[3], end=cal[6]), dict(date=cal[8], code="9999", start=cal[9], end=cal[9])])
    b = under_disposition(d, cal, pd.Index(["1101", "2330"]))
    # announced on the evening of day 2: from then on the next session is under disposition; the evening of day 5 is the last one
    assert not b["1101"].any() and b["2330"].tolist() == [False, False, True, True, True, True, False, False, False, False]


def test_weights_and_conditions_of_gates():
    T, N = 3, 4
    fs = type("F", (), {})()
    ctx = S.Ctx(fs, pd.bdate_range("2024-01-01", periods=T), pd.Index(list("abcd")), *(np.ones((T, N)) for _ in range(3)), np.ones((T, N), bool), np.zeros(T), np.zeros(T), np.full(N, -1), "us")
    P = {"big": np.tile([1.0, 0.5, 0.2, 0.9], (T, 1)), "price": np.tile([0.4, 0.5, 0.8, 0.6], (T, 1))}
    V = {"f13_w_chg": np.ones((T, N))}
    assert np.allclose(G.total(ctx, P, ("big", "price"), V)[0], [0.8, 0.5, 0.4, 0.8])                      # chips count twice
    assert np.allclose(G.total(ctx, P, ("big", "price"), V, once=True)[0], [0.7, 0.5, 0.5, 0.75])
    ctx.extra["buy"] = np.ones((T, N), bool)
    assert G.all_pass(ctx, P, ("big", "price"))[0].tolist() == [False, True, False, True]
    ctx.market = "cn"
    P = {"big": np.full((T, N), 0.9), "price": np.full((T, N), 0.9), "calm": np.full((T, N), 0.9), "margin": np.tile([0.2, 0.4, np.nan, 0.9], (T, 1))}
    keys = ("big", "price", "calm", "margin")
    assert G.all_pass(ctx, P, keys)[0].tolist() == [False, True, True, True]                                # unknown margin does not block
    assert np.allclose(G.total(ctx, P, keys)[0], 0.9)                                                       # and it is no part of the total
    ctx.extra["block"] = np.tile([False, True, False, False], (T, 1))
    assert G.all_pass(ctx, P, keys)[0].tolist() == [False, False, True, True] and G.all_pass(ctx, P, keys, block=False)[0, 1]


def test_adjustment_days_and_their_average():
    for m in G.GATES:
        days = [p[1] for p in G.phases(m, "M")]
        assert len(days) == len(set(days)) == 9 and days[0] == G.ANCHOR[m] and len(G.phases(m, "Q")) == 9 and G.phases(m, "Q")[0] == ("Q", G.ANCHOR[m], G.Q_PHASE[m])
    cal = pd.bdate_range("2020-01-01", periods=520)
    ctx = type("C", (), {"cal": cal, "bench": np.zeros(520), "ew": np.zeros(520)})()
    a, b = np.linspace(1, 1.2, 520), np.r_[np.linspace(1, 0.8, 260), np.linspace(0.8, 1.4, 260)]
    r, one = G.across(ctx, [a, b], 0, 519), S.perf(ctx, b, 0, 519)
    assert r["days"] == 2 and np.isclose(r["rdd"], one["rdd"] / 2, atol=1e-4) and np.isclose(r["rdd_w"], one["rdd"], atol=1e-4)      # not the fall of the averaged value
    assert r["ann_lo"] < r["ann"] < r["ann_hi"] and G.yearly(ctx, [a, b], 0)[0]["y"] == 2020


def test_points_agree_with_the_rule():
    assert [G.points(x) for x in (0.4999, 0.5, 0.8499, 0.85, 1.0, np.float32(0.4), np.nan)] == [49, 50, 84, 85, 99, 40, None]


def test_no_order_without_money():
    """Two places are free but the cash only pays for one of them: the second is not an order, today or on any later day."""
    T = 40
    ctx = market(np.full((T, 5), 100.0))
    tot = np.tile([5.0, 4.0, 3.0, 2.0, 1.0], (T, 1))
    ctx.fs.meta["name"] = [f"n{i}" for i in range(5)]
    w = np.array([0.45, 0.30, 0, 0, 0])
    sim = S.Sim(None, 0, None, 0, 0, [(5, -1, 0, 0.1), (5, -1, 1, 0.1)], {T - 1: [0, 1, 2, 3]}, 0, w)
    b = G.book(ctx, sim, tot, "M", 4)
    assert [x["c"] for x in b["buys"]] == ["c2"] and 0.24 < b["buys"][0]["w"] < 0.25
    sim.weight = np.array([0.6, 0.4, 0, 0, 0])
    assert G.book(ctx, sim, tot, "M", 4)["buys"] == []


def test_waiting_list():
    """What is bought next: the holdings that stay count for the limits, the ones on their way out are free places, and nothing is listed twice."""
    T, N = 30, 12
    rng = np.random.default_rng(1)
    ctx = market(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), 0)), industry=["A"] * 4 + ["B"] * 4 + ["C"] * 4)
    ctx.ind = np.array([0] * 4 + [1] * 4 + [2] * 4)
    tot = np.tile(np.arange(N, 0, -1.0), (T, 1)); buy = np.ones((T, N), bool)
    own = lambda js: S.Sim(None, 0, None, 0, 0, [(5, -1, j, 0.0) for j in js], {}, 0)
    kin, S.kin = S.kin, lambda *a: 0
    try:
        w = G.waiting(ctx, own([0, 1, 11]), tot, buy, None, 10, size=6)          # three of a kind at most; c11 is last of all, so it is on its way out
        assert w["wait"] == ["c2", "c4", "c5", "c6", "c8", "c9"] and w["left"] == [["c3", "ind"], ["c7", "ind"]]
        low = np.zeros((T, N), bool); low[-1, 3] = True
        w = G.waiting(ctx, own([]), tot, buy & ~low, low, 10, size=3)
        assert w["wait"] == ["c0", "c1", "c2"] and w["left"] == []                  # blocked, but its total is below the last one listed
        assert ["c3", "block"] in G.waiting(ctx, own([]), tot, buy & ~low, low, 10, size=5)["left"]
    finally:
        S.kin = kin


def test_what_a_holder_was_paid():
    """Read from the traded and the adjusted closes: a cash dividend of 2, a tenfold split and nothing on other days."""
    from pipeline import output
    cal = pd.bdate_range("2026-01-01", periods=8)
    raw = pd.DataFrame({"x": [100, 100, 98, 98, 98, 9.8, 9.9, 9.9], "y": [50.0] * 8}, index=cal)
    adj = raw.copy()
    adj.loc[cal[:5], "x"] /= 10; adj.loc[cal[:2], "x"] *= 0.98
    fs = FactorSet("us", cal, raw.columns, {}, adj, pd.DataFrame(index=raw.columns), None)
    fs.raw = {"traded": raw}
    ex = output.paid_out(fs, {"x", "y", "gone"})
    assert ex == {"x": [[str(cal[2].date()), 2.0, 1], [str(cal[5].date()), 0, 10.0]]}


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)


def test_revenue_trend_needs_ten_months_and_uses_plain_averages():
    from pipeline.markets.tw import revenue_factors
    rev = [100.0] * 9 + [70.0] * 3 + [200.0] * 3
    df = pd.DataFrame({"code": "1101", "ym": range(1, 16), "rev": rev, "rev_ly": 100.0})
    got = revenue_factors(df, lambda r, k, _: r[k].to_numpy())["rev_trend"]
    assert np.isnan(got[:9]).all()
    assert np.isclose(got[11], (70 / np.mean(rev[:12]) - 1) * 100) and got[11] < 0 < got[14]


def test_a_fading_fact_blocks_buying_and_sells(monkeypatch):
    T, N = 60, 6
    ctx = market(np.full((T, N), 50.0))
    ctx.extra.update(buy=np.ones((T, N), bool))
    V = {"rev_trend": np.full((T, N), 5.0)}
    V["rev_trend"][40:, 0] = -1.0
    V["rev_trend"][:, 1] = 0.0                                          # not above zero
    V["rev_trend"][:, 2] = np.nan                                      # unknown: the holding is left alone
    way = G.how(ctx, V, ("rev",), "rev")
    assert way["exit_"] == 0.50 and G.how(ctx, V, ("rev",), "calm")["exit_"] == G.EXIT and G.how(ctx, V, ("big",), "calm")["bad"] is None
    assert way["bad"][:, 1].all() and not way["bad"][:, 2].any() and not way["bad"][:40, 0].any()
    monkeypatch.setattr(G, "START", 5)
    tot = np.tile(np.linspace(1, .9, N), (T, 1))
    sims, _, _ = G.run(ctx, tot, ctx.extra["buy"], "M", 3, core=False, kin=None, keep=0.0, **{**way, "exit_": 0.0})
    for s in sims:
        assert all(1 not in h for h in s.holdings.values())
        assert all(0 not in h for t, h in s.holdings.items() if t >= 40) and any(0 in h for t, h in s.holdings.items() if t < 40)


def test_two_versions_side_by_side():
    ctx = market(np.full((300, 2), 50.0))
    up, flat = np.full(300, np.nan), np.full(300, np.nan)
    up[10:], flat[10:] = 1.001 ** np.arange(290), 1.0
    sim = lambda nav: S.Sim(nav, 10, np.ones(300), 1.0, 0.0, [], {}, 1.0)
    nav, w = G.halves(ctx, sim(up), sim(flat))
    y = int(np.argmax(ctx.cal.year == 2021))
    a, b = up[y] / 2, 0.5
    left = a + b - abs(a - (a + b) / 2) * sum(S.COSTS["tw"])
    assert nav[10] == 1 and np.isclose(nav[y], left) and np.isclose(nav[-1], left / 2 * (up[-1] / up[y] + 1)) and w > .5
    h = lambda c, w, s, **k: {"c": c, "n": c, "d": "2026-01-05", "r": .1, "w": w, "k": 90, "s": s, **k}
    base = {"last": "2026-01-12", "did": None, "today": True, "next": "2026-02-11", "closed": [], "left": []}
    core = {"c": "2330", "n": "t", "d": "2015-01-05", "r": 1.0, "k": .6}
    x = {**base, "held": [h("A", .1, "sell"), h("B", .1, "keep"), h("C", .1, "next", to=.06)], "buys": [{"c": "D", "n": "D", "w": .1}, {"c": "E", "n": "E", "w": .1}], "wait": ["F", "G"], "core": {**core, "w": .6}, "live": None}
    z = {**base, "held": [h("A", .1, "sell"), h("B", .2, "sell"), h("E", .1, "keep")], "buys": [{"c": "D", "n": "D", "w": .1}], "wait": ["F", "B", "H"], "core": {**core, "w": .5}, "live": None}
    m = G.merge(x, z, .5)
    r = {q["c"]: q for q in m["held"]}
    assert r["A"]["s"] == "sell" and np.isclose(r["A"]["w"], .1)
    assert r["B"]["s"] == "keep" and np.isclose(r["B"]["w"], .15) and np.isclose(r["B"]["to"], .05)          # one of the two sells it
    assert r["C"]["s"] == "next" and np.isclose(r["C"]["to"], .03)
    assert np.isclose(r["E"]["w"], .05) and np.isclose(r["E"]["to"], .1)                                   # the other one buys it too
    assert [(q["c"], q["w"]) for q in m["buys"]] == [("D", .1)] and m["wait"] == ["F", "G", "H"]
    assert np.isclose(m["core"]["w"], .55) and m["core"]["do"] == "buy"


def test_a_missing_gate_gives_no_total_and_is_sold_on_the_adjustment_day():
    """Without the figures of a gate that has to be passed there is no total; a holding waits for the adjustment day and is sold then."""
    T = 80
    ctx = market(np.full((T, 3), 100.0))
    g = {k: np.full((T, 3), .9) for k in ("big", "short", "price", "rev", "holders", "dealer")}
    g["rev"][30:, 1] = np.nan                                     # its revenue is no longer reported
    g["holders"][30:, 2] = np.nan                                 # only counts in the total: the others decide
    ctx.market = "tw"
    tot = G.total(ctx, g, list(g))
    assert np.isfinite(tot[:30]).all() and np.isnan(tot[30:, 1]).all() and np.isfinite(tot[30:, 2]).all()
    k = G.keep_mask(ctx, np.where(np.isfinite(tot), .9, np.nan), np.array([20, 50]))
    assert k[30:50, 1].all() and not k[50, 1] and k[:, 2].all()


def test_not_on_a_complete_list_is_none_on_a_missing_list_unknown():
    cal, codes = pd.bdate_range("2026-01-01", periods=4), pd.Index(["a", "b"])
    rows = pd.DataFrame([{"date": d, "code": f"x{i}"} for d in cal[:2] for i in range(60)] + [{"date": cal[2], "code": "x1"}])      # the third day came with one row only
    from pipeline.factors import listed
    on = listed(rows, ["A"] * len(rows), ["A", "B"], cal, codes, keep=1)
    assert on["a"].tolist()[:2] == [True, True] and not on["a"].iloc[3] and not on["b"].any()
