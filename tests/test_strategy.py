"""Checks of the simulation engine on tiny hand-made markets (run: python -m tests.test_strategy)."""
import numpy as np
import pandas as pd

from pipeline import gates as G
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
    assert k[:, 0].all() and k[:, 1].all() and k[:100, 2].all() and not k[100:, 2].any()
    sim = S.simulate(ctx, np.arange(20, T), np.isfinite(px), k, np.tile([1.0, 2.0, 3.0], (T, 1)), 3, costs=(0, 0))
    out = [t for t in sim.trades if t[2] == 2]
    assert len(out) == 1 and out[0][1] == 101 and np.isclose(sim.nav[-1], 1.0)


def test_points_agree_with_the_rule():
    assert [G.points(x) for x in (0.4999, 0.5, 0.8499, 0.85, 1.0, np.float32(0.4), np.nan)] == [49, 50, 84, 85, 99, 40, None]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
