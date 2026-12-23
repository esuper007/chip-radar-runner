"""Once orders are published they stay: corrected old data must not rewrite the model portfolio."""
import numpy as np
import pandas as pd

from pipeline import live
from pipeline import strategy as S
from tests.test_strategy import market


class MemoryStore:
    def __init__(self):
        self.d = {}

    def load(self, name):
        return self.d.get(name, pd.DataFrame())

    def append(self, name, df):
        self.d[name] = pd.concat([self.load(name), df], ignore_index=True)


def ranks(p):
    hi = pd.DataFrame(p).rolling(60, min_periods=20).max().values
    return p / hi


def simulate(ctx, p, forced=None):
    x = ranks(p)
    return S.simulate(ctx, np.arange(100, len(p)), x > 0.9, x > 0.8, x, 5, start=100, forced=forced)


def prices(seed=0, T=400, N=40):
    return 50 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, (T, N)), 0))


def test_corrected_history_leaves_published_orders_alone(monkeypatch):
    p, T, t0 = prices(), 400, 300
    ctx = market(p, "us")                                              # no daily price limits here
    a = simulate(ctx, p)
    monkeypatch.setattr(live, "SINCE", ctx.cal[t0])
    st = MemoryStore()
    for t in range(t0, T):                                             # one build a day
        live.record_orders(st, ctx.cal[t], {"core": {"target": {"M": [str(ctx.codes[j]) for j in a.holdings[t]]}}})
    live.record_orders(st, ctx.cal[T - 1], {"core": {"target": {"M": ["c0"]}}})      # a second build of the same day is ignored
    q = p.copy()
    q[:, ::3] *= np.exp(np.random.default_rng(5).normal(0, 0.03, (T, 14)))            # a third of the prices is corrected later
    c2 = market(q, "us")
    free = simulate(c2, q)
    kept = simulate(c2, q, live.forced(c2, live.load_orders(st)[("core", "M")]))
    days = range(t0, T)
    assert any(set(free.holdings[t]) != set(a.holdings[t]) for t in days)              # without the record the past would change
    assert all(set(kept.holdings[t]) == set(a.holdings[t]) for t in days)
    after = lambda s: sorted((e, x, j) for e, x, j, _ in s.trades if e > t0 + 1)
    assert after(kept) == after(a)


def test_a_day_without_a_build_changes_nothing(monkeypatch):
    p, T, t0 = prices(1), 400, 390
    ctx = market(p)
    a = simulate(ctx, p)
    orders = {ctx.cal[t]: [str(ctx.codes[j]) for j in a.holdings[t]] for t in (t0, t0 + 3)}
    f = live.forced(ctx, orders)
    assert f[t0 + 1] is None and f[t0 + 2] is None and T - 1 not in f                  # today is decided by the rule
    s = simulate(ctx, p, f)
    assert set(s.holdings[t0 + 1]) == set(s.holdings[t0 + 2]) == set(a.holdings[t0])
    assert live.forced(ctx, None) is None


def test_return_since_launch(monkeypatch):
    p = prices(2)
    ctx = market(p)
    s = simulate(ctx, p)
    monkeypatch.setattr(live, "SINCE", ctx.cal[395])
    r = live.model_return(ctx, s)
    assert r["days"] == 4 and np.isclose(r["r"], s.nav[-1] / s.nav[395] - 1, atol=1e-4)
    monkeypatch.setattr(live, "SINCE", ctx.cal[-1] + pd.Timedelta(days=1))
    assert live.model_return(ctx, s) is None
