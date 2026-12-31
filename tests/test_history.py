"""The published past must not move, and when it does the log says why."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from pipeline import history as H
from pipeline.factors import above, daily_return, price_context, snap


def test_rescaling_changes_nothing():
    """The same prices scaled to another last close give the same ranks: a close equal to the one-year high is at the high."""
    rng = np.random.default_rng(1)
    raw = np.round(50 * np.cumprod(1 + rng.normal(0, .02, (400, 30)), axis=0) * 20) / 20
    raw[-1] = raw[:-1].max(axis=0)                        # back at exactly the old high
    a = None
    for k in (1.0, 1.0371, 0.99913, 7.3):
        px = pd.DataFrame(raw * k / 3)
        hi = px.rolling(250, min_periods=120).max()
        b = (above(px.values, hi.values), daily_return(px).values, price_context(px, None, None)["vol_60"].values)
        assert (b[0][-1] == 0).all()
        if a:
            assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))
        a = b
    assert snap(np.array([-0.78125 - 1e-15, -0.78125 + 1e-15])).tolist() == [-0.7812, -0.7812]


def result(ret, trades, T):
    cal = pd.bdate_range("2024-01-01", periods=T)
    n = ret.shape[1]
    codes = pd.Index([f"c{i}" for i in range(n)])
    on = np.ones((T, n), bool)
    fs = NS(meta=pd.DataFrame({"industry": ["x"] * n}, index=codes), raw={"value20": pd.DataFrame(np.ones((T, n)))})
    ctx = NS(cal=cal, codes=codes, ret=ret[:T], ok=on, px=on * 1.0, ind=np.zeros(n), extra={"buy": on}, fs=fs, market="xx")
    return {"ctx": ctx, "V": {"x_high": ret[:T] * 2}, "versions": {"rev": {"sims": {"M10": [NS(trades=trades)]}}}}


def build(d, res, nav, old):
    (d / "nav.json").write_text(json.dumps({"d": [str(x.date()) for x in res["ctx"].cal], "v": {"rev|M10|0": nav}}))
    return H.update(d, res, old, str(res["ctx"].cal[-1].date()), "t")


def test_reasons(tmp_path):
    ret = np.random.default_rng(2).normal(0, .01, (12, 3))
    nav = np.cumprod(1 + ret[:, 0]).round(5).tolist()
    read = lambda: json.loads((tmp_path / "nav.json").read_text())
    r = result(ret, [(1, 5, 0, .1), (6, -1, 1, .1)], 10)
    assert build(tmp_path, r, nav[:10], None) == []
    assert build(tmp_path, result(ret, [(1, 5, 0, .1), (6, 10, 1, .1)], 11), nav[:11], read()) == []          # one more day: the past is the same
    other = nav[:5] + [x * 1.01 for x in nav[5:12]]
    e = build(tmp_path, result(ret, [(1, 5, 0, .1), (5, -1, 2, .1)], 12), other, read())[0]
    assert e["kind"] == "unknown" and not H.check([e], e["asof"])["ok"]
    assert list(e["versions"]) == ["rev|M10|0"] and e["versions"]["rev|M10|0"]["from"] == "2024-01-08" and e["first"]["rev|M10|0"][1:] == ["c2", "new"]
    fixed = ret.copy(); fixed[3, 2] += .01
    e = build(tmp_path, result(fixed, [(1, 5, 0, .1), (6, -1, 1, .1)], 12), nav, read())[0]
    assert e["kind"] == "data" and e["data"]["ret"]["codes"] == ["c2"] and H.check([e], e["asof"])["ok"]
    assert H.brief([e])[0]["changed"] == 1


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__]))
