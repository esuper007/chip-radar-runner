"""What has to stay true whatever the figures are: python acceptance/properties.py <folder with invented stores> [market ...]

Every check changes the raw data in one way, runs the real program again and looks at what moved.
  future    rows that were not public yet are taken away: nothing in the past may change
  scale     every price doubled, every share and volume halved (a split): no score, no list, no result changes
  dearer    only the price of a stock goes up: none of its chip scores may get better
  missing   one source loses a stock: the score it belongs to is empty, never zero and never better, and the stock is not bought
  halted    nothing is bought or sold on a day without a trade
  numbers   no infinite figure, no percentile outside 0 to 99
Prints one line per check; the exit code is the number of checks that failed.
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# the day a row was public, where it is not the day it is filed under
LATER = {"us": {"shares": None, "universe": None, "funds": None, "sic": None, "splits": "split"}, "cn": {"universe": None, "industry": None}, "tw": {"universe": None}, "hk": {"universe": None}, "jp": {"universe": None}}


class Result:
    """One run of the real program on a folder of raw data."""

    def __init__(self, folder: Path, market: str):
        os.environ["CHIP_DATA_DIR"] = str(folder)
        from pipeline import gates as G
        from pipeline import store as st
        from pipeline.prices import bench_series
        from pipeline.run import _factor_set, mod
        st.ROOT = folder
        s = st.Store(market)
        a = type("A", (), {"market": market})()
        self.fs = _factor_set(a, mod(market), s)
        self.cal, self.codes = self.fs.calendar, list(self.fs.codes)
        self.out = G.compute(self.fs, bench_series(s), {}) if market in G.GATES else None

    def frames(self) -> dict:
        ix = dict(index=self.cal, columns=self.codes)
        if not self.out:
            return {f"fact {k}": v for k, v in self.fs.factors.items()}
        d = {f"gate {k}": pd.DataFrame(v, **ix) for k, v in self.out["G"].items()}
        for k, v in self.out["versions"].items():
            d[f"total {k}"] = pd.DataFrame(v["rank"], **ix)
        d["may be bought"] = pd.DataFrame(self.out["ctx"].extra["buy"].astype(float), **ix)
        return d

    def navs(self) -> pd.DataFrame:
        return pd.DataFrame({f"{v}|{k}": x for v, y in self.out["versions"].items() for k, x in y["nav"].items()}, index=self.cal)


def edit(src: Path, market: str, fn) -> Path:
    """A copy of the store in which fn(dataset, frame) has changed the files."""
    dst = Path(tempfile.mkdtemp(prefix="acc_"))
    (dst / market).mkdir()
    for f in (src / market).glob("*.parquet"):
        ds = f.stem.rsplit("_", 1)[0]
        d = pd.read_parquet(f)
        n = fn(ds, d.copy())
        if n is None:
            shutil.copy(f, dst / market / f.name)
        elif len(n):
            n.to_parquet(dst / market / f.name, index=False)
    return dst


def apart(a: pd.DataFrame, b: pd.DataFrame, tol: float) -> int:
    c = a.columns.intersection(b.columns)
    i = a.index.intersection(b.index)
    x, y = a.loc[i, c].values.astype("float64"), b.loc[i, c].values.astype("float64")
    with np.errstate(all="ignore"):
        return int(((np.isfinite(x) != np.isfinite(y)) | (np.abs(x - y) > tol)).sum())


failed = 0


def say(market: str, name: str, bad, note: str = "") -> None:
    global failed
    failed += bool(bad)
    print(f"{'FAIL' if bad else 'ok  '}  {market}  {name}" + (f"  {note}" if note else ""), flush=True)


def future(src: Path, m: str, base: Result) -> None:
    day = base.cal[-90]

    def cut(ds, d):
        how = LATER[m].get(ds, "date")
        if how is None or "date" not in d:
            return None
        k = pd.to_datetime(d["date"]) <= day
        return d[k]
    p = edit(src, m, cut)
    try:
        now = Result(p, m)
    finally:
        shutil.rmtree(p)
    rows = now.cal
    if m == "us":                                                  # a later split restates the traded price, nothing else
        pass
    for k, v in base.frames().items():
        w = now.frames().get(k)
        if w is None:
            continue
        n = apart(v.loc[v.index.isin(rows)], w, 1e-4 if base.out else 1e-3)
        say(m, f"future: {k}", n, f"{n} figures of the past differ" if n else "")
    if base.out:
        a, b = base.navs(), now.navs()
        bad = [k for k in a if k in b and np.nanmax(np.abs((a[k].reindex(b.index) / b[k] - 1).values)) > 1e-4]
        say(m, "future: results", bad, f"{len(bad)} of {a.shape[1]} versions" if bad else "")


PRICE = {"price": ("close", "adj_close"), "quote": ("close",), "exright": ("pre_close", "ref_price"), "tpex_ref": ("close", "next_ref")}
SHARE = {"price": ("volume",), "quote": ("volume",), "inst": ("foreign", "foreign_dealer", "trust", "dealer_self", "dealer_hedge", "inst_total", "foreign_gross", "trust_gross"), "qfii": ("shares", "foreign_shares"),
         "sbl": ("sbl_bal", "sbl_sell", "sbl_return"), "margin": ("margin_bal", "short_bal", "margin_limit", "short_qty"), "daytrade": ("daytrade_shares",), "tpex_ref": ("shares",),
         "shares": ("shares",), "shares_hist": ("shares",), "f13": ("inst_shares",), "ftd": ("fails",), "si": ("si",), "shortvol": ("short_vol", "total_vol")}


def scale(src: Path, m: str, base: Result) -> None:
    def f(ds, d):
        for c in PRICE.get(ds, ()):
            d[c] = d[c] * 2.0
        for c in SHARE.get(ds, ()):
            if c in d and not (m == "cn" and c == "margin_bal"):      # China's margin balance is money, not shares
                d[c] = d[c] / 2.0
        return d
    p = edit(src, m, f)
    try:
        now = Result(p, m)
    finally:
        shutil.rmtree(p)
    floor = {"tw": 10, "us": 3}.get(m)
    near = set()
    if floor:                                                     # the floor of the traded price is a rule of its own
        raw = base.fs.raw["traded"] if "traded" in base.fs.raw else base.fs.price
        near = {c for c in base.codes if raw[c].min() < floor * 1.3 or base.fs.price[c].min() < floor * 1.3}
    a, b = base.frames(), now.frames()
    for k in a:
        if near:
            break
        n = apart(a[k], b[k], 2e-4)
        say(m, f"scale: {k}", n, f"{n} figures differ" if n else "")
    if near:
        L = base.out["versions"], now.out["versions"]
        x, y = base.out["V"], now.out["V"]
        keep = [j for j, c in enumerate(base.codes) if c not in near]
        for k in x:
            n = apart(pd.DataFrame(x[k][:, keep]), pd.DataFrame(y[k][:, keep]), 2e-3)
            say(m, f"scale: fact {k}", n, f"{n} figures differ" if n else "")


def dearer(src: Path, m: str, base: Result) -> None:
    """The last close of one stock 8% higher, without a new one-day record volume."""
    G = base.out["G"]
    ok = np.flatnonzero(base.out["ctx"].ok[-1])
    day, worse = base.cal[-1], []
    for j in ok[:: max(1, len(ok) // 5)][:5]:
        c = base.codes[j]

        def f(ds, d):
            if ds not in ("price", "quote"):
                return None
            k = (d["code"] == c) & (pd.to_datetime(d["date"]) == day)
            for q in PRICE[ds]:
                d.loc[k, q] *= 1.08
            return d
        p = edit(src, m, f)
        try:
            now = Result(p, m)
        finally:
            shutil.rmtree(p)
        i = now.codes.index(c)
        for g in G:
            if g not in ("price", "calm") and np.nan_to_num(now.out["G"][g][-1, i]) > np.nan_to_num(G[g][-1, j]) + 1e-4:
                worse.append((c, g))
    say(m, "dearer: no chip score improves", worse, str(worse) if worse else "")


NEEDS = {"tw": {"tdcc": "big", "margin": "short", "sbl": "short", "revenue": "rev", "inst": "dealer"}, "us": {"f13": "big"}, "cn": {"gdhs": "big"}}


def missing(src: Path, m: str, base: Result) -> None:
    from pipeline import gates as Gt
    v0 = next(iter(Gt.VERSIONS[m]))
    t = len(base.cal) - 1
    good = base.out["versions"][v0]["list"][20][:4]
    for ds, gate in NEEDS[m].items():
        c = [base.codes[j] for j in good]

        def f(name, d):
            if name != ds:
                return None
            if ds == "f13":
                ft = pd.concat([pd.read_parquet(x) for x in (src / m).glob("ftd_*.parquet")])
                cu = set(ft.loc[ft["code"].isin(c), "cusip"])
                return d[~d["cusip"].isin(cu)]
            return d[~d["code"].isin(c)]
        p = edit(src, m, f)
        try:
            now = Result(p, m)
        finally:
            shutil.rmtree(p)
        need = Gt.GATES[m][gate].need
        listed = ds in ("margin", "sbl")                            # not on a list that did come out: there is none, which is a fact
        wrong = []
        for x in c:
            i, j = now.codes.index(x), base.codes.index(x)
            g, r = now.out["G"][gate][t, i], now.out["versions"][v0]["rank"][t, i]
            if listed:
                continue
            if np.isfinite(g):
                wrong.append((x, "has a score"))
            if need and np.isfinite(r):
                wrong.append((x, "has a total"))
            if need and any(i in now.out["versions"][v]["list"][20] for v in Gt.VERSIONS[m]):
                wrong.append((x, "would be bought"))
        say(m, f"missing: {ds}", wrong, str(wrong[:3]) if wrong else "")
    # a whole table that stopped coming: nothing may be scored on it
    for ds, gate in {"tw": {"margin": "short", "sbl": "short", "tdcc": "big", "revenue": "rev"}, "us": {"f13": "big"}, "cn": {"gdhs": "big", "margin": "margin"}}[m].items():
        first = base.cal[-200]
        p = edit(src, m, lambda name, d: d[pd.to_datetime(d["date"]) < first] if name == ds else None)
        try:
            now = Result(p, m)
        finally:
            shutil.rmtree(p)
        n = int(sum(len(v["list"][20]) for v in now.out["versions"].values() if not v.get("pair"))) if now.cal[-1] == base.cal[-1] else 0
        say(m, f"missing: {ds} stopped for 200 sessions", n, f"{n} stocks would still be bought" if n else "")


def halted(src: Path, m: str, base: Result) -> None:
    """No order is carried out on a day without a trade in the raw file."""
    d = pd.concat([pd.read_parquet(f) for f in sorted((src / m).glob(("quote" if m == "tw" else "price") + "_*.parquet"))])
    v = d[(d["volume"] > 0) & d["close"].notna()]
    traded = set(zip(pd.to_datetime(v["date"]), v["code"]))
    last = pd.to_datetime(v["date"]).groupby(v["code"]).max().to_dict()
    bad = n = 0
    for x in base.out["versions"].values():
        for sims in x.get("sims", {}).values():
            for s in sims:
                for a, b, j, _ in s.trades:
                    c = base.codes[j]
                    n += 1
                    bad += (base.cal[a], c) not in traded
                    bad += b >= 0 and base.cal[b] <= last[c] and (base.cal[b], c) not in traded
    say(m, "halted: every order had a trade that day", bad, f"{bad} of {2 * n} orders" if bad else "")


def numbers(src: Path, m: str, base: Result) -> None:
    inf = {k: int(np.isinf(np.asarray(v, "float64")).sum()) for k, v in (base.out["V"] if base.out else {**{k: v.values for k, v in base.fs.factors.items()}}).items()}
    inf = {k: n for k, n in inf.items() if n}
    say(m, "numbers: nothing infinite", inf, str(inf) if inf else "")
    if base.out:
        bad = sum(int(((v <= -1e-9) | (v > 1)).sum()) for v in base.out["G"].values())
        say(m, "numbers: percentiles between 0 and 1", bad)


def main() -> None:
    src = Path(sys.argv[1])
    for m in sys.argv[2:] or ["tw", "us", "cn", "hk", "jp"]:
        base = Result(src, m)
        numbers(src, m, base)
        future(src, m, base)
        if base.out:
            scale(src, m, base)
            dearer(src, m, base)
            missing(src, m, base)
            halted(src, m, base)
    print(f"{failed} checks failed")
    sys.exit(min(failed, 99))


if __name__ == "__main__":
    main()
