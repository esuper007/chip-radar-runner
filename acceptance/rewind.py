"""Going back in time with the real data: python acceptance/rewind.py <raw data folder> <results folder> <market> <day>

Prices of the source are always in today's shares, so splits after <day> are turned back. Everything dated after <day> is taken out of a copy of the raw data and the real program builds the results as they would have been that
evening. Every daily value, every total and every list up to that day has to be what the present results say about it: if not, a figure
from later was used. Names, industries and the kind of security are today's in both and are not tested by this.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TODAYS = {"universe", "industry", "funds", "sic", "delisted", "closed"}      # tables that only describe the securities
RECORD = {"orders", "live", "_checks", "picks"}


def cut(store: Path, m: str, day: pd.Timestamp, d: Path) -> int:
    """Writes the raw data as of that day to d; how many rows were taken away."""
    gone = 0
    part = [pd.read_parquet(f) for f in (store / m).glob("splits_*.parquet")]
    part = pd.concat(part) if part else pd.DataFrame({"date": [], "code": [], "ratio": []})
    part = part[(pd.to_datetime(part["date"]) > day) & (part["ratio"] > 0)].groupby("code")["ratio"].prod()
    for f in sorted((store / m).glob("*.parquet")):
        name = f.stem.rsplit("_", 1)[0]
        if name in RECORD:
            continue
        if name in TODAYS:
            os.link(f, d / f.name) if os.stat(f).st_dev == os.stat(d).st_dev else (d / f.name).write_bytes(f.read_bytes())
            continue
        if f.stem.rsplit("_", 1)[1] < str(day.year) and not (name == "price" and len(part)):
            os.symlink(f.resolve(), d / f.name)
            continue
        x = pd.read_parquet(f)
        when = pd.to_datetime(x["end" if name == "shares" and "end" in x else "date"], errors="coerce")
        y = x[when <= day]
        if name == "price" and len(part):
            k = y["code"].map(part).fillna(1.0)
            y = y.assign(close=y["close"] * k, adj_close=y["adj_close"] * k, volume=y["volume"] / k)
        if name == "ftd" and len(y) < len(x):                       # which ticker a security number belongs to is a name, not a figure
            new = x[~(when <= day)].sort_values("date", kind="stable").drop_duplicates(["cusip", "code"], keep="last")
            y = pd.concat([y, new.assign(date=day, fails=0.0).astype({c: x[c].dtype for c in ("date", "fails")})], ignore_index=True)
        gone += len(x) - len(y)
        if len(y):
            y.to_parquet(d / f.name, index=False)
    return gone


def main() -> None:
    store, dist, m, day = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], pd.Timestamp(sys.argv[4])
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "store" / m
        d.mkdir(parents=True)
        gone = cut(store, m, day, d)
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pipeline.run", "build", m], cwd=tmp, capture_output=True, text=True,
                           env={**os.environ, "CHIP_DATA_DIR": str(Path(tmp) / "store"), "PYTHONPATH": str(ROOT), "GITHUB_ACTIONS": ""})
        if r.returncode:
            print(r.stderr[-1500:])
            sys.exit("the build failed")
        then, now = (json.loads((p / m / "nav.json").read_text()) for p in (Path(tmp) / "dist", dist))
        old = json.loads((Path(tmp) / "dist" / m / "summary.js").read_text())
    n = len(then["d"])
    if then["d"] != now["d"][:n]:
        sys.exit("other days")
    bad, first, worst = 0, [], 0.0
    for k, a in then["v"].items():
        b = now["v"].get(k) or []
        gap = [i for i, (x, y) in enumerate(zip(a, b)) if (x is None) != (y is None) or x is not None and abs(x / y - 1) > 3e-5]
        if gap or not b:
            bad += 1
            first.append(then["d"][gap[0]] if gap else "missing")
            worst = max(worst, max((abs(a[i] / b[i] - 1) for i in gap if a[i] and b[i]), default=0))
    print(f"rewind {m} to {old['asof']}: {gone} rows taken away, {len(then['v'])} portfolios over {n} days, {bad} different" + (f" (first on {min(first)}, at most {worst:.2%})" if bad else ""))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
