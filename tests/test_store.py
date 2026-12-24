"""The history store must never lose rows: a fake `gh` stands in for the GitHub release."""
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from pipeline import store


class FakeRelease:
    def __init__(self, folder: Path):
        self.dir, self.ver, self.exists, self.fail, self.calls = folder, {}, True, [], []
        folder.mkdir()

    def put(self, name, df):
        df.to_parquet(self.dir / name, index=False)
        self.ver[name] = self.ver.get(name, 0) + 1

    def __call__(self, args):
        out = lambda code=0, text="", err="": subprocess.CompletedProcess(args, code, text, err)
        self.calls.append(args[:2])
        if args[1] == "rate_limit":
            return out(text="0\n")
        if self.fail:
            return out(1, err=self.fail.pop(0))
        if args[0] == "api":
            if not self.exists:
                return out(1, err="gh: Not Found (HTTP 404)")
            return out(text=json.dumps({"assets": [{"name": p.name, "size": p.stat().st_size, "updated_at": self.ver[p.name]} for p in self.dir.iterdir()]}))
        if args[1] == "create":
            self.exists = True
        if args[1] == "download":
            to = Path(args[args.index("-D") + 1])
            for i, a in enumerate(args):
                if a == "-p":
                    shutil.copy(self.dir / args[i + 1], to)
        if args[1] == "upload":
            for f in args[3:]:
                if f.startswith("--"):
                    continue
                shutil.copy(f, self.dir)
                self.ver[Path(f).name] = self.ver.get(Path(f).name, 0) + 1
        return out()


@pytest.fixture
def gh(tmp_path, monkeypatch):
    fake = FakeRelease(tmp_path / "remote")
    monkeypatch.setattr(store, "IN_CI", True)
    monkeypatch.setattr(store, "ROOT", tmp_path / "local")
    monkeypatch.setattr(store, "_run", fake)
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    return fake


def rows(*r):
    return pd.DataFrame(r, columns=["date", "code", "v"]).assign(date=lambda x: pd.to_datetime(x["date"]))


def test_second_step_downloads_only_what_changed(gh):
    gh.put("a_2025.parquet", rows(("2025-01-02", "1", 1)))
    gh.put("a_2026.parquet", rows(("2026-01-02", "1", 1)))
    s = store.Store("tw")
    s.pull()
    s.append("a", rows(("2026-01-05", "1", 2)))
    s.push()
    gh.calls.clear()
    t = store.Store("tw")
    t.pull()
    assert len(t.load("a")) == 3
    s2 = store.Store("tw")
    n = len([c for c in gh.calls if c[1] == "download"])
    s2.pull()
    assert n == 1 and len([c for c in gh.calls if c[1] == "download"]) == n          # nothing new, nothing downloaded


def test_unchanged_rows_are_not_uploaded(gh):
    gh.put("a_2026.parquet", rows(("2026-01-02", "1", 1)))
    s = store.Store("tw")
    s.pull()
    s.append("a", rows(("2026-01-02", "1", 1)))
    assert not s.dirty


def test_rows_of_another_job_survive(gh):
    gh.put("a_2026.parquet", rows(("2026-01-02", "1", 1)))
    s = store.Store("tw")
    s.pull()
    gh.put("a_2026.parquet", rows(("2026-01-02", "1", 1), ("2026-01-06", "1", 9)))     # uploaded meanwhile
    s.append("a", rows(("2026-01-05", "1", 2)))
    s.push()
    assert list(pd.read_parquet(gh.dir / "a_2026.parquet")["v"]) == [1, 2, 9]


def test_rate_limit_waits_and_errors_never_mean_empty(gh):
    gh.put("a_2026.parquet", rows(("2026-01-02", "1", 1)))
    gh.fail = ["HTTP 403: API rate limit exceeded for user"]
    s = store.Store("tw")
    s.pull()
    assert len(s.load("a")) == 1
    gh.fail = ["HTTP 401: Bad credentials"]
    with pytest.raises(RuntimeError):
        store.Store("tw").pull()


def test_new_release_starts_empty(gh):
    gh.exists = False
    s = store.Store("tw")
    s.pull()
    s.append("a", rows(("2026-01-05", "1", 2)))
    s.push()
    assert gh.exists and len(pd.read_parquet(gh.dir / "a_2026.parquet")) == 1


def test_split_is_kept_where_splits_are_not_fetched(tmp_path, monkeypatch):
    """A 1.3-for-1 split changes the stored closes; the ratio is written down on the first new day, a plain dividend is not."""
    from pipeline import prices
    monkeypatch.setattr(store, "ROOT", tmp_path)
    st = store.Store("cn")
    d = pd.bdate_range("2026-05-04", periods=6)
    have = pd.concat([pd.DataFrame({"date": d[:4], "code": c, "adj_close": 13.0, "close": 13.0, "volume": 100.0}) for c in ("a", "b")])
    st.append("price", have)
    new = pd.concat([pd.DataFrame({"date": d[1:], "code": "a", "adj_close": 10.0, "close": 10.0, "volume": 130.0}),
                     pd.DataFrame({"date": d[1:], "code": "b", "adj_close": 12.9, "close": 13.0, "volume": 100.0})])
    old = st.load("price").copy()
    st.append("price", new)
    prices._rescale(st, old, new)
    sp = st.load("splits")
    assert sp["code"].tolist() == ["a"] and sp["ratio"].tolist() == [1.3] and pd.Timestamp(sp["date"].iloc[0]) == d[4]
