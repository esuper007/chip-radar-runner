"""History store: one parquet per (dataset, year), kept as GitHub Release assets.

Keeping history in a Release (tag `store-<market>`) instead of git commits keeps the
repository small: re-uploading a year file replaces the asset without growing history.
Locally (no GITHUB_ACTIONS env) it simply works on ./data/<market>/.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd

from .common import log

ROOT = Path(os.environ.get("CHIP_DATA_DIR", "data"))
IN_CI = os.environ.get("GITHUB_ACTIONS") == "true"


def _run(args) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True)


def _gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """gh with patience. GitHub allows 5,000 requests an hour and every file is one, so several markets in the same
    hour can use them up: wait for the next hour instead of failing. Short outages are retried as well."""
    for i in range(6):
        r = _run(args)
        err = (r.stderr or "").strip()
        low = err.lower()
        if r.returncode == 0:
            return r
        if "rate limit" in low:
            q = _run(["api", "rate_limit", "--jq", ".resources.core.reset"])
            pause = int(q.stdout) - time.time() + 10 if q.returncode == 0 and q.stdout.strip().isdigit() else 600
            pause = min(3700, max(60, pause))
        elif any(w in low for w in ("http 5", "timeout", "timed out", "connection", "eof", "tls")):
            pause = 15 * (i + 1)
        else:
            break
        log.warning("gh %s %s must wait %d s: %s", *args[:2], pause, err[:160])
        time.sleep(pause)
    if check:
        raise RuntimeError(f"gh {' '.join(args[:3])}: {err[:300]}")
    return r


class Store:
    def __init__(self, market: str):
        self.market = market
        self.tag = f"store-{market}"
        self.dir = ROOT / market
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dirty: set[Path] = set()
        self.new_rows: dict[Path, list[pd.DataFrame]] = {}   # rows written by THIS job, per file
        self.replaced: set[Path] = set()                     # files rewritten wholesale (e.g. price rescale)
        self._cache: dict[str, pd.DataFrame] = {}
        self.only: set | None = None                         # research: load just these codes (saves memory)
        self.lean = False                                    # building a page: read large datasets again instead of keeping them
        self.seen: dict[str, str] = {}                       # version of every file as this job downloaded it

    # ---------- sync with GitHub Release ----------
    def _assets(self) -> dict[str, str] | None:
        """File name -> version in the release; None when there is no release yet. Any other problem raises:
        taking an error for an empty store would end in history being overwritten."""
        r = _gh("api", f"repos/{os.environ.get('GH_REPO', '')}/releases/tags/{self.tag}", check=False)
        if r.returncode:
            if "HTTP 404" in (r.stderr or ""):
                return None
            raise RuntimeError(f"cannot read {self.tag}: {(r.stderr or '').strip()[:300]}")
        return {x["name"]: f'{x["size"]} {x["updated_at"]}' for x in json.loads(r.stdout)["assets"]}

    def _ensure(self) -> dict[str, str]:
        have = self._assets()
        if have is None:
            _gh("release", "create", self.tag, "--title", f"Data store: {self.market}",
                "--notes", "Auto-managed history store. Do not edit by hand.", "--latest=false")
        return have or {}

    def pull(self) -> None:
        """Download what changed since the previous step of the same job."""
        if not IN_CI:
            return
        have = self._assets()
        if have is None:
            log.info("release %s not found yet; starting empty", self.tag)
            return
        note = self.dir / ".seen"
        old = json.loads(note.read_text()) if note.exists() else {}
        want = [n for n, v in have.items() if n.endswith(".parquet") and (old.get(n) != v or not (self.dir / n).exists())]
        for i in range(0, len(want), 40):
            _gh("release", "download", self.tag, "-D", str(self.dir), "--clobber", *[x for n in want[i:i + 40] for x in ("-p", n)])
        lost = [n for n in want if not (self.dir / n).exists()]
        if lost:
            raise RuntimeError(f"{len(lost)} files of {self.tag} did not arrive")
        self.seen = {n: v for n, v in have.items() if n.endswith(".parquet")}
        note.write_text(json.dumps(self.seen))
        log.info("pulled %d of %d files for %s", len(want), len(self.seen), self.market)

    def push(self) -> None:
        if not IN_CI or not self.dirty:
            return
        have = self._ensure()
        # Another job (daily vs backfill) may have uploaded newer rows meanwhile. Start from the
        # remote copy and lay only the rows THIS job wrote on top, so stale rows pulled at the
        # start of a long job never overwrite fresher ones.
        with tempfile.TemporaryDirectory() as tmp:
            for p in sorted(self.dirty):
                mine = self.new_rows.get(p)
                if p in self.replaced or p.name not in have or have[p.name] == self.seen.get(p.name) or not mine:
                    continue
                _gh("release", "download", self.tag, "-p", p.name, "-D", tmp, "--clobber")     # raises rather than overwrite unseen rows
                both = pd.concat([pd.read_parquet(Path(tmp) / p.name), *mine], ignore_index=True)
                keys = [k for k in ("date", "code", "cik", "cusip") if k in both.columns][:2] + \
                    (["list"] if "list" in both.columns else [])
                both.drop_duplicates(keys, keep="last").sort_values(keys).to_parquet(p, index=False, compression="zstd")
        files = [str(p) for p in sorted(self.dirty)]
        for i in range(0, len(files), 20):
            self._upload(files[i:i + 20])
        log.info("pushed %d files to %s", len(files), self.tag)
        for p in self.dirty:
            self.seen.pop(p.name, None)          # our own upload is a new version: compare again next time
        self.dirty.clear()
        self.new_rows.clear()
        self.replaced.clear()
        self._cache.clear()

    def _upload(self, files: list[str]) -> None:
        """Upload with retries: a backfill running at the same time may be replacing the same asset
        (gh deletes and re-creates it), which makes a single attempt fail now and then."""
        for attempt in range(5):
            r = _gh("release", "upload", self.tag, *files, "--clobber", check=False)
            if r.returncode == 0:
                return
            log.warning("upload to %s failed (attempt %d): %s", self.tag, attempt + 1, (r.stderr or "").strip()[:300])
            time.sleep(10 * (attempt + 1))
            if len(files) > 1:                       # retry one by one so one bad file cannot block the rest
                for f in files:
                    self._upload([f])
                return
        raise RuntimeError(f"could not upload {files} to {self.tag}")

    # ---------- read / write ----------
    def _path(self, dataset: str, year: int) -> Path:
        return self.dir / f"{dataset}_{year}.parquet"

    def files(self, dataset: str) -> list[str]:
        """The year files of a dataset. `shares_*` alone would also take in `shares_hist_2019.parquet`, which is another dataset."""
        return [f for f in sorted(glob.glob(str(self.dir / f"{dataset}_*.parquet"))) if Path(f).stem[len(dataset) + 1:].isdigit()]

    def append(self, dataset: str, df: pd.DataFrame, keys=("date", "code")) -> None:
        if df is None or df.empty:
            return
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        for year, part in df.groupby(df["date"].dt.year):
            p = self._path(dataset, int(year))
            new, old = part, None
            if p.exists():
                old = pd.read_parquet(p)
                part = pd.concat([old, part], ignore_index=True)
            part = part.drop_duplicates(list(keys), keep="last").sort_values(list(keys)).reset_index(drop=True)
            if old is not None and part.equals(old):
                continue                                     # nothing new: no upload
            self.new_rows.setdefault(p, []).append(new.copy())
            part.to_parquet(p, index=False, compression="zstd")
            self.dirty.add(p)
        self._cache.pop(dataset, None)

    def rewrite(self, dataset: str, df: pd.DataFrame) -> None:
        """Replace a dataset wholesale (used to purge bad rows); every year file is re-uploaded as-is."""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        years = {int(Path(f).stem.rsplit("_", 1)[1]) for f in self.files(dataset)}
        for y in years | set(df["date"].dt.year.unique().tolist()):
            p = self._path(dataset, int(y))
            part = df[df["date"].dt.year == y]
            part.sort_values([k for k in ("date", "code", "cusip") if k in df.columns]).to_parquet(p, index=False, compression="zstd")
            self.dirty.add(p)
            self.replaced.add(p)
        self._cache.pop(dataset, None)

    def load(self, dataset: str, since: dt.date | None = None) -> pd.DataFrame:
        if dataset not in self._cache:
            files = self.files(dataset)
            if not files:
                return pd.DataFrame()
            parts = [pd.read_parquet(f) for f in files]
            if self.only is not None and "code" in parts[0].columns and dataset not in ("bench", "taifex"):
                parts = [d[d["code"].isin(self.only)] for d in parts]
            df = pd.concat(parts, ignore_index=True)
            del parts
            if not (self.lean and len(df) > 300_000):
                self._cache[dataset] = df
        else:
            df = self._cache[dataset]
        if since is not None and not df.empty and df["date"].min() < pd.Timestamp(since):
            df = df[df["date"] >= pd.Timestamp(since)]           # only copy when there is something to cut
        return df

    def each(self, dataset: str, since=None):
        """The files of a dataset one after the other, for tables that are too large to hold at once. Nothing is kept."""
        for f in self.files(dataset):
            d = pd.read_parquet(f)
            if since is not None and len(d):
                d = d[d["date"] >= pd.Timestamp(since)]
            if len(d):
                yield d

    def dates(self, dataset: str) -> set[dt.date]:
        df = self.load(dataset)
        if df.empty:
            return set()
        return set(pd.to_datetime(df["date"].unique()).date)

    def save_meta(self, name: str, obj) -> None:
        """Small JSON state kept next to the data (e.g. optimized parameters); uploaded right away."""
        p = self.dir / f"{name}.json"
        p.write_text(json.dumps(obj, ensure_ascii=False, default=str, indent=1))
        if IN_CI:
            self._ensure()
            self._upload([str(p)])

    def load_meta(self, name: str):
        p = self.dir / f"{name}.json"
        if IN_CI and not p.exists():
            _gh("release", "download", self.tag, "-D", str(self.dir), "--clobber", "-p", p.name, check=False)
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except Exception as e:
            log.warning("could not read %s: %s", p.name, e)
            return None
