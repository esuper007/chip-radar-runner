"""Does the acceptance notice mistakes? python acceptance/mutants.py <folder for the invented markets> [name ...]

Every line of MUTANTS puts one mistake into a copy of the program, builds the invented markets with it and runs the acceptance. All of them
have to be caught, and the program as it is has to pass. Exit code: how many were missed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P, M = "pipeline/", "pipeline/markets/"
PAGE = "dashboard/index.html"
# name, file, what stands there, what the mistake makes of it, market, the check that has to notice
MUTANTS = [
    # raw data and units
    ("today's share count is used for the past", M + "us.py", 'shares = W(h, "shares", 400, "float64")', 'shares = W(h, "shares", 400, "float64").bfill()', "us", "recalc"),
    ("borrowed shares counted in lots", M + "tw.py", 'f["sbl_dtc"] = sbl_bal / adv ', 'f["sbl_dtc"] = sbl_bal / 1000 / adv ', "tw", "recalc"),
    ("a split turned the wrong way round", P + "prices.py", "lr[p, col[c]] += np.log(r)", "lr[p, col[c]] -= np.log(r)", "us", "recalc"),
    ("price without dividends", M + "cn.py", 'W(price, "adj_close", 0, "float64")', 'W(price, "close", 0, "float64")', "cn", "recalc"),
    ("three rows taken for three months", M + "tw.py", 'r = every.merge(r, on=["code", "m"], how="left")', "r = r", "tw", "recalc"),
    # missing figures
    ("missing figures become zero", P + "gates.py", "return a if fill is None else np.where(np.isnan(a), fill.values[rows], a)", "return np.nan_to_num(a)", "tw", "recalc"),
    ("a missing gate is left out of the average", P + "gates.py", "t = np.where(np.isfinite(G[k]), t, np.nan)", "pass", "tw", "properties"),
    ("a list that did not arrive counts as 'not on it'", P + "factors.py", "n = n[n >= LISTED_ROWS]", "n = n[n >= 0]; n = n.reindex(pd.MultiIndex.from_product([np.unique(group), cal]), fill_value=1)", "tw", "recalc"),
    # what was not known yet
    ("margin of the same evening (China)", M + "cn.py", 'M = lambda col: W(mg, col, 3, "float64").shift(1)', 'M = lambda col: W(mg, col, 3, "float64")', "cn", "recalc"),
    ("fund reports known on the last day of the quarter", M + "us.py", 'held = W(q, "inst_shares", lag, "float64").shift(32)', 'held = W(q, "inst_shares", lag, "float64")', "us", "recalc"),
    ("share counts before they were reported", M + "us.py", "SHARES_LAG = 10 ", "SHARES_LAG = -400 ", "us", "recalc"),
    ("shareholder counts on the day of the count", M + "cn.py", 'gd = gd.assign(count=pd.to_datetime(gd["date"]), date=gdhs_public(gd))', 'gd = gd.assign(count=pd.to_datetime(gd["date"]), date=pd.to_datetime(gd["date"]))', "cn", "recalc"),
    ("an older shareholder count replaces the newest", M + "cn.py", 'return gd[gd["count"] >= gd.groupby("code")["count"].cummax()]', 'return gd.sort_values(["date", "count"], ascending=[True, False], kind="stable")', "cn", "recalc"),
    ("bought at the close that gave the signal", P + "strategy.py", "ret = ex[1:] / ex[:-1] - 1", "ret = np.vstack([ex[2:], ex[-1:]]) / ex[1:] - 1", "tw", "recalc"),
    ("the security that wins in the end is ranked from the start", M + "us.py", "n = holders.reindex(columns=codes).sort_index().expanding().mean().round(6)", "n = holders.reindex(columns=codes).sort_index(); n.iloc[:] = n.mean().values", "us", "recalc"),
    ("a new ticker takes the company's past with it", M + "us.py", "f13 = f13.assign(code=filed_codes(f13, ftd, px.notna()))", 'f13 = f13.assign(code=f13["cusip"].map(cusip_codes(ftd, codes)))', "us", "recalc"),
    # days that are wrong as a whole
    ("a typhoon is a session", P + "prices.py", "        df = df[~d.isin(closed)]", "        pass", "tw", "recalc"),
    ("a day without volumes is a day without trading", P + "prices.py", "where(~(d.isin(unknown) & none))", "where(~(d.isin(unknown) & none), 0)", "hk", "recalc"),
    ("the exchange's closes of a half day are not used", M + "hk.py", "close=np.where(ok, c, price[\"close\"])", "close=price[\"close\"]", "hk", "recalc"),
    # backtest
    ("no tax on sales", P + "strategy.py", '"tw": (0.001425 + SLIP, 0.001425 + 0.003 + SLIP)', '"tw": (0.001425 + SLIP, 0.001425 + SLIP)', "tw", "recalc"),
    ("delisted companies are left out", P + "gates.py", 'ctx = S.make_ctx(fs, bench, S.MIN_VALUE[mk] * SOFT)', 'ctx = S.make_ctx(fs, bench, S.MIN_VALUE[mk] * SOFT); ctx.ok &= np.isfinite(ctx.px[-30:]).any(axis=0)', "tw", "recalc"),
    ("a delisting is known on the last day of trading", P + "strategy.py", "GONE = 60 ", "GONE = 0 ", "us", "recalc"),
    ("trades on days without a trade", P + "factors.py", "return px.where((vol != 0) & (px > 0) & (close > 0))", "return px", "us", "recalc"),
    ("listed for a year counts the emerging board", M + "tw.py", 'fs_.raw["age"] = official.notna().cumsum()', 'fs_.raw["age"] = (px.notna() | fs_.raw["value20"].notna()).cumsum() + 120', "tw", "recalc"),
    ("sells below the best half instead of 40%", P + "gates.py", 'EXITS.get((ctx.market, vk), EXIT)}', 'EXITS.get((ctx.market, vk), EXIT) - .1}', "tw", "recalc"),
    ("equal totals told apart by the last digit", P + "strategy.py", "SAME_RANK = 9 ", "SAME_RANK = 17 ", "tw", "recalc"),
    ("the year 2021 is part of the first half", P + "gates.py", 'OOS_FROM = "2021-01-01"', 'OOS_FROM = "2022-01-01"', "tw", "recalc"),
    ("no exchange rates in the three-market portfolio", P + "mix.py", "if c and fx is not None:", "if False:", "mix", "recalc"),
    ("looking once a month: what was missed is never made up for", P + "study.py", "done[vk] = [daily, catch_up(ctx, daily, n, slip)]", 'done[vk] = [daily, G.run(ctx, tot, buy, "M", n, slip, **{**way, "exit_": None})[0]]', "tw", "study"),
    # the page
    ("a missing figure is shown as zero", PAGE, 'const num = (v, d = 1) => v == null || isNaN(v) ? "—" : ', "const num = (v, d = 1) => ", "tw", "page"),
    ("'keep' from 80 instead of 85", PAGE, "if (k >= 85) return {cls:\"go\", t:\"續抱\"", "if (k >= 80) return {cls:\"go\", t:\"續抱\"", "tw", "page"),
    ("percentages ten times too large", PAGE, "num(r0(v * 100, d), d) + \"%\"", "num(r0(v * 1000, d), d) + \"%\"", "tw", "page"),
    ("wider than the phone", PAGE, '<main id="main">', '<main id="main" style="min-width:520px">', "tw", "page"),
]
ENV = {**os.environ, "GITHUB_ACTIONS": "", "PYTHONWARNINGS": "ignore"}


def sh(*a, cwd: Path, **env) -> subprocess.CompletedProcess:
    return subprocess.run([str(x) for x in a], cwd=cwd, capture_output=True, text=True, env={**ENV, **env})


def build(code: Path, work: Path, market: str, *cmds: str) -> bool:
    """Runs in `work` (raw data in work/store, results in work/dist)."""
    for c in cmds:
        r = sh(sys.executable, "-m", "pipeline.run", c, market, cwd=work, PYTHONPATH=str(code), CHIP_DATA_DIR=str(work / "store"))
        if r.returncode:
            print(r.stderr[-800:])
            return False
    return True


def verdict(code: Path, work: Path, market: str, check: str) -> tuple[bool, str]:
    """(passed, what was said)"""
    if check in ("recalc", "study"):
        r = sh(os.environ["RECALC"], *(["-study"] if check == "study" else []), "none" if market == "mix" else "store", "dist", market, cwd=work)
        said = [x for x in r.stdout.splitlines() if x.startswith("DIFF")]
        if "fields compared" not in r.stdout:
            return False, "the second program stopped: " + (r.stdout + r.stderr)[-200:]
    elif check == "properties":
        r = sh(sys.executable, code / "acceptance" / "properties.py", "store", market, cwd=work)
        said = [x for x in r.stdout.splitlines() if x.startswith("FAIL")]
    else:
        r = sh(sys.executable, code / "acceptance" / "page.py", "dist", "--quick", f"--only={market}", cwd=work)
        said = [x for x in r.stdout.splitlines() if x.startswith("FAIL")]
        if "stocks opened" not in r.stdout:
            return False, "the page check stopped: " + (r.stdout + r.stderr)[-300:]
    return r.returncode == 0, f"{len(said)} checks, first: {' '.join(said[0].split()[1:])[:90]}" if said else ""


def main() -> None:
    base = Path(sys.argv[1]).resolve()
    names = sys.argv[2:]
    if not os.environ.get("RECALC"):
        sys.path.insert(0, str(HERE))
        from check import program
        os.environ["RECALC"] = program()
    base.mkdir(parents=True, exist_ok=True)
    bad = 0
    if not (base / "dist" / "mix" / "summary.js").exists():
        shutil.rmtree(base / "store", ignore_errors=True)
        sh(sys.executable, HERE / "fake.py", "store", cwd=base)
        for m in ("tw", "us", "cn", "hk", "jp"):
            if not build(ROOT, base, m, *(["study"] if m in ("tw", "us", "cn") else []), "build"):
                raise SystemExit(f"{m} cannot be built")
        sh(sys.executable, "-m", "pipeline.mix", "dist", cwd=base, PYTHONPATH=str(ROOT))
    if not names:
        for m in ("tw", "us", "cn", "hk", "jp", "mix"):
            r = sh(os.environ["RECALC"], *(["-study"] if m in ("tw", "us", "cn") else []), "none" if m == "mix" else "store", "dist", m, cwd=base)
            print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:], flush=True)
            bad += r.returncode != 0
        for check in ("properties", "page"):
            r = sh(sys.executable, HERE / f"{check}.py", *(["store"] if check == "properties" else ["dist"]), cwd=base)
            print("\n".join(x for x in r.stdout.splitlines() if x.startswith("FAIL")) or check, "|", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-400:], flush=True)
            bad += r.returncode != 0
        print("the program as it is:", "passed" if not bad else f"{bad} checks NOT passed", flush=True)
    missed = []
    for name, file, old, new, market, check in MUTANTS:
        if names and not any(n in name for n in names):
            continue
        t0, tmp = time.time(), Path(tempfile.mkdtemp(prefix="mutant_"))
        code, work = tmp / "code", tmp / "work"
        for d in ("pipeline", "acceptance", "dashboard"):
            shutil.copytree(ROOT / d, code / d, ignore=shutil.ignore_patterns("__pycache__", "recalc"))
        f = code / file
        s = f.read_text()
        if s.count(old) != 1:
            print(f"STALE   {name}: the line is no longer there", flush=True)
            missed.append(name)
            continue
        f.write_text(s.replace(old, new))
        work.mkdir()
        for d in ("store", "dist"):
            shutil.copytree(base / d, work / d)
        if market == "mix":
            sh(sys.executable, "-m", "pipeline.mix", "dist", cwd=work, PYTHONPATH=str(code))
            ok = True
        else:
            ok = file == PAGE or check == "properties" or build(code, work, market, *(["study"] if check == "study" else []), "build")
        passed, said = verdict(code, work, market, check) if ok else (False, "it does not even build")
        print(f"{'MISSED' if passed or not ok else 'caught'}  {name}  ({check} {market}: {said}, {time.time() - t0:.0f} s)", flush=True)
        if passed or not ok:
            missed.append(name)
        shutil.rmtree(tmp)
    print(f"{sum(1 for m in MUTANTS if not names or any(n in m[0] for n in names)) - len(missed)} mistakes caught, {len(missed)} missed; the program itself: {bad} checks not passed")
    sys.exit(min(len(missed) + bad, 99))


if __name__ == "__main__":
    main()
