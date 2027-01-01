"""Only accepted results replace what is published; a refused market keeps its version and does not touch the others."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def git(*a, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def world(tmp_path):
    """A remote with published results of every market and a job folder with new results of Taiwan."""
    seed, remote, job = tmp_path / "seed", tmp_path / "remote.git", tmp_path / "job"
    for m in ("tw", "us", "mix"):
        (seed / m).mkdir(parents=True)
        (seed / m / "summary.js").write_text('"old"')
    git("init", "-q", "-b", "dist", cwd=seed), git("add", "-A", cwd=seed), git("commit", "-qm", "x", cwd=seed)
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(remote)], check=True)
    (job / "dist" / "tw").mkdir(parents=True), (job / "dist" / "_logs").mkdir()
    (job / "dist" / "tw" / "summary.js").write_text('"new"')
    (job / "dist" / "_logs" / "tw.log").write_text("log")
    # a stand-in for the portfolio: it writes "new"; and for its check: the answer is in MIX_OK
    (job / "pipeline").mkdir()
    (job / "pipeline" / "__init__.py").write_text("")
    (job / "pipeline" / "mix.py").write_text("import sys,pathlib\np=pathlib.Path(sys.argv[1])/'mix'\np.mkdir(exist_ok=True)\n(p/'summary.js').write_text('\"new\"')\n")
    (job / "check.py").write_text("import json,os,sys,pathlib\nok=os.environ.get('MIX_OK')=='1'\np=pathlib.Path(sys.argv[2])/'_accept'\n"
                                  "(p/'mix.json').write_text(json.dumps({'ok':ok,'failed':[] if ok else ['x']}))\nsys.exit(not ok)\n")
    return remote, job


def publish(world, note, mix="1"):
    remote, job = world
    if note is not None:
        (job / "dist" / "_accept").mkdir(exist_ok=True)
        (job / "dist" / "_accept" / "tw.json").write_text(json.dumps({"market": "tw", "ok": note, "failed": [] if note else ["總分"], "asof": "2027-01-11"}))
    py = job / "bin"
    py.mkdir(exist_ok=True)
    (py / "python").exists() or (py / "python").symlink_to(sys.executable)
    r = subprocess.run(["bash", str(ROOT / "scripts" / "publish_dist.sh")], cwd=job, capture_output=True, text=True,
                       env={**os.environ, "PATH": f"{py}:{os.environ['PATH']}", "MARKET": "tw", "DIST_REMOTE": str(remote), "CHECK": "check.py", "MIX_OK": mix})
    read = lambda p: subprocess.run(["git", "show", f"dist:{p}"], cwd=remote, capture_output=True, text=True).stdout
    return r.returncode, read


def test_accepted(world):
    code, read = publish(world, True)
    assert code == 0 and read("tw/summary.js") == '"new"' and read("us/summary.js") == '"old"' and read("mix/summary.js") == '"new"'
    assert json.loads(read("_accept/tw.json"))["ok"]


@pytest.mark.parametrize("note", [False, None])
def test_refused_or_never_checked(world, note):
    code, read = publish(world, note)
    assert code == 1 and read("tw/summary.js") == '"old"' and read("mix/summary.js") == '"old"' and read("us/summary.js") == '"old"'
    assert json.loads(read("_accept/tw.json"))["ok"] is False and read("_logs/tw.log") == "log"


def test_the_portfolio_is_refused_alone(world):
    code, read = publish(world, True, mix="0")
    assert code == 1 and read("tw/summary.js") == '"new"' and read("mix/summary.js") == '"old"'
    assert json.loads(read("_accept/mix.json"))["ok"] is False


def test_the_portfolio_check_works_without_raw_data():
    """The job of one market has no raw data of Taiwan: the exchange rates then come from Taiwan's checked results."""
    src = (ROOT / "scripts" / "publish_dist.sh").read_text()
    go = (ROOT / "acceptance" / "recalc" / "mix.go").read_text()
    assert '"${CHECK:-acceptance/check.py}" . "$W" mix' in src and 'if t.N == 0 {' in go and '"nav.json"' in go
