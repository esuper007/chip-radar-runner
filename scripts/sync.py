"""Helper of the scheduled task that keeps the dashboard page up to date. Runs in the task's own workspace.

  python3 scripts/sync.py refresh [--all] [--minutes 28]   start the daily job of every market whose results are old, wait for it
  python3 scripts/sync.py collect OUT PREV                 copy the published results to OUT/data, list the files that changed since
                                                           PREV (= data/_sync.json of the page, "-" if there is none)
  python3 scripts/sync.py remind OUT WATCH PREFS STATE     text of the reminder + the new state (WATCH, PREFS, STATE: json files or "-")

Exit code 3 = nothing to do. Needs `gh` with access to both repositories. Nothing here prints prices or holdings of others.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUNNER, DATA = "esuper007/chip-radar-runner", "esuper007/chip-radar"
MARKETS = {"tw": "台股", "us": "美股", "cn": "陸股", "hk": "港股", "jp": "日股"}
# UTC offset, and the local hour from which the day's chip data is published
READY = {"tw": (8, 21.75), "us": (-5, 18.5), "cn": (8, 18.0), "hk": (8, 18.5), "jp": (9, 18.0)}


def gh(*a, check=True) -> str:
    r = subprocess.run(["gh", *a], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout


def expected(m: str) -> dt.date:
    """Latest weekday whose data should be out. Exchange holidays are not known here: the job then simply finds nothing new."""
    off, hour = READY[m]
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(hours=off)
    d = now.date() if now.hour + now.minute / 60 >= hour else now.date() - dt.timedelta(days=1)
    while d.weekday() > 4:
        d -= dt.timedelta(days=1)
    return d


def fetch_dist() -> Path:
    d = Path(tempfile.mkdtemp())
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "dist", f"https://github.com/{DATA}", str(d)], check=True)
    return d


def asof(d: Path, m: str) -> str:
    p = d / m / "summary.js"
    return json.loads(p.read_text())["asof"] if p.exists() else ""


def runs() -> list[dict]:
    return json.loads(gh("api", f"repos/{RUNNER}/actions/workflows/market-daily.yml/runs?per_page=30"))["workflow_runs"]


def refresh(force: bool, minutes: float) -> None:
    d = fetch_dist()
    have = {m: asof(d, m) for m in MARKETS}
    old = [m for m in MARKETS if force or have[m] < str(expected(m))]
    print("資料日", have, "需要更新", old or "無")
    if not old:
        sys.exit(3)
    busy = [r for r in runs() if r["status"] != "completed"]
    t0 = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not busy or force:
        for m in old:
            gh("api", "-X", "POST", f"repos/{RUNNER}/actions/workflows/market-daily.yml/dispatches", "-f", "ref=main", "-f", f"inputs[market]={m}")
            time.sleep(1)
    end = time.time() + minutes * 60
    time.sleep(20)
    while time.time() < end:
        r = [x for x in runs() if x["status"] != "completed" or x["created_at"] >= t0]
        left = [x for x in r if x["status"] != "completed"]
        if r and not left:
            break
        time.sleep(30)
    d2 = fetch_dist()
    now = {m: asof(d2, m) for m in MARKETS}
    bad = [x["id"] for x in runs() if x["created_at"] >= t0 and x["conclusion"] not in (None, "success")]
    print("更新後", now, "失敗的工作", bad or "無", "" if time.time() < end else "（等待逾時，工作可能還在跑）")


def collect(out: Path, prev: str) -> None:
    d = fetch_dist()
    old = json.loads(Path(prev).read_text()).get("files", {}) if prev != "-" else {}
    data = out / "data"
    shutil.rmtree(data, ignore_errors=True)
    files, asofs = {}, {}
    for m in MARKETS:
        for f in sorted((d / m).glob("*.js")):
            json.loads(f.read_text())                       # must be valid JSON: the page cannot read anything else
            t = data / m / f.name
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, t)
            files[f"data/{m}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
        asofs[m] = asof(d, m)
    changed = [k for k, v in files.items() if old.get(k) != v]
    gone = [k for k in old if k not in files]
    (data / "_sync.json").write_text(json.dumps({"synced_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "asof": asofs, "files": files}))
    if not changed and not gone:
        print("沒有變動", asofs)
        sys.exit(3)
    up = changed + ["data/_sync.json"]
    print(json.dumps({"asof": asofs, "files": [{"as": k, "path": str((out / k).resolve())} for k in up], "remove": gone}, ensure_ascii=False))


def load(p: str) -> dict:
    if p == "-" or not Path(p).exists():
        return {}
    x = json.loads(Path(p).read_text() or "{}")
    return x.get("data", x) if isinstance(x, dict) else {}


def remind(out: Path, watch: str, prefs: str, state: str) -> None:
    items, pref, seen = load(watch).get("items", []), load(prefs), load(state)
    freq = pref.get("freq") if pref.get("freq") in ("M", "Q") else "M"
    msg, new = [], {"markets": {}}
    for m, name in MARKETS.items():
        s = json.loads((out / "data" / m / "summary.js").read_text())
        was = seen.get("markets", {}).get(m, {})
        cur = {"asof": s["asof"], "own": {}, "data": [x["name"] for x in s["alerts"].get("data", [])]}
        mine = [x["c"] for x in items if x.get("m") == m]
        lines = []
        late = (expected(m) - dt.date.fromisoformat(s["asof"])).days
        cur["late"] = late > 4
        if cur["late"] and not was.get("late"):
            lines.append(f"資料停在 {s['asof']}，已經 {late} 天沒有更新")
        for x in cur["data"]:
            if x not in was.get("data", []):
                lines.append(f"資料檢查需要注意：{x}")
        if "v" in s:
            vk = (pref.get("ver") or {}).get(m)
            vk = vk if vk in s["v"] else next(iter(s["v"]))
            rows = {r["c"]: r for r in json.loads((out / "data" / m / "screen.js").read_text())["rows"]}
            nm = lambda c, n: c if m == "us" else f"{n} {c}"
            b, R = s["v"][vk]["book"][freq], s["rule"]
            if s["asof"] != was.get("asof"):
                sell = [h for h in b["held"] if h["s"] == "sell"]
                if sell or b["buys"]:
                    lines.append(f"模型下一個交易日收盤：賣 {'、'.join(nm(h['c'], h['n']) for h in sell) or '無'}；買 {'、'.join(nm(h['c'], h['n']) for h in b['buys']) or '無'}")
                left = (dt.date.fromisoformat(b["next"]) - dt.date.fromisoformat(s["asof"])).days
                if 0 < left <= 4 and was.get("next") != b["next"]:
                    lines.append(f"{b['next']} 是調整日，當天收盤後看新名單")
                    cur["next"] = b["next"]
                else:
                    cur["next"] = was.get("next")
            else:
                cur["next"] = was.get("next")
            for c in mine:
                r = rows.get(c)
                k = (r or {}).get("k", {}).get(vk, [None])[0]
                st = "none" if k is None else "keep" if k >= 100 - R["keep"] else "wait" if k >= 100 - R["exit"] else "out"
                cur["own"][c] = st
                if st == was.get("own", {}).get(c) or st == "none" or (st == "keep" and c not in was.get("own", {})):
                    continue
                bad = [s["gates"][g]["name"] for g in s["v"][vk]["gates"] if (r["g"].get(g) or 0) < R["pass"]]
                why = f"（總分 {k}{'，沒過：' + '、'.join(bad) if bad else ''}）"
                lines.append({"out": "你的持股該換掉：", "wait": "你的持股掉出前 15%，下次調整日賣：", "keep": "你的持股回到續抱："}[st] + nm(c, r["n"]) + why)
        new["markets"][m] = cur
        if lines:
            msg += [f"【{name}】資料日 {s['asof']}"] + ["・" + x for x in lines]
    Path(out / "state.json").write_text(json.dumps(new, ensure_ascii=False))
    print("\n".join(msg) if msg else "沒有新提醒")
    if not msg:
        sys.exit(3)


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "refresh":
        refresh("--all" in a, float(a[a.index("--minutes") + 1]) if "--minutes" in a else 28)
    elif c == "collect":
        collect(Path(a[0]), a[1])
    elif c == "remind":
        remind(Path(a[0]), *a[1:4])
