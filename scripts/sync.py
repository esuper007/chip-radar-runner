"""Helper of the scheduled task that updates the dashboard page (scripts/task.md). Runs in the task's own workspace.

  python3 scripts/sync.py swap PREV              the adjustment days the page is waiting for: start the jobs that are missing, wait up to
                                                 8 minutes (PREV = data/_sync.json of the page)
  python3 scripts/sync.py refresh [--all]        the same for every market whose results are old, whatever day it is
  python3 scripts/sync.py wait                   wait another 8 minutes
  python3 scripts/sync.py collect OUT PREV       copy the published results to OUT/data, list the files that changed since PREV ("-" if none) and
                                                 data/_sync.json, which tells the page when it was last checked
  python3 scripts/sync.py orders OUT PREV PREFS  text of the notification: what to sell and buy today (PREFS = the viewer's choices, "-" if none)

Exit code 3 = nothing to do, 4 = not there yet, call again. Needs `gh` with access to both repositories. Nothing here prints prices.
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
from zoneinfo import ZoneInfo

RUNNER, DATA = "esuper007/chip-radar-runner", "esuper007/chip-radar"
MARKETS = {"tw": "台股", "us": "美股", "cn": "陸股", "hk": "港股", "jp": "日股"}
RULE = ("tw", "us", "cn")                                # markets with a rule; adjustment days exist only for these
WEEK = "一二三四五六日"
# UTC offset, and the local hour from which the day's chip data is published
READY = {"tw": (8, 21.75), "us": (-5, 18.5), "cn": (8, 18.0), "hk": (8, 18.5), "jp": (9, 18.0)}


def gh(*a, check=True) -> str:
    r = subprocess.run(["gh", *a], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def expected(m: str, shut=()) -> dt.date:
    """Latest trading day whose data should be out. `shut`: weekdays without trading; where none are known the job simply finds nothing new."""
    off, hour = READY[m]
    now = utcnow() + dt.timedelta(hours=off)
    d = now.date() if now.hour + now.minute / 60 >= hour else now.date() - dt.timedelta(days=1)
    while d.weekday() > 4 or str(d) in shut:
        d -= dt.timedelta(days=1)
    return d


def next_open(day: str, shut=()) -> str:
    d = dt.date.fromisoformat(day) + dt.timedelta(days=1)
    while d.weekday() > 4 or str(d) in shut:
        d += dt.timedelta(days=1)
    return str(d)


def fetch_dist() -> Path:
    d = Path(tempfile.mkdtemp())
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "dist", f"https://github.com/{DATA}", str(d)], check=True)
    return d


def summary(d: Path, m: str) -> dict:
    p = d / m / "summary.js"
    return json.loads(p.read_text()) if p.exists() else {}


def asof(d: Path, m: str) -> str:
    return summary(d, m).get("asof", "")


def held(d: Path) -> dict:
    """{market or "mix": {"why": [...], "at": ...}} of everything whose newest results did not pass the acceptance. The page keeps the version before."""
    out = {}
    for m in [*MARKETS, "mix"]:
        p = d / "_accept" / f"{m}.json"
        x = json.loads(p.read_text()) if p.exists() else {"ok": True}
        if not x["ok"]:
            out[m] = {"why": x["failed"], "at": x["at"], "asof": x.get("asof")}
    return out


def shut(s: dict) -> list[str]:
    return (s.get("closed") or {}).get("days") or []


def due(s: dict) -> dict:
    """What the page waits for next: the new list is worked out after the close of `day`; the viewer trades on `trade`, the
    session after it, and gets the list that morning at eight in Taiwan (`at`, UTC)."""
    day = next(iter(s["v"].values()))["book"]["M10"]["next"]
    t = next_open(day, shut(s))
    return {"day": day, "trade": t, "at": f"{t}T00:00:00Z"}


def runs() -> list[dict]:
    r = json.loads(gh("api", f"repos/{RUNNER}/actions/workflows/market-daily.yml/runs?per_page=40"))["workflow_runs"]
    return [{"id": x["id"], "m": x["display_title"].split()[-1], "status": x["status"], "ok": x["conclusion"] == "success", "at": x["created_at"]} for x in r]


def ready_at(m: str, d: dt.date) -> str:
    """UTC time from which a run can have seen the data of day d."""
    off, hour = READY[m]
    return (dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=hour - off)).strftime("%Y-%m-%dT%H:%M:%SZ")


def stale(m: str, have: str, mine: list[dict], off=()) -> bool:
    """Is a new run worth it? Not when the day is there, nor when a run after the data was due found nothing newer
    less than six hours ago: a holiday nobody announced, or a source that is late."""
    day = expected(m, off)
    if have >= str(day):
        return False
    since = max(ready_at(m, day), (utcnow() - dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return not any(x["ok"] and x["at"] >= since for x in mine)


def start(m: str) -> None:
    gh("api", "-X", "POST", f"repos/{RUNNER}/actions/workflows/market-daily.yml/dispatches", "-f", "ref=main", "-f", f"inputs[market]={m}")
    time.sleep(1)


def swap(prev: str, minutes: float = 8) -> None:
    now = utcnow()
    want = {m: x["day"] for m, x in (json.loads(Path(prev).read_text()).get("due") or {}).items() if x["at"] <= now.strftime("%Y-%m-%dT%H:%M:%SZ")}
    if not want:
        print("還沒到換股的日子")
        sys.exit(3)
    def missing(d: Path) -> list:
        """Not there yet. A day that was worked out but did not pass is not waited for: another run gives the same result."""
        no = held(d)
        return [m for m, day in want.items() if asof(d, m) < day and not (no.get(m, {}).get("asof") or "") >= day]
    left = missing(fetch_dist())
    if left:
        log, late = runs(), []
        for m in left:
            mine = [x for x in log if x["m"] == m]
            if any(x["status"] != "completed" for x in mine):
                continue
            # a run that saw the day's publication and did not bring it: the source is late, try again after 20 minutes
            if any(x["at"] >= max(ready_at(m, dt.date.fromisoformat(want[m])), (now - dt.timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")) for x in mine):
                late.append(m)
            else:
                start(m)
        time.sleep(15)
        end = time.time() + minutes * 60
        while time.time() < end and (len(late) == len(left) or any(x["status"] != "completed" for x in runs() if x["m"] in left)):
            time.sleep(20)
        left = missing(fetch_dist())
    if left:
        print("換股日的資料還沒到齊", {m: want[m] for m in left})
        sys.exit(4)
    d = fetch_dist()
    print("換股日的資料到齊了", want, "沒有通過驗收，保留舊版", {m: x["why"] for m, x in held(d).items()} or "無")


def refresh(force: bool) -> None:
    d = fetch_dist()
    have = {m: asof(d, m) for m in MARKETS}
    log = runs()
    old = []
    for m in MARKETS:
        mine = [x for x in log if x["m"] == m]
        if not force and not stale(m, have[m], mine, shut(summary(d, m))):
            continue
        if not any(x["status"] != "completed" for x in mine):
            start(m)
        old.append(m)
    print("資料日", have, "更新中", old or "無")
    if not old:
        sys.exit(3)
    time.sleep(15)
    wait(8)


def wait(minutes: float) -> None:
    """Exit code 4 = still running, call again."""
    end = time.time() + minutes * 60
    while True:
        r = runs()
        left = [x["m"] for x in r if x["status"] != "completed"]
        if not left:
            break
        if time.time() > end:
            print("還在跑", left)
            sys.exit(4)
        time.sleep(20)
    d = fetch_dist()
    since = (utcnow() - dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    print("更新後資料日", {m: asof(d, m) for m in MARKETS}, "近兩小時失敗的工作", [x["m"] for x in r if x["at"] >= since and not x["ok"]] or "無",
          "沒有通過驗收，保留舊版", {m: x["why"] for m, x in held(d).items()} or "無")


def collect(out: Path, prev: str) -> None:
    d = fetch_dist()
    old = json.loads(Path(prev).read_text()).get("files", {}) if prev != "-" else {}
    data = out / "data"
    shutil.rmtree(data, ignore_errors=True)
    files, asofs = {}, {}
    for m in [*MARKETS, "mix"]:                             # mix = the three markets as one portfolio
        for f in sorted((d / m).glob("*.js")):
            json.loads(f.read_text())                       # must be valid JSON: the page cannot read anything else
            t = data / m / f.name
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, t)
            files[f"data/{m}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
        if m in MARKETS:
            asofs[m] = asof(d, m)
    changed = [k for k, v in files.items() if old.get(k) != v]
    gone = [k for k in old if k not in files]
    (data / "_sync.json").write_text(json.dumps({"synced_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "asof": asofs,
                                                 "due": {m: due(summary(d, m)) for m in RULE}, "held": held(d), "files": files}, ensure_ascii=False))
    up = changed + ["data/_sync.json"]
    print(json.dumps({"asof": asofs, "files": [{"as": k, "path": str((out / k).resolve())} for k in up], "remove": gone}, ensure_ascii=False))


def load(p: str) -> dict:
    if p == "-" or not Path(p).exists():
        return {}
    x = json.loads(Path(p).read_text() or "{}")
    return x.get("data", x) if isinstance(x, dict) else {}


def when(m: str, day: str) -> str:
    """The day and the hour in Taiwan at which the orders of a market are placed."""
    d = dt.date.fromisoformat(day)
    today = (utcnow() + dt.timedelta(hours=8)).date()
    if m == "us":
        o = dt.datetime(d.year, d.month, d.day, 9, 30, tzinfo=ZoneInfo("America/New_York")).astimezone(ZoneInfo("Asia/Taipei"))
        return ("今晚" if d == today else f"{d.month}/{d.day}（{WEEK[d.weekday()]}）晚上") + f" {o.hour - 12}:30 後"
    return ("今天" if d == today else f"{d.month}/{d.day}（{WEEK[d.weekday()]}）") + (" 13:30 收盤前" if m == "tw" else " 15:00 收盤前")


def orders(out: Path, prev: str, prefs: str) -> None:
    """The notification: the first line says it all, then one line for each market that has something to do. The viewer's own number
    of shares is on the page."""
    pref, was = load(prefs), (json.loads(Path(prev).read_text()).get("due") or {}) if prev != "-" else {}
    now, new = utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), pref.get("v", 0) >= 3
    freq = pref["freq"] if pref.get("freq") in ("M", "Q") else "M"
    size = pref["n"] if new and pref.get("n") in ("20", "10") else "10"                        # as on the page
    msg, n, nxt, late, today, swapped = [], [0, 0, 0], [], [], False, False
    p = out / "data" / "_sync.json"
    no = json.loads(p.read_text()).get("held") or {} if p.exists() else {}
    for m in RULE:
        if m == "cn" and pref.get("split") == "c":                                             # this split buys no Chinese stocks
            continue
        s = summary(out / "data", m)
        vk, x, d = (pref.get("ver") or {}).get(m), was.get(m) or {}, due(s)
        b = s["v"][vk if vk in s["v"] else next(iter(s["v"]))]["book"][freq + size]
        nm = (lambda h: h["c"]) if m == "us" else (lambda h: h["n"])
        nxt.append((d["trade"], MARKETS[m]))
        if x and x["at"] <= now and x["day"] > s["asof"]:
            if m not in no:
                late.append(MARKETS[m])
            continue
        old = bool(x) and x["day"] < s["asof"] and d["day"] != x["day"]                        # updated later than planned: the model has already traded
        swapped |= bool(b.get("today")) or old
        sell, buy = [h for h in b["held"] if h["s"] == "sell"], b["buys"]
        if old:
            sell += [h for h in b["closed"] if x["trade"] <= h["x"] <= s["asof"]]
            buy = buy + [h for h in b["held"] if x["trade"] <= h["d"] <= s["asof"] and h["s"] != "sell"]
        do = [f"{word} {'、'.join(map(nm, hs))}" for word, hs in (("賣", sell), ("買", buy)) if hs]
        cut = [f"{nm(h)} {'減' if h['to'] < h['w'] else '加'}到 {h['to']:.0%}" for h in b["held"] if h.get("to")]
        k = b.get("core") or {}
        if k.get("do"):
            cut.append(f"{nm(k)} {'減到' if k['do'] == 'sell' else '補到'} {k['k']:.0%}")
        n = [n[0] + len(sell), n[1] + len(buy), n[2] + len(cut)]
        if do or cut:
            t = when(m, next_open(s["asof"], shut(s)))
            today |= t[0] == "今"
            msg.append(f"{MARKETS[m]}（{t}{'，補做' if old else ''}）：{'；'.join(do + cut)}")
    head = "、".join(f"{w} {c} 檔" for w, c in zip(("賣", "買", "調整"), n) if c)
    if head:
        msg.insert(0, f"籌碼雷達：{'今天' if today else ''}{'換股' if swapped else '有單子'}，{head}")
        msg.append("要賣幾股、買幾股，看頁面")
    if late:
        msg.append(f"{'、'.join(late)}的官方資料還沒到齊，名單還沒算出來，先不要動")
    if no:
        quiet = not msg
        msg += [f"{MARKETS.get(m, '三市場組合')}的新資料沒有通過驗收，頁面保留 {(summary(out / 'data', m).get('asof') or '') if m != 'mix' else ''}".rstrip()
                + f" 舊版，先不要照{MARKETS.get(m, '三市場組合')}下單。沒過的是：{'；'.join(x['why'][:3])}" for m, x in no.items()]
        if quiet:
            msg.insert(0, f"籌碼雷達：{'、'.join(MARKETS.get(m, '三市場組合') for m in no)}沒有通過驗收，保留舊版")
    if not msg:
        t = min(nxt)[0]
        who = "、".join(w for d, w in nxt if d == t)
        msg = [f"籌碼雷達：不用動，持股都續抱。下次換股 {int(t[5:7])}/{int(t[8:])}（{WEEK[dt.date.fromisoformat(t).weekday()]}），{who}"]
    print("\n".join(msg))


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "swap":
        swap(a[0])
    elif c == "refresh":
        refresh("--all" in a)
    elif c == "wait":
        wait(8)
    elif c == "collect":
        collect(Path(a[0]), a[1])
    elif c == "orders":
        orders(Path(a[0]), *a[1:3])
