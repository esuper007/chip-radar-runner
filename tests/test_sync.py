"""The scheduled update: which day the page waits for, when a job is started, and what the notification says."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import sync  # noqa: E402

SHUT = {"tw": ["2027-01-01", "2027-02-02"], "us": ["2026-12-25", "2027-01-18"], "cn": ["2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12"]}
NEXT = {"tw": "2027-01-11", "us": "2027-01-19", "cn": "2027-01-11"}


def stock(c, n, s="keep", d="2026-11-12", **kw):
    return {"c": c, "n": n, "s": s, "d": d, **kw}


def make(d, asof="2026-12-24", nxt=None, **books):
    """Published results: books = {market: what its model portfolio looks like}."""
    for m in sync.MARKETS:
        s = {"asof": asof if isinstance(asof, str) else asof[m]}
        if m in sync.RULE:
            b = {"held": [stock("1", "甲"), stock("2", "乙")], "closed": [], "buys": [], "next": (nxt or NEXT)[m]} | books.get(m, {})
            s |= {"closed": {"to": "2027-12-31", "days": SHUT[m]}, "v": {"rev": {"book": {k: b for k in ("M10", "M20", "Q10", "Q20")}}}}
        (d / m).mkdir(parents=True, exist_ok=True)
        (d / m / "summary.js").write_text(json.dumps(s))
    return d


def at(monkeypatch, *t):
    monkeypatch.setattr(sync, "utcnow", lambda: sync.dt.datetime(*t))


def test_the_day_the_page_waits_for(tmp_path):
    due = {m: sync.due(sync.summary(make(tmp_path), m)) for m in sync.RULE}
    assert due["tw"] == {"day": "2027-01-11", "trade": "2027-01-12", "at": "2027-01-12T00:00:00Z"}          # eight in the morning in Taiwan
    assert due["us"]["trade"] == "2027-01-20"
    make(tmp_path, nxt={"tw": "2027-06-11", "us": "2027-01-15", "cn": "2027-02-04"})                         # a Friday; a long weekend; the spring festival
    assert [sync.due(sync.summary(tmp_path, m))["trade"] for m in sync.RULE] == ["2027-06-14", "2027-01-19", "2027-02-15"]


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """The two repositories: `jobs` are the runs, a finished run brings what `brings` says."""
    c = type("C", (), {"jobs": [], "started": [], "brings": {}, "asof": dict.fromkeys(sync.MARKETS, "2027-01-08"), "clock": 0})()
    prev = tmp_path / "prev.json"
    prev.write_text(json.dumps({"due": {"tw": {"day": "2027-01-11", "trade": "2027-01-12", "at": "2027-01-12T00:00:00Z"},
                                        "cn": {"day": "2027-01-11", "trade": "2027-01-12", "at": "2027-01-12T00:00:00Z"},
                                        "us": {"day": "2027-01-19", "trade": "2027-01-20", "at": "2027-01-20T00:00:00Z"}}}))

    def start(m):
        c.started.append(m)
        c.jobs.append({"m": m, "status": "in_progress", "ok": False, "at": sync.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")})

    def sleep(t):
        c.clock += t
        if c.clock >= 60:
            for x in c.jobs:
                if x["status"] != "completed":
                    x |= {"status": "completed", "ok": True}
                    c.asof[x["m"]] = c.brings.get(x["m"], c.asof[x["m"]])
    monkeypatch.setattr(sync, "start", start)
    monkeypatch.setattr(sync, "runs", lambda: [dict(x) for x in c.jobs])
    monkeypatch.setattr(sync, "fetch_dist", lambda: make(tmp_path / "dist", asof=c.asof))
    monkeypatch.setattr(sync.time, "sleep", sleep)
    monkeypatch.setattr(sync.time, "time", lambda: c.clock)

    def go():
        try:
            sync.swap(str(prev))
        except SystemExit as e:
            return e.code
        return 0
    c.go = go
    return c


def test_nothing_happens_on_other_days(cloud, monkeypatch):
    at(monkeypatch, 2027, 1, 11, 0, 12)                                     # the day before: the list does not exist yet
    assert cloud.go() == 3 and not cloud.started


def test_the_nightly_job_already_brought_the_day(cloud, monkeypatch):
    at(monkeypatch, 2027, 1, 12, 0, 12)
    cloud.asof |= {"tw": "2027-01-11", "cn": "2027-01-11"}
    assert cloud.go() == 0 and not cloud.started


def test_a_missing_day_is_fetched(cloud, monkeypatch):
    at(monkeypatch, 2027, 1, 12, 0, 12)
    cloud.asof["cn"], cloud.brings = "2027-01-11", {"tw": "2027-01-11"}
    assert cloud.go() == 0 and cloud.started == ["tw"]                      # the United States are not due


def test_a_late_source_is_asked_again_after_a_while(cloud, monkeypatch):
    at(monkeypatch, 2027, 1, 12, 0, 12)
    cloud.asof["cn"] = "2027-01-11"
    assert cloud.go() == 4 and cloud.started == ["tw"]
    at(monkeypatch, 2027, 1, 12, 0, 22)
    assert cloud.go() == 4 and cloud.started == ["tw"]                      # ten minutes later: too early
    at(monkeypatch, 2027, 1, 12, 0, 34)
    cloud.brings = {"tw": "2027-01-11"}
    assert cloud.go() == 0 and cloud.started == ["tw", "tw"]


@pytest.fixture
def told(tmp_path, monkeypatch, capsys):
    def go(prefs=None, due=None, asof="2027-01-11", nxt=None, **books):
        make(tmp_path / "data", asof=asof, nxt=nxt or {"tw": "2027-02-11", "cn": "2027-02-15", "us": "2027-01-19"}, **books)
        (tmp_path / "p.json").write_text(json.dumps({"data": prefs or {}}))
        day = {"day": "2027-01-11", "trade": "2027-01-12", "at": "2027-01-12T00:00:00Z"}
        (tmp_path / "prev.json").write_text(json.dumps({"due": due if due is not None else {"tw": day, "cn": day, "us": {"day": "2027-01-19", "trade": "2027-01-20", "at": "2027-01-20T00:00:00Z"}}}))
        sync.orders(tmp_path, str(tmp_path / "prev.json"), str(tmp_path / "p.json"))
        return capsys.readouterr().out.strip().split("\n")
    at(monkeypatch, 2027, 1, 12, 0, 25)
    return go


SWAP = {"today": True, "held": [stock("1", "甲", "sell"), stock("2", "乙"), stock("3", "丙", w=0.12, to=0.08)], "buys": [{"c": "4", "n": "丁"}, {"c": "5", "n": "戊"}]}


def test_the_notification(told):
    core = {"core": {"c": "2330", "n": "台積電", "w": 0.55, "k": 0.6, "do": "buy"}}
    assert told(tw=SWAP | core) == ["籌碼雷達：今天換股，賣 1 檔、買 2 檔、調整 2 檔", "台股（今天 13:30 收盤前）：賣 甲；買 丁、戊；丙 減到 8%；台積電 補到 60%", "要賣幾股、買幾股，看頁面"]


def test_a_sale_between_adjustment_days(told, monkeypatch):
    at(monkeypatch, 2027, 1, 20, 0, 25)
    text = told(asof={"tw": "2027-01-19", "us": "2027-01-19", "cn": "2027-01-19", "hk": "2027-01-19", "jp": "2027-01-19"}, due={}, nxt={"tw": "2027-02-11", "cn": "2027-02-15", "us": "2027-02-18"},
                tw={"held": [stock("1", "甲", "sell")]})
    assert text[:2] == ["籌碼雷達：今天有單子，賣 1 檔", "台股（今天 13:30 收盤前）：賣 甲"]


def test_nothing_to_change(told):
    assert told() == ["籌碼雷達：不用動，持股都續抱。下次換股 1/20（三），美股"]


def test_new_york_in_taiwan_time(told, monkeypatch):
    at(monkeypatch, 2027, 1, 20, 0, 25)
    us = {"today": True, "held": [stock("AAA", "A Corp", "sell")], "buys": [{"c": "BBB", "n": "B Corp"}]}
    nxt = {"tw": "2027-02-11", "cn": "2027-02-15", "us": "2027-02-18"}
    assert told(asof="2027-01-19", nxt=nxt, us=us)[1] == "美股（今晚 10:30 後）：賣 AAA；買 BBB"
    assert sync.when("us", "2027-07-20") == "7/20（二）晚上 9:30 後"


def test_updated_a_day_late(told, monkeypatch):
    at(monkeypatch, 2027, 1, 13, 0, 25)
    done = {"held": [stock("2", "乙"), stock("4", "丁", d="2027-01-12")], "closed": [stock("1", "甲", x="2027-01-12"), stock("9", "舊", x="2026-12-14")]}
    assert told(asof="2027-01-12", tw=done)[:2] == ["籌碼雷達：今天換股，賣 1 檔、買 1 檔", "台股（今天 13:30 收盤前，補做）：賣 甲；買 丁"]


def test_the_source_is_still_late(told):
    text = told(asof={"tw": "2027-01-08", "us": "2027-01-11", "cn": "2027-01-11", "hk": "2027-01-11", "jp": "2027-01-11"}, nxt={"tw": "2027-01-11", "cn": "2027-02-15", "us": "2027-01-19"}, cn=SWAP)
    assert text[1].startswith("陸股（今天 15:00 收盤前）：賣 甲") and text[-1] == "台股的官方資料還沒到齊，名單還沒算出來，先不要動"


def test_the_choices_of_the_viewer_count(told):
    assert told(prefs={"split": "c", "freq": "M", "n": "10", "v": 3}, cn=SWAP) == ["籌碼雷達：不用動，持股都續抱。下次換股 1/20（三），美股"]        # no Chinese stocks


def test_when_a_market_needs_a_new_run(monkeypatch):
    at(monkeypatch, 2026, 12, 23, 14, 20)                             # 22:20 in Taipei, 09:20 in New York
    ok = lambda at: [{"ok": True, "at": at}]
    assert str(sync.expected("tw")) == "2026-12-23" and str(sync.expected("us")) == "2026-12-22"
    assert not sync.stale("tw", "2026-12-23", [])
    assert sync.stale("tw", "2026-12-22", ok("2026-12-23T04:00:00Z"))        # ran before today's data was out
    assert not sync.stale("tw", "2026-12-22", ok("2026-12-23T14:00:00Z"))    # just tried: a holiday nobody announced
    assert sync.stale("us", "2026-12-21", ok("2026-12-23T00:30:00Z"))        # tried long ago, prices were incomplete: once more
    at(monkeypatch, 2026, 12, 26, 4, 0)
    assert str(sync.expected("us", SHUT["us"])) == "2026-12-24" and not sync.stale("us", "2026-12-24", [], SHUT["us"])        # Christmas


def test_the_page_learns_when_it_was_last_checked_even_if_nothing_changed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sync, "fetch_dist", lambda: make(tmp_path / "dist"))
    sync.collect(tmp_path / "out", "-")
    first = json.loads(capsys.readouterr().out)
    assert {"data/tw/summary.js", "data/_sync.json"} <= {f["as"] for f in first["files"]}
    prev = tmp_path / "prev.json"
    prev.write_text((tmp_path / "out/data/_sync.json").read_text())
    sync.collect(tmp_path / "out", str(prev))
    again = json.loads(capsys.readouterr().out)
    assert [f["as"] for f in again["files"]] == ["data/_sync.json"] and not again["remove"]


# ---------------------------------------------------------------- results that did not pass the acceptance
def refuse(d, m, asof, why=("獨立重算：總分不一致（3 筆）",)):
    (d / "_accept").mkdir(exist_ok=True)
    (d / "_accept" / f"{m}.json").write_text(json.dumps({"market": m, "ok": False, "asof": asof, "at": "2027-01-12T00:10:00Z", "failed": list(why), "notes": []}))
    return d


def test_a_refused_market_is_told_to_the_page_and_to_the_viewer(tmp_path, monkeypatch, capsys):
    at(monkeypatch, 2027, 1, 12, 0, 30)
    dist = refuse(make(tmp_path / "dist", asof={"tw": "2027-01-08", "us": "2027-01-08", "cn": "2027-01-11", "hk": "2027-01-11", "jp": "2027-01-11"}), "tw", "2027-01-11")
    prev = tmp_path / "prev.json"
    prev.write_text(json.dumps({"due": {"tw": {"day": "2027-01-11", "trade": "2027-01-12", "at": "2027-01-12T00:00:00Z"}}, "files": {}}))
    monkeypatch.setattr(sync, "fetch_dist", lambda: dist)
    sync.collect(tmp_path / "out", str(prev))
    page = json.loads((tmp_path / "out" / "data" / "_sync.json").read_text())
    assert list(page["held"]) == ["tw"] and page["asof"]["tw"] == "2027-01-08"
    capsys.readouterr()
    sync.orders(tmp_path / "out", str(prev), "-")
    said = capsys.readouterr().out
    assert said.startswith("籌碼雷達：台股沒有通過驗收") and "總分不一致" in said and "先不要照台股下單" in said and "還沒到齊" not in said and "2027-01-08" in said


def test_a_refused_day_is_not_waited_for(tmp_path, monkeypatch, capsys):
    at(monkeypatch, 2027, 1, 12, 0, 30)
    dist = refuse(make(tmp_path / "dist", asof="2027-01-08"), "tw", "2027-01-11")
    prev = tmp_path / "prev.json"
    prev.write_text(json.dumps({"due": {"tw": {"day": "2027-01-11", "trade": "2027-01-12", "at": "2027-01-12T00:00:00Z"}}}))
    monkeypatch.setattr(sync, "fetch_dist", lambda: dist)
    monkeypatch.setattr(sync, "start", lambda m: pytest.fail("no second run"))
    sync.swap(str(prev))
    assert "沒有通過驗收" in capsys.readouterr().out
