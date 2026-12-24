"""The daily reminder: says what needs action once, and stays quiet otherwise."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import sync  # noqa: E402


def make(out, asof="2026-12-23", total=30, today=False, sell="keep", nxt="2027-01-11", core=None, trim=None):
    rule = {"keep": 15, "exit": 60, "pass": 50, "core": {"c": "8", "n": "丁"} if core else None}
    book = {"held": [{"c": "1", "n": "甲", "s": sell}], "buys": [{"c": "2", "n": "乙"}] if sell == "sell" else [], "next": nxt, "today": today}
    if trim:
        book["held"][0] |= {"w": 0.123, "to": trim}
    if core:
        book["core"] = {"c": "8", "n": "丁", "w": 0.55, "k": 0.6, "do": core}
    for m in sync.MARKETS:
        d = out / "data" / m
        d.mkdir(parents=True, exist_ok=True)
        s = {"asof": asof, "alerts": {"data": []}}
        if m == "tw":
            s |= {"rule": rule, "gates": {"big": {"name": "籌碼在集中"}}, "v": {"rev": {"gates": ["big"], "book": {"M10": book, "Q10": book}}}}
            (d / "screen.js").write_text(json.dumps({"rows": [{"c": c, "n": n, "k": {"rev": [total]}, "g": {"big": 20}} for c, n in (("9", "丙"), ("8", "丁"))]}))
        (d / "summary.js").write_text(json.dumps(s))


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sync, "expected", lambda m: sync.dt.date(2026, 12, 23))
    watch = tmp_path / "w.json"
    watch.write_text(json.dumps({"data": {"items": [{"m": "tw", "c": "9"}, {"m": "tw", "c": "8"}]}}))

    def go(state="-", **kw):
        make(tmp_path, **kw)
        try:
            sync.remind(tmp_path, str(watch), "-", state)
        except SystemExit as e:
            assert e.code == 3
        keep = tmp_path / "old.json"
        keep.write_text((tmp_path / "state.json").read_text())
        return capsys.readouterr().out, str(keep)
    return go


def test_a_fall_below_the_limit_is_told_once(run):
    text, st = run()
    assert "丙 9" in text and "該換掉" in text and "籌碼在集中" in text
    text, _ = run(st)
    assert text.strip() == "沒有新提醒"


def test_a_dip_out_of_the_top_waits_for_the_adjustment_day(run):
    text, st = run(total=70)
    assert text.strip() == "沒有新提醒"
    text, _ = run(st, total=70, asof="2026-12-24", today=True)
    assert "今天是調整日" in text and "丙 9" in text


def test_trades_and_the_coming_adjustment_day(run):
    text, st = run(total=90, sell="sell")
    assert "賣 甲 1；買 乙 2" in text
    text, st = run(st, total=90, asof="2027-01-08")
    assert "2027-01-11 是調整日" in text
    text, _ = run(st, total=90, asof="2027-01-09")
    assert text.strip() == "沒有新提醒"


def test_a_position_that_grew_too_big(run):
    text, _ = run(total=90, trim=0.08)
    assert "模型下一個交易日收盤減碼：甲 1 從 12.3% 減到 8.0%" in text and "賣 甲" not in text


def test_the_stock_at_index_weight(run):
    text, _ = run(core="buy", today=True, total=30)
    assert "丁 8 目前 55%，指數約 60%：換股剩下的錢拿來補買" in text
    assert "你的股票 丙 9" in text and "你的股票 丁 8" not in text                # its own total does not matter


def test_when_a_market_needs_a_new_run(monkeypatch):
    now = sync.dt.datetime(2026, 12, 23, 14, 20)                      # 22:20 in Taipei, 09:20 in New York
    monkeypatch.setattr(sync, "utcnow", lambda: now)
    ok = lambda at: [{"ok": True, "at": at}]
    assert str(sync.expected("tw")) == "2026-12-23" and str(sync.expected("us")) == "2026-12-22"
    assert not sync.stale("tw", "2026-12-23", [])
    assert sync.stale("tw", "2026-12-22", ok("2026-12-23T04:00:00Z"))        # ran before today's data was out
    assert not sync.stale("tw", "2026-12-22", ok("2026-12-23T14:00:00Z"))    # just tried: a holiday
    assert sync.stale("us", "2026-12-21", ok("2026-12-23T00:30:00Z"))        # tried long ago, prices were incomplete: once more
