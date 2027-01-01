"""Numbers that are written into sentences on the page have to be the ones that were measured (acceptance/SPEC.md)."""
import datetime as dt
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def table():
    s = (ROOT / "acceptance" / "SPEC.md").read_text().split("## 寫在頁面上的固定數字")[1].split("\n## ")[0]
    return [[c.strip() for c in r.strip("|").split("|")] for r in s.splitlines() if r.startswith("|")][2:]


def test_fixed_numbers_are_the_measured_ones():
    page, rows = (ROOT / "dashboard" / "index.html").read_text(), table()
    assert len(rows) >= 3
    for said, found, day, _ in rows:
        assert said in page, said
        assert dt.date.fromisoformat(day)
    a, b = (float(re.search(r"([\d.]+)", r[1])[1]) for r in rows[:2])
    assert f"{a:.1f}%" in rows[0][0] and f"{b:.1f} 個" in rows[1][0]


def test_no_other_measured_number_is_written_into_a_sentence():
    """Percentages and multiples outside ${...} that are not thresholds of the rule or on the list above."""
    page = (ROOT / "dashboard" / "index.html").read_text().split("<script>")[1]
    plain = re.sub(r"\$\{(?:[^{}]|\{[^{}]*\})*\}", "#", page)
    known = [r[0] for r in table()] + ["前 5%", "前 15%", "前 40%", "後 40%", "最後 20%", "20% 股票", "20% 多漲", "最賺的 1%", "前 30%", "贏過 99%"]
    for k in known:
        plain = plain.replace(k, "")
    left = re.findall(r"[\u4e00-\u9fff][^\"`<>#\n]{0,25}?\d+(?:\.\d+)? ?(?:%|個百分點|倍)", plain)
    assert not left, left
