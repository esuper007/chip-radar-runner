"""One-off research tasks, run by the `research` workflow on the private data store.

  python -m pipeline.research <task> <market> [args]

Rule of this public repo: the log only shows field names and counts. Numbers (returns, prices, holdings)
are written to dist/_research/, which is published to the PRIVATE data repo.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

from .common import http_bytes, http_json, log, ymd

OUT = Path("dist/_research")


def save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log.info("saved %s", name)


# ---------------------------------------------------------------- probe: which sources answer, and with which columns
def probe(market: str, *args) -> None:
    from .markets import tw
    for d in (dt.date(2014, 3, 5), dt.date(2015, 6, 3), dt.date(2017, 5, 10), dt.date(2018, 3, 7), dt.date(2026, 12, 1)):
        try:
            j = http_json(f"{tw.TWSE}/fund/T86", {"date": ymd(d), "selectType": "ALLBUT0999", "response": "json"})
            log.info("T86 %s: stat=%s cols=%d rows=%d %s", d, (j or {}).get("stat"), len((j or {}).get("fields") or []),
                     len((j or {}).get("data") or []), (j or {}).get("fields"))
        except Exception as e:
            log.warning("T86 %s failed: %s", d, type(e).__name__)
        try:
            j = http_json(f"{tw.TPEX}/insti/dailyTrade", {"type": "Daily", "sect": "EW", "date": tw._tpex_date(d), "response": "json"})
            t = max((j or {}).get("tables") or [{}], key=lambda x: len(x.get("data") or []))
            log.info("TPEx insti %s: cols=%d rows=%d %s", d, len(t.get("fields") or []), len(t.get("data") or []), t.get("fields"))
        except Exception as e:
            log.warning("TPEx insti %s failed: %s", d, type(e).__name__)
    urls = {
        "mopsov sii csv": "https://mopsov.twse.com.tw/nas/t21/sii/t21sc03_113_5.csv",
        "mopsov otc csv": "https://mopsov.twse.com.tw/nas/t21/otc/t21sc03_113_5.csv",
        "mopsov sii html": "https://mopsov.twse.com.tw/nas/t21/sii/t21sc03_113_5_0.html",
        "mops sii html": "https://mops.twse.com.tw/nas/t21/sii/t21sc03_113_5_0.html",
        "mopsov sii 2014 html": "https://mopsov.twse.com.tw/nas/t21/sii/t21sc03_103_5_0.html",
        "twse openapi t187ap05_L": "https://openapi.twse.com.tw/v1/opendata/t187ap05_L",
        "tpex openapi t187ap05_O": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O",
        "finmind month revenue": "https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockMonthRevenue&data_id=2330&start_date=2014-01-01",
    }
    for name, u in urls.items():
        try:
            b = http_bytes(u, retries=2, timeout=60)
            head = ""
            if name.endswith("csv"):
                head = b[:600].decode("utf-8-sig", errors="replace").splitlines()[0]
            elif "openapi" in name:
                j = json.loads(b)
                head = f"rows={len(j)} keys={list(j[0].keys()) if j else []}"
            elif "finmind" in name:
                j = json.loads(b)
                head = f"rows={len(j.get('data') or [])} keys={list((j.get('data') or [{}])[0].keys())}"
            log.info("%s: %d bytes %s", name, len(b), head)
        except Exception as e:
            log.warning("%s failed: %s", name, str(e)[:160].replace("\n", " "))


TASKS = {"probe": probe}


def main() -> None:
    task, market, *args = sys.argv[1:]
    TASKS[task](market, *args)


if __name__ == "__main__":
    main()
