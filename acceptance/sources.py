"""A sample of closes against a source the program does not use: python acceptance/sources.py <raw data folder> <market> [n]

Price, unit and day have to agree. Taiwan's closes come from the exchanges themselves and are compared with Yahoo's for every stock
in the page's own checks, so it is not sampled here. A source that does not answer is reported as "not checked", never as passed.
"""
from __future__ import annotations

import csv
import io
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126 Safari/537.36", "Accept": "application/json,text/plain,*/*"}


def get(url: str) -> str | None:
    for k in range(2):
        try:
            r = requests.get(url, headers=UA, timeout=20)
            if r.status_code == 200:
                return r.content.decode("gbk" if "gtimg" in url else "utf-8", "replace")
        except requests.RequestException:
            pass
        time.sleep(1 + k)
    return None


def tencent(codes: list[str], name) -> dict:
    """{code: (day, close)} of the last session; Tencent's quotes carry their own time."""
    t, out = get("https://qt.gtimg.cn/q=" + ",".join(name(c) for c in codes)), {}
    for c in codes:
        m = re.search(r'v_r?_?%s="([^"]*)"' % re.escape(name(c)), t or "")
        f = m.group(1).split("~") if m else []
        if len(f) > 30 and (d := re.sub(r"\D", "", f[30])[:8]):
            out[c] = (d, float(f[3]))
    return out


def nasdaq(codes: list[str], day: str) -> dict:
    out = {}
    for c in codes:
        t = get(f"https://api.nasdaq.com/api/quote/{c.replace('-', '.')}/historical?assetclass=stocks&fromdate={pd.Timestamp(day) - pd.Timedelta(days=7):%Y-%m-%d}&limit=9&todate={pd.Timestamp(day) + pd.Timedelta(days=1):%Y-%m-%d}")
        for d, p in re.findall(r'"date":"(\d\d/\d\d/\d{4})","close":"\$?([\d.,]+)"', t or ""):
            if pd.Timestamp(d) == pd.Timestamp(day):
                out[c] = (f"{pd.Timestamp(d):%Y%m%d}", float(p.replace(",", "")))
    return out


def stooq(codes: list[str], day: str, tail: str) -> dict:
    out = {}
    for c in codes:
        t = get(f"https://stooq.com/q/d/l/?s={c.lower()}.{tail}&i=d&d1={pd.Timestamp(day) - pd.Timedelta(days=7):%Y%m%d}&d2={pd.Timestamp(day):%Y%m%d}")
        for r in csv.DictReader(io.StringIO(t or "")):
            if r.get("Date") == day and r.get("Close"):
                out[c] = (day.replace("-", ""), float(r["Close"]))
    return out


def sample(store: Path, market: str, n: int = 30) -> tuple[pd.Series, str]:
    f = sorted((store / market).glob("price_2*.parquet"))[-1]
    p = pd.read_parquet(f)
    day = p["date"].max()
    o = sorted((store / market).glob("official_*.parquet"))
    if o:                                                     # the program takes the exchange's closes where it has them
        x = pd.read_parquet(o[-1]).drop_duplicates(["date", "code"], keep="last").set_index(["date", "code"])
        k = pd.MultiIndex.from_frame(p[["date", "code"]])
        p = p.assign(close=x["close"].reindex(k).fillna(pd.Series(p["close"].values, index=k)).values, volume=x["volume"].reindex(k).fillna(pd.Series(p["volume"].values, index=k)).values)
    # the biggest by value of the last month: on a half day the source has no volume for the day itself
    w = p[p["date"] > day - pd.Timedelta(days=30)]
    big = (w["close"] * w["volume"]).groupby(w["code"]).sum()
    d = p[(p["date"] == day) & p["code"].isin(big.index[big.rank(pct=True) > .6])]
    codes = random.Random(str(day) + market).sample(sorted(d["code"]), min(n, len(d)))
    return d.set_index("code")["close"].loc[codes], str(day.date())


def check(store: Path, market: str, n: int = 30) -> dict:
    """{name, asked, found, wrong, ok}: ok is None when the source did not answer."""
    if market == "tw":
        return {"name": "第二來源抽查", "asked": 0, "found": 0, "wrong": 0, "ok": None, "why": "每檔都已和 Yahoo 比對，另見資料檢查"}
    mine, day = sample(store, market, n)
    codes = list(mine.index)
    got = {"us": lambda: tencent(codes, lambda c: "us" + c.replace("-", ".")) or nasdaq(codes, day), "cn": lambda: tencent(codes, lambda c: ("sh" if c[0] == "6" else "sz") + c), "hk": lambda: tencent(codes, lambda c: "hk" + c), "jp": lambda: stooq(codes, day, "jp")}[market]()
    same_day = {c: p for c, (d, p) in got.items() if d == day.replace("-", "")}
    wrong = [c for c, p in same_day.items() if abs(p / mine[c] - 1) > .002]
    enough = len(same_day) >= .5 * len(codes)
    return {"name": "第二來源抽查", "asked": len(codes), "found": len(same_day), "wrong": len(wrong), "ok": (len(wrong) <= 1) if enough else None, "codes": wrong, "day": day}


if __name__ == "__main__":
    r = check(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 30)
    print({k: v for k, v in r.items() if k != "codes"})
