"""Why did the past change?

The daily values of every version are worked out again from the first day in every build. The part that was already published should
come out the same; when it does not, this writes down when, which versions, from which day on, which stock was the first to be
traded differently, and why:

  data     facts of days that were already published are different now (a source corrected or completed old data)
  method   the calculation was changed on purpose (METHOD)
  unknown  neither: the same facts and the same method gave another result. That is a fault, and it fails the data check.

Files in dist/<market>/ (private repository, not for the page):
  basis.json     fingerprints of the facts behind the last build, and its trades
  history.json   the log, newest first; the last entries are also in summary.js
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .common import log

# Set a new date and text whenever the way the past is worked out is changed on purpose. It is the reason the log gives.
METHOD = ("2027-01-01.3", "全面檢查後修正：颱風停市的日子不算交易日；必要的關卡沒有資料就不給總分；官方名單完整公布而沒有這一檔，才算沒有放空或融資；上市滿一年從正式上市櫃日算；停牌日不成交；下市的股票等到 60 個交易日沒有成交才出清；美股股本和一家公司看哪一種股票，只用當時已知的資料；陸股股東戶數一律用最新一次；同分一律算同分")
SAME = 5e-5            # published values have five decimals
KEEP = 200


def _h(a: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=5).hexdigest()


def _facts(res: dict) -> dict[str, np.ndarray]:
    ctx = res["ctx"]
    f = {k: np.asarray(v, "float32") for k, v in res["V"].items()}
    f["ret"], f["ok"], f["buy"] = np.asarray(ctx.ret, "float32"), ctx.ok, ctx.extra["buy"]
    f["value"] = np.asarray(ctx.fs.raw["value20"].values, "float32")
    f["price"] = np.isfinite(ctx.px)
    if ctx.extra.get("block") is not None:
        f["block"] = ctx.extra["block"]
    if ctx.extra.get("core"):                                   # the index weight of the one stock that is always held
        w = np.zeros(ctx.px.shape, "float32")
        w[:, ctx.extra["core"][0]] = ctx.extra["core"][1]
        f["core"] = w
    return f


def prints(res: dict, upto: str | None = None) -> dict:
    """Fingerprints per fact: one per year and one per stock, of the days up to `upto`."""
    ctx = res["ctx"]
    n = len(ctx.cal) if upto is None else int(ctx.cal.searchsorted(np.datetime64(upto), side="right"))
    years, codes = ctx.cal.year.values[:n], [str(c) for c in ctx.codes]
    out = {}
    for k, a in _facts(res).items():
        a = np.where(np.isnan(a), np.float32(-9e9), a) + np.float32(0) if a.dtype.kind == "f" else a        # one NaN, no negative zero
        a = a[:n]
        out[k] = {"y": {str(y): _h(a[years == y]) for y in np.unique(years)}, "c": {c: _h(a[:, j]) for j, c in enumerate(codes)}}
    ind = np.asarray(ctx.ind)
    names = ctx.fs.meta["industry"].reindex(ctx.codes).fillna("").astype(str) if "industry" in ctx.fs.meta else [""] * len(codes)
    out["industry"] = {"y": {}, "c": {c: str(x) for c, x in zip(codes, names)} if (ind >= 0).any() else {}}
    return out


def trades(res: dict) -> dict[str, list[str]]:
    """Every trade of every version: 'day in,day out,stock'."""
    ctx, out = res["ctx"], {}
    day = [str(d.date()) for d in ctx.cal]
    for vk, v in res["versions"].items():
        for key, sims in (v.get("sims") or {}).items() if not v.get("pair") else ():
            for i, x in enumerate(sims):
                out[f"{vk}|{key}|{i}"] = sorted(f"{day[a]},{day[b] if b >= 0 else ''},{ctx.codes[j]}" for a, b, j, _ in x.trades)
    return out


def changed(old: dict, new: dict) -> dict[str, dict]:
    """Versions whose published values are different now: first day, largest and final difference. Both start at 1 on their first day."""
    out, at = {}, {d: i for i, d in enumerate(new["d"])}
    same = [(i, at[d]) for i, d in enumerate(old["d"]) if d in at]
    if not same:
        return out
    a, b = np.array(same).T
    for k, v in old["v"].items():
        if k not in new["v"]:
            continue
        x, y = np.array(v, "float64")[a], np.array(new["v"][k], "float64")[b]
        with np.errstate(all="ignore"):
            r = (y / y[0]) / (x / x[0]) - 1
        q = np.flatnonzero(np.nan_to_num(np.abs(r)) > SAME)
        if len(q):
            out[k] = {"from": old["d"][a[q[0]]], "max": round(float(r[np.nanargmax(np.abs(r))]), 5), "end": round(float(r[-1]), 5)}
    return out


def first_trade(a: list[str], b: list[str], last: str) -> list | None:
    """The first trade that is in only one of the two: [day, stock, 'gone' | 'new']. Sales after `last` were not known then."""
    cut = lambda t: {tuple(p if i != 1 or p <= last else "" for i, p in enumerate(x.split(","))) for x in t if x[:10] <= last}
    x, y = cut(a), cut(b)
    # a position that is only sold on another day changes the portfolio on the earlier of the two sales
    when = lambda t, other: min([s for s in (t[1], *[o[1] for o in other if (o[0], o[2]) == (t[0], t[2])]) if s] or [last]) if any((o[0], o[2]) == (t[0], t[2]) for o in other) else t[0]
    d = [(when(t, y), t[2], "gone") for t in x - y] + [(when(t, x), t[2], "new") for t in y - x]
    return list(min(d)) if d else None


def earlier(market: str) -> list[dict]:
    """Changes found by hand before the log existed (pipeline/earlier.json: versions and first days only)."""
    p = Path(__file__).with_name("earlier.json")
    return json.loads(p.read_text()).get(market, []) if p.exists() else []


def update(folder: Path, res: dict, old_nav: dict | None, asof: str, now: str = "") -> list[dict]:
    """Compare with the last build, write the log and the new basis. Returns the log, newest first."""
    read = lambda n: json.loads((folder / n).read_text()) if (folder / n).exists() else None
    past, notes = read("basis.json"), read("history.json") or earlier(res["ctx"].market)
    new_nav, mine = json.loads((folder / "nav.json").read_text()), trades(res)
    diff = changed(old_nav, new_nav) if old_nav else {}
    if diff:
        e = {"at": now, "asof": asof, "before": old_nav["d"][-1], "versions": diff, "n": len(old_nav["v"])}
        if past and past.get("asof") == old_nav["d"][-1]:
            was, is_, data = past["facts"], prints(res, past["asof"]), {}
            for k in sorted(set(was) & set(is_)):
                c = sorted(x for x in set(was[k]["c"]) | set(is_[k]["c"]) if was[k]["c"].get(x) != is_[k]["c"].get(x) and x in was[k]["c"])
                y = sorted(x for x in was[k]["y"] if was[k]["y"][x] != is_[k]["y"].get(x))
                if c:
                    data[k] = {"years": y, "n": len(c), "codes": c[:20]}
            e["method"] = past.get("method") != METHOD[0]
            e["data"] = data
            e["first"] = {k: t for k, v in mine.items() if k in diff and (t := first_trade(past["trades"].get(k, []), v, past["asof"]))}
        else:
            e["method"], e["data"] = True, None                # nothing to compare with: the first build that keeps a basis
        e["kind"] = "method" if e["method"] else "data" if e["data"] else "unknown"
        e["why"] = METHOD[1] if e["kind"] == "method" else "過去的資料有更正或補齊" if e["kind"] == "data" else "資料和算法都沒有變，結果卻不同，需要查"
        notes = [e, *notes][:KEEP]
        log.info("history: %d of %d versions changed before %s, reason: %s", len(diff), len(old_nav["v"]), e["before"], e["kind"])
    elif old_nav:
        log.info("history: the published part of %d versions is unchanged", len(old_nav["v"]))
    (folder / "history.json").write_text(json.dumps(notes, ensure_ascii=False, separators=(",", ":")))
    (folder / "basis.json").write_text(json.dumps({"asof": asof, "method": METHOD[0], "facts": prints(res), "trades": mine}, ensure_ascii=False, separators=(",", ":")))
    return notes


def brief(notes: list[dict], n: int = 12) -> list[dict]:
    """For the page: per change the date, the reason, and per version (all adjustment days together) the first day and the largest difference."""
    out = []
    for e in notes[:n]:
        g: dict = {}
        for k, x in e["versions"].items():
            q = g.setdefault("|".join(k.split("|")[:2]), {"from": x["from"], "max": None, "days": 0})
            q["from"], q["max"], q["days"] = min(q["from"], x["from"]), max(q["max"] or 0.0, abs(x["max"])) if x.get("max") is not None else None, q["days"] + 1
        out.append({k: e.get(k) for k in ("asof", "before", "kind", "why", "n")} | {"changed": len(e["versions"]), "v": g, "data": {k: v["n"] for k, v in (e.get("data") or {}).items()}})
    return out


def check(notes: list[dict], asof: str) -> dict:
    e = next((x for x in notes if x["asof"] == asof), None)
    d = "已公布的歷史淨值沒有變動" if not e else f"{len(e['versions'])} 個版本的歷史淨值和前一版不同，原因：{e['why']}"
    return dict(name="歷史淨值：和前一版一致", ok=not e or e["kind"] != "unknown", detail=d)
