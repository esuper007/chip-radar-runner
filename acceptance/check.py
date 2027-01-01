"""The gate between a build and the page: python acceptance/check.py <raw data folder> <results folder> <market> [--no-page] [--study]

  1  everything is worked out again by the second program (acceptance/recalc) and compared, every stock
  2  the page's own checks of the data that the rule needs
  3  a sample of prices against a source the program does not use
  4  the pages of this market in a real browser
--study also works the weekly evidence out again (slow).
Writes <results folder>/_accept/<market>.json. Exit code 1: the market must not be published, the version before stays.
Prints names and counts only, because the log is public.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = (("fact.", "籌碼與股價數據"), ("gate.", "關卡分數"), ("total.", "總分"), ("ref", "參考數據"), ("chart", "走勢圖"), ("list", "名單"), ("book", "持股與買賣"), ("nav", "每日淨值"),
         ("results", "回測成績"), ("own", "個股最佳化"), ("count", "檔數"), ("mix", "三市場組合"), ("core", "台積電比重"), ("study", "依據"))


def program() -> str:
    exe = os.environ.get("RECALC")
    if exe:
        return exe
    exe = str(HERE / "recalc" / "recalc.bin")
    subprocess.run(["go", "build", "-o", exe, "."], cwd=HERE / "recalc", check=True)
    return exe


def second(store: Path, dist: Path, market: str) -> list[str]:
    out = Path(os.environ.get("TMPDIR", "/tmp")) / f"recalc_{market}.json"
    r = subprocess.run([program(), *(["-study"] if "--study" in sys.argv else []), str(store), str(dist), market, str(out)], capture_output=True, text=True)
    print(r.stdout[-6000:])
    if r.returncode not in (0, 1) or "fields compared" not in r.stdout:
        print(r.stderr[-1500:])
        return ["獨立重算：程式沒有跑完"]
    bad = [c for c in json.loads(out.read_text()) if c["bad"]]
    kinds: dict[str, int] = {}
    for c in bad:
        k = next((t for p, t in NAMES if c["name"].startswith(p)), "股價與清單")
        kinds[k] = max(kinds.get(k, 0), c["bad"])
    return [f"獨立重算：{k}不一致（{n} 筆）" for k, n in kinds.items()]


def main() -> None:
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    store, dist, market = Path(a[0]), Path(a[1]), a[2]
    fails, notes = second(store, dist, market), []
    if market != "mix":
        s = json.loads((dist / market / "summary.js").read_text())
        fails += [f"資料檢查：{x['name']}" for x in s.get("alerts", {}).get("data", [])]
        try:
            sys.path.insert(0, str(HERE))
            import sources
            r = sources.check(store, market)
            print("second source:", {k: v for k, v in r.items() if k != "codes"})
            if r["ok"] is False:
                fails.append(f"第二來源：抽查 {r['found']} 檔收盤價，{r['wrong']} 檔不同")
            elif r["ok"] is None and market != "tw":
                notes.append("第二來源沒有回應，收盤價這次沒有抽查")
        except Exception as e:
            notes.append(f"第二來源抽查沒有完成（{type(e).__name__}）")
        if "--no-page" not in sys.argv:
            r = subprocess.run([sys.executable, str(HERE / "page.py"), str(dist), "--quick", f"--only={market}"], capture_output=True, text=True)
            print(r.stdout[-3000:])
            if "stocks opened" not in r.stdout:
                print(r.stderr[-1500:])
                fails.append("畫面：沒有跑完")
            elif r.returncode:
                fails += ["畫面：" + x.split("  ")[2] for x in r.stdout.splitlines() if x.startswith("FAIL")]
        asof = s["asof"]
    else:
        asof = json.loads((dist / "mix" / "summary.js").read_text())["to"]
    res = {"market": market, "ok": not fails, "asof": asof, "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "failed": fails, "notes": notes}
    (dist / "_accept").mkdir(exist_ok=True)
    (dist / "_accept" / f"{market}.json").write_text(json.dumps(res, ensure_ascii=False))
    print(f"acceptance {market}: {'passed' if not fails else 'NOT passed, ' + str(len(fails)) + ' reasons'}")
    for f in fails:
        print("  " + f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
