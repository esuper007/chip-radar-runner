# chip-radar 全球籌碼雷達

每天自動抓取台、美、陸、港、日股的公開籌碼資料。台股、美股、陸股用一套驗證過的「籌碼關卡」規則產生買進名單、模型持股和扣成本後的成績；港股、日股只列籌碼數據。結果顯示在 claude.ai 的「籌碼雷達」儀表板。

```
交易所／主管機關公開資料
        │  GitHub Actions（每個交易日收盤後）
        ▼
Release store-<市場>   歷史資料（每年一個 parquet，不佔 git 歷史）
        │  pipeline.run build（每天）、pipeline.run study（每週）
        ▼
分支 dist             當日結果：summary / screen / series / study（每次覆蓋）
        │  scripts/sync.py（手動，或打開每日排程工作）
        ▼
claude.ai 儀表板「籌碼雷達」
```

## 規則

一個關卡就是一個問題，例如「大錢在買嗎」。每一關用一到四項數據回答，和當天全市場比，換成百分位。

1. 只看上市滿一年、成交夠大的股票（美股另限市值前 1,000 大）。
2. 每一關都贏過一半的股票，才可以買。
3. 過關的股票取總分最高的 20 檔，每檔 5%，同產業最多 6 檔。
4. 調整日（每月或每季）留下總分還在前 15% 的，其他換掉；平常總分輸給 60% 的股票才提前換。
5. 收盤後決定，隔天收盤價成交，扣手續費、稅和滑價。

| 市場 | 關卡 |
|---|---|
| 台股 | 大錢在買（外資、投信 60 日買賣超，單日設上限）、空方沒盯上（借券賣出回補天數、券資比）、股價有確認（距一年高點、高於一年平均成本）、走勢平穩（波動）、營收在成長（月營收） |
| 美股 | 大錢在買（13F 集中型經理人的加碼）、股價有確認 |
| 陸股 | 籌碼在集中（股東戶數）、股價有確認（距一年高點）、走勢平穩（波動、短線漲幅） |

## 資料來源

| 市場 | 籌碼資料 |
|---|---|
| 台股 | 證交所、櫃買中心（三大法人、融資融券、借券、外資持股、當沖）、集保（股權分散）、公開資訊觀測站（月營收、董監持股與質押） |
| 美股 | SEC（13F、Form 4 內部人、交割失敗）、FINRA（空單餘額、每日放空量） |
| 陸股 | 上交所、深交所（融資融券）、港交所（陸股通持股）、東方財富（股東戶數、龍虎榜、增減持） |
| 港股 | 港交所（港股通持股、沽空成交）、證監會（淡倉） |
| 日股 | JPX（空売り残高報告、銘柄別信用取引残高、投資部門別） |
| 股價 | 台股用交易所官方收盤價；其他市場用 Yahoo Finance（含息還原） |

## Repo 與權限

- 本 repo（`chip-radar-runner`，公開）只放程式與工作流程；公開 repo 的 GitHub Actions 不計分鐘數。
- 資料放在私有 repo `esuper007/chip-radar`：Release `store-<市場>`（歷史資料）和 `dist` 分支（每日結果）。交易所資料不會公開再散布。
- 需要兩個 Actions Secret：
  - `DATA_TOKEN`：fine-grained 權杖，只能存取 `esuper007/chip-radar`，權限 Contents: Read and write。
  - `SEC_CONTACT`：SEC 要求的聯絡 email；未設定時跳過 SEC 資料。
- 也可以用 Actions variable `DATA_REPO` 改指向其他資料 repo。
- 執行紀錄是公開的，程式只記錄欄位名稱與筆數，不記錄資料數值。

## 工作流程（GitHub → Actions）

| 工作流程 | 何時執行 | 用途 |
|---|---|---|
| market-daily | 每個交易日收盤後；GitHub 常晚幾小時才開始；也可手動 | 抓當日資料、更新股價、重算名單與成績、發佈到 `dist` |
| weekly-study | 每週六 | 每一關的價值、其他做法、公開策略重跑，給頁面的「成績與依據」 |
| all-markets | 手動 | 同時更新五個市場 |
| backfill | 手動 | 回補歷史資料，超過 5.5 小時會自動接力 |
| research | 手動 | 補特定資料集的歷史，或把 study 的結果另存一份 |

`market-daily` 的 `force` 欄位可填資料集名稱（例如 `inst,daytrade`），強制重新下載最近 7 天。

## 程式結構

| 位置 | 內容 |
|---|---|
| `pipeline/markets/<市場>.py` | 各市場資料抓取與籌碼數據 |
| `pipeline/gates.py` | 關卡、總分、買進名單、模型持股、成績 |
| `pipeline/strategy.py` | 投資組合模擬與績效統計 |
| `pipeline/study.py` | 每週的依據 |
| `pipeline/live.py` | 上線後的實際紀錄：每天公布的名單和模型持股的買賣，存檔後不再更改 |
| `pipeline/output.py` | 輸出儀表板用的 JSON |
| `pipeline/quality.py` | 資料檢查 |
| `pipeline/store.py` | Release 歷史資料存取（多個工作同時寫入時會安全合併） |
| `scripts/sync.py`、`scripts/daily_task.md` | 更新儀表板：觸發更新、整理要上傳的檔案、產生提醒，以及完整步驟 |
| `dashboard/index.html` | 儀表板頁面原始碼 |
| `tests/` | `python -m pytest tests` |
