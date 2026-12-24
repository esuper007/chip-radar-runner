---
name: "global-chip-analysis"
description: "全球股票籌碼分析。台、美、陸股依驗證過的籌碼關卡給買進名單、續抱或換掉；港、日股只列籌碼數據。問個股或市場籌碼、現在可以買什麼、三個市場的資金怎麼放、該不該續抱，或要更新籌碼雷達儀表板時使用。"
---

# 全球籌碼分析

## 1. 東西放在哪裡

- **儀表板**「籌碼雷達」：https://claude.ai/artifact/TR1wdSdupeQtdjmJ9PsaoF
- **使用手冊**（Claude Docs）：https://claude.ai/code/artifact/06d858d1-379b-4791-bf64-72cf242d50da ，內容節點 `efe7988a-2dac`。使用者問某個數字怎麼算、怎麼看，先讀手冊再回答。
- **結果**：私有 repo `esuper007/chip-radar` 的 `dist` 分支，每個市場一個資料夾 `tw|us|cn|hk|jp`。
- **程式**：公開 repo `esuper007/chip-radar-runner`。根目錄的 `CLAUDE.md` 是維護規則，改程式前先讀。

台、美、陸股有買賣規則（買進名單、模型持股、成績），並合成一個三市場組合（資料夾 `mix`）。港、日股只有籌碼數據，不要自己給買賣結論。

## 2. 取得最新結果

```bash
git clone --depth 1 --branch dist https://github.com/esuper007/chip-radar /tmp/chip-dist
```
clone 失敗（403 或 404）時，先用 `add_repo` 加入 `esuper007/chip-radar` 再試。檔案副檔名是 .js，內容是純 JSON。用 Python 讀需要的部分，不要把整個檔案印到對話裡。

**`summary.js`**

| 欄位 | 內容 |
|---|---|
| `asof`、`freshness`、`quality` | 資料日、各資料集最新日期、資料檢查（`checks` 裡 `ok: false` 的要注意） |
| `rule` | 規則參數：名單檔數 `sizes`（20 和 10）、續抱門檻 `keep`（前幾 %）、換掉門檻 `exit`（輸給幾 %）、過關分數 `pass`、交易成本 `cost`、對照 ETF `bench`、`core`（台股：固定照 0050 比重持有的台積電，`w` 是現在的比重） |
| `gates` | 每個關卡的名稱 `name`、在問什麼 `ask`、用到的數據 `inputs`（`label`、`unit`、`why`、`sign` −1 代表愈低愈好）。`need` 是 false 的關卡只算進總分，沒過也可以買 |
| `v.<版本>` | `gates` 用到的關卡、`list.20` 和 `list.10` 買進名單（依名次）、`avoid` 避開名單、`n_pass` 過關檔數、`book.<做法>` 模型持股、`perf.<做法>` 扣成本後的回測。做法有 `M20`、`M10`（每月調整，20 或 10 檔）、`Q20`、`Q10`（每季） |
| `study` | 每週重算的證據：`v.<版本>.states` 各總分區間後來的報酬、`drop` 拿掉一關的結果、`alone` 不另外放台積電的結果、`tried` 試過沒採用的做法、`walk.v.<版本>` 每年只用過去資料重挑關卡的結果（`sharpe`、`ann` 是兩種挑法，`rule` 是現在的規則同一期間）、`published` 公開策略、`facts` 單項檢驗 |
| `live` | 上線後的實際紀錄 |
| `ref`、`charts`、`market_series` | 參考數據的名稱、走勢欄位、市場層級籌碼序列 |

版本：台股有 `rev`（積極，預設）和 `calm`（穩健，多看「走勢平穩」），說明在 `v.<版本>.note`；美股和陸股只有 `core`。台股的「籌碼在集中」用集保每週的股權分散表（10 張以下持股比例一季下降、100–400 張一季上升），不看千張大戶，也不看法人買賣超。

`perf.*.full` 和 `oos`（2021 年以後）：`ann` 年化、`ann_b` 同期 ETF、`ann_ew` 平均股票、`mdd` 最大回檔、`rdd` 相對 ETF 最慘落後、`ir` 資訊比率（每承擔一分相對風險換到的超額報酬，0.5 算好、1 算頂尖）、`sharpe`、`t_b` 對 ETF 領先的 t 值。`book.*.held` 的 `s`：`keep` 續抱、`next` 調整日賣、`sell` 隔天賣，`w` 是占比；`book.*.core` 是台積電（`w` 模型現在的占比、`k` 0050 的比重、`do` 調整日要買或賣）。

**`mix/summary.js`**（三市場組合，換算成台幣）：`splits` 三種資金比重（`a` 台 50／美 30／陸 20、`b` 40／40／20、`c` 50／50 不買陸股）、`v.<台股版本>|<做法>|<比重>` 成績（`ann_b` 是同樣比重買三檔 ETF）、`one` 只買一個市場的成績、`walk.v.<台股版本>.<比重>` 每年只用過去資料重挑關卡的結果、`corr` 三個市場超額報酬的相關係數、`more_cost` 用複委託估計每年多付的成本。今天的買賣和名單要看各市場的 `summary.js`。

**`screen.js`** 的 `rows` 每檔一列：`c` 代號、`n` 名稱、`i` 產業、`px` 收盤、`ch` 當日漲跌、`ok` 是否在評分範圍（上市滿一年、成交夠大，美股另看市值）、`k.<版本>` 總分百分位（現在、1、5、20 個交易日前）、`g.<關卡>` 關卡分數、`v` 關卡用到的數據、`f` 參考數據、`p` 參考數據的全市場百分位。

**`series_<k>.js`**：近半年股價和總分（`dates`）、每週一點的籌碼走勢（`wdates`），`k = sum(ord(ch) for ch in 代號) % summary.shards`。

```python
import json
D = '/tmp/chip-dist/tw/'; s = json.load(open(D + 'summary.js')); rows = json.load(open(D + 'screen.js'))['rows']
r = next(r for r in rows if r['c'] == '2330'); ver = next(iter(s['v']))
```

## 3. 回答個股問題

先給結論，再給理由，繁體中文，一般投資人看得懂：

1. **結論**：總分贏過幾 % 的股票。（台積電例外：規則是照 0050 的比重固定持有，不看總分。）持有的話照規則是續抱（85 分以上）、下次調整日賣（40 到 84 分）還是換掉（低於 40 分）。沒持有的話，在不在買進名單、第幾名，或哪一關沒過（只看 `need` 不是 false 的關卡）。
2. **理由**：逐關說分數和背後數據，用 `gates.*.inputs` 的中文名稱。
3. **同樣狀態的股票後來怎麼樣**：引用 `study.v.<版本>.states` 對應區間（`list` 買進名單，`a` 前 5%、`b` 前 15%、`c` 前 40%、`d` 中段、`e` 後 40%、`f` 最後 20%）的 `60.all.x`，這是一季後和平均股票的差距。
4. **接下來看什麼**：一兩個會改變結論的數字。

資料檢查有相關的問題要先說。沒有評分的股票，說明是上市不到一年、成交太少、規模不夠大還是資料不足。缺的數字照實說，不要用記憶補。不要預測漲跌機率或目標價。

補充來源（選用，只做敘述，不改分數）：台股的董監持股、質押和重大訊息用 ToAlpha 連接器單檔查詢，授權禁止批次匯出，不可放進每日流程；美股新聞用 Bigdata.com 連接器。

## 4. 回答「現在可以買什麼」「該不該賣」

- 直接用 `v.<版本>.list` 和 `book`，說明資料日、下次調整日（`book.*.next`）和每檔放多少。台股先放台積電（`rule.core.w`），其餘平均分給名單；美股、陸股平均分給名單。
- 沒有指定市場時，用三市場組合回答：先說資金比重，再說每個市場怎麼放。
- 單一檔贏過平均的機會不到一半，成績來自少數大漲的股票（`perf.*.trades.top1` 是最賺的 1% 交易貢獻多少報酬），所以要整份名單一起持有。使用者只想買一兩檔時要講清楚。
- 台股預設用「積極」。使用者在意不要落後大盤太多時，說明「穩健」的差別：報酬較低，但相對最慘落後小很多。
- 結尾一句：這是固定規則的計算結果，不是投資建議。

## 5. 說到成績時

- 一律用扣成本後的數字，和同期 ETF 並列，附最大回檔和相對最慘落後。
- 同時說 `study.walk.v.<版本>`（三市場組合是 `mix/summary.js` 的 `walk.v`）的結果（每年只用過去資料重挑關卡，比較接近真的照做會得到的成績）。`t_b` 低於 2 就說領先還不能排除運氣。
- 美股回測缺少已下市公司的股價，成績偏樂觀。

## 6. 更新資料

- `dist` 每天由 GitHub 自動重算，常晚幾小時。儀表板頁面的每日自動更新沒有打開，頁面會停在上次更新的資料。
- 使用者說「更新籌碼雷達」時，照 runner repo 的 `scripts/daily_task.md` 步驟 1 到 5 做一次。說「打開籌碼雷達每日更新」時，照 `CLAUDE.md` 的步驟做。
- 只重算單一市場：
  ```bash
  gh api -X POST repos/esuper007/chip-radar-runner/actions/workflows/market-daily.yml/dispatches -f ref=main -f 'inputs[market]=tw'
  ```
  輸入一律寫成 `-f 'inputs[名稱]=值'`，各市場有自己的執行佇列。五個市場一起：`all-markets.yml`。重算成績與依據：`weekly-study.yml`（`inputs[market]=all`）。回補歷史：`backfill.yml`（`market`、`start`）。
- 把 `dist` 搬進儀表板：runner repo 的 `scripts/sync.py`，用法寫在檔案開頭。
- 對照 ETF 或匯率有缺時，觸發 `research.yml`（`inputs[task]=refs`、`inputs[market]=tw|us|cn`）重抓，再重算那個市場。
- 失敗時先看 `dist/_logs/<市場>.log`。權杖 `DATA_TOKEN`（只能讀寫私有 repo 的內容）失效時，每個工作都會在存取資料時失敗，要請使用者更新 Secret。`SEC_CONTACT` 是 SEC 要求的聯絡 email，只能放在 Secret。
- 期交所會限制抓取頻率，台股每天只補 6 個月的缺漏，不要加快。
- 集保股權分散表每週六公布，每日工作會自動接上。2014 年以來的歷史是使用者自己下載的檔案（私有 repo 的 `seed` 分支），已經併進資料庫；資料庫重建時用 `research.yml`（`inputs[task]=holders`、`inputs[market]=tw`）再併一次。

## 7. 修改規則

- 關卡、門檻、換股規則和台積電的比重在 `pipeline/gates.py`，三市場組合在 `pipeline/mix.py`，證據在 `pipeline/study.py`，各市場的數據在 `pipeline/markets/<市場>.py`。
- 任何新關卡都要先證明：扣成本後有幫助、拿掉會變差、只用過去資料時也會被挑中。沒有明顯變好就不加。
- 只用當時已公布的資料：台股月營收從次月 11 日、美股 13F 從季底後 48 天、FINRA 空單從結算日後 8 個營業日、交割失敗依公布日、陸股股東戶數依公告日。訓練或挑選用的期間要在測試期間開始前結束。改完跑 `python3 -m pytest tests` 再推到 main。
- 公開 repo 的程式和紀錄只能出現欄位名稱與筆數，不印資料數值、email 或權杖。

## 8. 手冊同步

儀表板上的功能、數據、驗證方法、門檻或排程有任何改變，同一次工作內更新手冊：先讀大綱（`projection: outline`），只改需要改的段落，並在「更新紀錄」表格最上方加一列（日期、項目、一行說明）。手冊寫畫面上是什麼、怎麼算、怎麼看，不寫程式細節。沒有 Docs 工具時，告訴使用者手冊尚未同步並列出要改的地方。
