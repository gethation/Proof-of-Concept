# CCF/UMC deviation EWMA sigma：失效診斷

研究日期：2026-09-05。分支：`codex/ccf-sigma-diagnostics`。基底：`1ff9087`。

**這段回測的退步主要是進場選擇提高了波動、出場變更侵蝕收益；尚不能判定新版普遍不適用於 CCF。** 對齊兩版可交易時間後，新版淨利略增，Sharpe 仍下降。1 月的少數行情對結論影響很大，開盤跳動與整體尺度不合的直覺解釋沒有通過直接介入實驗。

先將 [六個假設與反證條件](ccf_sigma_diagnostics_plan.md) 提交為 `e1027ce`，再執行 38 組固定規則實驗。事前已知道既有移植結果不佳；這是已研究歷史樣本的機制診斷。1 月追查另外標記為 [事後診斷](ccf_sigma_diagnostics_followup.md)。

## 比較口徑

- CCF/UMC：2026-01-06 至 2026-08-26，共 57,718 根分鐘 bars、148 個美股正常交易時段；初始資金 200 萬 TWD。
- 固定 SMA 均值 1560、進場 1.5、出場 0.5。舊 sigma 為 spread 的 rolling sample std；新 sigma 為各時點 `spread − rolling mean` 的 EWMA RMS。
- 主要移植使用 span=390，即一個 CCF 交易日；另檢查直接沿用 QFF 的 995。
- 主要比較使用新舊估計器都允許進場的 bars；保留完整價格路徑與出場時機。所有淨利已扣成本。
- 本報告 Sharpe 使用 session 報酬、樣本標準差與 √252，包含第一期初始資金至 session-end 報酬。原引擎省略第一期，因此數字略有差異。

## 進場與出場的交叉介入

| 進場 sigma | 出場 sigma | 交易數 | 淨利 TWD | Sharpe | 最大回撤 |
|---|---|---:|---:|---:|---:|
| 舊 | 舊 | 40 | 408,819 | 4.275 | −2.528% |
| 新 | 舊 | 44 | 441,177 | 3.891 | −3.328% |
| 舊 | 新 | 39 | 391,638 | 4.144 | −2.607% |
| 新 | 新 | 44 | 412,626 | 3.740 | −3.328% |

只換進場，平均 session 報酬由 12.68 升至 13.63 bps，標準差卻由 47.10 升至 55.62 bps。因此淨利增加而 Sharpe 下降。只換出場則少賺 17,181 TWD。將兩種介入順序平均，淨利效果分攤為進場 +26,673、出場 −22,866，合計 +3,807 TWD；這是模型內的效果分攤。

原始、不對齊進場資格的舊版為 43 筆、淨利 430,999、引擎 Sharpe 4.483；新版為 44 筆、412,626、3.753。原始淨利差 −18,373，包含舊版套上新版額外暖機／長缺口限制後的 −22,180。不能把這部分全歸因於估計器預測能力。

來源：[全部回測](../data/runs/study_ccf_sigma_diagnostics/runs.csv)、[效果分攤](../data/runs/study_ccf_sigma_diagnostics/attribution.csv)、[風險統計](../data/runs/study_ccf_sigma_diagnostics/risk_metrics.csv)。

## 一筆新增交易暴露了持有途中的風險

2026-01-17 04:50，新版進場 long UMC ADR／short CCF。訊號當時，舊 sigma 為 0.791，新 sigma 為 0.528；考慮簿寬的 z_long 由 −1.370 變 −2.050，跨過 −1.5 門檻。舊版在同一訊號時點不會進場。

這筆交易最終虧 7,126 TWD，但在 1 月 21 日 01:16 的帳面損益低至 −60,202 TWD，約初始資金的 −3.01%，此數字已扣進場費、尚未扣出場費。CCF 空頭腿當時 −211,200，ADR 與 FX 腿 +156,730，進場成本 5,732。小額最終損失掩蓋了持有途中的風險。

1 月占新舊 session 報酬變異增加量約 86.3%。刪去 1 月 session 後，Sharpe 差由 −0.535 反轉為 +0.105。這是事後風險分解，不能據此設計避開 1 月的規則。新版新增交易也有不少獲利，不能把所有 sigma 收縮的進場概括為壞交易。

來源：[逐分鐘部位損益](../data/runs/study_ccf_sigma_diagnostics/january_position_path.csv)、[月份變異分解](../data/runs/study_ccf_sigma_diagnostics/variance_by_month.csv)、[移除月份檢查](../data/runs/study_ccf_sigma_diagnostics/leave_month_out.csv)。互動報告的路徑圖每 10 根取樣並保留首尾與極值，CSV 保留全部 816 根。

## 假設驗證結果

| 事前假設 | 實驗結果 | 判定 |
|---|---|---|
| H1：主要是進場選擇，或出場時機？ | 進場提高波動與淨利；出場侵蝕淨利。 | 兩端都有影響，不能用交易最終淨利代替風險解釋。 |
| H2：只是 sigma 整體尺度不合？ | 用 1–4 月中位比例 1.0923 校準，5–8 月 Sharpe 從原新版 7.499 降到 7.168；舊版 7.530。 | 未支持尺度校準能修復落差。 |
| H3：span 太短？ | 六個 span 使用最大共同進場限制時，舊版只剩 23 筆；短 span=390 也能勝出。直接用 995 的獨立共同樣本，舊版 Sharpe 4.354、新版 4.043。 | span 與樣本限制互相影響，不能挑最佳格宣稱修復。 |
| H4：開盤跳動污染 sigma？ | 保留交易時鐘，只略過每 session 前 15 根的 EWMA 更新，Sharpe 3.740→3.780。開盤占增量平方 21.4%，但只占偏離量平方 5.1%。 | 開盤觀察值是主要原因的解釋未獲支持。 |
| H5：CCF 的大偏離機會與 QFF 相反？ | 舊進場中，新舊 sigma 比例 >1.5 的 CCF 樣本只有 1 筆；共同 3–8 月、空倉起跑時 CCF 新版 Sharpe 差小幅轉正。 | 樣本不足以支持固定的 pair 結構解釋。 |
| H6：簿寬與交易選擇交互作用？ | 同時縮放訊號門檻中的簿寬與成交成本，0.5／1／1.5 倍時新舊 Sharpe 差為 +0.378／−0.535／−0.631。 | 模型內支持；半價簿寬只是反事實情境。 |

QFF 正向對照在相同進場資格下淨利增加 78,884 TWD，效果分攤幾乎全部來自進場端（+78,929），出場端約 −44。兩個 pair 的歷史改變不同，但 CCF 的月份與成本敏感度，使「CCF 市場結構必然失效」的說法過強。

## 驗證與限制

原引擎的舊／新同進同出結果與研究 runner 的逐筆交易、分鐘 equity 完全相等。38 組實驗全部通過獨立成交成本與損益重算、帳本恆等式；原始 bars 的 spread、FX 已知時間、歷史前綴檢查及 18 個引擎自測通過。開盤略過 EWMA 亦通過獨立迴圈與前綴核對。

33 個日曆週的 5,000 次成對區塊重抽樣，Sharpe 差第 5–95 百分位為 [−1.443, +0.512]，約 19.8% 重抽樣為正。這個比例不代表未來獲利機率，區間跨零也限制了對永久失效的判斷。

所有切分仍來自已反覆研究的歷史；5–8 月只對本次尺度校準保持未使用。CCF 約 51% bars 的台灣腿價格由前值補齊，且缺少完整同期 bid/ask，故結果限於這份資料與成本模型。進場資格對齊控制了暖機影響，也改變了實際策略，原生比較與共同樣本比較都應保留。

下一步最有價值的是用新增月份與可成交報價，驗證 sigma 收縮新增的持倉風險，以及出場尺度的收益侵蝕是否重複。本次未從診斷採用新濾網或參數。

## 重現

在此 worktree 根目錄使用 ConceptProof Python 執行：

```powershell
python scripts/features/spread.py --pair ccf_umc
python scripts/features/spread.py --pair qff_tsm
python scripts/research/ccf_sigma_diagnostics.py
python scripts/research/ccf_sigma_followup.py
python scripts/research/ccf_sigma_report.py
```

如環境有 `nbformat`、`nbclient` 及 `python3` kernel，可追加 `--notebook` 執行 notebook；本次 notebook 使用 base Python 執行完成。

- [已執行 notebook](../notebooks/ccf_sigma_diagnostics.ipynb)：檢查已儲存的 38 組證據與分解恆等式。
- [互動報告定義與資料](../data/runs/study_ccf_sigma_diagnostics/artifact.json)：由報告程式產生，經 Data Analytics validator 通過。
- [資料與程式雜湊](../data/runs/study_ccf_sigma_diagnostics/manifest.json)、[原始資料驗證紀錄](../data/runs/study_ccf_sigma_diagnostics/validation_log.txt)、[引擎自測紀錄](../data/runs/study_ccf_sigma_diagnostics/feature_build_and_engine_tests.txt)。
- 報告 SQLite／SQL 是展示階段的可重跑查詢；回測與假設驗證由 Python 執行，沒有以 SQL 替代交易引擎。
