"""Build the canonical technical-report artifact and an executed evidence notebook.

python scripts/research/ccf_sigma_report.py
python scripts/research/ccf_sigma_report.py --notebook  # nbformat/nbclient kernel
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/runs/study_ccf_sigma_diagnostics"


def rows(frame):
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def build_report():
    runs = pd.read_csv(OUT / "runs.csv")
    manifest_data = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc).isoformat()
    names = {"SS": "舊進場／舊出場", "DS": "新進場／舊出場", "SD": "舊進場／新出場", "DD": "新進場／新出場"}
    four = runs[runs.run.str.startswith("ccf_umc_primary_")].copy()
    four["設定"] = four.run.str[-2:].map(names)
    four["order"] = four.run.str[-2:].map({"SS": 0, "DS": 1, "SD": 2, "DD": 3})
    risk = pd.read_csv(OUT / "risk_metrics.csv")
    four = four.merge(risk, on="run", validate="one_to_one")
    four["mean_bps"] = four["mean"] * 1e4
    four["std_bps"] = four["std"] * 1e4
    native = runs[runs.run.isin(["ccf_umc_native_SS", "ccf_umc_native_DD"])].copy()
    native["設定"] = native.run.str[-2:].map(names)
    native["order"] = native.run.str[-2:].map({"SS": 0, "DD": 1})
    variance = pd.read_csv(OUT / "variance_by_month.csv")
    path = pd.read_csv(OUT / "january_position_path.csv")
    path_observations = len(path)
    # Bound the reader snapshot; keep fixed-stride observations and both extremes.
    # All minute observations remain in january_position_path.csv.
    marks = path.position_mtm_after_entry_cost
    sample_ids = sorted(set(range(0, len(path), 10)) | {0, len(path) - 1, marks.idxmin(), marks.idxmax()})
    path = path.loc[sample_ids]
    costs = runs[runs.run.str.startswith("ccf_cost")].copy()
    costs["book_scale"] = costs.run.str.extract(r"ccf_cost([0-9.]+)_").astype(float)
    costs["設定"] = costs.run.str.rsplit("_", n=1).str[-1].map({"old": "舊 sigma", "new": "新 sigma"})
    hypothesis_rows = [
        {"order": 1, "假設": "進場選擇造成退步", "判定": "風險面支持；淨利面不支持", "證據": "新進場／舊出場：淨利 +32.4k，但波動 47.1→55.6 bps，Sharpe 4.27→3.89。"},
        {"order": 2, "假設": "出場尺度扭曲收益", "判定": "部分支持", "證據": "固定舊進場、換新出場，淨利減 17.2k；兩種介入順序平均的出場效果為 −22.9k。"},
        {"order": 3, "假設": "只是 sigma 整體尺度不合", "判定": "未獲支持", "證據": "用 1–4 月比例校準，5–8 月 Sharpe 由新版 7.50 降為 7.17；舊版為 7.53。"},
        {"order": 4, "假設": "開盤跳動污染 EWMA", "判定": "主要原因未獲支持", "證據": "略過開盤 15 根的 sigma 觀察值，Sharpe 僅由 3.74 改為 3.78。"},
        {"order": 5, "假設": "只是 span 太短／CCF 大偏離特別有利", "判定": "不足以判定", "證據": "長 span 同時減少可交易時段；同一限制時段內短 span 也改善。進場狀態分組未支持簡單的反向機制。"},
        {"order": 6, "假設": "簿寬與行情階段放大退步", "判定": "回測中的交互作用獲支持", "證據": "0.5 倍簿寬下新舊 Sharpe 差轉為 +0.38；1.5 倍下為 −0.63。1 月貢獻變異增加量約 86%。"},
    ]
    datasets = {"interventions": rows(four.sort_values("order")), "native": rows(native),
                "variance": rows(variance), "january": rows(path), "costs": rows(costs),
                "hypotheses": hypothesis_rows,
                "uncertainty": rows(pd.read_csv(OUT / "uncertainty.csv"))}

    def source(id_, label, filename, script):
        return {"id": id_, "label": label, "path": f"data/runs/study_ccf_sigma_diagnostics/{filename}",
                "query": {"engine": "Python", "language": "python",
                          **({"executed_at": manifest_data["generated_at"]} if script.endswith("ccf_sigma_diagnostics.py") else {}),
                          "description": f"由 {script} 產生；原始資料與主要回測程式 SHA256 記錄於 manifest.json。",
                          "tables_used": [f"data/runs/study_ccf_sigma_diagnostics/{filename}"],
                          "filters": ["固定 CCF mean=1560、entry=1.5、exit=0.5；新版 span=390", "共同時間遮罩只限制進場，保留價格路徑及所有出場時機"],
                          "metric_definitions": ["Sharpe = mean(session return)/sample std(session return)*sqrt(252)，包括第一個初始資金至 session-end 報酬", "淨利 = 所有交易毛利減每筆成本，以 TWD 計；最大回撤使用分鐘 equity", "CCF 研究樣本：2026-01-06 至 2026-08-26，148 個 NYSE RTH sessions，Asia/Taipei"]}}
    sources = [source("runs", "38 組固定規則回測", "runs.csv", "scripts/research/ccf_sigma_diagnostics.py"),
               source("risk", "session 風險分解", "risk_metrics.csv", "scripts/research/ccf_sigma_followup.py"),
               source("variance", "每月報酬變異貢獻", "variance_by_month.csv", "scripts/research/ccf_sigma_followup.py"),
               source("january", "一月部位逐分鐘損益", "january_position_path.csv", "scripts/research/ccf_sigma_followup.py"),
               source("uncertainty", "成對每週區塊重抽樣", "uncertainty.csv", "scripts/research/ccf_sigma_diagnostics.py"),
               source("hypotheses", "事前假設與完整結果", "summary.json", "scripts/research/ccf_sigma_diagnostics.py")]
    # Joined table fields and cross-experiment findings retain all contributing sources.
    sources[0]["query"]["tables_used"].append("data/runs/study_ccf_sigma_diagnostics/risk_metrics.csv")
    sources[-1]["query"]["tables_used"].extend([
        "docs/ccf_sigma_diagnostics_plan.md",
        "data/runs/study_ccf_sigma_diagnostics/followup.json",
        "data/runs/study_ccf_sigma_diagnostics/variance_by_month.csv",
    ])
    sources[4]["query"]["tables_used"].append("data/runs/study_ccf_sigma_diagnostics/manifest.json")
    sources[3]["query"]["filters"] += [f"Chart: deterministic every-10-observation sample plus endpoints and global extrema; {len(path)} of {path_observations} minute observations"]
    def md(id_, body, source_id=None):
        return {"id": id_, "type": "markdown", "body": body, **({"sourceId": source_id} if source_id else {})}
    blocks = [
        md("title", "# CCF/UMC 新 sigma 退步的原因"),
        md("summary", "## 研究結果\n\n**新版主要改變了承擔風險的時點，並沒有讓 CCF 的均值回歸普遍消失。** 對齊可交易時間後，新版淨利略增，Sharpe 仍下降：進場端增加波動，出場端侵蝕收益；1 月的少數行情對總結論影響很大。\n\n原先『開盤跳動使 sigma 失真』的說法，未被直接介入實驗支持。現有資料也不足以證明這個估計器永久不適合 CCF。這份研究解釋已發生的回測差異，不採用新交易規則。"),
        md("definitions", "## 先把比較定義固定\n\nCCF 使用 2026 年 1 月 6 日至 8 月 26 日的 57,718 根分鐘 bars、148 個美股正常交易時段。均值固定 SMA 1560，進場門檻 1.5、出場 0.5。**舊 sigma 是 spread 的 rolling sample std；新 sigma 是 spread 減各時點 rolling mean 的 EWMA RMS，span=390（CCF 一個交易日）。** 原 QFF 的 995 也另列敏感度，沒有重選門檻。\n\n以下主要對照使用兩種估計器都允許進場的時間。Sharpe 以 session 報酬乘 √252，包含第一個 session；因此比既有引擎省略第一期的數字略低。每組資金固定 200 萬 TWD，淨利均扣交易費、稅與跨簿成本。"),
        md("native_note", "## 原始退步包含可交易時間的差異\n\n原引擎口徑可重現舊版 Sharpe **4.48**、新版 **3.75**，淨利 **431.0k→412.6k**。但 residual EWMA 的計算範圍較長，也使資料長缺口後的進場禁用期延長。只把舊版套上共同時間限制，其淨利就降至 **408.8k**。\n\n所以原始淨利少 18.4k，包含約 22.2k 的時間限制效果。把兩者放到同一組允許進場的 bars 後，新版反而多 3.8k；仍然存在的是風險調整後表現下降。", "runs"),
        {"id": "native_table", "type": "table", "tableId": "native"},
        md("intervention_note", "## 進場增加波動，出場侵蝕收益\n\n四組交叉對照讓進場與出場各自選用新舊 sigma，其餘成交、費用、部位管理均使用原引擎。同一有效時間內，只換進場，淨利由 **408.8k 增至 441.2k**，Sharpe 卻由 **4.27 降至 3.89**；只換出場，淨利降至 **391.6k**。\n\n下面比較四組 Sharpe。這能辨認回測規則的介入效果，尚不能識別真實市場的根本因果。", "runs"),
        {"id": "intervention_chart", "type": "chart", "chartId": "interventions"},
        md("risk_note", "新進場／舊出場的每 session 波動由 **47.1 升至 55.6 bps**，平均報酬只由 **12.68 升至 13.63 bps**；風險增加快於收益。完整新版的波動為 **54.5 bps**，平均報酬 **12.83 bps**。", "risk"),
        {"id": "intervention_table", "type": "table", "tableId": "interventions"},
        md("january_note", "## 1 月的一筆新增持倉揭露差異\n\n1 月 17 日 04:50，新版開出 long ADR／short CCF。進場訊號時 sigma 由舊版 **0.791** 降至新版 **0.528**，扣簿寬後的 z 由 **−1.37** 變 **−2.05**，因而跨過 −1.5 進場門檻。舊版在那一刻不會進場。\n\n這筆交易最後虧 **7.1k TWD**，途中扣進場費後一度虧 **60.2k**。圖中是同一持倉的逐分鐘帳面損益，會顯示為何只看最終交易淨利無法解釋 Sharpe 與回撤。這個案例是第一輪後才挑出的診斷例子。"),
        {"id": "january_chart", "type": "chart", "chartId": "january"},
        md("variance_note", "## 退步集中在少數時段\n\n將每 session 報酬相對各版全期均值的平方差按月加總，1 月貢獻兩版變異增加量約 **86%**。圖中的負值代表該月份抵銷其他月份的風險增加，所有月份合計為 100%。這是同一樣本的風險帳務分解，不是 1 月行情會重現的機率。", "variance"),
        {"id": "variance_chart", "type": "chart", "chartId": "variance"},
        md("period_note", "刪去 1 月 session 後，新版相對 Sharpe 由 **−0.54** 反轉為 **+0.11**。另一個預先列出的對照：兩個 pair 都從共同的 3 月資料開始、以空倉起跑，CCF 新版差距也小幅轉正。這削弱『CCF 的市場結構必然使新版失效』的強說法；也不構成刪去 1 月或改起跑日的交易建議。"),
        md("hypotheses_note", "## 多個直覺解釋沒有通過驗證\n\n保留完整價格與交易時鐘，只略過每個 session 前 15 根對 EWMA 的更新，Sharpe 僅提高約 0.04。開盤確實集中價格跳動，但不代表它主導 residual 平方值或本次退步。\n\nsigma 整體尺度校準也沒有改善後段結果。較長 span 的研究則與額外禁用時段纏在一起：最大共同計算範圍使舊版只剩 23 筆交易；在這些時段內，短 span 390 也能勝出。不能只挑一個較長 span 宣稱問題解決。\n\n直接沿用 QFF 的 span=995，在該 span 與舊版共同允許進場的時段，舊版為 36 筆、淨利 394.8k、Sharpe 4.35；新版為 27 筆、313.6k、4.04。因此直接搬 995 也未修復落差。", "hypotheses"),
        {"id": "hypothesis_table", "type": "table", "tableId": "hypotheses"},
        md("cost_note", "## 簿寬與選擇交易的時點存在交互作用\n\n在相同市場路徑上，同時縮放可成交門檻及每筆跨簿費用：0.5 倍簿寬下，新版 Sharpe 比舊版高 **0.38**；實測模型的 1 倍為 **−0.54**；1.5 倍為 **−0.63**。因此成本與交易選擇的交互作用確實會改變結論。\n\n這三個值是事前列出的反事實成本情境，並不表示實盤可以取得半價簿寬，也未隔離真實價位與其他市場特徵的關係。", "runs"),
        {"id": "cost_table", "type": "table", "tableId": "costs"},
        md("methods", "## 實驗設計與核對\n\n假設先保存於獨立提交 e1027ce，之後執行 38 組固定規則回測。主要介入是 2×2 進場／出場 sigma；淨利分解採兩種介入順序的平均：CCF 進場效果 +26.7k、出場效果 −22.9k，精確加總為 +3.8k。這些是模型內的效果分攤，不能把它們當成獨立市場收益來源。\n\n兩種同進同出的研究路徑與原引擎交易、分鐘 equity 完全相等；全部回測逐筆重算成交成本與淨利、核对帳本恆等式。原始 bars 的 spread／FX 已知時間驗證、18 個引擎自測均通過。另檢查重新計算的歷史前綴不受未來資料影響，以及開盤略過 EWMA 與獨立迴圈相符。"),
        md("uncertainty_note", "## 樣本支持診斷，尚不足以判定永久失效\n\nCCF 的 33 個日曆週以成對區塊重抽樣 5,000 次，Sharpe 差的第 5–95 百分位約 **[−1.44, +0.51]**；新版較好的比例約 **20%**。這是重抽樣分布，不能解讀為未來獲利機率。\n\n兩版共享同一段已被多次研究的歷史。後段切分只保證本次尺度校準沒看測試段，並非全新的研究外樣本。CCF 約 51% bars 的台灣腿價格由前值補齊；成本是模型化簿寬，未有完整同期 bid/ask 來重演成交。診斷的可信範圍是既有回測引擎與這份資料。", "uncertainty"),
        md("next", "## 下一步應驗證新增持倉的風險\n\n維持原已凍結設定，另行記錄新舊 sigma 對進場選擇、持有途中最大不利變動與出場收益的差異。之後用新增月份及更完整的可成交報價驗證，尤其追蹤 sigma 收縮而提前進場的案例。\n\n仍待回答：一月的風險集中會否在其他低價／寬簿行情重複？出場尺度能否在新資料中持續改善？更長 span 的改善是否能在固定進場資格後保留？本次沒有從這些問題採用新濾網或重新選參。"),
    ]
    charts = [
        {"id": "interventions", "title": "進場與出場 sigma 的四組對照", "type": "bar", "dataset": "interventions", "sourceId": "runs", "layout": "full",
         "subtitle": "CCF／UMC，2026 年 1–8 月；共同進場資格；session Sharpe", "showDescription": True,
         "encodings": {"x": {"field": "設定", "type": "nominal"}, "y": {"field": "sharpe", "type": "quantitative", "label": "Sharpe"}}},
        {"id": "january", "title": "1 月 17–22 日持倉損益路徑", "type": "line", "dataset": "january", "sourceId": "january", "layout": "full",
         "subtitle": "TWD；已扣進場費；每 10 根分鐘 bars 取樣並保留最高、最低值", "showDescription": True,
         "encodings": {"x": {"field": "timestamp", "type": "temporal"}, "y": {"field": "position_mtm_after_entry_cost", "type": "quantitative", "label": "TWD"}}},
        {"id": "variance", "title": "報酬變異增加量的月份貢獻", "type": "bar", "dataset": "variance", "sourceId": "variance", "layout": "full",
         "subtitle": "新版減舊版；各月貢獻占全期增加量，負值表示抵銷", "showDescription": True,
         "encodings": {"x": {"field": "month", "type": "ordinal"}, "y": {"field": "share_of_variance_increase", "type": "quantitative", "format": "percent", "label": "貢獻比例"}}},
    ]
    def table(id_, title, columns, source_id, sort="order"):
        return {"id": id_, "title": title, "dataset": id_, "sourceId": source_id, "layout": "full", "density": "spacious",
                "defaultSort": {"field": sort, "direction": "asc"}, "columns": [{"field": f, "label": label, "format": fmt} for f, label, fmt in columns]}
    metrics = [("order", "順序", "number"), ("設定", "設定", "number"), ("n_trades", "交易數", "number"), ("net_twd", "淨利 TWD", "number"), ("sharpe", "Sharpe", "number"), ("max_drawdown", "最大回撤", "percent")]
    tables = [table("native", "原生時間限制的回測", [("order", "順序", "number"), ("設定", "設定", "number"), ("n_trades", "交易數", "number"), ("net_twd", "淨利 TWD", "number"), ("engine_sharpe", "既有引擎 Sharpe", "number")], "runs"),
              table("interventions", "共同進場資格的精確比較", metrics + [("mean_bps", "平均報酬 bps", "number"), ("std_bps", "報酬標準差 bps", "number")], "runs"),
              table("costs", "簿寬敏感度", [("book_scale", "簿寬倍率", "number"), ("設定", "估計器", "number"), ("n_trades", "交易數", "number"), ("net_twd", "淨利 TWD", "number"), ("sharpe", "Sharpe", "number")], "runs", "book_scale"),
              table("hypotheses", "假設驗證結果", [("order", "順序", "number"), ("假設", "假設", "number"), ("判定", "判定", "number"), ("證據", "證據", "number")], "hypotheses")]
    # Text columns have type text and no numerical display format.
    text_fields = {"設定", "假設", "判定", "證據"}
    for t in tables:
        for c in t["columns"]:
            if c["field"] in text_fields:
                c.pop("format")
                c["type"] = "text"
    # The native renderer requires executable SQL provenance. Materialize these
    # reviewed Python/CSV transformations, then actually query the report tables.
    # This SQL is a presentation-stage read, not the source of backtest returns.
    queries = {}
    with sqlite3.connect(OUT / "report_evidence.sqlite") as connection:
        for name, data in datasets.items():
            table_name = "report_" + name
            pd.DataFrame(data).to_sql(table_name, connection, index=False, if_exists="replace")
            order = {"interventions": "order", "native": "order", "variance": "month",
                     "january": "timestamp", "costs": "book_scale", "hypotheses": "order",
                     "uncertainty": "pair"}[name]
            sql = f'SELECT * FROM "{table_name}" ORDER BY "{order}" ASC'
            datasets[name] = rows(pd.read_sql_query(sql, connection))
            queries[name] = sql
            sources.append({"id": "evidence_" + name, "label": "可重跑的報告資料：" + name,
                            "path": "data/runs/study_ccf_sigma_diagnostics/report_evidence.sqlite",
                            "query": {"engine": "SQLite", "language": "sql", "sql": sql,
                                      "executed_at": now, "tables_used": [table_name],
                                      "description": "以 ccf_sigma_report.py 將已核對的回測 CSV 與假設判定載入 SQLite，再執行本查詢取得報告資料。回測結果來自 ccf_sigma_diagnostics.py；風險追查來自 ccf_sigma_followup.py。",
                                      "metric_definitions": sources[0]["query"]["metric_definitions"]}})
    for asset in charts + tables:
        asset["sourceId"] = "evidence_" + asset["dataset"]
    (OUT / "report_queries.json").write_text(json.dumps(queries, indent=2), encoding="utf-8")
    artifact = {"surface": "report", "manifest": {"version": 1, "surface": "report", "title": "CCF/UMC 新 sigma 退步的原因", "generatedAt": now, "blocks": blocks, "charts": charts, "tables": tables, "sources": sources},
                "snapshot": {"version": 1, "generatedAt": now, "status": "ready", "datasets": datasets}, "sources": sources}
    (OUT / "artifact.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = {"audience": "technical", "surface": "mcp-app report", "chart_map": [
        {"id": "interventions", "question": "Where does the Sharpe change enter?", "family": "bar", "points": 4, "palette": "single blue root; axis labels identify interventions"},
        {"id": "january", "question": "How does a small final loss hide path risk?", "family": "line", "points": len(path), "palette": "single blue root"},
        {"id": "variance", "question": "Which month contributes additional variance?", "family": "bar", "points": 8, "palette": "single blue root; sign and zero distinguish offsets"}],
        "table_reason": "Cost experiment has exactly three preregistered counterfactual levels; exact paired lookup is preferable to a sparse trend. Hypothesis outcomes are categorical evidence judgments.",
        "structure": "Technical summary; definitions moved before evidence; intervention and path evidence; explicit experimental design; uncertainty; next steps and open questions.",
        "validation_assessment": "Share with caveats: audited historical model diagnosis, small repeated sample and incomplete quote history.",
        "reproduce": ["python scripts/features/spread.py --pair ccf_umc", "python scripts/features/spread.py --pair qff_tsm", "python scripts/research/ccf_sigma_diagnostics.py", "python scripts/research/ccf_sigma_followup.py", "python scripts/research/ccf_sigma_report.py"]}
    (OUT / "report_notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", OUT / "artifact.json")


def build_notebook():
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.v4.new_notebook()
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    nb.cells = [
        md("# CCF sigma diagnosis — evidence companion\n\n## tl;dr\nCommon-eligibility net PnL rises slightly, but session volatility rises faster than mean return. January concentrates the additional variance. The skip-open and scale-normalization interventions do not repair the gap. This notebook reads the saved 38-run evidence; the report holds the full narrative."),
        md("## Context & Methods\nPlan: `docs/ccf_sigma_diagnostics_plan.md`, committed as e1027ce before the run. Root scripts: `scripts/research/ccf_sigma_diagnostics.py` and `ccf_sigma_followup.py`.\n\n### Key Assumptions\nExisting researched Jan–Aug 2026 data, fixed thresholds, common entry eligibility, 2M TWD capital; no live trading. Report Sharpe includes the first capital-to-session return, unlike the legacy engine summary. The January drill-down was post-result."),
        code("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\nroot = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'scripts/research/ccf_sigma_diagnostics.py').exists())\nout = root / 'data/runs/study_ccf_sigma_diagnostics'\nruns = pd.read_csv(out / 'runs.csv')\nsessions = pd.read_csv(out / 'session_returns.csv')\ntrades = pd.read_csv(out / 'trades.csv')\nmanifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))\nprint('Audited runs:', manifest['audited_runs'])"),
        md("## Data\nFeature frames were rebuilt from this branch's raw bars and independently validated. Review period, rows, missing native opens and long gaps before interpreting results."),
        code("pd.DataFrame(manifest['quality']).T"),
        md("## Results\n### 1. Four interventions on the same eligible bars"),
        code("primary = runs[runs.run.str.startswith('ccf_umc_primary_')].copy()\nprimary[['run', 'n_trades', 'net_twd', 'sharpe', 'max_drawdown']]"),
        md("### 2. Net attribution reconciles; it does not substitute for risk"),
        code("attribution = pd.read_csv(out / 'attribution.csv')\nassert np.allclose(attribution.entry_effect + attribution.exit_effect, attribution.total_change)\nfor name, g in trades.groupby('run'):\n    recorded = runs.set_index('run').loc[name, 'net_twd']\n    assert abs(g.net_pnl.sum() - recorded) < 1e-6\nattribution"),
        md("### 3. Monthly variance and the tail case"),
        code("variance = pd.read_csv(out / 'variance_by_month.csv')\nassert abs(variance.share_of_variance_increase.sum() - 1) < 1e-10\nvariance[['month', 'share_of_variance_increase']]"),
        code("followup = json.loads((out / 'followup.json').read_text())\npd.Series(followup['january_case'])"),
        md("### 4. Uncertainty and negative checks"),
        code("pd.read_csv(out / 'uncertainty.csv')"),
        code("runs[runs.run.str.startswith(('ccf_test_', 'ccf_skipopen_', 'ccf_cost'))][['run','n_trades','net_twd','sharpe']]"),
        md("## Takeaways\nThe sigma change alters both trade selection and exit distance. It exposes an extra January path loss and modest exit erosion, while the total net difference is confounded by the estimator's additional hole/warmup mask. Results change with period and book width. No threshold or replacement estimator was adopted. Verify future months and executable quotes before treating these historical patterns as persistent."),
    ]
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    dest = ROOT / "notebooks/ccf_sigma_diagnostics.ipynb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    nbformat.validate(nb)
    nbformat.write(nb, dest)
    print("Executed and wrote", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", action="store_true")
    args = parser.parse_args()
    build_report()
    if args.notebook:
        build_notebook()
