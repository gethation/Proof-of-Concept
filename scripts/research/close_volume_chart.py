"""The close-volume study on one page: the shape, and its history.

    python scripts/research/close_volume_chart.py

Reads the tables `close_volume.py` wrote under `data/runs/study_umc_close/` and
renders `docs/umc_close_volume.html` -- self-contained, no network, the same
light/dark tokens as `report/equity_chart.py`.

Three panels, because the three claims are different shapes:

  1. the intraday profile, one line per calendar year, so "the close is busy"
     and "the close is getting busier" can be told apart by eye;
  2. the last 30 minutes, UMC against its controls, normalised to each
     symbol's own session -- the comparison that decides whether this is UMC's
     phenomenon or the market's;
  3. the monthly history of `share_l15`, which is the persistence question.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402

OUT_HTML = paths.REPO_ROOT / "docs" / "umc_close_volume.html"
RUNS = paths.RUNS / "study_umc_close"
# Muted, distinguishable in both themes; UMC first so it reads as the subject.
COLORS = ["#2a78d6", "#d08b2f", "#3f9b6d", "#b4566b", "#7a6cc4", "#5b8fb9"]

TEMPLATE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UMC 收盤前成交量</title>
<style>
  :root { color-scheme: light dark; }
  html, body { margin: 0; }
  body { background: var(--page); }
  .viz-root {
    color-scheme: light;
    --surface-1: #fcfcfb; --page: #f9f9f7;
    --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #898781;
    --grid: #e1e0d9; --baseline: #c3c2b7;
    --border: rgba(11,11,11,0.10);
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root {
      color-scheme: dark;
      --surface-1: #1a1a19; --page: #0d0d0d;
      --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --baseline: #383835;
      --border: rgba(255,255,255,0.10);
    }
  }
  :root[data-theme="dark"] .viz-root {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #383835;
    --border: rgba(255,255,255,0.10);
  }
  .viz-root {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--page); color: var(--text-primary);
    min-height: 100vh; padding: 20px; box-sizing: border-box;
  }
  .card {
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 10px; padding: 20px 22px; max-width: 1060px;
    margin: 0 auto 18px;
  }
  h1 { font-size: 17px; font-weight: 600; margin: 0 0 4px; }
  h2 { font-size: 14.5px; font-weight: 600; margin: 0 0 2px; }
  .sub { font-size: 12.5px; color: var(--text-secondary); margin: 0 0 14px;
         line-height: 1.55; }
  svg { display: block; width: 100%; height: auto; }
  .gridline { stroke: var(--grid); stroke-width: 1; }
  .baseline { stroke: var(--baseline); stroke-width: 1; stroke-dasharray: 4 4; }
  .axis-label { fill: var(--muted); font-size: 11px;
                font-variant-numeric: tabular-nums; }
  .series { stroke-width: 1.9; fill: none; stroke-linejoin: round;
            stroke-linecap: round; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; }
  .legend div { font-size: 12px; color: var(--text-secondary); }
  .legend i { display: inline-block; width: 11px; height: 3px;
              border-radius: 2px; margin-right: 5px; vertical-align: middle; }
  .foot { font-size: 11.5px; color: var(--muted); margin-top: 12px;
          line-height: 1.6; }
  table { border-collapse: collapse; font-size: 12.5px; width: 100%;
          font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 5px 8px;
           border-bottom: 1px solid var(--border); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; }
</style>
</head>
<body>
<div class="viz-root">
__CARDS__
</div>
<script>
const PANELS = __PANELS__;
const ns = 'http://www.w3.org/2000/svg';
function el(name, attrs, parent) {
  const node = document.createElementNS(ns, name);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  parent.appendChild(node); return node;
}
for (const panel of PANELS) {
  const svg = document.getElementById(panel.id);
  const W = 1000, H = panel.height, M = {top: 12, right: 14, bottom: 30, left: 56};
  const IW = W - M.left - M.right, IH = H - M.top - M.bottom;
  const xs = panel.series.flatMap(s => s.x), ys = panel.series.flatMap(s => s.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  // A volume profile spans two orders of magnitude -- 0.15% of the day in a
  // quiet minute against 10% in the last one. On a linear axis the whole
  // session is a flat line with one spike, which hides the only thing the
  // panel is for: the shape. Log where the panel asks for it.
  const f = panel.logy ? Math.log10 : (v => v);
  const g = panel.logy ? (v => Math.pow(10, v)) : (v => v);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (panel.zero && !panel.logy) lo = 0;
  const fLo0 = f(lo), fHi0 = f(hi);
  const pad = (fHi0 - fLo0) * 0.08 || 1;
  // Padding below zero would print a negative share on the axis, which is not
  // a thing a share can be.
  const yLo = (panel.zero && !panel.logy) ? 0 : fLo0 - pad, yHi = fHi0 + pad;
  const X = v => M.left + ((v - x0) / (x1 - x0 || 1)) * IW;
  const Y = v => M.top + (1 - (f(v) - yLo) / (yHi - yLo)) * IH;
  for (let k = 0; k <= 4; k++) {
    const v = g(yLo + (k / 4) * (yHi - yLo)), yy = Y(v);
    el('line', {x1: M.left, x2: W - M.right, y1: yy, y2: yy, class: 'gridline'}, svg);
    el('text', {x: M.left - 8, y: yy + 4, 'text-anchor': 'end', class: 'axis-label'},
       svg).textContent = panel.yfmt === 'pct'
         ? (v * 100).toFixed(v < 0.01 ? 2 : 1) + '%' : v.toFixed(2);
  }
  // Compare in the TRANSFORMED coordinate: on a log panel yLo/yHi are
  // log10 values and an untransformed rule is never inside them, which
  // silently dropped the reference line.
  if (panel.rule !== undefined && f(panel.rule) >= yLo && f(panel.rule) <= yHi) {
    el('line', {x1: M.left, x2: W - M.right, y1: Y(panel.rule), y2: Y(panel.rule),
                class: 'baseline'}, svg);
  }
  for (const t of panel.xticks) {
    el('text', {x: X(t.v), y: H - 10, 'text-anchor': 'middle', class: 'axis-label'},
       svg).textContent = t.label;
  }
  for (const s of panel.series) {
    const d = s.x.map((v, i) => (i ? 'L' : 'M') + X(v).toFixed(1) + ' '
                                + Y(s.y[i]).toFixed(1)).join(' ');
    el('path', {d: d, class: 'series', stroke: s.color}, svg);
  }
}
</script>
</body>
</html>
"""

CARD = """  <div class="card">
    <h2>__H__</h2>
    <p class="sub">__SUB__</p>
    <svg id="__ID__" viewBox="0 0 1000 __HEIGHT__" role="img" aria-label="__H__"></svg>
    <div class="legend">__LEGEND__</div>
    <div class="foot">__FOOT__</div>
  </div>
"""


def legend(names: list[str], colors: list[str]) -> str:
    return "".join(
        f'<div><i style="background:{color}"></i>{name}</div>'
        for name, color in zip(names, colors)
    )


def profile_panel(runs: Path) -> tuple[dict, str]:
    frame = pd.read_csv(runs / "profile_umc.csv")
    years = [c for c in frame.columns if c != "from_end"]
    series, names, colors = [], [], []
    for i, year in enumerate(years):
        column = frame[["from_end", year]].dropna()
        series.append(
            {
                # x runs left-to-right as the session does: 389 bars from the
                # close on the left, 0 (the last bar) hard against the right.
                "x": (389 - column["from_end"]).tolist(),
                "y": column[year].tolist(),
                "color": COLORS[i % len(COLORS)],
            }
        )
        names.append(str(year))
        colors.append(COLORS[i % len(COLORS)])
    panel = {
        "id": "profile",
        "height": 330,
        "zero": True,
        "logy": True,
        "yfmt": "pct",
        "rule": 1 / 390,
        "xticks": [
            {"v": 0, "label": "09:30"},
            {"v": 90, "label": "11:00"},
            {"v": 180, "label": "12:30"},
            {"v": 270, "label": "14:00"},
            {"v": 360, "label": "15:30"},
            {"v": 389, "label": "15:59"},
        ],
        "series": series,
    }
    return panel, legend(names, colors)


def tail_panel(runs: Path, symbols: list[str]) -> tuple[dict, str]:
    series, names, colors = [], [], []
    for i, symbol in enumerate(symbols):
        path = runs / f"profile_{symbol.lower()}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        years = [c for c in frame.columns if c != "from_end"]
        # One curve per symbol: the mean over the years it has, so the panel
        # compares symbols rather than symbol-years.
        frame["mean"] = frame[years].mean(axis=1)
        tail = frame[frame["from_end"] <= 30].sort_values("from_end")
        series.append(
            {
                "x": (-tail["from_end"]).tolist(),
                "y": tail["mean"].tolist(),
                "color": COLORS[i % len(COLORS)],
            }
        )
        names.append(symbol)
        colors.append(COLORS[i % len(COLORS)])
    panel = {
        "id": "tail",
        "height": 300,
        "zero": True,
        "logy": True,
        "yfmt": "pct",
        "rule": 1 / 390,
        "xticks": [
            {"v": -30, "label": "收盤前 30 分"},
            {"v": -20, "label": "-20"},
            {"v": -10, "label": "-10"},
            {"v": -5, "label": "-5"},
            {"v": 0, "label": "最後 1 分"},
        ],
        "series": series,
    }
    return panel, legend(names, colors)


def history_panel(runs: Path, symbols: list[str]) -> tuple[dict, str, list[str]]:
    series, names, colors, labels = [], [], [], []
    months: list[str] = []
    for path in (runs / f"monthly_{s.lower()}.csv" for s in symbols):
        if path.exists():
            months = sorted(set(months) | set(pd.read_csv(path)["month"]))
    index = {month: i for i, month in enumerate(months)}
    for i, symbol in enumerate(symbols):
        path = runs / f"monthly_{symbol.lower()}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        # A six-month centred rolling median. The claim this panel carries is
        # about the LEVEL and when it moved, and one month of medians is noisy
        # enough to hide a step of three points. The raw monthly numbers are in
        # monthly_<symbol>.csv; nothing is smoothed away, only drawn smoothed.
        smooth = (
            frame["share_l15"].rolling(6, center=True, min_periods=3).median()
        )
        series.append(
            {
                "x": [index[m] for m in frame["month"]],
                "y": smooth.tolist(),
                "color": COLORS[i % len(COLORS)],
            }
        )
        names.append(symbol)
        colors.append(COLORS[i % len(COLORS)])
    step = max(1, len(months) // 8)
    for i in range(0, len(months), step):
        labels.append(months[i])
    panel = {
        "id": "history",
        "height": 300,
        "zero": True,
        "yfmt": "pct",
        "rule": 15 / 390,
        "xticks": [
            {"v": index[m], "label": m} for m in labels
        ],
        "series": series,
    }
    return panel, legend(names, colors), months


def persistence_table(runs: Path) -> str:
    frame = pd.read_csv(runs / "persistence.csv")
    columns = [
        ("symbol", "標的", "{}"),
        ("sessions", "交易日", "{:,.0f}"),
        ("start", "起", "{}"),
        ("median_share_l15", "末 15 分佔比", "{:.1%}"),
        ("x_uniform_l15", "／均勻分布", "{:.1f}x"),
        ("median_share_l1", "末 1 分", "{:.1%}"),
        ("median_pshare_l15", "末 15 分筆數佔比", "{:.1%}"),
        ("kendall_p", "趨勢 p", "{:.3f}"),
    ]
    head = "".join(f"<th>{label}</th>" for _, label, _ in columns)
    body = ""
    for _, row in frame.iterrows():
        cells = "".join(
            f"<td>{fmt.format(row[key])}</td>" for key, _, fmt in columns
        )
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build(runs: Path, symbols: list[str], out: Path) -> None:
    panels = []
    cards = []

    profile, profile_legend = profile_panel(runs)
    panels.append(profile)
    cards.append(
        CARD.replace("__H__", "一整天的成交量分布，逐年一條線")
        .replace(
            "__SUB__",
            "每分鐘成交量佔當日的比例（IBKR 盤中 tape，僅 390 根完整交易日）。"
            "虛線是完全均勻時的 1/390。",
        )
        .replace("__ID__", "profile")
        .replace("__HEIGHT__", str(profile["height"]))
        .replace("__LEGEND__", profile_legend)
        .replace(
            "__FOOT__",
            "收盤的 16:00 競價撮合<b>不在這份資料裡</b>："
            "標為 15:59 的 bar 涵蓋 [15:59, 16:00)，而撮合成交打在 16:00:00。"
            "以 tick 查證 2026-09-15 15:58–16:05，最後一筆在 15:59:59，"
            "16:00:00 之後成交量為 0。所以這裡量到的是<b>撮合前的衝刺</b>，不是撮合本身。",
        )
    )

    tail, tail_legend = tail_panel(runs, symbols)
    panels.append(tail)
    cards.append(
        CARD.replace("__H__", "收盤前 30 分鐘：UMC 與對照組")
        .replace(
            "__SUB__",
            "同樣是「佔自己當日成交量的比例」，所以流動性差距已經被除掉；"
            "剩下的差別才是結構差別。",
        )
        .replace("__ID__", "tail")
        .replace("__HEIGHT__", str(tail["height"]))
        .replace("__LEGEND__", tail_legend)
        .replace(
            "__FOOT__",
            "SPY 是全市場基準，TSM 與 ASX 是另外兩檔流動性好的台灣 ADR——"
            "同樣的 ADR 結構、同樣在美股收盤時台北已休市、規模差三個量級。",
        )
    )

    history, history_legend, months = history_panel(runs, symbols)
    panels.append(history)
    cards.append(
        CARD.replace("__H__", "這件事有多久了")
        .replace(
            "__SUB__",
            "每月末 15 分鐘佔比中位數的 6 個月置中滾動中位數（原始月值在 "
            "monthly_&lt;symbol&gt;.csv）。虛線是均勻分布的 15/390 = 3.85%。",
        )
        .replace("__ID__", "history")
        .replace("__HEIGHT__", str(history["height"]))
        .replace("__LEGEND__", history_legend)
        .replace("__FOOT__", persistence_table(runs))
    )

    html = TEMPLATE.replace("__CARDS__", "".join(cards)).replace(
        "__PANELS__", json.dumps(panels, separators=(",", ":"))
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out}  ({len(months)} months, {len(panels)} panels)")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--symbols", default="UMC,TSM,ASX,SPY")
    p.add_argument("--out", type=Path, default=OUT_HTML)
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    build(
        args.runs,
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()],
        args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
