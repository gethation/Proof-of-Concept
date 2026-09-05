"""Render the price-crossover study as one HTML page.

    python scripts/report/price_crossover_report.py

Reads data/runs/study_price_crossover/results.json and writes crossover.html
beside it. The chart is the point of the page: two axes that mean different
things (a swept counterfactual against fixed baselines) on one frame, with the
observed price marked so the reader can see how far the answer sits from where
the contract actually trades.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402

CSS = """
:root { color-scheme: light dark; }
html, body { margin: 0; }
body { background: var(--page); }
.viz-root {
  color-scheme: light;
  --surface-1: #fcfcfb; --page: #f9f9f7;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #898781;
  --grid: #e1e0d9; --baseline: #c3c2b7; --series-1: #2a78d6; --series-2: #eb6834;
  --series-3: #7a6fd0; --border: rgba(11,11,11,0.10);
  --good: #006300; --bad: #d03b3b; --band: rgba(137,135,129,0.14);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #383835; --series-1: #3987e5; --series-2: #d95926;
    --series-3: #9a90e8; --border: rgba(255,255,255,0.10);
    --good: #0ca30c; --bad: #e66767; --band: rgba(137,135,129,0.18);
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --surface-1: #1a1a19; --page: #0d0d0d;
  --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --baseline: #383835; --series-1: #3987e5; --series-2: #d95926;
  --series-3: #9a90e8; --border: rgba(255,255,255,0.10);
  --good: #0ca30c; --bad: #e66767; --band: rgba(137,135,129,0.18);
}
.viz-root { font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  background: var(--page); color: var(--text-primary);
  min-height: 100vh; padding: 20px; box-sizing: border-box; }
.card { background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 10px; padding: 20px 22px; max-width: 1060px; margin: 0 auto 16px; }
h1 { font-size: 17px; font-weight: 650; margin: 0 0 2px; }
h2 { font-size: 14px; font-weight: 600; margin: 0 0 2px; }
.sub { font-size: 12.5px; color: var(--text-secondary); margin: 0 0 12px; line-height: 1.55; }
svg { display: block; width: 100%; height: auto; }
.gridline { stroke: var(--grid); stroke-width: 1; }
.zero { stroke: var(--baseline); stroke-width: 1; }
.axis-label { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.axis-title { fill: var(--muted); font-size: 11px; }
.dot1 { fill: var(--series-1); stroke: var(--surface-1); stroke-width: 1.5; }
.line1 { stroke: var(--series-1); stroke-width: 2.5; fill: none; }
.base { stroke-width: 1.5; fill: none; stroke-dasharray: 6 4; }
.blab { font-size: 11px; }
table { border-collapse: collapse; font-size: 12.5px; margin: 6px 0 2px; width: 100%;
  font-variant-numeric: tabular-nums; }
th, td { padding: 5px 10px; text-align: right; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 500; font-size: 11.5px; }
.pos { color: var(--good); } .neg { color: var(--bad); }
.foot { font-size: 11.5px; color: var(--muted); margin-top: 10px; line-height: 1.6; }
ul { margin: 6px 0; padding-left: 18px; font-size: 12.5px; color: var(--text-secondary);
  line-height: 1.6; }
b { color: var(--text-primary); }
"""

W, H = 1000, 420
M = dict(l=58, r=210, t=18, b=38)


def sx(p, x0, x1):
    return M["l"] + (p - x0) / (x1 - x0) * (W - M["l"] - M["r"])


def sy(v, y0, y1):
    return M["t"] + (1 - (v - y0) / (y1 - y0)) * (H - M["t"] - M["b"])


def crossover(sweep, target):
    """Linear interpolation of the price at which the sweep passes target."""
    for a, b in zip(sweep, sweep[1:]):
        ya, yb = a["annualised_return"], b["annualised_return"]
        if (ya - target) * (yb - target) <= 0 and ya != yb:
            return a["price_level"] + (b["price_level"] - a["price_level"]) * (
                target - ya
            ) / (yb - ya)
    return None


def main() -> int:
    run = paths.run_dir("study_price_crossover")
    data = json.loads((run / "results.json").read_text(encoding="utf-8"))
    sweep = data["sweep"]
    bases = data["baselines"]
    observed = data["observed_median_ccf_price"]

    x0, x1 = 35, 305
    y0, y1 = 0.0, 0.58
    parts = []

    # axes
    for v in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        y = sy(v, y0, y1)
        cls = "zero" if v == 0 else "gridline"
        parts.append(f'<line class="{cls}" x1="{M["l"]}" x2="{W-M["r"]}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="axis-label" x="{M["l"]-8}" y="{y+4:.1f}" text-anchor="end">{v:.0%}</text>')
    for p in [50, 100, 150, 200, 250, 300]:
        x = sx(p, x0, x1)
        parts.append(f'<line class="gridline" x1="{x:.1f}" x2="{x:.1f}" y1="{H-M["b"]}" y2="{H-M["b"]+5}"/>')
        parts.append(f'<text class="axis-label" x="{x:.1f}" y="{H-M["b"]+18}" text-anchor="middle">{p}</text>')
    parts.append(f'<text class="axis-title" x="{W-M["r"]}" y="{H-6}" text-anchor="end">假設的 CCF 價位（TWD）</text>')
    parts.append(f'<text class="axis-title" x="{M["l"]}" y="{M["t"]-4}">年化報酬</text>')

    # observed price marker
    ox = sx(observed, x0, x1)
    parts.append(f'<line x1="{ox:.1f}" x2="{ox:.1f}" y1="{M["t"]}" y2="{H-M["b"]}" '
                 f'stroke="var(--baseline)" stroke-width="1.5" stroke-dasharray="3 3"/>')
    parts.append(f'<text class="axis-label" x="{ox+5:.1f}" y="{M["t"]+12}">實際中位價 {observed:.0f}</text>')

    # baselines
    colours = {
        "qff_tsm adopted dev_ewm995": "var(--series-2)",
        "qff_tsm frozen, book x1": "var(--series-3)",
        "qff_tsm frozen, book x1.5": "var(--muted)",
        "qff_tsm frozen, book x2": "var(--muted)",
    }
    for label, row in bases.items():
        v = row["annualised_return"]
        y = sy(v, y0, y1)
        c = colours.get(label, "var(--muted)")
        parts.append(f'<line class="base" x1="{M["l"]}" x2="{W-M["r"]}" y1="{y:.1f}" y2="{y:.1f}" stroke="{c}"/>')
        parts.append(f'<text class="blab" x="{W-M["r"]+8}" y="{y+4:.1f}" fill="{c}">{label} · {v:.1%}</text>')

    # the sweep
    pts = [(sx(r["price_level"], x0, x1), sy(r["annualised_return"], y0, y1)) for r in sweep]
    d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    parts.append(f'<path class="line1" d="{d}"/>')
    for x, y in pts:
        parts.append(f'<circle class="dot1" cx="{x:.1f}" cy="{y:.1f}" r="3.5"/>')
    parts.append(f'<text class="blab" x="{pts[-1][0]-6:.1f}" y="{pts[-1][1]-10:.1f}" '
                 f'text-anchor="end" fill="var(--series-1)">ccf_umc（反事實掃描）</text>')

    svg = f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>"

    # crossover table
    rows = []
    for label, row in bases.items():
        p = crossover(sweep, row["annualised_return"])
        rows.append(
            f"<tr><td>{label}</td><td>{row['annualised_return']:.2%}</td>"
            f"<td>{row['sharpe']:.2f}</td><td>{row['n_trades']}</td>"
            f"<td><b>{'約 ' + format(p, '.0f') + ' TWD' if p else '低於 40（掃描範圍外）'}</b></td></tr>"
        )
    cross_table = (
        "<table><tr><th>QFF/TSM 基準</th><th>年化報酬</th><th>Sharpe</th>"
        "<th>交易數</th><th>CCF 追平所需價位</th></tr>" + "".join(rows) + "</table>"
    )

    sweep_rows = "".join(
        f"<tr><td>{r['price_level']}</td><td>{r['round_trip_bps']:.1f}</td>"
        f"<td>{r['annualised_return']:.2%}</td><td>{r['sharpe']:.2f}</td>"
        f"<td>{r['n_trades']}</td><td>{r['median_ticks']:.2f}</td>"
        f"<td>{r['pct_under_1_tick']:.0%}</td></tr>"
        for r in sweep
    )

    html = f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CCF 價位臨界點：ccf_umc 何時勝過 qff_tsm</title>
<style>{CSS}</style></head><body><div class="viz-root">

<div class="card">
<h1>在什麼 CCF 價位下，ccf_umc 的年化報酬會超過 qff_tsm？</h1>
<p class="sub">共同視窗 <b>{data['common_window'][0]} → {data['common_window'][1]}</b>，兩個 pair 用同一組 session 計算，
資本 200 萬 TWD。CCF 的曲線是<b>反事實掃描</b>：過書寬度隨價位以 1/價位縮放，把它乘上 1/k
等同於「同一個合約報價在 k 倍的價位」，市場實際走勢完全不動。參數兩邊都固定，不隨價位重新最佳化。</p>
{svg}
</div>

<div class="card">
<h2>臨界價位</h2>
<p class="sub">線性內插。CCF 在此視窗的實際中位價是 <b>{observed:.0f} TWD</b>。</p>
{cross_table}
<p class="foot">QFF 的 displacement 在 <code>pairs.py</code> 裡被明確標記為 INHERITED, NOT OBSERVED
——量自 Binance 的簿，但資料腳現在是較薄的 OKX，「成本很可能低估」。×1.5 / ×2 是這個不確定性，
不是價位掃描。它把臨界價位往下推；反事實本身的三個未建模通道則把它往上推（見下）。</p>
</div>

<div class="card">
<h2>完整掃描</h2>
<table><tr><th>假設 CCF 價位</th><th>來回過書 bps</th><th>年化報酬</th><th>Sharpe</th>
<th>交易數</th><th>中位 ticks</th><th>&lt;1 tick 比例</th></tr>{sweep_rows}</table>
<p class="foot">曲線在約 120 TWD 以上<b>飽和</b>：120 → 300 年化只從 47.9% 走到 52.7%，
而 40 → 80 就走了 15.6% → 39.2%。過書成本降到約 45 bps 以下之後就不再是綁定約束，
所以這不是「越貴越好」，是一個轉折點。</p>
</div>

<div class="card">
<h2>這個數字不能拿來做什麼</h2>
<ul>
<li><b>反事實在低價位是樂觀的</b>，有三個未建模通道，方向一致：spread 自身的 tick 量化
（價位減半，一個 tick 是兩倍的 spread 單位，訊號本身變粗，不只是變貴）；口數
（名目金額固定，低價位買更多口，每口 88 TWD 的期交所費用佔比上升，此掃描沿用實際口數）；
以及流動性——便宜的合約不等於同一個簿只是報得寬一點。真實臨界價位<b>應該比這裡高</b>。</li>
<li><b>視窗選擇本身值 13 個百分點。</b>ccf_umc 自己的完整 run（1/6 起）年化是 34.0%；
砍到共同視窗（3/12 起）是約 47%。差別就是被排除的 1–4 月，那正是它的虧損期。
共同視窗對公平比較是必要的，但 CCF 曲線的<b>水平位置</b>因此是期間特定的。</li>
<li><b>兩個 pair 的差距在統計上分不開。</b>舊研究在 25 個重疊交易日上做過 bootstrap，
Sharpe 差距的 95% 信賴區間跨過零。這個掃描沒有改善那件事，只是把成本通道分離出來。</li>
<li><b>樣本內。</b>5.5 個月、每個 pair 一組固定參數。此掃描不做選擇（參數不隨價位重調），
所以沒有加入新的過度配適，但兩條曲線的水平都是樣本內的。</li>
</ul>
</div>

</div></body></html>
"""
    dest = run / "crossover.html"
    dest.write_text(html, encoding="utf-8")
    print(f"wrote {dest}")
    for label, row in bases.items():
        p = crossover(sweep, row["annualised_return"])
        print(f"  vs {label:34s} ({row['annualised_return']:6.2%}) -> crossover "
              f"{('%.1f TWD' % p) if p else 'below 40'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
