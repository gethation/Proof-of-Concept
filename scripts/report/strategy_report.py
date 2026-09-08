"""One page for the three configurations main tracks: curves and the numbers.

    python scripts/report/strategy_report.py
    python scripts/report/strategy_report.py --out docs/strategy_report.html

`equity_chart.py` draws one run and `equity_compare.py` overlays several, but
both need a single spread frame -- so neither can put qff_tsm and ccf_umc on
one page, and the numbers a reader actually asks for (ticks, crossing share,
what fraction of trades are under one tick) live in `summary.json` where no
chart shows them. This is the page that answers "what do the three
configurations do", with a panel per pair -- the pairs keep separate x-axes
because their trading clocks are different -- and one table over all three.

It reads each run's `equity.csv`, which is rebuilt rather than tracked, so
re-run the runs (or `reproduce.py`) before regenerating this.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from lib.pairs import get_pair  # noqa: E402
from report.equity_chart import FOOTNOTES  # noqa: E402
from report.equity_compare import COLORS, describe, load_run  # noqa: E402

# COLORS[2] is the grey the axis labels and muted text already use, so a
# series drawn in it reads as disabled rather than as a third strategy.
PALETTE = [COLORS[0], COLORS[1], COLORS[3], COLORS[4]]

# One panel per pair, first run emphasised. These are exactly the runs main
# tracks; adding a fourth here without tracking it would draw a curve nobody
# can reproduce.
PANELS = [
    ("qff_tsm", [("qff_tsm_recommended", "採用配置 dev_ewm 995"),
                 ("qff_tsm_best", "基準（level sigma，無夜盤規則）")]),
    ("ccf_umc", [("ccf_umc_best", "ccf_umc_best")]),
]

TEMPLATE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: light dark; }
  html, body { margin: 0; }
  body { background: var(--page); }
  .viz-root {
    color-scheme: light;
    --surface-1: #fcfcfb; --page: #f9f9f7;
    --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #898781;
    --grid: #e1e0d9; --baseline: #c3c2b7;
    --border: rgba(11,11,11,0.10); --good: #006300; --bad: #d03b3b;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root {
      color-scheme: dark;
      --surface-1: #1a1a19; --page: #0d0d0d;
      --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --baseline: #383835;
      --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
    }
  }
  :root[data-theme="dark"] .viz-root {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #383835;
    --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
  }
  .viz-root { font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--page); color: var(--text-primary); min-height: 100vh;
    padding: 20px; box-sizing: border-box; }
  .card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
    padding: 20px 22px; max-width: 1060px; margin: 0 auto 16px; }
  h1 { font-size: 16px; font-weight: 600; margin: 0 0 2px; }
  h2 { font-size: 14px; font-weight: 600; margin: 0 0 2px; }
  .sub { font-size: 12.5px; color: var(--text-secondary); margin: 0 0 14px; }
  .scroll { overflow-x: auto; }
  table.stats { border-collapse: collapse; margin: 0 0 14px; font-size: 12.5px; }
  table.stats th, table.stats td { text-align: right; padding: 3px 14px 3px 0;
    font-variant-numeric: tabular-nums; white-space: nowrap; }
  table.stats th { color: var(--muted); font-weight: 500; font-size: 11.5px; }
  table.stats td:first-child, table.stats th:first-child { text-align: left; }
  table.stats tbody tr + tr td { border-top: 1px solid var(--border); }
  .param { color: var(--muted); font-size: 11.5px; }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
    margin-right: 6px; vertical-align: -1px; }
  .up { color: var(--good); } .down { color: var(--bad); }
  .plot { position: relative; }
  svg { display: block; width: 100%; height: auto; }
  .gridline { stroke: var(--grid); stroke-width: 1; }
  .baseline { stroke: var(--baseline); stroke-width: 1; stroke-dasharray: 4 4; }
  .axis-label { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .series { fill: none; stroke-linejoin: round; stroke-linecap: round; }
  .crosshair { stroke: var(--baseline); stroke-width: 1; opacity: 0; }
  .hoverdot { stroke: var(--surface-1); stroke-width: 2; opacity: 0; }
  .tooltip { position: absolute; pointer-events: none; opacity: 0;
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; font-size: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.12);
    white-space: nowrap; transition: opacity 80ms; }
  .tooltip .tt-t { color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .tooltip .tt-row { font-variant-numeric: tabular-nums; }
  .foot { font-size: 11.5px; color: var(--muted); margin-top: 10px; }
</style>
</head>
<body>
<div class="viz-root">
  <div class="card">
    <h1>__TITLE__</h1>
    <p class="sub">__SUBTITLE__</p>
    <div class="scroll"><table class="stats"><thead><tr>
      <th>配置</th><th>交易</th><th>淨損益（TWD）</th><th>期間報酬</th><th>最大回撤</th>
      <th>Sharpe</th><th>勝率</th><th>中位 ticks</th><th>&lt;1 tick</th><th>過書成本佔比</th>
    </tr></thead><tbody>__ROWS__</tbody></table></div>
    <p class="foot">__NOTE__</p>
  </div>
__PANELS__
</div>
<script>
const PANELS = __DATA__;
const M = {top: 14, right: 16, bottom: 30, left: 62};
const W = 1000, H = 380, IW = W - M.left - M.right, IH = H - M.top - M.bottom;
const ns = 'http://www.w3.org/2000/svg';
const fmt = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});

for (const P of PANELS) {
  const svg = document.getElementById('chart-' + P.id);
  const tip = document.getElementById('tip-' + P.id);
  const T = P.t, S = P.series, N = T.length, CAP = P.capital;
  let lo = CAP, hi = CAP;
  for (const s of S) for (const v of s.e) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const pad = (hi - lo) * 0.06, y0 = lo - pad, y1 = hi + pad;
  const X = i => M.left + (i / (N - 1)) * IW;
  const Y = v => M.top + (1 - (v - y0) / (y1 - y0)) * IH;
  const el = (name, attrs, parent) => { const n = document.createElementNS(ns, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]); (parent || svg).appendChild(n); return n; };
  for (let k = 0; k <= 5; k++) { const v = y0 + (k / 5) * (y1 - y0), yy = Y(v);
    el('line', {x1: M.left, x2: W - M.right, y1: yy, y2: yy, class: 'gridline'});
    el('text', {x: M.left - 8, y: yy + 4, 'text-anchor': 'end', class: 'axis-label'})
      .textContent = (v / 1e6).toFixed(2) + 'M'; }
  el('line', {x1: M.left, x2: W - M.right, y1: Y(CAP), y2: Y(CAP), class: 'baseline'});
  for (const t of P.ticks) { const xx = X(t.i);
    el('line', {x1: xx, x2: xx, y1: H - M.bottom, y2: H - M.bottom + 5, class: 'gridline'});
    el('text', {x: xx, y: H - M.bottom + 18, 'text-anchor': 'middle', class: 'axis-label'})
      .textContent = t.label; }
  for (const s of S) { let d = '';
    for (let i = 0; i < N; i++) d += (i ? 'L' : 'M') + X(i).toFixed(2) + ' ' + Y(s.e[i]).toFixed(2);
    el('path', {d, class: 'series', stroke: s.color,
                'stroke-width': s.emph ? 2.4 : 1.6, opacity: s.emph ? 1 : 0.85}); }
  const cross = el('line', {y1: M.top, y2: H - M.bottom, class: 'crosshair'});
  const dots = S.map(s => el('circle', {r: 4, class: 'hoverdot', fill: s.color}));
  svg.addEventListener('mousemove', ev => {
    const rect = svg.getBoundingClientRect();
    const sx = (ev.clientX - rect.left) * (W / rect.width);
    let i = Math.round(((sx - M.left) / IW) * (N - 1));
    i = Math.max(0, Math.min(N - 1, i));
    const xx = X(i);
    cross.setAttribute('x1', xx); cross.setAttribute('x2', xx); cross.style.opacity = 1;
    let html = '<div class="tt-t">' + T[i] + '</div>';
    S.forEach((s, k) => { const yy = Y(s.e[i]);
      dots[k].setAttribute('cx', xx); dots[k].setAttribute('cy', yy); dots[k].style.opacity = 1;
      const r = (s.e[i] / CAP - 1) * 100;
      html += '<div class="tt-row"><span class="sw" style="background:' + s.color + '"></span>'
            + s.label + ' ' + fmt.format(s.e[i]) + ' (' + (r >= 0 ? '+' : '') + r.toFixed(2) + '%)</div>'; });
    tip.innerHTML = html;
    const px = xx * (rect.width / W);
    // Flip on the tooltip's measured width, not on a fraction of the plot:
    // a two-series tooltip is wide enough to push the page sideways well
    // before the cursor reaches any fixed threshold.
    const flip = px + 12 + tip.getBoundingClientRect().width > rect.width;
    tip.style.left = (px + (flip ? -12 : 12)) + 'px';
    tip.style.transform = flip ? 'translateX(-100%)' : 'none';
    tip.style.top = (Y(S[0].e[i]) * (rect.height / H) - 8) + 'px';
    tip.style.opacity = 1; });
  svg.addEventListener('mouseleave', () => { cross.style.opacity = 0;
    for (const d of dots) d.style.opacity = 0; tip.style.opacity = 0; });
}
</script>
</body>
</html>
"""

PANEL_HTML = """  <div class="card">
    <h2>__HEAD__</h2>
    <p class="sub">__SUB__</p>
    <div class="plot">
      <svg id="chart-__ID__" viewBox="0 0 1000 380" role="img" aria-label="__HEAD__"></svg>
      <div class="tooltip" id="tip-__ID__"></div>
    </div>
    <div class="foot">__FOOT__</div>
  </div>
"""


def downsample(runs: list[tuple[str, pd.DataFrame, dict]]) -> pd.DataFrame:
    """Align one pair's runs on timestamp, then keep the last bar per 30 minutes.

    The extremes are kept whatever bucket they fall in: a drawdown that a
    bucket boundary happens to skip is the one number a reader most wants the
    curve to show.
    """
    merged = runs[0][1][["timestamp", "equity"]].rename(columns={"equity": "e0"})
    for k, (_, eq, _) in enumerate(runs[1:], start=1):
        merged = merged.merge(eq[["timestamp", "equity"]].rename(columns={"equity": f"e{k}"}),
                              on="timestamp", how="inner")
    if merged.empty:
        raise SystemExit("runs share no timestamps -- are they from the same spread frame?")
    keep = merged.groupby(merged["timestamp"].dt.floor("30min"), sort=False).tail(1).index
    for k in range(len(runs)):
        keep = keep.union([merged[f"e{k}"].idxmax(), merged[f"e{k}"].idxmin()])
    return merged.loc[sorted(keep)].reset_index(drop=True)


def month_ticks(ds: pd.DataFrame) -> list[dict]:
    ticks: list[dict] = []
    for _, group in ds.groupby(ds["timestamp"].dt.strftime("%Y-%m"), sort=True):
        i = int(group.index[0])
        ts = ds["timestamp"].iloc[i]
        ticks.append({"i": i, "label": f"{ts.year}年{ts.month}月" if not ticks else f"{ts.month}月"})
    return ticks


def stats_row(label: str, color: str, summary: dict) -> str:
    net = summary.get("net_pnl_twd", 0.0)
    cls = "up" if net >= 0 else "down"
    sign = "+" if net >= 0 else ""
    return (
        f'<tr><td><span class="sw" style="background:{color}"></span><b>{label}</b><br>'
        f'<span class="param">{summary["pair"]} · {describe(summary)}</span></td>'
        f'<td>{summary.get("n_trades", summary.get("n_positions", 0))}</td>'
        f'<td class="{cls}">{sign}{net:,.0f}</td>'
        f'<td class="{cls}">{sign}{summary.get("period_return", 0.0) * 100:.2f}%</td>'
        f'<td class="down">{summary.get("max_drawdown", 0.0) * 100:.2f}%</td>'
        f'<td>{summary.get("sharpe_session", float("nan")):.2f}</td>'
        f'<td>{summary.get("win_rate", 0.0) * 100:.1f}%</td>'
        f'<td>{summary.get("median_ticks", 0.0):.2f}</td>'
        f'<td>{summary.get("pct_trades_under_1_tick", 0.0) * 100:.0f}%</td>'
        f'<td>{summary.get("crossing_cost_share", 0.0) * 100:.0f}%</td></tr>'
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("docs/strategy_report.html"))
    args = ap.parse_args(argv)

    panels_data, panels_html, rows = [], [], []
    colour = 0
    for pair, wanted in PANELS:
        spec = get_pair(pair)
        runs = [(label, *load_run(tag)) for tag, label in wanted]
        capital = float(runs[0][2].get("capital_twd_for_returns", spec.capital_twd))
        ds = downsample(runs)

        series = []
        for k, (label, _, summary) in enumerate(runs):
            color = PALETTE[colour % len(PALETTE)]
            colour += 1
            series.append({"label": label, "color": color, "emph": k == 0,
                           "e": [round(float(v), 2) for v in ds[f"e{k}"]]})
            rows.append(stats_row(label, color, summary))

        head = runs[0][2]
        panels_data.append({
            "id": pair, "capital": capital, "series": series, "ticks": month_ticks(ds),
            "t": [ts.strftime("%Y-%m-%d %H:%M") for ts in ds["timestamp"]],
        })
        foot = FOOTNOTES[spec.session_model]
        if "INHERITED" in spec.displacement_provenance:
            foot += "displacement 為 Binance 簿上量測的繼承值，OKX 簿較薄，成本可能低估。"
        panels_html.append(
            PANEL_HTML.replace("__ID__", pair).replace("__HEAD__", f"{pair} 權益曲線")
            .replace("__FOOT__", foot)
            .replace("__SUB__",
                     f"{head['period_start'][:10]} → {head['period_end'][:10]} · "
                     f"{head['sessions']:,} 個交易時段 · {head['bars']:,} 根 1 分鐘 bar · "
                     f"起始資金 {capital:,.0f} TWD"))

    last = max(s["period_end"] for _, _, s in
               [(None, None, load_run(t)[1]) for pair, w in PANELS for t, _ in w])
    title = "Proof of Concept — 三個配置的權益曲線與回測數據"
    subtitle = (f"資料至 {last[:16]} · 每 30 分鐘取最後值，極值保留 · "
                f"報酬未年化 · 兩個 pair 的交易時鐘不同，故各自一張圖")
    note = ("每一列都來自該 run 自己的 summary.json，指令由 reproduce.py 從 run 的輸出反推。"
            "過書成本佔比是總成本中穿越兩邊買賣價差的部分 —— 它必須是大頭，"
            "否則代表 displacement 沒有真的作用到成交價上。")

    html = (TEMPLATE.replace("__DATA__", json.dumps(panels_data, ensure_ascii=False,
                                                    separators=(",", ":")))
            .replace("__PANELS__", "".join(panels_html))
            .replace("__ROWS__", "".join(rows))
            .replace("__TITLE__", title).replace("__SUBTITLE__", subtitle)
            .replace("__NOTE__", note))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"panels={len(panels_data)} runs={len(rows)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
