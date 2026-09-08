"""Overlay several runs' equity curves on one interactive chart.

    python scripts/report/equity_compare.py --run qff_tsm_recommended=REC \
        --run qff_tsm_w3120_e1.5_x0_ne2.5_nx0.25=B1 --run qff_tsm_best=B0 \
        --out data/runs/qff_tsm_recommended/equity_compare.html

Each --run is TAG[=LABEL]. Runs must come from the same spread frame (same
bar timestamps); the curves are aligned on timestamp, downsampled to the
last value of each 30-minute block, and drawn in trading time (closed hours
take no width). One stats row per run; the tooltip shows every series at
the hovered bar. Engine and scaled-engine runs both work (the scaled
summary names its trade count n_positions).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from report.equity_chart import FOOTNOTES  # noqa: E402

COLORS = ["#2a78d6", "#e0862b", "#898781", "#3a9d5d", "#b04ac0"]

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
    padding: 20px 22px; max-width: 1060px; margin: 0 auto; }
  h1 { font-size: 16px; font-weight: 600; margin: 0 0 2px; }
  .sub { font-size: 12.5px; color: var(--text-secondary); margin: 0 0 14px; }
  table.stats { border-collapse: collapse; margin: 0 0 14px; font-size: 12.5px; }
  table.stats th, table.stats td { text-align: right; padding: 3px 14px 3px 0;
    font-variant-numeric: tabular-nums; }
  table.stats th { color: var(--muted); font-weight: 500; font-size: 11.5px; }
  table.stats td:first-child, table.stats th:first-child { text-align: left; }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
    margin-right: 6px; vertical-align: -1px; }
  .up { color: var(--good); } .down { color: var(--bad); }
  .plot { position: relative; }
  svg { display: block; width: 100%; height: auto; }
  .gridline { stroke: var(--grid); stroke-width: 1; }
  .baseline { stroke: var(--baseline); stroke-width: 1; stroke-dasharray: 4 4; }
  .axis-label { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .series { stroke-width: 2; fill: none; stroke-linejoin: round; stroke-linecap: round; }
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
<div class="viz-root"><div class="card">
  <h1>__TITLE__</h1>
  <p class="sub">__SUBTITLE__</p>
  <table class="stats"><thead><tr>
    <th>設定</th><th>淨損益（TWD）</th><th>期間報酬</th><th>最大回撤</th><th>交易筆數</th><th>Sharpe</th>
  </tr></thead><tbody>__ROWS__</tbody></table>
  <div class="plot" id="plot">
    <svg id="chart" viewBox="0 0 1000 400" role="img" aria-label="__TITLE__"></svg>
    <div class="tooltip" id="tooltip"></div>
  </div>
  <div class="foot">__FOOTNOTE__</div>
</div></div>
<script>
const DATA = __DATA__;
const T = DATA.t, S = DATA.series, N = T.length, CAP = DATA.capital;
const M = {top: 14, right: 16, bottom: 30, left: 62};
const W = 1000, H = 400, IW = W - M.left - M.right, IH = H - M.top - M.bottom;
let lo = CAP, hi = CAP;
for (const s of S) for (const v of s.e) { if (v < lo) lo = v; if (v > hi) hi = v; }
const pad = (hi - lo) * 0.06, y0 = lo - pad, y1 = hi + pad;
const X = i => M.left + (i / (N - 1)) * IW;
const Y = v => M.top + (1 - (v - y0) / (y1 - y0)) * IH;
const svg = document.getElementById('chart'), ns = 'http://www.w3.org/2000/svg';
function el(name, attrs, parent) { const n = document.createElementNS(ns, name);
  for (const k in attrs) n.setAttribute(k, attrs[k]); (parent || svg).appendChild(n); return n; }
for (let k = 0; k <= 5; k++) { const v = y0 + (k / 5) * (y1 - y0), yy = Y(v);
  el('line', {x1: M.left, x2: W - M.right, y1: yy, y2: yy, class: 'gridline'});
  el('text', {x: M.left - 8, y: yy + 4, 'text-anchor': 'end', class: 'axis-label'}).textContent = (v / 1e6).toFixed(2) + 'M'; }
el('line', {x1: M.left, x2: W - M.right, y1: Y(CAP), y2: Y(CAP), class: 'baseline'});
for (const t of DATA.ticks) { const xx = X(t.i);
  el('line', {x1: xx, x2: xx, y1: H - M.bottom, y2: H - M.bottom + 5, class: 'gridline'});
  el('text', {x: xx, y: H - M.bottom + 18, 'text-anchor': 'middle', class: 'axis-label'}).textContent = t.label; }
const dots = [];
for (const s of S) { let d = '';
  for (let i = 0; i < N; i++) d += (i ? 'L' : 'M') + X(i).toFixed(2) + ' ' + Y(s.e[i]).toFixed(2);
  el('path', {d, class: 'series', stroke: s.color, 'stroke-width': s.emph ? 2.4 : 1.6, opacity: s.emph ? 1 : 0.85}); }
const cross = el('line', {y1: M.top, y2: H - M.bottom, class: 'crosshair'});
for (const s of S) dots.push(el('circle', {r: 4, class: 'hoverdot', fill: s.color}));
const tip = document.getElementById('tooltip');
const fmt = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
svg.addEventListener('mousemove', ev => {
  const rect = svg.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * (W / rect.width);
  let i = Math.round(((sx - M.left) / IW) * (N - 1)); i = Math.max(0, Math.min(N - 1, i));
  const xx = X(i); cross.setAttribute('x1', xx); cross.setAttribute('x2', xx); cross.style.opacity = 1;
  let html = '<div class="tt-t">' + T[i] + '</div>';
  S.forEach((s, k) => { const yy = Y(s.e[i]); dots[k].setAttribute('cx', xx); dots[k].setAttribute('cy', yy); dots[k].style.opacity = 1;
    const r = (s.e[i] / CAP - 1) * 100;
    html += '<div class="tt-row"><span class="sw" style="background:' + s.color + '"></span>' + s.label + ' ' + fmt.format(s.e[i]) + ' (' + (r >= 0 ? '+' : '') + r.toFixed(2) + '%)</div>'; });
  tip.innerHTML = html;
  const rw = rect.width, px = xx * (rect.width / W);
  tip.style.left = (px + (px > rw * 0.72 ? -12 : 12)) + 'px';
  tip.style.transform = px > rw * 0.72 ? 'translateX(-100%)' : 'none';
  tip.style.top = (Y(S[0].e[i]) * (rect.height / H) - 8) + 'px'; tip.style.opacity = 1; });
svg.addEventListener('mouseleave', () => { cross.style.opacity = 0; for (const d of dots) d.style.opacity = 0; tip.style.opacity = 0; });
</script>
</body>
</html>
"""


def load_run(tag: str) -> tuple[pd.DataFrame, dict]:
    run_dir = paths.run_dir(tag)
    eq = pd.read_csv(run_dir / "equity.csv")
    eq["timestamp"] = pd.to_datetime(eq["timestamp"], utc=True).dt.tz_convert("Asia/Taipei")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return eq, summary


def describe(summary: dict) -> str:
    p = summary["params"]
    s = f"w{p['window']} {p['entry_z']:g}/{p['exit_z']:g}"
    if p.get("night_entry_z") is not None or p.get("night_exit_z") is not None:
        s += f" 夜 {p.get('night_entry_z', p['entry_z']):g}/{p.get('night_exit_z', p['exit_z']):g}"
    if summary.get("ladder") and summary["ladder"].get("label") != "plain":
        s += f" + {summary['ladder']['label']}"
    return s


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="TAG[=LABEL]; first is emphasised")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", default=None, help="Taipei time; draw and score only bars at or after it")
    ap.add_argument("--end", default=None, help="Taipei time; draw and score only bars at or before it")
    args = ap.parse_args(argv)

    runs = []
    for text in args.run:
        tag, _, label = text.partition("=")
        eq, summary = load_run(tag)
        runs.append((label or tag, eq, summary))
    pair = runs[0][2]["pair"]
    spec = get_pair(pair)
    capital = float(runs[0][2].get("capital_twd_for_returns", spec.capital_twd))

    # align on timestamp, then downsample to the last value per 30-minute block
    merged = runs[0][1][["timestamp", "equity"]].rename(columns={"equity": "e0"})
    for k, (_, eq, _) in enumerate(runs[1:], start=1):
        merged = merged.merge(eq[["timestamp", "equity"]].rename(columns={"equity": f"e{k}"}), on="timestamp", how="inner")
    if merged.empty:
        raise SystemExit("runs share no timestamps -- are they from the same spread frame?")
    # A window draws a slice and RE-SCORES it: the summary's figures are the
    # whole run's and would be wrong for the slice, so net, return, drawdown,
    # trade count and the session Sharpe are recomputed on the bars kept.
    windowed = args.start is not None or args.end is not None
    if windowed:
        lo = pd.Timestamp(args.start, tz="Asia/Taipei") if args.start else merged["timestamp"].iloc[0]
        hi = pd.Timestamp(args.end, tz="Asia/Taipei") if args.end else merged["timestamp"].iloc[-1]
        merged = merged[(merged["timestamp"] >= lo) & (merged["timestamp"] <= hi)].reset_index(drop=True)
        if merged.empty:
            raise SystemExit("the window keeps no bars")
    window_stats = {}
    if windowed:
        from backtest.engine import TRADING_DAYS_PER_YEAR, build_masks

        index = pd.DatetimeIndex(merged["timestamp"])
        session_id = build_masks(spec, index)[0]
        last = np.zeros(len(index), dtype=bool)
        last[:-1] = session_id[1:] != session_id[:-1]
        last[-1] = True
        for k, (_, _, summary) in enumerate(runs):
            e = merged[f"e{k}"].to_numpy(dtype=float)
            start_eq = capital if index[0] == runs[k][1]["timestamp"].iloc[0] else float(e[0])
            se = np.concatenate([[start_eq], e[last]])
            r = np.diff(se) / se[:-1]
            sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) > 1 and r.std(ddof=1) > 0 else float("nan")
            running = np.maximum.accumulate(np.concatenate([[start_eq], e]))
            dd = float(((np.concatenate([[start_eq], e]) - running) / running).min())
            tag = args.run[k].partition("=")[0]
            trades = pd.read_csv(paths.run_dir(tag) / "trades.csv")
            exits = pd.to_datetime(trades["exit_ts"], utc=True).dt.tz_convert("Asia/Taipei")
            n = int(((exits >= index[0]) & (exits <= index[-1])).sum())
            window_stats[k] = {"net_pnl_twd": float(e[-1] - start_eq), "period_return": float((e[-1] - start_eq) / start_eq),
                               "max_drawdown": dd, "n_trades": n, "sharpe_session": sharpe}
    bucket = merged["timestamp"].dt.floor("30min")
    keep = merged.groupby(bucket, sort=False).tail(1).index
    for k in range(len(runs)):
        keep = keep.union([merged[f"e{k}"].idxmax(), merged[f"e{k}"].idxmin()])
    ds = merged.loc[sorted(keep)].reset_index(drop=True)

    ticks = []
    for _, group in ds.groupby(ds["timestamp"].dt.strftime("%Y-%m"), sort=True):
        i = int(group.index[0])
        ts = ds["timestamp"].iloc[i]
        ticks.append({"i": i, "label": f"{ts.year}年{ts.month}月" if not ticks else f"{ts.month}月"})

    series, rows = [], []
    for k, (label, _, summary) in enumerate(runs):
        color = COLORS[k % len(COLORS)]
        series.append({"label": label, "color": color, "emph": k == 0,
                       "e": [round(float(v), 2) for v in ds[f"e{k}"]]})
        if windowed:
            summary = {**summary, **window_stats[k]}
        net = summary.get("net_pnl_twd", 0.0)
        ret = summary.get("period_return", 0.0)
        cls = "up" if net >= 0 else "down"
        sign = "+" if net >= 0 else ""
        n = summary.get("n_trades", summary.get("n_positions", 0))
        rows.append(
            f'<tr><td><span class="sw" style="background:{color}"></span><b>{label}</b> '
            f'<span style="color:var(--muted)">{describe(summary)}</span></td>'
            f'<td class="{cls}">{sign}{net:,.0f}</td><td class="{cls}">{sign}{ret * 100:.2f}%</td>'
            f'<td class="down">{summary.get("max_drawdown", 0.0) * 100:.2f}%</td>'
            f'<td>{n}</td><td>{summary.get("sharpe_session", float("nan")):.2f}</td></tr>'
        )

    title = args.title or f"{pair} 權益曲線比較"
    subtitle = (f"{ds['timestamp'].iloc[0]:%Y-%m-%d} → {ds['timestamp'].iloc[-1]:%Y-%m-%d} · "
                f"起始資金 {capital:,.0f} TWD · 每 30 分鐘取最後值"
                + ("（區間切片：表中數字以此區間重算）" if windowed else ""))
    footnote = FOOTNOTES[spec.session_model]
    if "INHERITED" in spec.displacement_provenance:
        footnote += "displacement 為 Binance 簿上量測的繼承值，OKX 簿較薄，成本可能低估。"
    data = {"t": [ts.strftime("%Y-%m-%d %H:%M") for ts in ds["timestamp"]], "series": series,
            "ticks": ticks, "capital": capital}
    html = (TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
            .replace("__TITLE__", title).replace("__SUBTITLE__", subtitle)
            .replace("__ROWS__", "".join(rows)).replace("__FOOTNOTE__", footnote))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"points={len(ds)} series={len(series)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
