"""Render a run's equity curve to a self-contained interactive HTML chart.

    python scripts/report/equity_chart.py --run qff_tsm_best
    python scripts/report/equity_chart.py --run ccf_umc_best --title "..."

Reads data/runs/<tag>/{equity.csv, summary.json} and writes equity_curve.html
beside them. The per-minute equity series is downsampled to the last value of
each 30-minute block (global peak and trough rows always kept, so drawdown
extremes survive); the x axis is trading time -- closed hours take no width.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402

FOOTNOTES = {
    "taifex_grid": (
        "x 軸為交易時間（TAIFEX 日盤 08:45–13:45 與夜盤 {night_start}–05:00 的分鐘 bar，"
        "休市不佔寬度）；虛線為起始資金。"
    ),
    "us_rth": (
        "x 軸為交易時間（僅 NYSE 交易時段的分鐘 bar，夜間與週末不佔寬度）；"
        "虛線為起始資金。"
    ),
    "us_rth_ovn": (
        "x 軸為交易時間（NYSE 交易時段，加上 TAIFEX 日盤 08:45–13:45 內 ADR 隔夜盤"
        "有報價的分鐘 bar，其餘時間不佔寬度）；虛線為起始資金。"
    ),
    "us_ovn": (
        "x 軸為交易時間（僅 TAIFEX 日盤 08:45–13:45 內 ADR 隔夜盤有報價的分鐘 bar，"
        "其餘時間不佔寬度）；虛線為起始資金。"
    ),
}


def footnote_for(spec) -> str:
    """The x-axis footnote for a pair's session model. A model without one is
    refused by name: the chart's axis would otherwise be described by nobody."""
    try:
        text = FOOTNOTES[spec.session_model]
    except KeyError:
        raise SystemExit(
            f"No chart footnote for session model {spec.session_model!r} ({spec.name}); "
            "add one to report/equity_chart.py FOOTNOTES."
        ) from None
    # the night session opens at the pair's own minute (17:25 stock futures,
    # 15:00 index futures); only the TAIFEX-clock footnote names it
    hour, minute = divmod(spec.night_start_minute, 60)
    return text.replace("{night_start}", f"{hour:02d}:{minute:02d}")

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
    --grid: #e1e0d9; --baseline: #c3c2b7; --series-1: #2a78d6;
    --border: rgba(11,11,11,0.10); --good: #006300; --bad: #d03b3b;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root {
      color-scheme: dark;
      --surface-1: #1a1a19; --page: #0d0d0d;
      --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --baseline: #383835; --series-1: #3987e5;
      --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
    }
  }
  :root[data-theme="dark"] .viz-root {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #383835; --series-1: #3987e5;
    --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
  }
  .viz-root {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--page); color: var(--text-primary);
    min-height: 100vh; padding: 20px; box-sizing: border-box;
  }
  .card {
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 10px; padding: 20px 22px; max-width: 1060px; margin: 0 auto;
  }
  h1 { font-size: 16px; font-weight: 600; margin: 0 0 2px; }
  .sub { font-size: 12.5px; color: var(--text-secondary); margin: 0 0 14px; }
  .stats { display: flex; flex-wrap: wrap; gap: 26px; margin: 0 0 16px; }
  .stat .v { font-size: 19px; font-weight: 650; }
  .stat .v.up { color: var(--good); }
  .stat .v.down { color: var(--bad); }
  .stat .k { font-size: 11.5px; color: var(--muted); margin-top: 1px; }
  .plot { position: relative; }
  svg { display: block; width: 100%; height: auto; }
  .gridline { stroke: var(--grid); stroke-width: 1; }
  .baseline { stroke: var(--baseline); stroke-width: 1; stroke-dasharray: 4 4; }
  .axis-label { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .series { stroke: var(--series-1); stroke-width: 2; fill: none;
            stroke-linejoin: round; stroke-linecap: round; }
  .crosshair { stroke: var(--baseline); stroke-width: 1; opacity: 0; }
  .hoverdot { fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; opacity: 0; }
  .tooltip {
    position: absolute; pointer-events: none; opacity: 0;
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.12); white-space: nowrap;
    transition: opacity 80ms;
  }
  .tooltip .tt-t { color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .tooltip .tt-e { font-weight: 650; font-variant-numeric: tabular-nums; }
  .tooltip .tt-r { font-variant-numeric: tabular-nums; color: var(--text-secondary); }
  .foot { font-size: 11.5px; color: var(--muted); margin-top: 10px; }
</style>
</head>
<body>
<div class="viz-root">
  <div class="card">
    <h1>__TITLE__</h1>
    <p class="sub">__SUBTITLE__</p>
    <div class="stats">
      <div class="stat"><div class="v __NETCLS__">__NET__</div><div class="k">淨損益（TWD）</div></div>
      <div class="stat"><div class="v __NETCLS__">__RET__%</div><div class="k">期間報酬（未年化）</div></div>
      <div class="stat"><div class="v down">__MDD__%</div><div class="k">最大回撤</div></div>
      <div class="stat"><div class="v">__TRADES__</div><div class="k">交易筆數</div></div>
      <div class="stat"><div class="v">__SHARPE__</div><div class="k">Sharpe（session 日報酬）</div></div>
    </div>
    <div class="plot" id="plot">
      <svg id="chart" viewBox="0 0 1000 400" role="img" aria-label="__TITLE__"></svg>
      <div class="tooltip" id="tooltip"></div>
    </div>
    <div class="foot">__FOOTNOTE__</div>
  </div>
</div>
<script>
const DATA = __DATA__;
const P = DATA.points, N = P.length, CAP = DATA.capital;
const M = {top: 14, right: 16, bottom: 30, left: 62};
const W = 1000, H = 400, IW = W - M.left - M.right, IH = H - M.top - M.bottom;
const eq = P.map(p => p.e);
const lo = Math.min(...eq, CAP), hi = Math.max(...eq, CAP);
const pad = (hi - lo) * 0.06;
const y0 = lo - pad, y1 = hi + pad;
const X = i => M.left + (i / (N - 1)) * IW;
const Y = v => M.top + (1 - (v - y0) / (y1 - y0)) * IH;
const svg = document.getElementById('chart');
const ns = 'http://www.w3.org/2000/svg';
function el(name, attrs, parent) {
  const node = document.createElementNS(ns, name);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  (parent || svg).appendChild(node); return node;
}
const yTicks = 5;
for (let k = 0; k <= yTicks; k++) {
  const v = y0 + (k / yTicks) * (y1 - y0);
  const yy = Y(v);
  el('line', {x1: M.left, x2: W - M.right, y1: yy, y2: yy, class: 'gridline'});
  el('text', {x: M.left - 8, y: yy + 4, 'text-anchor': 'end', class: 'axis-label'})
    .textContent = (v / 1e6).toFixed(2) + 'M';
}
el('line', {x1: M.left, x2: W - M.right, y1: Y(CAP), y2: Y(CAP), class: 'baseline'});
for (const t of DATA.ticks) {
  const xx = X(t.i);
  el('line', {x1: xx, x2: xx, y1: H - M.bottom, y2: H - M.bottom + 5, class: 'gridline'});
  el('text', {x: xx, y: H - M.bottom + 18, 'text-anchor': 'middle', class: 'axis-label'})
    .textContent = t.label;
}
let d = '';
for (let i = 0; i < N; i++) d += (i ? 'L' : 'M') + X(i).toFixed(2) + ' ' + Y(eq[i]).toFixed(2);
el('path', {d, class: 'series'});
const cross = el('line', {y1: M.top, y2: H - M.bottom, class: 'crosshair'});
const dot = el('circle', {r: 4.5, class: 'hoverdot'});
const tip = document.getElementById('tooltip');
const fmt = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
svg.addEventListener('mousemove', ev => {
  const rect = svg.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * (W / rect.width);
  let i = Math.round(((sx - M.left) / IW) * (N - 1));
  i = Math.max(0, Math.min(N - 1, i));
  const xx = X(i), yy = Y(eq[i]);
  cross.setAttribute('x1', xx); cross.setAttribute('x2', xx);
  cross.style.opacity = 1;
  dot.setAttribute('cx', xx); dot.setAttribute('cy', yy);
  dot.style.opacity = 1;
  const r = (eq[i] / CAP - 1) * 100;
  tip.innerHTML = '<div class="tt-t">' + P[i].t + '</div>' +
    '<div class="tt-e">' + fmt.format(eq[i]) + ' TWD</div>' +
    '<div class="tt-r">累計 ' + (r >= 0 ? '+' : '') + r.toFixed(2) + '%</div>';
  const rw = rect.width, px = xx * (rect.width / W);
  tip.style.left = (px + (px > rw * 0.72 ? -12 : 12)) + 'px';
  tip.style.transform = px > rw * 0.72 ? 'translateX(-100%)' : 'none';
  tip.style.top = (yy * (rect.height / H) - 8) + 'px';
  tip.style.opacity = 1;
});
svg.addEventListener('mouseleave', () => {
  cross.style.opacity = 0; dot.style.opacity = 0; tip.style.opacity = 0;
});
</script>
</body>
</html>
"""


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="Run tag under data/runs/")
    parser.add_argument("--title", default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    run_dir = paths.run_dir(args.run)
    equity = pd.read_csv(run_dir / "equity.csv")
    equity["timestamp"] = pd.to_datetime(equity["timestamp"], utc=True).dt.tz_convert(
        "Asia/Taipei"
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    spec = get_pair(summary["pair"])
    capital = spec.capital_twd

    bucket = equity["timestamp"].dt.floor("30min")
    keep = equity.groupby(bucket, sort=False).tail(1).index
    keep = keep.union([equity["equity"].idxmax(), equity["equity"].idxmin()])
    ds = equity.loc[sorted(keep)].reset_index(drop=True)

    points = [
        {"t": ts.strftime("%Y-%m-%d %H:%M"), "e": round(float(v), 2)}
        for ts, v in zip(ds["timestamp"], ds["equity"])
    ]
    ticks = []
    for _, group in ds.groupby(ds["timestamp"].dt.strftime("%Y-%m"), sort=True):
        i = int(group.index[0])
        ts = ds["timestamp"].iloc[i]
        label = f"{ts.year}年{ts.month}月" if not ticks else f"{ts.month}月"
        ticks.append({"i": i, "label": label})

    params = summary["params"]
    if summary.get("exit_sessions") == "night":
        session_note = "（僅夜盤進出）"
    elif summary.get("entry_sessions") == "day":
        session_note = "（僅日盤進場）"
    else:
        session_note = ""
    title = args.title or f"{summary['pair']} 權益曲線{session_note} — {args.run}"
    subtitle = (
        f"window {params['window']} bars · entry_z {params['entry_z']:g} · "
        f"exit_z {params['exit_z']:g} · "
        f"{ds['timestamp'].iloc[0]:%Y-%m-%d} → {ds['timestamp'].iloc[-1]:%Y-%m-%d} · "
        f"起始資金 {capital:,.0f} TWD"
    )
    footnote = footnote_for(spec)
    if "INHERITED" in spec.displacement_provenance:
        footnote += "displacement 為 Binance 簿上量測的繼承值，OKX 簿較薄，成本可能低估。"

    net = summary.get("net_pnl_twd", 0.0)
    ret = summary.get("period_return", 0.0)
    net_cls = "up" if net >= 0 else "down"
    sign = "+" if net >= 0 else ""
    data_json = json.dumps(
        {"points": points, "ticks": ticks, "capital": capital},
        ensure_ascii=False, separators=(",", ":"),
    )
    html = (
        TEMPLATE
        .replace("__DATA__", data_json)
        .replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__FOOTNOTE__", footnote)
        .replace("__NETCLS__", net_cls)
        .replace("__NET__", f"{sign}{net:,.0f}")
        .replace("__RET__", f"{sign}{ret * 100:.2f}")
        .replace("__MDD__", f"{summary.get('max_drawdown', 0.0) * 100:.2f}")
        .replace("__TRADES__", str(summary["n_trades"]))
        .replace("__SHARPE__", f"{summary.get('sharpe_session', float('nan')):.2f}")
    )
    out = args.out or (run_dir / "equity_curve.html")
    out.write_text(html, encoding="utf-8")
    print(f"points={len(points)} ticks={len(ticks)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
