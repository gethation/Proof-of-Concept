"""Equity curves as self-contained interactive HTML pages.

    python scripts/report/chart.py --run qff_tsm_best      # -> data/runs/qff_tsm_best/equity_curve.html
    python scripts/report/chart.py --run qff_tsm_recommended=REC --run qff_tsm_best=B0 --out X.html
    python scripts/report/chart.py --report                # -> docs/strategy_report.html

One run is drawn with its headline figures. Several are overlaid on one chart
with a table row each; they must share bar timestamps, and the first is
emphasised. The report is the page that answers "what do the three
configurations do": a panel per pair -- the pairs keep separate x-axes because
their trading clocks are different -- and one table over all three.

A page reads each run's summary.json and equity.csv. The second is rebuilt
rather than tracked: reproduce.py --write makes it. The x axis is trading time:
closed hours take no width.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from backtest.cli import OVERRIDES, dest  # noqa: E402
from backtest.params import KNOBS  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import read_taipei  # noqa: E402

# The grey the muted text uses comes last: a series drawn in it reads as
# disabled rather than as one more strategy.
COLORS = ["#2a78d6", "#e0862b", "#3a9d5d", "#b04ac0", "#898781"]

# The report's runs, pair by pair, the emphasised one first. These are exactly
# the runs main tracks; adding a fourth here without tracking it would draw a
# curve nobody can reproduce.
TRACKED = [
    ("qff_tsm_recommended", "採用配置 dev_ewm 995"),
    ("qff_tsm_best", "基準（level sigma，無夜盤規則）"),
    ("ccf_umc_best", "ccf_umc_best"),
]

# What the x axis holds, by the pair's session model. The night session opens
# at the pair's own minute (17:25 stock futures, 15:00 index futures).
AXIS_NOTES = {
    "taifex_grid": "TAIFEX 日盤 08:45–13:45 與夜盤 {night}–05:00 的分鐘 bar，休市不佔寬度",
    "us_rth": "僅 NYSE 交易時段的分鐘 bar，夜間與週末不佔寬度",
    "us_rth_ovn": (
        "NYSE 交易時段，加上 TAIFEX 日盤 08:45–13:45 內 ADR 隔夜盤有報價的分鐘 bar，其餘時間不佔寬度"
    ),
}

METHOD = "每 30 分鐘取最後值，極值保留 · 報酬未年化 · Sharpe 每個交易日取樣一次"

HEADLINE = ("淨損益（TWD）", "期間報酬", "最大回撤", "交易筆數", "Sharpe")
REPORT_COLUMNS = ("交易筆數", "淨損益（TWD）", "期間報酬", "最大回撤", "Sharpe",
                  "勝率", "中位 ticks", "&lt;1 tick", "過書成本佔比")

TEMPLATE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: light dark;
    --surface: light-dark(#fcfcfb, #1a1a19); --page: light-dark(#f9f9f7, #0d0d0d);
    --text: light-dark(#0b0b0b, #ffffff); --secondary: light-dark(#52514e, #c3c2b7); --muted: #898781;
    --grid: light-dark(#e1e0d9, #2c2c2a); --baseline: light-dark(#c3c2b7, #383835);
    --border: light-dark(rgba(11,11,11,0.10), rgba(255,255,255,0.10));
    --good: light-dark(#006300, #0ca30c); --bad: light-dark(#d03b3b, #e66767); }
  :root[data-theme="light"] { color-scheme: light; }
  :root[data-theme="dark"] { color-scheme: dark; }
  body { margin: 0; padding: 20px; background: var(--page); color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 20px 22px; max-width: 1060px; margin: 0 auto 16px; }
  h1 { font-size: 16px; font-weight: 600; margin: 0 0 2px; }
  h2 { font-size: 14px; font-weight: 600; margin: 0 0 2px; }
  .sub { font-size: 12.5px; color: var(--secondary); margin: 0 0 14px; }
  .tiles { display: flex; flex-wrap: wrap; gap: 26px; margin: 0 0 16px; }
  .tiles .v { font-size: 19px; font-weight: 650; }
  .tiles .k { font-size: 11.5px; color: var(--muted); margin-top: 1px; }
  .scroll { overflow-x: auto; }
  table { border-collapse: collapse; margin: 0 0 14px; font-size: 12.5px; }
  th, td { text-align: right; padding: 3px 14px 3px 0; white-space: nowrap;
    font-variant-numeric: tabular-nums; }
  th { color: var(--muted); font-weight: 500; font-size: 11.5px; }
  td:first-child, th:first-child { text-align: left; }
  tbody tr + tr td { border-top: 1px solid var(--border); }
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
  .hoverdot { stroke: var(--surface); stroke-width: 2; opacity: 0; }
  .tooltip { position: absolute; pointer-events: none; opacity: 0;
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; font-size: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.12);
    white-space: nowrap; font-variant-numeric: tabular-nums; transition: opacity 80ms; }
  .tooltip .tt-t { color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .foot { font-size: 11.5px; color: var(--muted); margin-top: 10px; }
</style>
</head>
<body>
__BODY__
<script>
const PANELS = __DATA__;
const M = {top: 14, right: 16, bottom: 30, left: 62};
const W = 1000, H = 400, IW = W - M.left - M.right, IH = H - M.top - M.bottom;
const ns = 'http://www.w3.org/2000/svg';
const fmt = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});

document.querySelectorAll('.plot').forEach((plot, p) => {
  const svg = plot.querySelector('svg'), tip = plot.querySelector('.tooltip');
  const {t: T, series: S, capital: CAP, ticks} = PANELS[p], N = T.length;
  let lo = CAP, hi = CAP;
  for (const s of S) for (const v of s.e) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const pad = (hi - lo) * 0.06 || 1, y0 = lo - pad, y1 = hi + pad;
  const X = i => M.left + (i / (N - 1)) * IW;
  const Y = v => M.top + (1 - (v - y0) / (y1 - y0)) * IH;
  const el = (name, attrs) => { const n = document.createElementNS(ns, name);
    for (const k in attrs) n.setAttribute(k, attrs[k]); return svg.appendChild(n); };
  for (let k = 0; k <= 5; k++) { const v = y0 + (k / 5) * (y1 - y0), yy = Y(v);
    el('line', {x1: M.left, x2: W - M.right, y1: yy, y2: yy, class: 'gridline'});
    el('text', {x: M.left - 8, y: yy + 4, 'text-anchor': 'end', class: 'axis-label'})
      .textContent = (v / 1e6).toFixed(2) + 'M'; }
  el('line', {x1: M.left, x2: W - M.right, y1: Y(CAP), y2: Y(CAP), class: 'baseline'});
  for (const t of ticks) { const xx = X(t.i);
    el('line', {x1: xx, x2: xx, y1: H - M.bottom, y2: H - M.bottom + 5, class: 'gridline'});
    el('text', {x: xx, y: H - M.bottom + 18, 'text-anchor': 'middle', class: 'axis-label'})
      .textContent = t.label; }
  S.forEach((s, k) => { let d = '';
    for (let i = 0; i < N; i++) d += (i ? 'L' : 'M') + X(i).toFixed(2) + ' ' + Y(s.e[i]).toFixed(2);
    el('path', {d, class: 'series', stroke: s.color, 'stroke-width': k ? 1.6 : 2.4, opacity: k ? 0.85 : 1}); });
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
    S.forEach((s, k) => {
      dots[k].setAttribute('cx', xx); dots[k].setAttribute('cy', Y(s.e[i])); dots[k].style.opacity = 1;
      const r = (s.e[i] / CAP - 1) * 100;
      html += '<div><span class="sw" style="background:' + s.color + '"></span>'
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
  svg.addEventListener('mouseleave', () => { for (const n of [cross, tip, ...dots]) n.style.opacity = 0; });
});
</script>
</body>
</html>
"""


class Run(NamedTuple):
    label: str
    color: str
    equity: pd.DataFrame  # timestamp, equity: one row per bar
    summary: dict


def load_runs(wanted: list[tuple[str, str]]) -> list[Run]:
    """(tag, label) pairs as runs, coloured in the order given."""
    runs = []
    for k, (tag, label) in enumerate(wanted):
        run_dir = paths.run_dir(tag)
        if not (run_dir / "equity.csv").exists():
            raise FileNotFoundError(f"{run_dir / 'equity.csv'} is not tracked: run scripts/report/reproduce.py --write")
        equity = pd.read_csv(run_dir / "equity.csv")
        equity["timestamp"] = read_taipei(equity["timestamp"])
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        runs.append(Run(label, COLORS[k % len(COLORS)], equity, summary))
    return runs


def money(summary: dict) -> tuple[float, float]:
    """A run's starting capital and PnL in TWD, the two its curve runs between.

    An FX-accounts run's curve and return include the FX on its cash; its
    trade net does not, so the account's PnL is the one that agrees with them.
    """
    pnl = summary.get("account_pnl_twd", summary["net_pnl_twd"])
    return get_pair(summary["pair"]).capital_twd, pnl


NAMED = ("night_entry_z", "night_exit_z", "sigma_kind", "sigma_window")


def describe(summary: dict) -> str:
    """The settings that tell a run from its neighbours; a default goes unsaid."""
    p = summary["params"]
    day = (p["entry_z"], p["exit_z"])
    text = f"w{p['window']} {day[0]:g}/{day[1]:g}"
    # a night threshold left unset inherits the day's
    night = [z if own is None else own
             for own, z in zip((p.get("night_entry_z"), p.get("night_exit_z")), day)]
    if night != list(day):
        text += f" 夜 {night[0]:g}/{night[1]:g}"
    if (p["sigma_kind"], p["sigma_window"]) != ("sma", p["window"]):
        text += f" · sigma {p['sigma_kind']} {p['sigma_window']}"
    for knob in KNOBS:
        value = p.get(knob.name, knob.default)
        if knob.name not in NAMED and value != knob.default:
            text += f" · {knob.name} {value}"
    for flag, _, _ in OVERRIDES:
        value = summary.get(dest(flag))
        if value not in (None, "all"):
            text += f" · {flag[2:]} {value}"
    if "fx_accounts" in summary:
        text += f" · 雙帳戶 美元本金 {summary['fx_accounts']['usd_capital_twd'] / 1000:,.0f}k"
    return text


def footnote(summary: dict) -> str:
    spec = get_pair(summary["pair"])
    hour, minute = divmod(spec.night_start_minute, 60)
    axis = AXIS_NOTES[spec.session_model].format(night=f"{hour:02d}:{minute:02d}")
    text = f"x 軸為交易時間（{axis}）；虛線為起始資金。"
    # the run's own record, not the registry's: a run on a measured book inherited nothing
    if "INHERITED" in summary["displacement_provenance"]:
        text += "displacement 為 Binance 簿上量測的繼承值，OKX 簿較薄，成本可能低估。"
    return text


def numbers(summary: dict) -> dict[str, tuple[str, str]]:
    """Every figure a page can show, by its heading, as (text, css class)."""
    pnl = money(summary)[1]
    way = "up" if pnl >= 0 else "down"
    # records from before 2026-12-22 were sampled twice a day on the TAIFEX clock
    sharpe = f"{summary['sharpe_daily']:.2f}" if "sharpe_daily" in summary else f"{summary['sharpe_session']:.2f}（舊取樣）"
    # a run without trades has no win rate, ticks or costs in its summary
    return {
        "交易筆數": (str(summary["n_trades"]), ""),
        "淨損益（TWD）": (f"{pnl:+,.0f}", way),
        "期間報酬": (f"{summary['period_return']:+.2%}", way),
        "最大回撤": (f"{summary['max_drawdown']:.2%}", "down"),
        "Sharpe": (sharpe, ""),
        "勝率": (f"{summary.get('win_rate', 0.0):.1%}", ""),
        "中位 ticks": (f"{summary.get('median_ticks', 0.0):.2f}", ""),
        "&lt;1 tick": (f"{summary.get('pct_trades_under_1_tick', 0.0):.0%}", ""),
        "過書成本佔比": (f"{summary.get('crossing_cost_share', 0.0):.0%}", ""),
    }


def tiles(run: Run) -> str:
    figures = numbers(run.summary)
    return '<div class="tiles">' + "".join(
        f'<div><div class="v {figures[name][1]}">{figures[name][0]}</div><div class="k">{name}</div></div>'
        for name in HEADLINE) + "</div>"


def table(runs: list[Run], columns: tuple[str, ...]) -> str:
    rows = []
    for run in runs:
        figures = numbers(run.summary)
        rows.append(
            f'<tr><td><span class="sw" style="background:{run.color}"></span><b>{run.label}</b><br>'
            f'<span class="param">{run.summary["pair"]} · {describe(run.summary)}</span></td>'
            + "".join(f'<td class="{figures[name][1]}">{figures[name][0]}</td>' for name in columns) + "</tr>")
    head = "".join(f"<th>{name}</th>" for name in ("配置", *columns))
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def downsample(runs: list[Run]) -> pd.DataFrame:
    """The runs' equity on their shared timestamps, the last bar per 30 minutes.

    The extremes are kept whatever bucket they fall in: a drawdown that a
    bucket boundary happens to skip is the one number a reader most wants the
    curve to show.
    """
    shared = pd.concat([run.equity.set_index("timestamp")["equity"] for run in runs],
                       axis=1, join="inner", keys=range(len(runs)))
    if shared.empty:
        raise SystemExit("runs share no timestamps -- are they from the same spread frame?")
    last = ~shared.index.floor("30min").duplicated(keep="last")
    return shared[last | shared.index.isin([*shared.idxmax(), *shared.idxmin()])]


def chart(runs: list[Run]) -> tuple[dict, str, str]:
    """One panel overlaying ``runs``: the script's data, its period line, its HTML."""
    points = downsample(runs)
    capital = money(runs[0].summary)[0]
    ticks: list[dict] = []
    for i in (~points.index.strftime("%Y-%m").duplicated()).nonzero()[0]:
        ts = points.index[i]
        ticks.append({"i": int(i), "label": f"{ts.year}年{ts.month}月" if not ticks else f"{ts.month}月"})
    data = {
        "capital": capital,
        "ticks": ticks,
        "t": points.index.strftime("%Y-%m-%d %H:%M").tolist(),
        "series": [{"label": run.label, "color": run.color, "e": [round(v, 2) for v in points[k].tolist()]}
                   for k, run in enumerate(runs)],
    }
    period = f"{points.index[0]:%Y-%m-%d} → {points.index[-1]:%Y-%m-%d} · 起始資金 {capital:,.0f} TWD"
    html = (f'<div class="plot"><svg viewBox="0 0 1000 400" role="img" '
            f'aria-label="{runs[0].summary["pair"]} 權益曲線"></svg><div class="tooltip"></div></div>\n'
            f'<div class="foot">{footnote(runs[0].summary)}</div>')
    return data, period, html


def page(title: str, cards: list[str], panels: list[dict]) -> str:
    body = "\n".join(f'<div class="card">\n{card}\n</div>' for card in cards)
    data = json.dumps(panels, ensure_ascii=False, separators=(",", ":"))
    return TEMPLATE.replace("__TITLE__", title).replace("__BODY__", body).replace("__DATA__", data)


def runs_page(runs: list[Run], title: str | None) -> str:
    """One run with its headline figures, or several overlaid with a row each."""
    data, period, plot = chart(runs)
    pair = runs[0].summary["pair"]
    if len(runs) == 1:
        title = title or f"{pair} 權益曲線 — {runs[0].label}"
        period = f"{describe(runs[0].summary)} · {period}"
        figures = tiles(runs[0])
    else:
        title = title or f"{pair} 權益曲線比較"
        figures = table(runs, HEADLINE)
    return page(title, [f'<h1>{title}</h1>\n<p class="sub">{period} · {METHOD}</p>\n{figures}\n{plot}'], [data])


def report_page(runs: list[Run], title: str | None) -> str:
    """Every tracked run: one table, and a panel per pair."""
    title = title or "Proof of Concept — 三個配置的權益曲線與回測數據"
    until = max(run.summary["period_end"] for run in runs)[:16]
    cards = [
        f'<h1>{title}</h1>\n<p class="sub">資料至 {until} · {METHOD} · 兩個 pair 的交易時鐘不同，故各自一張圖</p>\n'
        f"{table(runs, REPORT_COLUMNS)}\n"
        '<p class="foot">每一列都來自該 run 自己的 summary.json，指令由 reproduce.py 從 run 的輸出反推。'
        "過書成本佔比是總成本中穿越兩邊買賣價差的部分 —— 它必須是大頭，"
        "否則代表 displacement 沒有真的作用到成交價上。</p>"
    ]
    panels = []
    for pair, group in groupby(runs, key=lambda run: run.summary["pair"]):
        own = list(group)
        data, period, plot = chart(own)
        head = own[0].summary
        cards.append(f'<h2>{pair} 權益曲線</h2>\n<p class="sub">{period} · {head["sessions"]:,} 個交易時段 · '
                     f'{head["bars"]:,} 根 1 分鐘 bar</p>\n{plot}')
        panels.append(data)
    return page(title, cards, panels)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", action="append", metavar="TAG[=LABEL]",
                      help="a run under data/runs; repeat to overlay, first is emphasised")
    what.add_argument("--report", action="store_true", help="the page over every tracked run")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", type=Path, default=None, help="required when overlaying")
    args = ap.parse_args(argv)

    if args.report:
        html = report_page(load_runs(TRACKED), args.title)
        out = args.out or paths.REPO_ROOT / "docs" / "strategy_report.html"
    else:
        wanted = [(tag, label or tag) for tag, _, label in (text.partition("=") for text in args.run)]
        if len(wanted) > 1 and args.out is None:
            ap.error("several runs on one chart belong to no single run directory: give --out")
        html = runs_page(load_runs(wanted), args.title)
        out = args.out or paths.run_dir(wanted[0][0]) / "equity_curve.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
