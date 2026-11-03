"""Chart the CCF / Taiwan-linked UMC perp basis to a self-contained HTML page.

    python scripts/research/tw_perp_basis_chart.py

Two panels on the series tw_perp_basis.py studies. First, the basis of mexc
UMCSTOCK and bitget TWUMC against CCF on the 5-minute buckets where both legs
printed; the x axis is those buckets, so closed hours take no width. Second,
each night's deviation from the previous day session's median basis (mexc),
from 03:00 to 10:30 next morning, signed so the deviation at entry is
positive: what the night-to-open trade collects is that line's fall to zero.
A table of the nights follows, with the 09:30 exit's gross, cost and net
costed as tw_perp_basis.night_to_open_rule does.

Writes data/runs/study_tw_perp_basis/basis_chart.html.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tw_perp_basis as T  # noqa: E402

KEYS = ("mexc", "bitget")
SESSION_CODE = {"day": "d", "night US RTH": "r", "night other": "n"}
SIGNAL_BPS = 100       # nights the trade would have entered (tw_perp_basis: |signal| > 100)
EXIT = "09:30"
NIGHT_FROM = pd.Timedelta(hours=3)     # the night panel starts at 03:00 ...
MORNING_FROM = pd.Timedelta(hours=8, minutes=45)
MORNING_TO = pd.Timedelta(hours=10, minutes=30)  # ... and ends at 10:30 next morning
NIGHT_SPAN = 120  # minutes 03:00 -> 05:00; morning clock values follow on from it


def series(usdttwd: pd.Series) -> dict:
    """Both pairs on the union of their buckets, with session runs and trading days."""
    js = {k: T.basis("CCF", k, usdttwd) for k in KEYS}
    ix = js["mexc"].index.union(js["bitget"].index)
    sess = pd.Series(T.session(ix - pd.Timedelta("1min")), index=ix)
    family = sess.eq("day")
    run = (family.ne(family.shift()) | ix.to_series().diff().gt(pd.Timedelta("1h"))).cumsum()
    fut = js["mexc"]["fut"].combine_first(js["bitget"]["fut"]).reindex(ix)
    # trading date: a night belongs to the next day session (Friday's to Monday's)
    td = pd.DatetimeIndex((ix + pd.Timedelta(hours=9)).normalize().tz_localize(None))
    td = td.map(lambda d: d + pd.offsets.BDay(0))
    points = []
    for i, t in enumerate(ix):
        row = [t.strftime("%m-%d %H:%M"), SESSION_CODE[sess.iloc[i]], int(run.iloc[i])]
        for k in KEYS:
            j = js[k]
            row.append(round(float(j.at[t, "basis_bps"]), 1) if t in j.index else None)
        row.append(round(float(fut.iloc[i]), 2))
        for k in KEYS:
            j = js[k]
            row.append(round(float(j.at[t, "perp"] * j.at[t, "fx"]), 2) if t in j.index else None)
        points.append(row)
    first = pd.Series(range(len(ix))).groupby(np.asarray(td)).min()
    day_starts = [i for i in range(len(ix)) if sess.iloc[i] == "day" and (i == 0 or run.iloc[i] != run.iloc[i - 1])]
    ticks = [{"i": i, "label": f"{ix[i].month}/{ix[i].day}"} for i in day_starts]
    return {"points": points, "days": [int(v) for v in first.to_numpy()], "ticks": ticks,
            "from": ix[0].strftime("%Y-%m-%d"), "to": ix[-1].strftime("%Y-%m-%d %H:%M"),
            "bitget_from": js["bitget"].index[0].strftime("%m-%d")}, js


def clock(t: pd.Timestamp, d0: pd.Timestamp) -> float:
    """Minutes on the night panel's axis: 0-120 from 03:00, then 120 + minutes from 08:45."""
    if t - d0 <= pd.Timedelta(hours=5):
        return (t - d0 - NIGHT_FROM) / pd.Timedelta("1min")
    return NIGHT_SPAN + (t - d0 - MORNING_FROM) / pd.Timedelta("1min")


def nights(j: pd.DataFrame, usdttwd: pd.Series) -> tuple[list, list, list]:
    n = T.night_to_open(j)
    # perp cost per side at one CCF lot, by session, from the book snapshots (as the study)
    px = T.futures_bars("CCF")["close"].iloc[-1]
    tb = T.perp_take_bps(T.book_snapshots(), "mexc", px * T.FUTURES["CCF"][1] / usdttwd.iloc[-1])
    perp_side = (tb["take_bps"] + T.PERP_FEES["mexc"][0]).to_dict()
    fund = T.funding("mexc")
    lines, table, grid = [], [], {}
    for _, r in n.iterrows():
        e, ref = r["night_end"], r["ref"]
        d0 = e.normalize()
        sign = 1.0 if r["signal"] >= 0 else -1.0
        q = j[((j.index > d0 + NIGHT_FROM) & (j.index <= e))
              | ((j.index >= d0 + MORNING_FROM) & (j.index <= d0 + MORNING_TO))]
        on = abs(r["signal"]) > SIGNAL_BPS
        pts = [[clock(t, d0), round(float((v - ref) * sign), 1)] for t, v in q["basis_bps"].items()]
        if on:
            for c, v in pts:
                grid.setdefault(c, []).append(v)
        start = e - pd.Timedelta(hours=14)  # the night session began 15:00 the day before
        label = f"{start.month}/{start.day}→{e.month}/{e.day}"
        lines.append({"label": label, "sig": round(float(r["signal"])), "on": bool(on), "pts": pts})
        row = {"label": label, "sig": r["signal"], "fill": r["fill"], "08:50": r["08:50"],
               "09:00": r["09:00"], EXIT: r[EXIT], "on": on}
        if on:
            pos = -sign  # +1 = long the basis = long the perp
            gross = pos * (r[EXIT] - r["fill"])
            cost = (T.futures_cost_bps("CCF", r["fut_fill"]) + T.futures_cost_bps("CCF", r[f"fut_{EXIT}"])
                    + perp_side["night other"] + perp_side["day"])
            fr = fund[(fund.index > e.tz_convert("UTC")) & (fund.index <= r[f"t_{EXIT}"].tz_convert("UTC"))].sum()
            row.update(gross=gross, cost=cost, net=gross - pos * fr * 1e4 - cost)
        table.append(row)
    need = (sum(x["on"] for x in lines) + 1) // 2
    median = [[c, round(float(np.median(v)), 1)] for c, v in sorted(grid.items()) if len(v) >= need]
    return lines, median, table


def fmt(v: float) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:+.0f}"


def table_html(rows: list) -> str:
    head = ("<tr><th>夜盤（開始→結束）</th><th>訊號</th><th>05:00 進場</th><th>08:50</th>"
            f"<th>09:00</th><th>{EXIT}</th><th>毛利</th><th>成本</th><th>淨利</th></tr>")
    body = []
    for r in rows:
        cls = "" if r["on"] else ' class="off"'
        net = r.get("net")
        net_cls = "" if net is None else (' class="up"' if net > 0 else ' class="down"')
        body.append(f"<tr{cls}><td>{r['label']}</td><td>{fmt(r['sig'])}</td><td>{fmt(r['fill'])}</td>"
                    f"<td>{fmt(r['08:50'])}</td><td>{fmt(r['09:00'])}</td><td>{fmt(r[EXIT])}</td>"
                    f"<td>{fmt(r.get('gross'))}</td><td>{fmt(r.get('cost'))}</td><td{net_cls}>{fmt(net)}</td></tr>")
    on = [r for r in rows if r["on"]]
    mean = {k: np.mean([r[k] for r in on]) for k in ("gross", "cost", "net")}
    body.append(f'<tr class="total"><td>平均（{len(on)} 晚進場）</td><td></td><td></td><td></td><td></td><td></td>'
                f"<td>{fmt(mean['gross'])}</td><td>{fmt(mean['cost'])}</td><td>{fmt(mean['net'])}</td></tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


TEMPLATE = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CCF 與 UMC 永續價差</title>
<style>
  :root {
    color-scheme: light;
    --surface-1: #fcfcfb; --page: #f9f9f7;
    --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #898781;
    --grid: #e1e0d9; --baseline: #c3c2b7; --band: #f0efec; --other: #c3c2b7;
    --s1: #2a78d6; --s2: #eb6834;
    --border: rgba(11,11,11,0.10); --good: #006300; --bad: #d03b3b;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --surface-1: #1a1a19; --page: #0d0d0d;
      --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --baseline: #4a4a46; --band: #242423; --other: #4a4a46;
      --s1: #3987e5; --s2: #d95926;
      --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #4a4a46; --band: #242423; --other: #4a4a46;
    --s1: #3987e5; --s2: #d95926;
    --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
  }
  html, body { margin: 0; }
  body {
    background: var(--page); color: var(--text-primary);
    font-family: system-ui, -apple-system, "Segoe UI", "Microsoft JhengHei", sans-serif;
  }
  .wrap { padding: 20px; box-sizing: border-box; }
  .card {
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 10px; padding: 20px 22px; max-width: 1060px; margin: 0 auto 16px;
  }
  h1 { font-size: 16px; font-weight: 600; margin: 0 0 2px; }
  .sub { font-size: 12.5px; color: var(--text-secondary); margin: 0 0 12px; line-height: 1.5; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 22px; margin: 0 0 8px; }
  .seg { display: inline-flex; border: 1px solid var(--border); border-radius: 7px; overflow: hidden; }
  .seg button {
    font: inherit; font-size: 12px; padding: 4px 11px; border: 0; cursor: pointer;
    background: transparent; color: var(--text-secondary);
  }
  .seg button + button { border-left: 1px solid var(--border); }
  .seg button.on { background: var(--band); color: var(--text-primary); font-weight: 600; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 12px; color: var(--text-secondary); }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .sw { display: inline-block; width: 16px; height: 2px; border-radius: 1px; }
  .sw.thick { height: 3px; }
  .sw.box { width: 12px; height: 10px; border-radius: 2px; border: 1px solid var(--border); }
  .plot { position: relative; }
  svg { display: block; width: 100%; height: auto; touch-action: pan-y; }
  .gridline { stroke: var(--grid); stroke-width: 1; }
  .zero { stroke: var(--baseline); stroke-width: 1; }
  .axis-label { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .note { fill: var(--muted); font-size: 11px; }
  .line { fill: none; stroke-width: 1.5; stroke-linejoin: round; stroke-linecap: round; }
  .crosshair { stroke: var(--baseline); stroke-width: 1; opacity: 0; }
  .hoverdot { stroke: var(--surface-1); stroke-width: 2; opacity: 0; }
  .tooltip {
    position: absolute; pointer-events: none; opacity: 0; z-index: 2;
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.12); white-space: nowrap; transition: opacity 80ms;
  }
  .tt-t { color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .tt-row { display: flex; align-items: center; gap: 6px; font-variant-numeric: tabular-nums; }
  .tt-row b { font-weight: 650; }
  .tt-r { color: var(--text-secondary); font-variant-numeric: tabular-nums; margin-top: 2px; }
  .foot { font-size: 11.5px; color: var(--muted); margin-top: 10px; line-height: 1.6; }
  .tablewrap { overflow-x: auto; margin-top: 14px; }
  table { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; width: 100%; }
  th, td { padding: 5px 9px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 500; }
  tr.off td { color: var(--muted); }
  tr.total td { font-weight: 650; border-bottom: 0; }
  td.up { color: var(--good); }
  td.down { color: var(--bad); }
  @media (max-width: 600px) {
    .wrap { padding: 16px; }
    .card { padding: 16px 14px; }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>CCF 與台股掛鉤 UMC 永續合約的價差</h1>
    <p class="sub">basis = 永續價格 × USDT/TWD ÷ CCF − 1（bps）。5 分鐘 bucket，兩邊都有成交才計；
      x 軸只放這些 bucket，休市不佔寬度。__FROM__ → __TO__（Bitget 自 __BITGET_FROM__ 起）。</p>
    <div class="bar">
      <div class="seg" id="range">
        <button data-n="0" class="on">全期</button><button data-n="10">近 10 日</button><button data-n="5">近 5 日</button><button data-n="2">近 2 日</button>
      </div>
      <div class="legend">
        <span><i class="sw" style="background:var(--s1)"></i>MEXC UMCSTOCK</span>
        <span><i class="sw" style="background:var(--s2)"></i>Bitget TWUMC</span>
        <span><i class="sw box" style="background:var(--band)"></i>CCF 日盤（其餘為夜盤）</span>
      </div>
    </div>
    <div class="plot" id="plot1">
      <svg id="chart1" role="img" aria-label="CCF 與 UMC 永續合約的 basis 時間序列"></svg>
      <div class="tooltip" id="tip1"></div>
    </div>
    <div class="foot">0 = 永續與 CCF 同價；正值 = 永續較貴。夜盤時 CCF 跟著 ADR 走、MEXC 不跟，價差在夜盤拉開，
      台股開盤時收回（下圖）。10-19 起 Bitget 與 MEXC 幾乎同步（夜盤相關 0.96–0.99）：拉開的是台股掛鉤永續整體，不是單一交易所。</div>
  </div>

  <div class="card">
    <h1>夜盤結束 → 台股開盤：MEXC 偏離的收斂</h1>
    <p class="sub">偏離 = basis − 前一個日盤的 basis 中位數，乘上訊號方向，使進場時為正；線往 0 走就是這筆交易賺的部分。
      藍線為 |訊號| &gt; __SIG__ bps 的夜（實際會進場），粗線為其中位數；灰線為未達門檻的夜。</p>
    <div class="bar">
      <div class="legend">
        <span><i class="sw thick" style="background:var(--s1)"></i>中位數（進場的夜）</span>
        <span><i class="sw" style="background:var(--s1);opacity:.5"></i>單晚，進場</span>
        <span><i class="sw" style="background:var(--other)"></i>單晚，未進場</span>
      </div>
    </div>
    <div class="plot" id="plot2">
      <svg id="chart2" role="img" aria-label="夜盤結束到隔天早上的偏離路徑"></svg>
      <div class="tooltip" id="tip2"></div>
    </div>
    <div class="tablewrap">__TABLE__</div>
    <div class="foot">表中偏離為原始正負號（bps）。進場 = 夜盤最後一個 bucket（05:00 前）兩邊同時成交，出場 __EXIT__；
      成本 = CCF 兩邊（registry 量測的簿 + 手續費 + 稅）+ MEXC 夜盤進場與日盤出場（3 分鐘簿快照中位數 + 2 bps taker），含 funding。
      只有 __N_ON__ 晚、四週、一個交易所，出場時間是看過資料後選的：這是候選，不是結論。
      CCF 資料到 __TO__。</div>
  </div>
</div>
<script>
const D = __DATA__;
const SES = {d: '日盤', r: '夜盤・美股交易時段', n: '夜盤・其他時段'};
const ns = 'http://www.w3.org/2000/svg';
function el(svg, name, attrs) {
  const node = document.createElementNS(ns, name);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  svg.appendChild(node); return node;
}
const widthOf = node => Math.max(300, Math.round(node.getBoundingClientRect().width) || 1000);
const sgn = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(Math.round(v));
function niceStep(span, n) {
  const raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function yAxis(svg, M, W, lo, hi, H) {
  const step = niceStep(hi - lo, H < 300 ? 4 : 6);
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    const yy = M.Y(v);
    el(svg, 'line', {x1: M.left, x2: W - M.right, y1: yy, y2: yy, class: v === 0 ? 'zero' : 'gridline'});
    el(svg, 'text', {x: M.left - 8, y: yy + 4, 'text-anchor': 'end', class: 'axis-label'}).textContent = sgn(v);
  }
}
function placeTip(tip, plot, xx, yy, W, H) {
  const rect = plot.getBoundingClientRect();
  const px = xx * rect.width / W, right = px > rect.width * 0.62;
  tip.style.left = (px + (right ? -12 : 12)) + 'px';
  tip.style.transform = right ? 'translateX(-100%)' : 'none';
  tip.style.top = Math.max(0, yy * rect.height / H - 10) + 'px';
  tip.style.opacity = 1;
}

/* ---- panel 1: the basis over time ---- */
const P = D.series.points;   // [time, session, run, mexc, bitget, ccf, mexc_twd, bitget_twd]
const S1 = {a: 0, n: 0};
const plot1 = document.getElementById('plot1'), svg1 = document.getElementById('chart1');
const tip1 = document.getElementById('tip1');
function render1() {
  const W = widthOf(plot1), H = W < 600 ? 260 : 360;
  svg1.setAttribute('viewBox', `0 0 ${W} ${H}`); svg1.innerHTML = '';
  const days = D.series.days, a = S1.n ? days[Math.max(0, days.length - S1.n)] : 0, b = P.length - 1;
  let lo = 0, hi = 0;
  for (let i = a; i <= b; i++) for (const k of [3, 4]) if (P[i][k] !== null) {
    lo = Math.min(lo, P[i][k]); hi = Math.max(hi, P[i][k]);
  }
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const M = {top: 12, right: 12, bottom: 28, left: W < 600 ? 40 : 48};
  const IW = W - M.left - M.right, IH = H - M.top - M.bottom;
  const X = i => M.left + (i - a) / Math.max(1, b - a) * IW;
  M.Y = v => M.top + (1 - (v - lo) / (hi - lo)) * IH;
  const half = IW / Math.max(1, b - a) / 2;
  // day-session bands
  let i0 = null;
  for (let i = a; i <= b + 1; i++) {
    const isDay = i <= b && P[i][1] === 'd';
    const sameRun = i <= b && i0 !== null && P[i][2] === P[i0][2];
    if (i0 !== null && (!isDay || !sameRun)) {
      el(svg1, 'rect', {x: X(i0) - half, y: M.top, width: X(i - 1) - X(i0) + 2 * half, height: IH, fill: 'var(--band)'});
      i0 = null;
    }
    if (isDay && i0 === null) i0 = i;
  }
  yAxis(svg1, M, W, lo, hi, H);
  const ticks = D.series.ticks.filter(t => t.i >= a);
  const every = Math.max(1, Math.ceil(ticks.length / Math.floor(IW / 52)));
  ticks.forEach((t, k) => {
    if (k % every) return;
    el(svg1, 'text', {x: X(t.i), y: H - M.bottom + 17, 'text-anchor': 'start', class: 'axis-label'}).textContent = t.label;
  });
  for (const [k, color] of [[4, 'var(--s2)'], [3, 'var(--s1)']]) {
    let d = '', run = null;
    for (let i = a; i <= b; i++) {
      const v = P[i][k];
      if (v === null) continue;
      d += (P[i][2] !== run ? 'M' : 'L') + X(i).toFixed(1) + ' ' + M.Y(v).toFixed(1);
      run = P[i][2];
    }
    el(svg1, 'path', {d, class: 'line', stroke: color});
  }
  const cross = el(svg1, 'line', {y1: M.top, y2: H - M.bottom, class: 'crosshair'});
  const dots = [el(svg1, 'circle', {r: 4, class: 'hoverdot', fill: 'var(--s1)'}),
                el(svg1, 'circle', {r: 4, class: 'hoverdot', fill: 'var(--s2)'})];
  Object.assign(S1, {a, b, W, H, M, IW, X, cross, dots});
}
svg1.addEventListener('mousemove', ev => {
  const {a, b, W, H, M, IW, X, cross, dots} = S1;
  const rect = svg1.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * W / rect.width;
  const i = Math.max(a, Math.min(b, Math.round(a + (sx - M.left) / IW * (b - a))));
  const p = P[i], xx = X(i);
  cross.setAttribute('x1', xx); cross.setAttribute('x2', xx); cross.style.opacity = 1;
  [3, 4].forEach((k, n) => {
    if (p[k] === null) { dots[n].style.opacity = 0; return; }
    dots[n].setAttribute('cx', xx); dots[n].setAttribute('cy', M.Y(p[k])); dots[n].style.opacity = 1;
  });
  const row = (k, name, c) => `<div class="tt-row"><i class="sw" style="background:${c}"></i>${name} <b>${p[k] === null ? '—' : sgn(p[k]) + ' bps'}</b></div>`;
  let px = `CCF ${p[5].toFixed(2)}`;
  if (p[6] !== null) px += ` · MEXC 換算 ${p[6].toFixed(2)}`;
  if (p[7] !== null) px += ` · Bitget 換算 ${p[7].toFixed(2)}`;
  tip1.innerHTML = `<div class="tt-t">${p[0]} · ${SES[p[1]]}</div>` + row(3, 'MEXC', 'var(--s1)') +
    row(4, 'Bitget', 'var(--s2)') + `<div class="tt-r">${px} TWD</div>`;
  const yy = Math.min(...[3, 4].filter(k => p[k] !== null).map(k => M.Y(p[k])), H / 2);
  placeTip(tip1, plot1, xx, yy, W, H);
});
svg1.addEventListener('mouseleave', () => {
  S1.cross.style.opacity = 0; S1.dots.forEach(d => d.style.opacity = 0); tip1.style.opacity = 0;
});
document.querySelectorAll('#range button').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#range button').forEach(x => x.classList.toggle('on', x === btn));
  S1.n = +btn.dataset.n; render1();
}));

/* ---- panel 2: night end -> open ---- */
const NS = D.nights, MED = D.median, NIGHT = D.night_span, MORN = 105;
const plot2 = document.getElementById('plot2'), svg2 = document.getElementById('chart2');
const tip2 = document.getElementById('tip2');
const S2 = {};
function render2() {
  const W = widthOf(plot2), H = W < 600 ? 260 : 340;
  svg2.setAttribute('viewBox', `0 0 ${W} ${H}`); svg2.innerHTML = '';
  let lo = 0, hi = 0;
  for (const n of NS) for (const [, v] of n.pts) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const M = {top: 22, right: 12, bottom: 28, left: W < 600 ? 40 : 48};
  const IW = W - M.left - M.right, IH = H - M.top - M.bottom;
  const GAP = Math.min(90, IW * 0.12), k = (IW - GAP) / (NIGHT + MORN);
  const X = c => M.left + (c <= NIGHT ? c * k : NIGHT * k + GAP + (c - NIGHT) * k);
  M.Y = v => M.top + (1 - (v - lo) / (hi - lo)) * IH;
  el(svg2, 'rect', {x: X(NIGHT), y: M.top, width: GAP, height: IH, fill: 'var(--band)'});
  const gx = X(NIGHT) + GAP / 2;
  el(svg2, 'text', {x: gx, y: M.top + 14, 'text-anchor': 'middle', class: 'note'}).textContent = 'CCF 休市';
  el(svg2, 'text', {x: gx, y: M.top + 28, 'text-anchor': 'middle', class: 'note'}).textContent = '05:00–08:45';
  yAxis(svg2, M, W, lo, hi, H);
  const tk = [[0, '03:00'], [60, '04:00'], [NIGHT, '05:00'], [NIGHT + 15, '09:00'], [NIGHT + 45, '09:30'],
              [NIGHT + 75, '10:00'], [NIGHT + 105, '10:30']];
  for (const [c, label] of tk) {
    if (W < 600 && (label === '04:00' || label === '10:00')) continue;
    el(svg2, 'text', {x: X(c), y: H - M.bottom + 17, 'text-anchor': c === 0 ? 'start' : c === NIGHT + MORN ? 'end' : 'middle', class: 'axis-label'}).textContent = label;
  }
  el(svg2, 'text', {x: X(NIGHT) + GAP + 2, y: H - M.bottom + 17, 'text-anchor': 'start', class: 'axis-label'}).textContent = W < 600 ? '' : '08:45';
  const x9 = X(NIGHT + 15);
  el(svg2, 'line', {x1: x9, x2: x9, y1: M.top, y2: H - M.bottom, class: 'zero'});
  el(svg2, 'text', {x: x9 + 4, y: M.top - 8, class: 'note'}).textContent = '09:00 現股開盤';
  el(svg2, 'text', {x: X(NIGHT) - 4, y: M.top - 8, 'text-anchor': 'end', class: 'note'}).textContent = '05:00 前進場';
  const pathOf = pts => {
    let d = '', prev = null;
    for (const [c, v] of pts) {
      d += (prev === null || (prev <= NIGHT) !== (c <= NIGHT) ? 'M' : 'L') + X(c).toFixed(1) + ' ' + M.Y(v).toFixed(1);
      prev = c;
    }
    return d;
  };
  const order = NS.map((n, i) => i).sort((x, y) => NS[x].on - NS[y].on);
  const paths = [];
  for (const i of order) {
    const n = NS[i];
    paths[i] = el(svg2, 'path', {d: pathOf(n.pts), class: 'line', stroke: n.on ? 'var(--s1)' : 'var(--other)',
      'stroke-width': n.on ? 1.25 : 1, opacity: n.on ? 0.5 : 1});
  }
  el(svg2, 'path', {d: pathOf(MED), class: 'line', stroke: 'var(--s1)', 'stroke-width': 3});
  const last = MED[MED.length - 1];
  el(svg2, 'text', {x: X(last[0]) - 2, y: M.Y(last[1]) - 8, 'text-anchor': 'end', class: 'note'}).textContent = '中位數';
  const hl = el(svg2, 'path', {d: '', class: 'line', stroke: 'var(--s1)', 'stroke-width': 2.5, opacity: 0});
  const cross = el(svg2, 'line', {y1: M.top, y2: H - M.bottom, class: 'crosshair'});
  const dot = el(svg2, 'circle', {r: 4, class: 'hoverdot', fill: 'var(--s1)'});
  Object.assign(S2, {W, H, M, X, k, GAP, IW, hl, cross, dot, pathOf});
}
const clocks = [...new Set(NS.flatMap(n => n.pts.map(p => p[0])))].sort((x, y) => x - y);
svg2.addEventListener('mousemove', ev => {
  const {W, H, M, X, hl, cross, dot, pathOf} = S2;
  const rect = svg2.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * W / rect.width, sy = (ev.clientY - rect.top) * H / rect.height;
  let c = clocks[0];
  for (const v of clocks) if (Math.abs(X(v) - sx) < Math.abs(X(c) - sx)) c = v;
  const xx = X(c);
  cross.setAttribute('x1', xx); cross.setAttribute('x2', xx); cross.style.opacity = 1;
  let best = null, dist = 14;
  for (const n of NS) {
    const p = n.pts.find(q => q[0] === c);
    if (p && Math.abs(M.Y(p[1]) - sy) < dist) { dist = Math.abs(M.Y(p[1]) - sy); best = [n, p[1]]; }
  }
  const m = MED.find(q => q[0] === c);
  const tm = c <= NIGHT ? 180 + c : 525 + (c - NIGHT);
  const hhmm = String(Math.floor(tm / 60)).padStart(2, '0') + ':' + String(tm % 60).padStart(2, '0');
  let html = `<div class="tt-t">${hhmm}</div>`, yy;
  if (best) {
    const [n, v] = best;
    hl.setAttribute('d', pathOf(n.pts));
    hl.setAttribute('stroke', n.on ? 'var(--s1)' : 'var(--muted)'); hl.style.opacity = 1;
    html += `<div class="tt-row"><b>${n.label}</b>${n.on ? '' : '（未進場）'}</div>` +
      `<div class="tt-row">此刻偏離 <b>${sgn(v)} bps</b></div><div class="tt-r">訊號 ${sgn(n.sig)} bps</div>`;
    yy = M.Y(v);
  } else if (m) {
    hl.style.opacity = 0;
    html += `<div class="tt-row">中位數 <b>${sgn(m[1])} bps</b></div><div class="tt-r">進場的夜</div>`;
    yy = M.Y(m[1]);
  } else { hl.style.opacity = 0; tip2.style.opacity = 0; dot.style.opacity = 0; return; }
  dot.setAttribute('cx', xx); dot.setAttribute('cy', yy); dot.style.opacity = 1;
  tip2.innerHTML = html;
  placeTip(tip2, plot2, xx, yy, W, H);
});
svg2.addEventListener('mouseleave', () => {
  S2.cross.style.opacity = 0; S2.dot.style.opacity = 0; S2.hl.style.opacity = 0; tip2.style.opacity = 0;
});
// redraw at the plot's real width (text stays 11px); the observer also catches a late first layout
let rz, lastW = 0;
new ResizeObserver(() => {
  const w = widthOf(plot1);
  if (w === lastW) return;
  lastW = w; clearTimeout(rz); rz = setTimeout(() => { render1(); render2(); }, 60);
}).observe(plot1);
render1(); render2();
</script>
</body>
</html>
"""


def main() -> None:
    T.OUT.mkdir(parents=True, exist_ok=True)
    usdttwd = T.fx()
    data, js = series(usdttwd)
    lines, median, table = nights(js["mexc"], usdttwd)
    payload = json.dumps({"series": data, "nights": lines, "median": median, "night_span": NIGHT_SPAN},
                         ensure_ascii=False, separators=(",", ":"))
    html = (TEMPLATE
            .replace("__DATA__", payload)
            .replace("__TABLE__", table_html(table))
            .replace("__FROM__", data["from"])
            .replace("__TO__", data["to"])
            .replace("__BITGET_FROM__", data["bitget_from"])
            .replace("__SIG__", str(SIGNAL_BPS))
            .replace("__EXIT__", EXIT)
            .replace("__N_ON__", str(sum(x["on"] for x in lines))))
    out = T.OUT / "basis_chart.html"
    out.write_text(html, encoding="utf-8")
    on = [r for r in table if r["on"]]
    print(f"points={len(data['points'])} nights={len(lines)} entered={len(on)} "
          f"net_mean={np.mean([r['net'] for r in on]):+.1f} -> {out}")


if __name__ == "__main__":
    main()
