"""Chart the night-to-open grid search to a self-contained HTML page.

    python scripts/research/tw_perp_night_grid_chart.py
    python scripts/research/tw_perp_night_grid_chart.py --artifact <path>

Recomputes what tw_perp_night_grid.py reports (merged mexc+bitget book, one
CCF lot unless the panel says otherwise) and draws five panels: net by exit
time with each night's result, a threshold x exit heatmap, the perp leg's
cost by window and book, the selection scored out of sample, and the perps'
traded notional in the entry and exit hours against the lot size.

Writes data/runs/study_tw_perp_basis/night_grid_chart.html; ``--artifact``
also writes the page without its document skeleton, for publishing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tw_perp_basis as T  # noqa: E402
import tw_perp_night_grid as G  # noqa: E402

MERGED = "mexc+bitget"
PLATEAU = ("09:20", "09:30", "09:45", "10:00", "10:30")
WINDOW_LABELS = {"04:00-05:00": "04–05 進場", "08:45-09:00": "08:45–09", "09:00-09:15": "09–09:15",
                 "09:15-10:00": "09:15–10 出場", "10:00-13:45": "10–13:45"}


def num(v, nd: int = 1):
    return None if v is None or pd.isna(v) else round(float(v), nd)


def night_label(end: pd.Timestamp) -> str:
    start = end - pd.Timedelta(hours=14)  # the night session began 15:00 the day before
    return f"{start.month}/{start.day}→{end.month}/{end.day}"


def payload() -> dict:
    usdttwd = T.fx()
    px = T.futures_bars("CCF")["close"].iloc[-1]
    lot_usd = px * G.SHARES / usdttwd.iloc[-1]
    costs = G.book_costs(T.book_snapshots(), lot_usd)
    j = T.basis("CCF", "mexc", usdttwd)
    ns = G.nights(j)
    n = len(ns)
    labels = [night_label(x["end"]) for x in ns]
    t = G.trades(G.entries(ns), G.exits(ns), costs, T.funding("mexc"))
    g = G.grid(t, n)
    tm = t[(t["book"] == MERGED) & (t["size"] == 1)]
    b = G.BASE

    base = tm[(tm["signal"].abs() > b["k"]) & (tm["lookback"] == b["lookback"])
              & (tm["entry"] == b["entry"]) & (tm["ref"] == b["ref"])]
    traded = sorted(base["night"].unique())
    by_exit = {x: base[base["exit"] == x].set_index("night") for x in G.EXITS}
    exit_curve = {
        "labels": list(G.EXITS),
        "nights": [{"label": labels[i], "v": [num(by_exit[x]["net"].get(i)) for x in G.EXITS]} for i in traded],
        "mean": [num(by_exit[x]["net"].mean()) for x in G.EXITS],
        "med": [num(by_exit[x]["net"].median()) for x in G.EXITS],
        "gross": [num(by_exit[x]["gross"].mean()) for x in G.EXITS],
        "cost": [num(by_exit[x]["cost"].mean()) for x in G.EXITS],
    }

    h = g[(g["book"] == MERGED) & (g["size"] == 1) & (g["lookback"] == b["lookback"])
          & (g["entry"] == b["entry"]) & (g["ref"] == b["ref"])]

    def pivot(col: str) -> list:
        p = h.pivot(index="k", columns="exit", values=col).reindex(index=list(G.THRESHOLDS), columns=list(G.EXITS))
        return [[num(v) for v in row] for row in p.to_numpy()]

    heat = {"k": list(G.THRESHOLDS), "exits": list(G.EXITS), "per_night": pivot("per_night"),
            "trades": pivot("trades"), "net": pivot("net"), "worst": pivot("worst"),
            "base": [G.THRESHOLDS.index(b["k"]), G.EXITS.index(b["exit"])]}

    wins = list(G.WINDOWS)
    cost_v = {str(s): {bk: [num(costs.at[(w, bk, s), "cost"]) for w in wins] for bk in G.BOOKS} for s in G.SIZES}
    rounds = [int(costs.at[(w, MERGED, 1), "rounds"]) for w in wins]
    days = [int(costs.at[(w, MERGED, 1), "days"]) for w in wins]

    sel = G.selection(tm, n)
    warm = 5
    loo = sel["leave-one-out"][2][warm:]
    exp = sel[f"expanding (from night {warm + 1})"][2]
    fixed = sel["base cell, all nights"][2][warm:]
    selection = {"labels": labels[warm:], "series": [
        {"name": "固定基準格", "color": "var(--s1)", "v": [num(v) for v in fixed]},
        {"name": "留一晚選格", "color": "var(--s2)", "v": [num(v) for v in loo]},
        {"name": "滾動重選", "color": "var(--s3)", "v": [num(v) for v in exp]}]}

    vols = {}
    for key, win in (("entry", ("04:00", "05:00")), ("exit", ("09:00", "10:00"))):
        v = G.volumes(win)
        vols[key] = {"dates": [f"{d.month}/{d.day}" for d in v.index], "total": [num(x, 0) for x in v["total"]],
                     "mexc": [num(x, 0) for x in v["mexc"]], "bitget": [num(x, 0) for x in v["bitget"]]}

    bc = g[(g["k"] == b["k"]) & (g["lookback"] == b["lookback"]) & (g["entry"] == b["entry"])
           & (g["exit"] == b["exit"]) & (g["ref"] == b["ref"]) & (g["size"] == 1)].set_index("book")
    stats = {"net": num(bc.at[MERGED, "net"], 0), "trades": int(bc.at[MERGED, "trades"]),
             "right": num(bc.at[MERGED, "right_way"], 0), "cost": num(bc.at[MERGED, "cost"], 0),
             "saved": num(bc.at["mexc", "cost"] - bc.at[MERGED, "cost"]),
             "fixed_sum": num(sum(fixed), 0), "exp_sum": num(sum(exp), 0), "loo_sum": num(sum(loo), 0),
             "cells": len(G.THRESHOLDS) * len(G.LOOKBACKS) * len(G.ENTRIES) * len(G.EXITS) * len(G.REFS),
             "plateau": [num(min(exit_curve["mean"][G.EXITS.index(x)] for x in PLATEAU), 0),
                         num(max(exit_curve["mean"][G.EXITS.index(x)] for x in PLATEAU), 0)],
             "exit_saved": [num(min(cost_v["1"]["mexc"][i] - cost_v["1"][MERGED][i] for i in (2, 3))),
                            num(max(cost_v["1"]["mexc"][i] - cost_v["1"][MERGED][i] for i in (2, 3)))],
             "nights": n, "from": ns[0]["end"].strftime("%m-%d"), "to": ns[-1]["end"].strftime("%m-%d"),
             "lot_usd": num(lot_usd, 0), "book_days": max(days)}
    return {"exit": exit_curve, "heat": heat, "costs": {"windows": [WINDOW_LABELS[w] for w in wins],
            "v": cost_v, "rounds": rounds, "days": days}, "sel": selection, "vol": vols, "stats": stats}


HEAD = """<title>夜盤收斂參數掃描</title>
__META__
<style>
  /* layout: one column of chart cards, summary tiles first; two-up for the smaller pair */
  :root {
    color-scheme: light;
    --surface-1: #fcfcfb; --page: #f9f9f7;
    --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #898781;
    --grid: #e1e0d9; --baseline: #c3c2b7; --band: #f0efec; --other: #c3c2b7;
    --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a;
    --pos: #2a78d6; --neg: #e34948; --mid: #f0efec;
    --border: rgba(11,11,11,0.10); --good: #006300; --bad: #d03b3b;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --surface-1: #1a1a19; --page: #0d0d0d;
      --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --baseline: #4a4a46; --band: #242423; --other: #5a5a55;
      --s1: #3987e5; --s2: #d95926; --s3: #199e70;
      --pos: #3987e5; --neg: #e66767; --mid: #383835;
      --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #4a4a46; --band: #242423; --other: #5a5a55;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70;
    --pos: #3987e5; --neg: #e66767; --mid: #383835;
    --border: rgba(255,255,255,0.10); --good: #0ca30c; --bad: #e66767;
  }
  html, body { margin: 0; }
  body {
    background: var(--page); color: var(--text-primary);
    font-family: system-ui, -apple-system, "Segoe UI", "Microsoft JhengHei", sans-serif;
  }
  .wrap {
    padding-block: 20px; box-sizing: border-box; max-width: 1060px; margin: 0 auto;
    padding-left: max(16px, env(safe-area-inset-left, 0px));
    padding-right: max(16px, env(safe-area-inset-right, 0px));
    display: flex; flex-direction: column; gap: 16px;
  }
  header h1 { font-size: 18px; font-weight: 650; margin: 0 0 4px; text-wrap: balance; }
  header p { font-size: 13px; color: var(--text-secondary); margin: 0; line-height: 1.55; max-width: 72ch; }
  .stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  .stat { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .stat .v { font-size: 21px; font-weight: 650; font-variant-numeric: tabular-nums; }
  .stat .v.up { color: var(--good); }
  .stat .k { font-size: 12px; color: var(--muted); margin-top: 3px; line-height: 1.4; }
  .card {
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 10px; padding: 18px 20px; min-width: 0;
  }
  .two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  h2 { font-size: 14.5px; font-weight: 600; margin: 0 0 3px; }
  .sub { font-size: 12.5px; color: var(--text-secondary); margin: 0 0 10px; line-height: 1.55; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 18px; margin: 0 0 6px; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; color: var(--text-secondary); }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .sw { display: inline-block; width: 16px; height: 2px; border-radius: 1px; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; }
  .sq { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }
  .ramp { display: inline-block; width: 120px; height: 8px; border-radius: 2px;
          background: linear-gradient(to right, var(--neg), var(--mid), var(--pos)); }
  .seg { display: inline-flex; border: 1px solid var(--border); border-radius: 7px; overflow: hidden; }
  .seg button { font: inherit; font-size: 12px; padding: 4px 11px; border: 0; cursor: pointer;
                background: transparent; color: var(--text-secondary); }
  .seg button + button { border-left: 1px solid var(--border); }
  .seg button.on { background: var(--band); color: var(--text-primary); font-weight: 600; }
  .seg button:focus-visible { outline: 2px solid var(--s1); outline-offset: -2px; }
  .plot { position: relative; }
  svg { display: block; width: 100%; height: auto; touch-action: pan-y; }
  .gridline { stroke: var(--grid); stroke-width: 1; }
  .zero { stroke: var(--baseline); stroke-width: 1; }
  .ref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; }
  .axis-label { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .note { fill: var(--muted); font-size: 11px; }
  .dlabel { fill: var(--text-secondary); font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .crosshair { stroke: var(--baseline); stroke-width: 1; opacity: 0; }
  .tooltip {
    position: absolute; pointer-events: none; opacity: 0; z-index: 2;
    background: var(--surface-1); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 12px; color: var(--text-primary);
    box-shadow: 0 2px 10px rgba(0,0,0,0.12); white-space: nowrap; transition: opacity 80ms;
  }
  .tt-t { color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .tt-row { display: flex; align-items: center; gap: 6px; font-variant-numeric: tabular-nums; }
  .tt-row b { font-weight: 650; }
  .tt-r { color: var(--text-secondary); font-variant-numeric: tabular-nums; margin-top: 2px; }
  .foot { font-size: 11.5px; color: var(--muted); line-height: 1.6; }
  @media (max-width: 820px) {
    .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .two { grid-template-columns: minmax(0, 1fr); }
    .card { padding: 16px 14px; }
  }
  @media (prefers-reduced-motion: reduce) { .tooltip { transition: none; } }
</style>
"""

BODY = """<div class="wrap">
  <header>
    <h1>夜盤收斂參數掃描</h1>
    <p>CCF 對台股掛鉤 UMC 永續的夜盤收斂交易：05:00 前兩邊進場，隔天早上出場。__NIGHTS__ 晚（__FROM__ → __TO__），
      __CELLS__ 個參數組合；永續腿用 MEXC 與 Bitget 合併後的盤口計成本，一口 CCF ≈ $__LOT__。</p>
  </header>
  <div class="stats">
    <div class="stat"><div class="v up">+__NET__</div><div class="k">基準格每筆淨利（bps），__TRADES__ 晚全部方向正確，成本 __COST__</div></div>
    <div class="stat"><div class="v">−__SAVED__</div><div class="k">合併 Bitget 盤口後每筆少付（bps，1 口）</div></div>
    <div class="stat"><div class="v">09:20–10:30</div><div class="k">出場時間的穩定區間，各點每筆淨利 +__PLAT_LO__ 到 +__PLAT_HI__</div></div>
    <div class="stat"><div class="v">+__FIXED__ / +__EXP__</div><div class="k">第 6 晚起累計（bps）：固定基準格 / 每晚滾動重選參數</div></div>
  </div>

  <section class="card">
    <h2>出場時間：每筆淨利</h2>
    <p class="sub">基準格（|訊號| &gt; 100、05:00 進場），只改出場時間。灰點是單晚，藍線是平均。08:50 還沒收斂，
      09:00 現股開盤後收斂，13:45 又跑掉；09:20–10:30 之間差不多，但同一晚換個出場時間可以差上百 bps。</p>
    <div class="bar"><div class="legend">
      <span><i class="sw" style="background:var(--s1)"></i>平均（__TRADES__ 晚）</span>
      <span><i class="dot" style="background:var(--other)"></i>單晚</span>
    </div></div>
    <div class="plot" id="pExit"><svg role="img" aria-label="各出場時間的每筆淨利"></svg><div class="tooltip"></div></div>
  </section>

  <section class="card">
    <h2>進場門檻 × 出場時間：平均每晚淨利</h2>
    <p class="sub">每格是 bps／晚（沒進場的晚上算 0），所以兼顧每筆賺多少和多常進場。框線是基準格；淡色格少於 4 筆，不列入選格。
      回看長度、參考基準、進場時間 04:00–05:00 對結果幾乎沒有影響，圖中固定。</p>
    <div class="bar"><div class="legend">
      <span><i class="ramp"></i>虧損 ← 0 → 獲利</span><span id="heatMax"></span>
    </div></div>
    <div class="plot" id="pHeat"><svg role="img" aria-label="進場門檻與出場時間的熱圖"></svg><div class="tooltip"></div></div>
  </section>

  <div class="two">
    <section class="card">
      <h2>永續腿成本：只用 MEXC vs 合併 Bitget</h2>
      <p class="sub">每邊成本（bps，含 taker 手續費），各時段盤口快照的中位數。進場時段 Bitget 幾乎沒貢獻；
        出場時段省 __XS_LO__–__XS_HI__ bps（1 口），部位愈大省愈少。只有 __BOOKDAYS__ 個早上的快照。</p>
      <div class="bar">
        <div class="seg" id="sizeSeg">
          <button data-s="1" class="on">1 口</button><button data-s="5">5 口</button><button data-s="10">10 口</button>
        </div>
        <div class="legend">
          <span><i class="sq" style="background:var(--s1)"></i>只用 MEXC</span>
          <span><i class="sq" style="background:var(--s2)"></i>MEXC + Bitget</span>
        </div>
      </div>
      <div class="plot" id="pCost"><svg role="img" aria-label="各時段的永續腿成本"></svg><div class="tooltip"></div></div>
    </section>

    <section class="card">
      <h2>挑參數會不會反而變差</h2>
      <p class="sub">第 6–14 晚的累計淨利（bps）。滾動重選：每晚用之前的晚上挑最佳格再交易；留一晚選格：用其他 13 晚挑。
        固定基準格最好，用少數幾晚挑參數等於在挑雜訊。</p>
      <div class="bar"><div class="legend">
        <span><i class="sw" style="background:var(--s1)"></i>固定基準格</span>
        <span><i class="sw" style="background:var(--s2)"></i>留一晚選格</span>
        <span><i class="sw" style="background:var(--s3)"></i>滾動重選</span>
      </div></div>
      <div class="plot" id="pSel"><svg role="img" aria-label="固定參數與重新選參數的累計淨利"></svg><div class="tooltip"></div></div>
    </section>
  </div>

  <section class="card">
    <h2>實際成交量 vs 一口的大小</h2>
    <p class="sub">MEXC + Bitget 在進場與出場時段每小時的成交金額（美元，對數刻度），10-20 起的平日。
      多數日子不到一口 CCF 的金額：盤口上看得到掛單，但照這個價格能不能成交還沒驗證。</p>
    <div class="bar"><div class="legend">
      <span><i class="dot" style="background:var(--s1)"></i>04:00–05:00（進場）</span>
      <span><i class="dot" style="background:var(--s2)"></i>09:00–10:00（出場）</span>
    </div></div>
    <div class="plot" id="pVol"><svg role="img" aria-label="進出場時段的成交金額"></svg><div class="tooltip"></div></div>
  </section>

  <p class="foot">毛利用 MEXC 的 basis 計算整條永續腿（夜盤與 Bitget 相關 0.96–0.99，Bitget 自己只有 3 晚）。
    CCF 成本用 registry 的單口過書成本，05:00 附近的深度沒量過，多口時可能低估。只有 __NIGHTS__ 晚、四週，
    結果是候選，不是結論。來源：scripts/research/tw_perp_night_grid.py。</p>
</div>
<script>
const D = __DATA__;
const NS = 'http://www.w3.org/2000/svg';
function el(p, name, attrs, style) {
  const n = document.createElementNS(NS, name);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (style) Object.assign(n.style, style);
  p.appendChild(n); return n;
}
const widthOf = node => Math.max(280, Math.round(node.getBoundingClientRect().width) || 900);
const sgn = v => v == null ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(Math.round(v));
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
  const st = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p, out = [];
  for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(Math.round(v * 1e6) / 1e6);
  return out;
}
function frame(id, H) {
  const plot = document.getElementById(id), svg = plot.querySelector('svg');
  const W = widthOf(plot);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.innerHTML = '';
  return {plot, svg, W, H, tip: plot.querySelector('.tooltip'), narrow: W < 520};
}
function yGrid(f, M, lo, hi, fmt, n) {
  for (const v of ticks(lo, hi, n || 5)) {
    const y = M.Y(v);
    el(f.svg, 'line', {x1: M.left, x2: f.W - M.right, y1: y, y2: y, class: v === 0 ? 'zero' : 'gridline'});
    el(f.svg, 'text', {x: M.left - 8, y: y + 4, 'text-anchor': 'end', class: 'axis-label'}).textContent = fmt(v);
  }
}
function showTip(f, html, x, y) {
  const r = f.plot.getBoundingClientRect(), px = x * r.width / f.W, right = px > r.width * 0.58;
  f.tip.innerHTML = html;
  f.tip.style.left = (px + (right ? -12 : 12)) + 'px';
  f.tip.style.transform = right ? 'translateX(-100%)' : 'none';
  f.tip.style.top = Math.max(0, y * r.height / f.H - 10) + 'px';
  f.tip.style.opacity = 1;
}

/* 1. net by exit time */
function chartExit() {
  const E = D.exit, f = frame('pExit', 320), n = E.labels.length;
  const M = {top: 26, right: 12, bottom: 30, left: 46};
  const IW = f.W - M.left - M.right, IH = f.H - M.top - M.bottom;
  const all = E.nights.flatMap(x => x.v).filter(v => v != null);
  let lo = Math.min(0, ...all), hi = Math.max(0, ...all);
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const step = IW / n, X = i => M.left + (i + 0.5) * step;
  M.Y = v => M.top + (1 - (v - lo) / (hi - lo)) * IH;
  const a = E.labels.indexOf('09:20'), b = E.labels.indexOf('10:30');
  el(f.svg, 'rect', {x: M.left + a * step, y: M.top, width: (b - a + 1) * step, height: IH, fill: 'var(--band)'});
  el(f.svg, 'text', {x: M.left + (a + (b - a + 1) / 2) * step, y: M.top - 9, 'text-anchor': 'middle', class: 'note'})
    .textContent = '穩定區間';
  yGrid(f, M, lo, hi, sgn);
  E.labels.forEach((l, i) => {
    if (f.narrow && i % 2) return;
    el(f.svg, 'text', {x: X(i), y: f.H - M.bottom + 17, 'text-anchor': 'middle', class: 'axis-label'}).textContent = l;
  });
  for (const nt of E.nights) nt.v.forEach((v, i) => {
    if (v != null) el(f.svg, 'circle', {cx: X(i), cy: M.Y(v), r: 3.5, fill: 'var(--other)'});
  });
  let d = '';
  E.mean.forEach((v, i) => { d += (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + M.Y(v).toFixed(1); });
  el(f.svg, 'path', {d, class: 'line', stroke: 'var(--s1)'});
  E.mean.forEach((v, i) => el(f.svg, 'circle', {cx: X(i), cy: M.Y(v), r: 4, fill: 'var(--s1)',
                                                  stroke: 'var(--surface-1)', 'stroke-width': 2}));
  for (const l of ['08:50', '09:30', '13:45']) {
    const i = E.labels.indexOf(l);
    el(f.svg, 'text', {x: X(i), y: M.Y(E.mean[i]) - 11, 'text-anchor': 'middle', class: 'dlabel'}).textContent = sgn(E.mean[i]);
  }
  const cross = el(f.svg, 'line', {y1: M.top, y2: f.H - M.bottom, class: 'crosshair'});
  E.labels.forEach((l, i) => {
    const hit = el(f.svg, 'rect', {x: M.left + i * step, y: M.top, width: step, height: IH, fill: 'transparent'});
    hit.onmousemove = () => {
      cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.style.opacity = 1;
      const vals = E.nights.map(x => x.v[i]).filter(v => v != null);
      showTip(f, `<div class="tt-t">${l} 出場 · ${vals.length} 晚</div>` +
        `<div class="tt-row">平均淨利 <b>${sgn(E.mean[i])} bps</b></div>` +
        `<div class="tt-row">中位數 <b>${sgn(E.med[i])}</b> · 最差 <b>${sgn(Math.min(...vals))}</b></div>` +
        `<div class="tt-r">毛利 ${sgn(E.gross[i])} − 成本 ${Math.round(E.cost[i])}</div>`, X(i), M.Y(E.mean[i]));
    };
  });
  f.svg.onmouseleave = () => { cross.style.opacity = 0; f.tip.style.opacity = 0; };
}

/* 2. threshold x exit heatmap */
function chartHeat() {
  const H0 = D.heat, f = frame('pHeat', 270), rows = H0.k.length, cols = H0.exits.length;
  const M = {top: 6, right: 12, bottom: 30, left: 56};
  const IW = f.W - M.left - M.right, IH = f.H - M.top - M.bottom, cw = IW / cols, rh = IH / rows;
  const max = Math.max(...H0.per_night.flat().filter(v => v != null).map(Math.abs));
  document.getElementById('heatMax').textContent = `色階 ±${Math.round(max)} bps／晚`;
  H0.k.forEach((k, r) => {
    el(f.svg, 'text', {x: M.left - 8, y: M.top + (r + 0.5) * rh + 4, 'text-anchor': 'end', class: 'axis-label'})
      .textContent = '> ' + k;
    H0.exits.forEach((x, c) => {
      const v = H0.per_night[r][c], tr = H0.trades[r][c];
      const p = v == null ? 0 : Math.round(Math.abs(v) / max * 100);
      const fill = v == null ? 'var(--band)'
        : `color-mix(in oklab, var(${v >= 0 ? '--pos' : '--neg'}) ${p}%, var(--mid))`;
      const cx = M.left + c * cw, cy = M.top + r * rh;
      const cell = el(f.svg, 'rect', {x: cx + 1, y: cy + 1, width: Math.max(1, cw - 2), height: Math.max(1, rh - 2), rx: 2},
                      {fill, opacity: (tr || 0) < 4 ? 0.4 : 1});
      cell.onmousemove = () => showTip(f, `<div class="tt-t">|訊號| &gt; ${k} · ${x} 出場</div>` +
        `<div class="tt-row">每晚 <b>${sgn(v)} bps</b></div>` +
        `<div class="tt-row">每筆 <b>${sgn(H0.net[r][c])}</b> · ${tr || 0} 筆</div>` +
        `<div class="tt-r">最差一筆 ${sgn(H0.worst[r][c])}${(tr || 0) < 4 ? ' · 少於 4 筆' : ''}</div>`,
        cx + cw / 2, cy + rh / 2);
    });
  });
  const [br, bc] = H0.base;
  el(f.svg, 'rect', {x: M.left + bc * cw + 0.5, y: M.top + br * rh + 0.5, width: cw - 1, height: rh - 1, rx: 2,
                     fill: 'none', stroke: 'var(--text-primary)', 'stroke-width': 1.5});
  H0.exits.forEach((x, c) => {
    if (f.narrow && c % 2) return;
    el(f.svg, 'text', {x: M.left + (c + 0.5) * cw, y: f.H - M.bottom + 17, 'text-anchor': 'middle', class: 'axis-label'})
      .textContent = x;
  });
  f.svg.onmouseleave = () => { f.tip.style.opacity = 0; };
}

/* 3. perp leg cost by window */
let costSize = '1';
function barPath(x, y, w, h, r) {
  r = Math.min(r, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}
function chartCost() {
  const C = D.costs, f = frame('pCost', 270), v = C.v[costSize];
  const M = {top: 24, right: 8, bottom: 34, left: 38};
  const IW = f.W - M.left - M.right, IH = f.H - M.top - M.bottom;
  const hi = Math.max(...Object.values(C.v).flatMap(s => [...s['mexc'], ...s['mexc+bitget']])) * 1.1;
  M.Y = y => M.top + (1 - y / hi) * IH;
  yGrid(f, M, 0, hi, x => Math.round(x), 4);
  const g = C.windows.length, gw = IW / g, bw = Math.min(26, (gw - 14) / 2);
  C.windows.forEach((w, i) => {
    const cx = M.left + (i + 0.5) * gw;
    [['mexc', 'var(--s1)', cx - bw - 1], ['mexc+bitget', 'var(--s2)', cx + 1]].forEach(([bk, color, x]) => {
      const val = v[bk][i];
      el(f.svg, 'path', {d: barPath(x, M.Y(val), bw, M.Y(0) - M.Y(val), 4), fill: color});
    });
    const saved = v['mexc'][i] - v['mexc+bitget'][i];
    el(f.svg, 'text', {x: cx, y: M.Y(Math.max(v['mexc'][i], v['mexc+bitget'][i])) - 7, 'text-anchor': 'middle', class: 'note'})
      .textContent = saved >= 0.05 ? '省 ' + saved.toFixed(1) : '≈';
    const lab = el(f.svg, 'text', {x: cx, y: f.H - M.bottom + 16, 'text-anchor': 'middle', class: 'axis-label'});
    const parts = w.split(' ');
    lab.textContent = parts[0];
    if (parts[1]) el(f.svg, 'text', {x: cx, y: f.H - M.bottom + 29, 'text-anchor': 'middle', class: 'axis-label'}).textContent = parts[1];
    const hit = el(f.svg, 'rect', {x: cx - gw / 2, y: M.top, width: gw, height: IH, fill: 'transparent'});
    hit.onmousemove = () => showTip(f, `<div class="tt-t">${w.replace(' ', ' · ')} · ${costSize} 口</div>` +
      `<div class="tt-row"><i class="sq" style="background:var(--s1)"></i>只用 MEXC <b>${v['mexc'][i].toFixed(1)}</b></div>` +
      `<div class="tt-row"><i class="sq" style="background:var(--s2)"></i>MEXC + Bitget <b>${v['mexc+bitget'][i].toFixed(1)}</b></div>` +
      `<div class="tt-r">只用 Bitget ${v['bitget'][i].toFixed(1)} · ${C.rounds[i]} 次快照、${C.days[i]} 天</div>`,
      cx, M.Y(v['mexc'][i]));
  });
  f.svg.onmouseleave = () => { f.tip.style.opacity = 0; };
}
document.querySelectorAll('#sizeSeg button').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#sizeSeg button').forEach(x => x.classList.toggle('on', x === btn));
  costSize = btn.dataset.s; chartCost();
}));

/* 4. selection scored out of sample */
function chartSel() {
  const S = D.sel, f = frame('pSel', 270), n = S.labels.length;
  const cum = S.series.map(s => { let c = 0; return s.v.map(v => (c += v || 0)); });
  const M = {top: 14, right: f.narrow ? 12 : 64, bottom: 30, left: 44};
  const IW = f.W - M.left - M.right, IH = f.H - M.top - M.bottom;
  let lo = Math.min(0, ...cum.flat()), hi = Math.max(0, ...cum.flat());
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const X = i => M.left + i / (n - 1) * IW;
  M.Y = v => M.top + (1 - (v - lo) / (hi - lo)) * IH;
  yGrid(f, M, lo, hi, sgn, 4);
  S.labels.forEach((l, i) => {
    if (i % (f.narrow ? 3 : 2)) return;
    el(f.svg, 'text', {x: X(i), y: f.H - M.bottom + 17, 'text-anchor': 'middle', class: 'axis-label'}).textContent = l.split('→')[1];
  });
  S.series.forEach((s, k) => {
    let d = '';
    cum[k].forEach((v, i) => { d += (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + M.Y(v).toFixed(1); });
    el(f.svg, 'path', {d, class: 'line', stroke: s.color});
    cum[k].forEach((v, i) => el(f.svg, 'circle', {cx: X(i), cy: M.Y(v), r: 3.5, fill: s.color,
                                                   stroke: 'var(--surface-1)', 'stroke-width': 1.5}));
  });
  if (!f.narrow) {
    const ends = S.series.map((s, k) => ({k, y: M.Y(cum[k][n - 1])})).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 14);
    for (const e of ends) el(f.svg, 'text', {x: X(n - 1) + 8, y: e.y + 4, class: 'dlabel'}).textContent = sgn(cum[e.k][n - 1]);
  }
  const cross = el(f.svg, 'line', {y1: M.top, y2: f.H - M.bottom, class: 'crosshair'});
  f.svg.onmousemove = ev => {
    const r = f.svg.getBoundingClientRect(), sx = (ev.clientX - r.left) * f.W / r.width;
    const i = Math.max(0, Math.min(n - 1, Math.round((sx - M.left) / IW * (n - 1))));
    cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.style.opacity = 1;
    showTip(f, `<div class="tt-t">${S.labels[i]}（當晚 / 累計）</div>` + S.series.map((s, k) =>
      `<div class="tt-row"><i class="sw" style="background:${s.color}"></i>${s.name} <b>${sgn(s.v[i])}</b> / ${sgn(cum[k][i])}</div>`).join(''),
      X(i), M.Y(Math.max(...cum.map(c => c[i]))));
  };
  f.svg.onmouseleave = () => { cross.style.opacity = 0; f.tip.style.opacity = 0; };
}

/* 5. traded notional vs the lot */
function chartVol() {
  const V = D.vol, f = frame('pVol', 260), dates = V.entry.dates, n = dates.length, lot = D.stats.lot_usd;
  const M = {top: 14, right: f.narrow ? 12 : 70, bottom: 30, left: 50};
  const IW = f.W - M.left - M.right, IH = f.H - M.top - M.bottom;
  const vals = [...V.entry.total, ...V.exit.total, lot, lot * 10].filter(v => v > 0);
  const l0 = Math.floor(Math.log10(Math.min(...vals))), l1 = Math.ceil(Math.log10(Math.max(...vals)));
  const X = i => M.left + (i + 0.5) * IW / n;
  M.Y = v => M.top + (1 - (Math.log10(Math.max(v, 1)) - l0) / (l1 - l0)) * IH;
  const money = v => v >= 1e6 ? '$' + v / 1e6 + 'M' : v >= 1e3 ? '$' + v / 1e3 + 'k' : '$' + v;
  for (let e = l0; e <= l1; e++) {
    const y = M.Y(Math.pow(10, e));
    el(f.svg, 'line', {x1: M.left, x2: f.W - M.right, y1: y, y2: y, class: 'gridline'});
    el(f.svg, 'text', {x: M.left - 8, y: y + 4, 'text-anchor': 'end', class: 'axis-label'}).textContent = money(Math.pow(10, e));
  }
  for (const [v, label] of [[lot, '1 口'], [lot * 10, '10 口']]) {
    el(f.svg, 'line', {x1: M.left, x2: f.W - M.right, y1: M.Y(v), y2: M.Y(v), class: 'ref'});
    el(f.svg, 'text', {x: f.narrow ? f.W - M.right : f.W - M.right + 6, y: M.Y(v) + (f.narrow ? -5 : 4),
                       'text-anchor': f.narrow ? 'end' : 'start', class: 'note'}).textContent = label;
  }
  dates.forEach((d, i) => {
    if (f.narrow && i % 2) return;
    el(f.svg, 'text', {x: X(i), y: f.H - M.bottom + 17, 'text-anchor': 'middle', class: 'axis-label'}).textContent = d;
  });
  [[V.entry, 'var(--s1)'], [V.exit, 'var(--s2)']].forEach(([s, color]) => {
    let d = '';
    s.total.forEach((v, i) => { d += (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + M.Y(v).toFixed(1); });
    el(f.svg, 'path', {d, class: 'line', stroke: color, 'stroke-width': 1.5, opacity: 0.6});
    s.total.forEach((v, i) => el(f.svg, 'circle', {cx: X(i), cy: M.Y(v), r: 4.5, fill: color,
                                                    stroke: 'var(--surface-1)', 'stroke-width': 2}));
  });
  const fmt = v => '$' + Math.round(v).toLocaleString('en-US');
  dates.forEach((d, i) => {
    const hit = el(f.svg, 'rect', {x: X(i) - IW / n / 2, y: M.top, width: IW / n, height: IH, fill: 'transparent'});
    hit.onmousemove = () => showTip(f, `<div class="tt-t">${d}</div>` +
      `<div class="tt-row"><i class="dot" style="background:var(--s1)"></i>04–05 <b>${fmt(V.entry.total[i])}</b></div>` +
      `<div class="tt-r">MEXC ${fmt(V.entry.mexc[i])} · Bitget ${fmt(V.entry.bitget[i])}</div>` +
      `<div class="tt-row"><i class="dot" style="background:var(--s2)"></i>09–10 <b>${fmt(V.exit.total[i])}</b></div>` +
      `<div class="tt-r">MEXC ${fmt(V.exit.mexc[i])} · Bitget ${fmt(V.exit.bitget[i])}</div>`,
      X(i), M.Y(Math.max(V.entry.total[i], V.exit.total[i])));
  });
  f.svg.onmouseleave = () => { f.tip.style.opacity = 0; };
}

function renderAll() { chartExit(); chartHeat(); chartCost(); chartSel(); chartVol(); }
let rz, lastW = 0;
const wrap = document.querySelector('.wrap');
new ResizeObserver(() => {
  const w = widthOf(wrap);
  if (w === lastW) return;
  lastW = w; clearTimeout(rz); rz = setTimeout(renderAll, 60);
}).observe(wrap);
renderAll();
</script>
"""

LOCAL_SHELL = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
__HEAD__</head>
<body>
__BODY__</body>
</html>
"""


def render(data: dict) -> tuple[str, str]:
    s = data["stats"]
    body = (BODY
            .replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
            .replace("__NIGHTS__", str(s["nights"])).replace("__FROM__", s["from"]).replace("__TO__", s["to"])
            .replace("__CELLS__", f"{s['cells']:,}").replace("__LOT__", f"{s['lot_usd']:,.0f}")
            .replace("__NET__", f"{s['net']:.0f}").replace("__TRADES__", str(s["trades"]))
            .replace("__COST__", f"{s['cost']:.0f}").replace("__SAVED__", f"{s['saved']:.1f}")
            .replace("__FIXED__", f"{s['fixed_sum']:.0f}").replace("__EXP__", f"{s['exp_sum']:.0f}")
            .replace("__BOOKDAYS__", str(s["book_days"]))
            .replace("__PLAT_LO__", f"{s['plateau'][0]:.0f}").replace("__PLAT_HI__", f"{s['plateau'][1]:.0f}")
            .replace("__XS_LO__", f"{s['exit_saved'][0]:.1f}").replace("__XS_HI__", f"{s['exit_saved'][1]:.1f}"))
    local = LOCAL_SHELL.replace("__HEAD__", HEAD.replace("__META__\n", "")).replace("__BODY__", body)
    artifact = HEAD.replace("__META__", '<meta name="claude:viewport-fit-sides" content="cover">') + body
    return local, artifact


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifact", type=Path, default=None, help="also write the skeleton-free page here")
    args = ap.parse_args(argv)
    data = payload()
    local, artifact = render(data)
    out = T.OUT / "night_grid_chart.html"
    out.write_text(local, encoding="utf-8")
    if args.artifact:
        args.artifact.write_text(artifact, encoding="utf-8")
    s = data["stats"]
    print(f"nights={s['nights']} base net={s['net']} saved={s['saved']} fixed/exp={s['fixed_sum']}/{s['exp_sum']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
