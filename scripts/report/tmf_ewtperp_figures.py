"""Figures for reports/微台對EWT永續合約策略研究報告.md.

Plotting only; the numbers come from CSVs the study scripts already wrote:
  data/runs/study_ewtperp_venues/report_curves.csv, report_finals.csv
      (scripts/research/tmf_ewtperp_report_data.py)
  data/runs/study_tmf_ewtperp/grid.csv, monthly.csv
      (scripts/research/tmf_ewtperp_grid.py)

The ConceptProof environment has no matplotlib, so this runs under the base
Anaconda interpreter (matplotlib + Microsoft JhengHei for the Chinese labels):

    C:/Users/huang/anaconda3/python.exe scripts/report/tmf_ewtperp_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data" / "runs"
OUT = ROOT / "reports" / "figures"

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
VENUES = {  # venue: (label, colour, linestyle)
    "mexc": ("MEXC（每邊 6.9 bps）", "#2a78d6", "-"),
    "okx_rpi": ("OKX 帶 RPI 參數（12.5）", "#eb6834", "--"),
    "bitget": ("Bitget（20.0）", "#1baf7a", ":"),
    "binance": ("Binance 參考，不能空（16.6）", "#888780", (0, (4, 3))),
}
DELAYS = {0: "不延遲（下一分鐘開盤成交）", 1: "延遲 1 分鐘", 5: "延遲 5 分鐘（保守下限）"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def curves() -> None:
    c = pd.read_csv(RUNS / "study_ewtperp_venues" / "report_curves.csv", parse_dates=["date"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (k, title) in zip(axes, DELAYS.items()):
        for venue, (label, colour, ls) in VENUES.items():
            d = c[(c["venue"] == venue) & (c["delay_min"] == k)]
            ax.plot(d["date"], d["return_pct"], color=colour, linestyle=ls, linewidth=2 if venue != "binance" else 1.5,
                    solid_capstyle="round", label=label)
            ax.annotate(f"{d['return_pct'].iloc[-1]:.1f}%", (d["date"].iloc[-1], d["return_pct"].iloc[-1]),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    axes[0].set_ylabel("累積報酬率（本金 90 萬）")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.savefig(OUT / "tmf_ewtperp_curves.png")
    plt.close(fig)


def costs() -> None:
    rows = [  # label, cost per side bps, reachable by an API strategy for this user
        ("MEXC（API）", 6.9, True), ("Bybit App 含 RPI（只能手動）", 11.0, False),
        ("OKX 帶 RPI 參數（API）", 12.5, True), ("Binance（不能放空）", 16.6, False),
        ("Bitget（API）", 20.0, True), ("Bybit API（不含 RPI）", 61.4, False), ("OKX API（不帶參數）", 143.9, False),
    ]
    cap = 70
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = ["#2a78d6" if r[2] else "#b4b2a9" for r in rows][::-1]
    ax.barh(labels, [min(v, cap) for v in vals], color=cols, height=0.6)
    for i, v in enumerate(vals):
        ax.text(min(v, cap) + 1, i, f"{v:.1f}" + ("（超出圖外）" if v > cap else ""), va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, cap + 18)
    ax.set_xlabel("1 口微台（135 股 EWT）每邊成本，bps：滑價到中價 + 吃單手續費")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2a78d6", label="程式自動下單可用"),
                       Patch(color="#b4b2a9", label="程式吃不到、只能手動，或不能放空")],
              loc="upper right", frameon=False, fontsize=8.5)
    fig.savefig(OUT / "tmf_ewtperp_costs.png")
    plt.close(fig)


def grid() -> None:
    g = pd.read_csv(RUNS / "study_tmf_ewtperp" / "grid.csv")
    b = g[(g["variant"] == "base") & (g["fill"] == "+5m")].sort_values("period_return")
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    vals = b["period_return"] * 100
    ax.barh(b["cell"].str.replace("_", " "), vals, color=["#2a78d6" if v >= 0 else "#e34948" for v in vals], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + (0.4 if v >= 0 else -0.4), i, f"{v:.1f}%", va="center", ha="left" if v >= 0 else "right",
                fontsize=8, color=INK2)
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    ax.set_xlim(vals.min() - 5, vals.max() + 4)
    ax.set_xlabel("期間報酬率（2026-06-01～11-27，延遲 5 分鐘成交，Binance 價格與成本）")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    fig.savefig(OUT / "tmf_ewtperp_grid.png")
    plt.close(fig)


def walk_forward() -> None:
    m = pd.read_csv(RUNS / "study_tmf_ewtperp" / "monthly.csv")
    m = m[m["fill"] == "+5m"].set_index("cell").drop(columns="fill")
    months = list(m.columns)
    picks, nets, medians = [], [], []
    for i, mo in enumerate(months[1:], start=1):
        pick = m[months[:i]].sum(axis=1).idxmax()
        picks.append(pick)
        nets.append(m.loc[pick, mo] / 1000)
        medians.append(m[mo].median() / 1000)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = range(len(nets))
    ax.bar([i - 0.18 for i in x], nets, width=0.34, color="#2a78d6", label="前幾個月最好的參數，用在下個月")
    ax.bar([i + 0.18 for i in x], medians, width=0.34, color="#b4b2a9", label="18 組參數的中位數")
    for i, (v, p) in enumerate(zip(nets, picks)):
        ax.text(i - 0.18, v + (0.8 if v >= 0 else -0.8), f"{v:.1f}k", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=8, color=INK2)
        ax.text(i - 0.18, -14.5, p.replace("_", " "), ha="center", fontsize=7, color=MUTED)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xticks(list(x), [f"{mo[-2:]} 月" for mo in months[1:]])
    ax.set_ylim(-16, max(nets + medians) + 6)
    ax.set_ylabel("當月淨利（千元台幣）")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.savefig(OUT / "tmf_ewtperp_walkforward.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    costs()
    grid()
    walk_forward()
    print("\n".join(str(p) for p in sorted(OUT.glob("tmf_ewtperp_*.png"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
