"""The ozf_asx results as small JSON tables, for the study's dashboard.

    python scripts/research/adr_overnight_viz.py

Reads the study's own outputs (grid.csv, posthoc.json) and re-runs the cells
it draws, so every series is one the engine produced on the frame the study
used. Writes data/runs/study_adr_overnight/viz/*.json, each an array of row
objects.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params, run_backtest  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.adr_overnight import OUT, daily_equity, gap_split, load_frame  # noqa: E402

VIZ = OUT / "viz"
NAME = "ozf_asx"
BEST = Params(window=600, entry_z=2.5, exit_z=0.0)


def write(name: str, rows: list[dict]) -> None:
    VIZ.mkdir(parents=True, exist_ok=True)
    path = VIZ / f"{name}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path} ({len(rows)} rows, {path.stat().st_size / 1024:.0f} KB)")


def cell_label(p: Params) -> str:
    return f"w{p.window} e{p.entry_z:g}/x{p.exit_z:g}"


def equity_rows(frame: pd.DataFrame, spec, p: Params, series: str) -> list[dict]:
    res = run_backtest(frame, spec, p)
    d = daily_equity(res["equity"]) - spec.capital_twd
    return [
        {"day": day.strftime("%Y-%m-%d"), "series": series, "cell": cell_label(p), "cum_net": round(float(v), 0)}
        for day, v in d.items()
    ]


def main() -> int:
    spec = get_pair(NAME)
    frame = load_frame(NAME)
    grid = pd.read_csv(OUT / "grid.csv")
    grid = grid[grid["pair"] == NAME]

    # 1. cumulative net by day: every carry cell, and the best cell three ways
    rows = []
    for _, r in grid[~grid["flat"]].iterrows():
        p = Params(window=int(r["window"]), entry_z=float(r["entry_z"]), exit_z=float(r["exit_z"]))
        series = "best" if (p.window, p.entry_z, p.exit_z) == (BEST.window, BEST.entry_z, BEST.exit_z) else "carry"
        rows += equity_rows(frame, spec, p, series)
    rows += equity_rows(frame, spec, replace(BEST, session_flat=True), "flat")
    rows += equity_rows(frame, spec, replace(BEST, open_minutes=45.0, open_entry_z=99.0), "open45")
    write("equity_daily", rows)

    # 2. the grid, both halves
    keep = ["flat", "window", "entry_z", "exit_z", "n_trades", "net_pnl_twd", "sharpe_daily",
            "median_ticks", "pct_under_1_tick", "max_drawdown", "win_rate", "passes_screen"]
    g = grid[keep].copy()
    g["cell"] = [f"w{int(w)} e{e:g}/x{x:g}" for w, e, x in zip(g["window"], g["entry_z"], g["exit_z"])]
    g["mode"] = np.where(g["flat"], "flat", "carry")
    g["key"] = g["mode"] + " " + g["cell"]
    g = g.drop(columns=["flat"])
    for c in ["net_pnl_twd"]:
        g[c] = g[c].round(0)
    for c in ["sharpe_daily", "median_ticks", "pct_under_1_tick", "max_drawdown", "win_rate"]:
        g[c] = g[c].round(4)
    write("grid", g.to_dict(orient="records"))

    # 3. the best cell's trades, with each one's legs
    res = run_backtest(frame, spec, BEST)
    t = res["trades"]
    split = gap_split(frame, spec, t)
    trades = []
    for (_, a), (_, b) in zip(t.iterrows(), split.iterrows()):
        m = b["entry_minute"]
        trades.append(
            {
                "entry": a["entry_ts"].strftime("%Y-%m-%d %H:%M"),
                "exit": a["exit_ts"].strftime("%Y-%m-%d %H:%M"),
                "entry_clock": f"{int(m // 60):02d}:{int(m % 60):02d}",
                "entry_minute": int(m),
                "phase": "開盤 45 分鐘" if b["entry_phase"] == "open45" else "之後",
                "side": "做空價差" if a["side"] == "short" else "做多價差",
                "hold_hours": round(float((a["exit_ts"] - a["entry_ts"]).total_seconds() / 3600), 1),
                "net": round(float(a["net_pnl"]), 0),
                "adr_leg": round(float(b["adr_leg"]), 0),
                "tw_leg": round(float(b["tw_leg"]), 0),
                "costs": round(float(b["costs"]), 0),
                "ticks": round(float(a["ticks"]), 2),
            }
        )
    write("trades_best", trades)

    # 4. the ADR entry filled k minutes later, from posthoc.json
    post = json.loads((OUT / "posthoc.json").read_text(encoding="utf-8"))
    lag = [{"lag_minutes": 0, "net_after": round(float(t["net_pnl"].sum()), 0)}]
    lag += [{"lag_minutes": int(r["lag_bars"]), "net_after": round(float(r["net_after"]), 0)}
            for r in post["best_carry_cell"]["adr_entry_lag"]]
    write("lag", lag)

    # 5. month by month: median carry cell, the best cell, and the window's open
    by = post["by_month"]
    monthly_cells = pd.read_csv(OUT / "posthoc_monthly_all_carry_cells.csv")
    best_row = monthly_cells[(monthly_cells["window"] == BEST.window) & (monthly_cells["entry_z"] == BEST.entry_z)
                             & (monthly_cells["exit_z"] == BEST.exit_z)].iloc[0]
    months = sorted(by["median_cell_net_twd"])
    write("monthly", [
        {
            "month": m,
            "median_cell_net": by["median_cell_net_twd"][m],
            "best_cell_net": float(best_row.get(m, 0.0)),
            "open15_dev_p90": by["open15_abs_dev_w600_p90"][m],
            "open15_adr_half_pct": by["open15_adr_half_pct_median"][m],
        }
        for m in months
    ])

    # 6. the book scaled, best carry cell and its flat twin
    book = []
    for mode, p in (("carry", BEST), ("flat", replace(BEST, session_flat=True))):
        for k in (1.0, 1.5, 2.0):
            s = run_backtest(frame, spec, replace(p, displacement_scale=k))["summary"]
            book.append({"mode": mode, "book": k, "net": round(float(s.get("net_pnl_twd", 0.0)), 0),
                         "sharpe": round(float(s["sharpe_session"]), 3)})
    write("book", book)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
