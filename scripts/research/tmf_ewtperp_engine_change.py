"""What main's engine of 2026-12-22 changes in the TMF / EWT-perp study, rule by rule.

    python scripts/research/tmf_ewtperp_engine_change.py

The study on the branch tx-ewt ran on the engine of 2026-12-05. Three rules came
to main after it that can move this pair:

  roll         the book is flat where the TMF contract changes
  after close  nothing fills on the 13:45 and 05:00 rows
  holes        a hole is a session the bars lack, not a gap longer than 3.3 days

With all three undone every cell of the old grid must come back to the cent, at
all three moments of filling: that is what says the pair, its bars and its costs
came over unchanged, and that whatever moves is these rules. Then the registered
cell with one rule at a time.

And what the roll rule leaves alone: the position is closed, but the window after
a roll still averages the old contract's level. Lux starts a window of the new
contract instead. So: how far the level jumped, and what the trades entered before
the window had turned over made.

Writes data/runs/study_tmf_ewtperp/engine_change.txt.
"""
from __future__ import annotations

import io
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths, sessions  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from tmf_ewtperp_grid import DELAYS, ENTRIES, EXITS, OUT, WINDOWS, delayed  # noqa: E402

OLD = "18ae11a:data/runs/study_tmf_ewtperp/grid.csv"  # the study's grid, on tx-ewt
OLD_MAX_GAP_DAYS = 3.3
CELL = (2000, 2.0, 0.5)
RULES = ("roll", "after close", "holes")


def run(frame, spec, params, k, rules):
    """One run, ``k`` minutes late, with only ``rules`` of the three in force."""
    f = frame.copy()
    if "roll" not in rules:
        f["tw_contract"] = f["tw_contract"].iloc[0]
    if "holes" not in rules:
        gap = np.diff(sessions.asi8_ns(pd.DatetimeIndex(f["timestamp"]))) > int(OLD_MAX_GAP_DAYS * 86400e9)
        f["sessions_missed"] = np.append(0, gap).astype(np.int64)
    kept = sessions.after_close_bars
    if "after close" not in rules:
        sessions.after_close_bars = lambda spec, index: np.zeros(len(index), dtype=bool)
    try:
        return run_backtest(delayed(f, k), spec, params)["summary"]
    finally:
        sessions.after_close_bars = kept


def after_rolls(frame, spec) -> list[str]:
    """The level's jump at each roll, and the trades entered on a window that still holds it."""
    stamps = pd.DatetimeIndex(frame["timestamp"])
    month = frame["tw_contract"].to_numpy()
    rolls = np.flatnonzero(np.diff(month)) + 1
    spread = frame["spread"]
    # each roll sits on the break from 13:45 to 17:25: compare with that break on other days
    breaks = [g for g in np.flatnonzero(np.diff(sessions.asi8_ns(stamps)) > 3600e9) + 1 if f"{stamps[g]:%H:%M}" == "17:25"]
    jump = {g: spread[g : g + 30].median() - spread[max(g - 30, 0) : g].median() for g in {*breaks, *rolls}}
    usual = np.percentile([abs(jump[g]) for g in breaks if g not in set(rolls)], [50, 90])
    window = CELL[0]
    share = sum(min(window, len(frame) - g) for g in rolls) / len(frame)
    out = [
        "the spread's jump at each roll, 30-bar medians: "
        + ", ".join(f"{stamps[g]:%m-%d} {jump[g]:+.2f}" for g in rolls),
        f"the same break on other days: {usual[0]:.2f} at the median, {usual[1]:.2f} at the 90th percentile, either way",
        f"trades entered within {window} bars after a roll ({share:.1%} of the bars):",
    ]
    for k in DELAYS:
        t = run_backtest(delayed(frame, k), spec, Params(*CELL, funding=True))["trades"]
        at = stamps.get_indexer(pd.DatetimeIndex(t["entry_signal_ts"]))
        near = np.any([(at >= g) & (at < g + window) for g in rolls], axis=0)
        out.append(
            f"  {'next open' if k == 0 else f'+{k}m':>9}: {near.sum()} of {len(t)}, "
            f"{t.loc[near, 'net_pnl'].sum():,.0f} of {t['net_pnl'].sum():,.0f} TWD"
        )
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = get_pair("tmf_ewtperp")
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    old = pd.read_csv(io.BytesIO(subprocess.run(["git", "show", OLD], cwd=paths.REPO_ROOT, capture_output=True, check=True).stdout))
    old = old[old["variant"] == "base"].set_index(["cell", "fill"])
    label = {0: "engine", 1: "+1m", 5: "+5m"}

    worst, compared = 0.0, 0
    for w, e, x in itertools.product(WINDOWS, ENTRIES, EXITS):
        for k in DELAYS:
            was = old.loc[(f"w{w}_e{e:g}_x{x:g}", label[k])]
            now = run(frame, spec, Params(w, e, x, funding=True), k, ())
            if now["n_trades"] != was["n_trades"]:
                raise SystemExit(f"w{w} e{e:g} x{x:g} {label[k]}: {now['n_trades']} trades, the old study had {was['n_trades']}")
            worst, compared = max(worst, abs(now["net_pnl_twd"] - was["net_pnl_twd"])), compared + 1
    rows = []
    for name, rules in (("the old engine", ()), *((f"+ {r}", (r,)) for r in RULES), ("main's engine", RULES)):
        for k in DELAYS:
            s = run(frame, spec, Params(*CELL, funding=True), k, rules)
            rows.append({"rules": name, "fill": "next open" if k == 0 else label[k], "trades": s["n_trades"],
                         "net_twd": s["net_pnl_twd"], "return_pct": s["period_return"] * 100,
                         "max_dd_pct": s["max_drawdown"] * 100, "sharpe_daily": s["sharpe_daily"],
                         "rolls": s["exit_reasons"].get("roll", 0)})
    lines = [
        f"three rules undone: {compared} runs of the old grid, the worst {worst:.2g} TWD off",
        "", f"w{CELL[0]} e{CELL[1]:g} x{CELL[2]:g}, funding charged",
        pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.2f}"),
        "", *after_rolls(frame, spec),
    ]
    (OUT / "engine_change.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if worst < 0.01 else 1


if __name__ == "__main__":
    raise SystemExit(main())
