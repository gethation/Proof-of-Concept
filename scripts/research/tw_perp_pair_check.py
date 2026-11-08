"""A TAIFEX future against a thin Taiwan-linked perp: how the grid's best cells hold up.

    python scripts/research/tw_perp_pair_check.py --pair qff_twtsm_bitget [--top 8]
    python scripts/research/tw_perp_pair_check.py --pair ozf_twasx_bitget

Takes the top cells by Sharpe among those with at least 8 trades, from
data/runs/grid_<pair>/grid.csv (grid.py may pass none), and prints for each:

1. P&L by holding pattern (night -> next day session, same session, longer),
   as in umc_perp_grid_check.py.
2. Net with every fill moved 1, 5 and 15 minutes later (both legs at their
   last price), as in umc_perp_grid_check.py.
3. Net with the displacement at 1.5x and 2x. The perp's share of it comes
   from a handful of book snapshots.
4. How stale the perp's price was at each fill. These perps trade in a small
   share of minutes, and a minute without a trade carries the last price.
5. Net by half month, by exit time, for the engine's fills and 1 and 5
   minutes later.

Writes data/runs/grid_<pair>/check.txt.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from umc_perp_grid_check import delayed, pattern  # noqa: E402

DELAYS = (1, 5, 15)
COST_SCALES = (1.5, 2.0)
HALVES = ("2026-10-01", "2026-10-16", "2026-11-01", "2026-11-16")


def price_age(bars_path: Path, tz) -> pd.Series:
    """Minutes since the perp's last trade, per minute (0 = it traded that minute)."""
    bars = pd.read_csv(bars_path, parse_dates=["timestamp"]).set_index("timestamp").tz_convert(tz)
    last = pd.Series(bars.index.where(bars["volume"] > 0), index=bars.index).ffill()
    return (bars.index.to_series() - last).dt.total_seconds() / 60


def by_half_month(trades: pd.DataFrame) -> pd.Series:
    tz = trades["exit_ts"].dt.tz
    edges = [pd.Timestamp(d, tz=tz) for d in HALVES]
    labels = [f"{a[5:]}..{(pd.Timestamp(b) - pd.Timedelta(days=1)):%m-%d}" for a, b in zip(HALVES, HALVES[1:])]
    half = pd.cut(trades["exit_ts"], edges, labels=labels, right=False)
    return trades.groupby(half, observed=False)["net_pnl"].sum()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args(argv)
    spec = get_pair(args.pair)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    run = paths.run_dir(f"grid_{spec.name}")
    grid = pd.read_csv(run / "grid.csv")
    top = grid[grid["n_trades"] >= 8].sort_values("sharpe_session", ascending=False).head(args.top)
    age = price_age(spec.overseas_bars, frame["timestamp"].dt.tz)
    lines = []

    def emit(title: str, obj) -> None:
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    emit("share of frame minutes in which the perp traded", f"{(age.reindex(frame['timestamp']) == 0).mean():.0%}")
    rows, by_pattern, halves = [], [], []
    for _, c in top.iterrows():
        p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
        cell = f"w{p.window} e{p.entry_z:g} x{p.exit_z:g}"
        base = run_backtest(frame, spec, p)
        t = base["trades"].copy()
        t["pattern"] = pattern(t)
        g = t.groupby("pattern")["net_pnl"].agg(["size", "sum"])
        g.insert(0, "cell", cell)
        by_pattern.append(g)
        entry_age = age.reindex(t["entry_ts"]).to_numpy()
        exit_age = age.reindex(t["exit_ts"]).to_numpy()
        ages = pd.Series(list(entry_age) + list(exit_age))
        stale = (entry_age > 0) | (exit_age > 0)
        row = {"cell": cell, "trades": len(t), "sharpe": base["summary"]["sharpe_session"],
               "net_engine": t["net_pnl"].sum(), "gross": t["gross_pnl"].sum(),
               "stale_fills": f"{(ages > 0).sum()}/{len(ages)}", "median_age_min": ages.median(),
               "net_both_fresh": t.loc[~stale, "net_pnl"].sum(), "net_stale": t.loc[stale, "net_pnl"].sum()}
        h = {"cell": cell, "fills": "engine", **by_half_month(t).to_dict()}
        halves.append(h)
        for k in DELAYS:
            r = run_backtest(delayed(frame, k), spec, p)
            row[f"net_fill+{k}m"] = r["summary"].get("net_pnl_twd", 0.0)
            if k in (1, 5) and len(r["trades"]):
                halves.append({"cell": cell, "fills": f"+{k}m", **by_half_month(r["trades"]).to_dict()})
        for s in COST_SCALES:
            reg = tuple(dataclasses.replace(r, displacement=r.displacement * s) for r in spec.regimes)
            row[f"net_cost_x{s:g}"] = run_backtest(frame, dataclasses.replace(spec, regimes=reg), p)["summary"].get(
                "net_pnl_twd", 0.0)
        rows.append(row)
    emit(f"{spec.name}: top {args.top} cells by Sharpe (>= 8 trades), "
         f"{frame['timestamp'].iloc[0]:%Y-%m-%d %H:%M} .. {frame['timestamp'].iloc[-1]:%Y-%m-%d %H:%M}",
         pd.DataFrame(rows).set_index("cell").round(1).T)
    emit("net TWD by holding pattern", pd.concat(by_pattern).round(0))
    emit("net TWD by half month (exit time)", pd.DataFrame(halves).set_index(["cell", "fills"]).round(0))
    emit("whole grid: share of cells net positive, summed net (TWD)",
         f"{(grid['net_pnl_twd'] > 0).mean():.0%} of {len(grid)}; {grid['net_pnl_twd'].sum():,.0f}")
    (run / "check.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
