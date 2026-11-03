"""ccf_umcperp's return on capital at a given leverage, and whether a leg survives it.

    python scripts/research/umc_perp_leverage.py [--pair ccf_umcperp] [--leverage 5]

The engine books every trade against capital_twd (2M TWD), the gross notional
of its two 1M TWD legs, i.e. 1x. Leverage L keeps the same position and posts
gross notional / L instead, so P&L is unchanged and every return is L times
larger. The position cannot grow with the capital: the perp book carries a
few thousand USD an hour, so the 1M TWD leg is already at its size.

For each cell and fill timing (the engine's own fills, then both legs filled
1 and 5 minutes later, as in umc_perp_grid_check.py) this prints the period
return on the leveraged capital, two annualisations (simple x 365/calendar days,
and compounded), the drawdown of the marked-to-market equity, and the same
without the best trade.

Leverage is posted per leg in two accounts that cannot margin each other (a
TWD futures account and a USDT perp account), so a hedged position can still
be called on the losing leg. The last table is each trade's worst move
against each leg, at bar closes, as a share of that leg's notional; a leg
posted at L has 100/L percent to lose before its margin is gone.

Writes data/runs/grid_<pair>/leverage.txt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from umc_perp_grid_check import delayed  # noqa: E402

CELLS = ((2340, 1.5, 0.5), (1950, 1.5, 0.5))  # engine top; top with 5-min-late fills
DELAYS = (0, 1, 5)


def leg_excursions(trades: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Each trade's worst bar-close move against each leg, % of that leg's entry notional."""
    frame = frame.set_index("timestamp")
    tw = frame["tw_close_filled"]
    os_twd = frame["overseas_close"] * frame["fx_close"]
    rows = []
    for _, t in trades.iterrows():
        held = slice(t["entry_ts"], t["exit_ts"])
        tw_dir, os_dir = (1, -1) if t["side"] == "short" else (-1, 1)
        ccf = tw_dir * (tw.loc[held] / t["tw_entry"] - 1) * 100
        perp = os_dir * (os_twd.loc[held] / (t["os_entry"] * t["fx_entry"]) - 1) * 100
        rows.append({"entry": t["entry_ts"].strftime("%m-%d %H:%M"), "side": t["side"],
                     "hours": (t["exit_ts"] - t["entry_ts"]).total_seconds() / 3600,
                     "ccf_worst_pct": min(ccf.min(), 0.0), "perp_worst_pct": min(perp.min(), 0.0),
                     "net_pnl": t["net_pnl"]})
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", default="ccf_umcperp")
    ap.add_argument("--leverage", type=float, default=5.0)
    args = ap.parse_args(argv)
    spec = get_pair(args.pair)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    capital = 2 * spec.leg_notional_twd / args.leverage
    lines = []

    def emit(title: str, obj) -> None:
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    rows, excursions = [], []
    for w, e, x in CELLS:
        p = Params(w, e, x)
        for k in DELAYS:
            r = run_backtest(delayed(frame, k) if k else frame, spec, p)
            sm, t = r["summary"], r["trades"]
            days = sm["period_days"]
            net = sm["net_pnl_twd"]
            equity = r["equity"]["equity"].to_numpy() - spec.capital_twd + capital
            dd = float(((equity - np.maximum.accumulate(equity)) / np.maximum.accumulate(equity)).min())
            ret = net / capital
            ret_ex = (net - t["net_pnl"].max()) / capital
            scale = 365 / days
            rows.append({"cell": f"w{w} e{e:g} x{x:g}", "fills": "engine" if k == 0 else f"+{k}m",
                         "trades": len(t), "days": days, "net_twd": net,
                         "period_return_pct": ret * 100, "annual_simple_pct": ret * scale * 100,
                         "annual_compound_pct": ((1 + ret) ** scale - 1) * 100,
                         "max_drawdown_pct": dd * 100,
                         "best_trade_twd": t["net_pnl"].max(),
                         "annual_simple_ex_best_pct": ret_ex * scale * 100})
            if k == 0:
                ex = leg_excursions(t, frame)
                ex.insert(0, "cell", f"w{w} e{e:g} x{x:g}")
                excursions.append(ex)
    out = pd.DataFrame(rows).set_index(["cell", "fills"])
    emit(f"{spec.name} at {args.leverage:g}x: capital {capital:,.0f} TWD for two "
         f"{spec.leg_notional_twd:,.0f} TWD legs; period {frame["timestamp"].iloc[0]:%Y-%m-%d} -> {frame["timestamp"].iloc[-1]:%Y-%m-%d}",
         out.round(1).T)
    ex = pd.concat(excursions)
    emit(f"worst move against each leg while held (% of leg notional, bar closes); a leg at "
         f"{args.leverage:g}x has {100 / args.leverage:g}% to lose", ex.round(2).to_string(index=False))
    emit("worst leg move by cell (% of leg notional)",
         ex.groupby("cell")[["ccf_worst_pct", "perp_worst_pct"]].min().round(2))
    run = paths.run_dir(f"grid_{spec.name}")
    (run / "leverage.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
