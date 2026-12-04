"""Trade-level look at grid cells: where the money came from, and when.

    python scripts/research/gold_perp_cells.py --venue bybit --leg-usd 100000 --gate fees \
        --cells 10080:2.5:0,10080:3:0

For each cell: every trade (entry time, side, gross/net bps, hold, funding,
whether either leg had a zero-volume bar at the signal), net by quarter, the
share of net carried by the single best trade, and the net inside a
sub-window (default: from Binance's XAUT listing, so venues compare on the
same months).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gold_perp_cost_check import volumes  # noqa: E402
from gold_perp_grid import FEES_BPS, Cost, build_frame, crossing_bps, read_funding, run_cell  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", required=True)
    ap.add_argument("--leg-usd", type=float, default=100_000)
    ap.add_argument("--gate", choices=["book", "fees"], default="fees")
    ap.add_argument("--cells", required=True, help="window:entry:exit, comma-separated")
    ap.add_argument("--since", default="2026-03-26 22:00")
    ap.add_argument("--show-trades", action="store_true")
    a = ap.parse_args(argv)

    frame = build_frame(a.venue)
    idx = frame.index
    local = idx.tz_convert(TAIPEI_TZ)
    arrays = {k: frame[k].to_numpy(float) for k in ["p_open", "x_open", "p_close", "x_close"]}
    arrays["tradable_idx"] = np.flatnonzero(frame["tradable"].to_numpy())
    funding = {"p": read_funding(a.venue, "paxg", idx), "x": read_funding(a.venue, "xaut", idx)}
    vol = volumes(a.venue, idx)
    zero_either = ((vol["paxg"] == 0) | (vol["xaut"] == 0)).to_numpy()
    xb = crossing_bps(a.venue, int(round(a.leg_usd / 1e3)))
    fee = FEES_BPS[a.venue]
    cost = Cost(fee["paxg"], fee["xaut"], xb["p50"])
    since = pd.Timestamp(a.since, tz=TAIPEI_TZ)
    N = a.leg_usd

    for spec in a.cells.split(","):
        w, e, x = spec.split(":")
        w, e, x = int(w), float(e), float(x)
        res = {}
        for d in (0, 1, 5):
            res[d] = run_cell(frame, arrays, funding, w, e, x, cost, a.gate, N, d)
        tr = res[0].copy()
        tr["entry_ts"] = local[tr["entry_i"]]
        tr["hold_h"] = (tr["exit_i"] - tr["entry_i"]) / 60
        for c in ("gross", "fees", "cross", "funding", "net"):
            tr[c + "_bps"] = tr[c] / N * 1e4
        tr["zero_vol_signal"] = zero_either[tr["signal_i"]]
        q = tr.groupby(tr["entry_ts"].dt.to_period("Q"))["net"].agg(["count", "sum"]).round(0)
        best = tr["net"].max()
        late = tr["entry_ts"] >= since
        print(f"\n=== {a.venue} {a.gate} ${N/1e3:.0f}k  w{w} e{e} x{x}: {len(tr)} trades, "
              f"net {tr['net'].sum():+,.0f} (+1m {res[1]['net'].sum():+,.0f}, +5m {res[5]['net'].sum():+,.0f}); "
              f"best trade {best:+,.0f} = {best / tr['net'].sum():.0%} of net; "
              f"win {np.mean(tr['net'] > 0):.0%}; median hold {tr['hold_h'].median():.1f} h")
        print(f"  per trade (bps of one leg): gross {tr['gross_bps'].mean():.1f}, fees {tr['fees_bps'].mean():.1f}, "
              f"crossing {tr['cross_bps'].mean():.1f}, funding {tr['funding_bps'].mean():+.1f}, net {tr['net_bps'].mean():+.1f}")
        print(f"  since {a.since}: {int(late.sum())} trades, net {tr.loc[late, 'net'].sum():+,.0f}; "
              f"signal on a zero-volume bar: {tr['zero_vol_signal'].mean():.0%}")
        print("  by quarter: " + ", ".join(f"{p} {int(r['count'])}/{r['sum']:+,.0f}" for p, r in q.iterrows()))
        if a.show_trades:
            cols = ["entry_ts", "side", "hold_h", "gross_bps", "fees_bps", "cross_bps", "funding_bps", "net_bps", "zero_vol_signal"]
            print(tr[cols].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
