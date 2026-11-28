"""Question 3 of docs/ewtperp_venues_plan.md: TMF vs each shortlisted venue's perp.

    python scripts/research/ewtperp_venues_grid.py

For each venue pair (tmf_ewtperp_bitget / _deepcoin / _mexc) the 18 cells run
at +1 and +5 minute fills (close-based; these venues' kline opens are the
previous close), funding charged from what the venue serves. Binance
(tmf_ewtperp) runs on exactly the same minutes, at its registered crossing
(12.0 bps, an earlier Saturday walk) and at the walk taken with the other
venues (16.1 bps, x1.336), so a difference is the venue, not the window.
Writes data/runs/study_ewtperp_venues/grid.csv and grid.txt.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from tmf_ewtperp_grid import ENTRIES, EXITS, WINDOWS, delayed  # noqa: E402

OUT = paths.RUNS / "study_ewtperp_venues"
VENUES = ("bitget", "deepcoin", "mexc")
BINANCE_SAME_WALK = (16.08 + 0.127) / (12.0 + 0.127)


def run(frame: pd.DataFrame, spec, w: int, e: float, x: float, scale: float = 1.0) -> dict:
    r = run_backtest(frame, spec, Params(w, e, x, funding=True, displacement_scale=scale))
    s = r["summary"]
    return {"trades": s.get("n_trades", 0), "net": s.get("net_pnl_twd", 0.0),
            "ret_pct": s.get("period_return", 0.0) * 100, "sharpe": s.get("sharpe_session", np.nan)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    binance = get_pair("tmf_ewtperp")
    bframe = load_spread_frame(paths.feature(binance.name, "spread_1m"), binance)
    rows = []
    for venue in VENUES:
        spec = get_pair(f"tmf_ewtperp_{venue}")
        vframe = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
        lo, hi = vframe["timestamp"].iloc[0], vframe["timestamp"].iloc[-1]
        bslice = bframe[(bframe["timestamp"] >= lo) & (bframe["timestamp"] <= hi)].reset_index(drop=True)
        days = (hi - lo).total_seconds() / 86400
        print(f"{venue}: {len(vframe):,} bars {lo} .. {hi} ({days:.0f} days); Binance same minutes {len(bslice):,}", flush=True)
        legs = {
            f"{venue}": (vframe, spec, 1.0),
            "binance_registered_walk": (bslice, binance, 1.0),
            "binance_same_day_walk": (bslice, binance, BINANCE_SAME_WALK),
        }
        if venue == "deepcoin":
            legs["deepcoin_fee_15bps"] = (vframe, replace(spec, overseas_fee_bps=15.0), 1.0)
        for k in (1, 5):
            dframes = {name: delayed(fr, k) for name, (fr, _, _) in legs.items()}
            for w in WINDOWS:
                for e in ENTRIES:
                    for x in EXITS:
                        for name, (_, sp, scale) in legs.items():
                            rows.append({"venue": venue, "days": round(days), "leg": name, "fill": f"+{k}m",
                                         "cell": f"w{w}_e{e:g}_x{x:g}", **run(dframes[name], sp, w, e, x, scale)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "grid.csv", index=False)
    summ = res.groupby(["venue", "days", "leg", "fill"]).agg(
        cells_positive=("net", lambda s: int((s > 0).sum())), best_net=("net", "max"),
        median_net=("net", "median"), best_ret_pct=("ret_pct", "max"), median_ret_pct=("ret_pct", "median"))
    best_cells = res.loc[res.groupby(["venue", "leg", "fill"])["net"].idxmax(), ["venue", "leg", "fill", "cell", "trades", "sharpe"]]
    top = res[res["cell"].isin(["w2000_e2_x0.5", "w2000_e1.5_x0.5", "w2000_e2.5_x0.5"])].pivot_table(
        index=["venue", "cell"], columns=["leg", "fill"], values="net").round(0)
    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.float_format", "{:,.1f}".format):
        text = ["summary over the 18 cells (net TWD; return on 900k for the venue's window)", summ.to_string(),
                "\nbest cell per leg", best_cells.to_string(index=False),
                "\nthe tmf_ewtperp top cells, net TWD", top.to_string()]
    (OUT / "grid.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
