"""Numbers behind the figures of reports/微台對EWT永續合約策略研究報告.md.

    python scripts/research/tmf_ewtperp_report_data.py

Runs the engine on tmf_ewtperp (Binance's EWTUSDT prices) at each API-reachable
venue's cost and writes, under data/runs/study_ewtperp_venues/:

  report_curves.csv   daily marked-to-market return on 900k capital, cell
                      w2000 e2.0 x0.5, per venue cost x fill delay (0/1/5 min)
  report_finals.csv   period return, max drawdown, trades, Sharpe per curve

Costs are the 135-EWT walks of 2026-11-28 22:13-22:14 Taipei (median of 3,
book_snapshots_api_vs_rpi_20261128.csv): average slippage to mid, plus the
venue's taker fee. They were measured once, on a Saturday evening.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import Regime, get_pair  # noqa: E402
from tmf_ewtperp_grid import delayed  # noqa: E402

OUT = paths.RUNS / "study_ewtperp_venues"
# venue: (average slippage to mid for 135 EWT, taker fee), bps
COSTS = {
    "mexc": (4.95, 2.0),
    "okx_rpi": (7.5, 5.0),
    "bitget": (14.05, 6.0),
    "binance": (11.65, 5.0),
}
CELL = (2000, 2.0, 0.5)


def main() -> int:
    spec = get_pair("tmf_ewtperp")
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    curves, finals = [], []
    for k in (0, 1, 5):
        fk = delayed(frame, k)
        for venue, (slip, fee) in COSTS.items():
            sp = replace(spec, regimes=(Regime("2000-01-01", 1.0, round((slip + 0.127) / 100, 5), 39363.0),),
                         overseas_fee_bps=fee)
            r = run_backtest(fk, sp, Params(*CELL, funding=True))
            eq = r["equity"].set_index("timestamp")["equity"]
            daily = (eq.resample("D").last().dropna() / spec.capital_twd - 1) * 100
            curves.append(pd.DataFrame({"date": daily.index.strftime("%Y-%m-%d"), "venue": venue,
                                        "delay_min": k, "return_pct": daily.round(3).to_numpy()}))
            s = r["summary"]
            finals.append({"venue": venue, "delay_min": k, "cost_per_side_bps": slip + fee,
                           "return_pct": round(daily.iloc[-1], 2), "max_dd_pct": round((daily - daily.cummax()).min(), 2),
                           "trades": s["n_trades"], "sharpe_session": round(s["sharpe_session"], 2)})
    pd.concat(curves).to_csv(OUT / "report_curves.csv", index=False)
    f = pd.DataFrame(finals)
    f.to_csv(OUT / "report_finals.csv", index=False)
    print(f.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
