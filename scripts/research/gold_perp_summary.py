"""One table over every gold_perp grid run: cost, passes, latency, break-even fee.

    python scripts/research/gold_perp_summary.py

``be_fee`` is the per-fill, per-leg fee (bps) at which a cell nets zero after
crossing and funding -- the fee level the edge can afford. Compare it with the
venue's taker (Binance 5.0, Bybit 5.5, Bitget 6.0, MEXC 4.0/2.0) and maker
(about 2) rates. Only cells with at least 15 trades are counted, so a lucky
two-trade cell cannot set the ceiling.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402

RUNS = paths.RUNS / "gold_perp"


def main() -> int:
    rows = []
    for f in sorted(RUNS.glob("grid_*.csv")):
        t = pd.read_csv(f)
        meta = json.loads((RUNS / f.name.replace("grid_", "meta_").replace(".csv", ".json")).read_text())
        fee = meta["fees_bps"]
        rt = 2 * (fee["paxg"] + fee["xaut"]) + 2 * meta["crossing"]["p50"]
        q = t[t["trades"] >= 15]
        best = t.sort_values("net", ascending=False).iloc[0]
        rows.append(
            {
                "run": f.stem.replace("grid_", ""),
                "days": round(meta["minutes"] / 1440),
                "rt_bps": round(rt, 1),
                "cells": len(t),
                "pass": int(t["pass"].sum()),
                "net>0": int((t["net"] > 0).sum()),
                "+1m>0": int((t["net_d1"] > 0).sum()),
                "+5m>0": int((t["net_d5"] > 0).sum()),
                "best_cell": f"w{best.window} e{best.entry_z:g} x{best.exit_z:g}",
                "best_ret%": round(best["ret_pct"], 2),
                "best_n": int(best["trades"]),
                "best_+5m": round(best["net_d5"]),
                "be_fee_max": round(q["be_fee_bps"].max(), 2) if len(q) else None,
                "be_fee_med": round(q["be_fee_bps"].median(), 2) if len(q) else None,
            }
        )
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    out.to_csv(RUNS / "summary.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
