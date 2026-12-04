"""Engine bars and funding for the ADR-linked UMC perps (OKX, Bybit).

    python scripts/research/umc_adr_perp_bars.py

The question (2026-11-22): can an ADR-linked UMC perp -- one unit = one NYSE
ADR = 5 shares, ~12.4 USDT -- replace the IBKR ADR as ccf_umc's overseas leg?
The 10-26 survey (docs/umc_perp_feasibility.md) said no on books; OKX listed
its contract on 11-02, after that survey, and is the one venue whose prints
are not bot flow (bingx/htx/xt trade every minute, weekends included).

Writes, with the same conventions as umc_perp_bars.py (traded minutes only,
untraded minutes carry the last price flat with zero volume):

    data/bars/umc_perp/okx_umc_1m.csv
    data/bars/umc_perp/bybit_umc_1m.csv
    data/funding/okx_umc.csv
    data/funding/bybit_umc.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import umc_perp_bars as B  # noqa: E402
from lib import paths  # noqa: E402

# venue -> (raw ohlcv key, symbol). Bybit's kline OPEN is the previous bar's
# close, not the minute's first trade, so a fill at "the next bar's open" is
# always the last print carried forward; its bars are rebuilt from Bybit's
# public trade dumps instead (ohlcv_bybittrades_1m.csv, open = first trade).
# OKX's kline open is a traded price.
LEGS = {"okx": ("okx", "UMC-USDT-SWAP"), "bybit": ("bybittrades", "UMCUSDT")}


def main() -> None:
    for venue, (key, symbol) in LEGS.items():
        B.write_bars(B.composite((key,)), B.OUT_BARS / f"{venue}_umc_1m.csv", symbol)
        d = pd.read_csv(B.T.RAW / f"funding_{venue}.csv").dropna().sort_values("ts").drop_duplicates("ts")
        out = pd.DataFrame({"timestamp": pd.to_datetime(d["ts"], unit="ms", utc=True), "funding_rate": d["rate"]})
        path = paths.FUNDING / f"{venue}_umc.csv"
        out.to_csv(path, index=False)
        print(f"{path.name}: {len(out)} settlements {out['timestamp'].iloc[0]} -> {out['timestamp'].iloc[-1]}, "
              f"mean {out['funding_rate'].mean() * 1e4:+.2f} bps, abs {out['funding_rate'].abs().mean() * 1e4:.2f}")


if __name__ == "__main__":
    main()
