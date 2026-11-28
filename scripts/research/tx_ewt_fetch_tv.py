"""Fetch EWT and TSM 1-minute bars from tvdatafeed for the TX-vs-EWT stage 0.

tvdatafeed's anonymous endpoint serves ~5.3k 1m bars, about 14 US sessions,
so this is a screen's worth of history, not a study's. Stage 1 would take the
full year from IBKR. Stamps arrive tz-naive on Taipei wall clock (see
scripts/ingest/tv_bars.py), so they are localized, not converted. Every write
append-merges with what is already on disk.

    python scripts/research/tx_ewt_fetch_tv.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from tvDatafeed import Interval, TvDatafeed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.barsio import normalize_ohlcv_frame, write_bars_csv  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

TARGETS = [("AMEX", "EWT", "ewt"), ("NYSE", "TSM", "tsm")]
OUT_DIR = paths.REPO_ROOT / "data" / "bars" / "tv"


def main() -> int:
    logging.disable(logging.WARNING)
    tv = TvDatafeed()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for exchange, symbol, stem in TARGETS:
        raw = tv.get_hist(
            symbol=symbol, exchange=exchange,
            interval=Interval.in_1_minute, n_bars=20_000,
        )
        if raw is None or raw.empty:
            raise RuntimeError(f"tvdatafeed returned nothing for {exchange}:{symbol}")
        frame = raw.reset_index().rename(columns={"datetime": "timestamp"})
        frame["timestamp"] = pd.to_datetime(frame["timestamp"]).dt.tz_localize(TAIPEI_TZ)
        frame = normalize_ohlcv_frame(frame)
        out = OUT_DIR / f"{stem}_1m.csv"
        merged = write_bars_csv(frame, out, f"{exchange}:{symbol}")
        print(
            f"{exchange}:{symbol}: fetched {len(frame):,} bars "
            f"{frame['timestamp'].min()} .. {frame['timestamp'].max()}; "
            f"{out.name} now {len(merged):,} bars"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
