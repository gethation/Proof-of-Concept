"""Extend the NYSE UMC and FX_IDC USDTWD archives from tvdatafeed.

Merges Concept-Proof's tv_umc.py (UMC 1m) and the FX part of tv_ccf_umc.py
(USDTWD 5m/15m/1h) into one updater. CCF itself is NOT fetched here: its
canonical source is TAIFEX time-and-sales (scripts/ingest/taifex_1m.py), which
is exact where tvdatafeed is approximate.

tvdatafeed's anonymous endpoint serves a fixed ~5-6k bars per interval, so the
calendar span you get is bars x interval: UMC reaches back ~19 days at 1m, and
the FX series a few weeks to two years depending on interval. Every write
append-merges, so running this on a schedule is what keeps history that the
feed has already dropped.

Known quirks, measured in the previous system:

* UMC 1m agreement with IBKR was verified on 5,208 overlapping bars: median
  close difference 0.000, correlation 0.999989. The volume column is NOT
  trustworthy (about a tenth of IBKR's) -- prices are what the spread is built
  from, so the splice is sound; do not read volume across the seam.
* tvdatafeed returns tz-naive stamps already on Taipei wall clock (verified
  against known session hours), so they are localized, not converted.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from tvDatafeed import Interval, TvDatafeed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.barsio import normalize_ohlcv_frame, write_bars_csv  # noqa: E402
from lib.calendars import nyse_holes  # noqa: E402
from lib.timeutil import TAIPEI_TZ, read_taipei  # noqa: E402

INTERVALS = {
    "1m": Interval.in_1_minute,
    "5m": Interval.in_5_minute,
    "15m": Interval.in_15_minute,
    "1h": Interval.in_1_hour,
}

UMC_SESSION_HOURS = set(range(21, 24)) | set(range(0, 6))
FX_SESSION_HOURS = set(range(0, 24))

# (exchange, symbol, bars subdirectory, file stem, intervals,
#  n_bars per interval, expected Taipei bar-start hours - warn only)
TV_DOWNLOADS = [
    ("NYSE", "UMC", "nyse", "umc", ["1m"], {"1m": 20_000}, UMC_SESSION_HOURS),
    ("FX_IDC", "USDTWD", "fxidc", "usdtwd", ["5m", "15m", "1h"],
     {"5m": 60_000, "15m": 30_000, "1h": 10_000}, FX_SESSION_HOURS),
]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=paths.BARS)
    parser.add_argument("--max-retries", type=int, default=4)
    return parser.parse_args(argv)


def download_tv_ohlcv(
    tv: TvDatafeed,
    *,
    exchange: str,
    symbol: str,
    interval_key: str,
    n_bars: int,
    max_retries: int,
) -> pd.DataFrame:
    last_error: Exception | None = None
    frame = None
    for attempt in range(max_retries):
        try:
            frame = tv.get_hist(
                symbol=symbol,
                exchange=exchange,
                interval=INTERVALS[interval_key],
                n_bars=n_bars,
            )
            if frame is not None and not frame.empty:
                break
        except Exception as exc:  # tvdatafeed raises bare Exceptions on timeouts
            last_error = exc
        time.sleep(2**attempt)
    if frame is None or frame.empty:
        raise RuntimeError(
            f"tvdatafeed returned no rows for {exchange}:{symbol} {interval_key}"
        ) from last_error

    data = frame.sort_index().reset_index()
    data = data.rename(columns={data.columns[0]: "timestamp"})
    timestamps = pd.to_datetime(data["timestamp"])
    if timestamps.dt.tz is None:
        data["timestamp"] = timestamps.dt.tz_localize(TAIPEI_TZ)
    else:
        data["timestamp"] = timestamps.dt.tz_convert(TAIPEI_TZ)
    data = data[["timestamp", "open", "high", "low", "close", "volume"]]
    return normalize_ohlcv_frame(data)


def check_session_hours(
    frame: pd.DataFrame, expected_hours: set[int], label: str
) -> None:
    observed = set(pd.DatetimeIndex(frame["timestamp"]).hour.unique())
    unexpected = observed - expected_hours
    if unexpected:
        print(
            f"WARNING: {label} has bars outside expected session hours: "
            f"{sorted(unexpected)} (expected within {sorted(expected_hours)}); "
            "check the timezone assumption before using this file"
        )


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    tv = TvDatafeed()
    for exchange, symbol, source, stem, interval_keys, n_bars_map, hours in TV_DOWNLOADS:
        for interval_key in interval_keys:
            label = f"{exchange}:{symbol} {interval_key}"
            frame = download_tv_ohlcv(
                tv,
                exchange=exchange,
                symbol=symbol,
                interval_key=interval_key,
                n_bars=n_bars_map[interval_key],
                max_retries=args.max_retries,
            )
            check_session_hours(frame, hours, label)
            out_path = args.out_dir / source / f"{stem}_{interval_key}.csv"
            # Summarise what landed on disk, not what was fetched -- the write
            # merges with existing history, so the two differ whenever the feed
            # serves a shorter window than the archive already holds.
            written = write_bars_csv(frame, out_path, f"{exchange}:{symbol}")
            print(
                f"{label}: wrote {len(written):,} rows to {out_path}; "
                f"range {written['timestamp'].iloc[0]} -> "
                f"{written['timestamp'].iloc[-1]}"
            )
            if exchange == "NYSE":
                # From the last bar before the fetch, so that days the feed
                # dropped between two runs show as well.
                stamps = pd.DatetimeIndex(read_taipei(written["timestamp"]))
                first = max(stamps.searchsorted(frame["timestamp"].iloc[0]) - 1, 0)
                for hole in nyse_holes(stamps[first:], pd.Timestamp.now(tz=TAIPEI_TZ)).values():
                    print(f"WARNING: {label} {hole}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
