"""UMC's overnight session (IBKR exchange OVERNIGHT) as 1-minute bars.

WHY A SEPARATE FILE. The overnight session -- 20:00-03:50 New York, which is
08:00-15:50 Taipei in EDT and 09:00-16:50 in EST -- is a different venue from
the NYSE RTH series in ``data/bars/nyse/umc_1m.csv``: IBKR's own overnight book
plus outside liquidity providers, quoted and printed separately from SMART. It
is also the only UMC price that exists while TAIFEX's day session trades. A
spread built on it is a new series, and merging it into the RTH file would
splice two venues into one history the existing runs were fitted on. So it
lives in its own directory and nothing in the core pipeline reads it.

Two series, two files, because they are two price definitions:

    TRADES   last-sale OHLCV. A minute with no print is simply absent.
    BID_ASK  IBKR's bid/ask bars: open = time-averaged bid, high = highest
             ask, low = lowest bid, close = time-averaged ask. Stored under
             those names, not as OHLC, so no reader mistakes them for prices.

PACING. Same account-wide budget as ``ibkr_umc.py`` and the same refusal to
start while Project Lux is quoting. IBKR counts a BID_ASK request as two, so
those are spaced twice as far apart.

    python scripts/ingest/ibkr_umc_overnight.py --since 2025-12-28
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest.ibkr_umc import (  # noqa: E402
    DEFAULT_HOST,
    DEFAULT_PORT,
    LUX_STORE,
    format_timestamps,
    live_run_active,
)
from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

TRADES_1M = paths.UMC_OVN_TRADES_1M
BIDASK_1M = paths.UMC_OVN_BIDASK_1M

TRADES_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "trade_count"]
BIDASK_COLUMNS = ["timestamp", "avg_bid", "max_ask", "min_bid", "avg_ask"]

DEFAULT_CLIENT_ID = 17312  # not Lux's 17002, not ibkr_umc's 17311
SECONDS_TRADES = 11.0
SECONDS_BIDASK = 22.0
CHUNK = "1 W"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", required=True, help="Taipei date to page back to")
    parser.add_argument("--what", choices=["TRADES", "BID_ASK", "both"], default="both")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--lux-store", type=Path, default=LUX_STORE)
    return parser.parse_args(argv)


def to_frame(bars, what: str) -> pd.DataFrame:
    stamps = pd.to_datetime([b.date for b in bars], utc=True).tz_convert(TAIPEI_TZ)
    if what == "TRADES":
        return pd.DataFrame(
            {
                "timestamp": stamps,
                "open": [float(b.open) for b in bars],
                "high": [float(b.high) for b in bars],
                "low": [float(b.low) for b in bars],
                "close": [float(b.close) for b in bars],
                "volume": [float(b.volume) for b in bars],
                "trade_count": [int(b.barCount) for b in bars],
            }
        )
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "avg_bid": [float(b.open) for b in bars],
            "max_ask": [float(b.high) for b in bars],
            "min_bid": [float(b.low) for b in bars],
            "avg_ask": [float(b.close) for b in bars],
        }
    )


def page_back(ib, contract, what: str, since: pd.Timestamp) -> pd.DataFrame:
    pause = SECONDS_TRADES if what == "TRADES" else SECONDS_BIDASK
    pieces: list[pd.DataFrame] = []
    end = ""
    for i in range(200):
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end,
            durationStr=CHUNK,
            barSizeSetting="1 min",
            whatToShow=what,
            useRTH=False,
            # Epoch seconds: any other format returns the Gateway login
            # screen's timezone, which would silently redefine every bar.
            formatDate=2,
            timeout=120,
        )
        if not bars:
            print(f"  {what} chunk {i + 1}: empty, feed exhausted", flush=True)
            break
        frame = to_frame(bars, what)
        pieces.append(frame)
        first = frame["timestamp"].min()
        print(f"  {what} chunk {i + 1}: {len(frame):,} bars back to {first}", flush=True)
        if first <= since:
            break
        end = first.tz_convert("UTC").strftime("%Y%m%d-%H:%M:%S")
        time.sleep(pause)
    if not pieces:
        raise RuntimeError(f"IBKR returned no {what} bars")
    out = pd.concat(pieces, ignore_index=True)
    out = out[out["timestamp"] >= since]
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    return out.sort_values("timestamp").reset_index(drop=True)


def merge_write(fresh: pd.DataFrame, path: Path, columns: list[str]) -> None:
    fresh = fresh[columns].copy()
    fresh["timestamp"] = format_timestamps(fresh["timestamp"])
    out = fresh
    if path.exists():
        existing = pd.read_csv(path)
        out = pd.concat([existing, fresh], ignore_index=True)
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
        order = pd.to_datetime(out["timestamp"], utc=True, format="mixed")
        out = out.iloc[order.argsort().to_numpy()].reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Wrote {len(out):,} rows to {path} ({out['timestamp'].iloc[0]} -> {out['timestamp'].iloc[-1]})")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    active = live_run_active(args.lux_store)
    if active and not args.force:
        print(f"ERROR: Project Lux is trading right now -- {active}.", file=sys.stderr)
        return 1
    since = pd.Timestamp(args.since, tz=TAIPEI_TZ)

    from ib_async import IB, Stock

    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=30)
    try:
        contract = Stock("UMC", "OVERNIGHT", "USD", primaryExchange="NYSE")
        ib.qualifyContracts(contract)
        print(f"Contract: {contract}", flush=True)
        whats = ["TRADES", "BID_ASK"] if args.what == "both" else [args.what]
        for what in whats:
            fresh = page_back(ib, contract, what, since)
            print(f"{what}: {len(fresh):,} bars {fresh['timestamp'].min()} -> {fresh['timestamp'].max()}")
            if what == "TRADES":
                merge_write(fresh, TRADES_1M, TRADES_COLUMNS)
            else:
                merge_write(fresh, BIDASK_1M, BIDASK_COLUMNS)
            time.sleep(SECONDS_BIDASK)
    finally:
        ib.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
