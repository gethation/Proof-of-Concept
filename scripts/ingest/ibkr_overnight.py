"""Any ADR on IBKR's overnight venue (exchange OVERNIGHT) as 1-minute bars.

``ibkr_umc_overnight.py`` with the symbol as an argument: the same two series
(TRADES, and BID_ASK stored as avg_bid / max_ask / min_bid / avg_ask), the
same pacing, the same refusal to start while Project Lux is quoting, written
to ``data/bars/ibkr_overnight/<symbol>_{trades,bidask}_1m.csv``.

One difference in the paging. UMC prints somewhere in every week; a thin ADR
need not, and IBKR answers a week with no prints with no bars. Stopping there
would read one quiet week as the start of the feed, so an empty chunk steps
back a week and keeps going, and only ``--max-empty`` empty chunks in a row
end the walk.

    python scripts/ingest/ibkr_overnight.py --symbol ASX --primary NYSE --since 2025-12-28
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
    live_run_active,
)
from ingest.ibkr_umc_overnight import (  # noqa: E402
    BIDASK_COLUMNS,
    CHUNK,
    SECONDS_BIDASK,
    SECONDS_TRADES,
    TRADES_COLUMNS,
    merge_write,
    to_frame,
)
from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

DEFAULT_CLIENT_ID = 17313  # not Lux's 17002, ibkr_umc's 17311 or the UMC overnight 17312


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--primary", required=True, help="primary listing, e.g. NYSE or NASDAQ")
    parser.add_argument("--since", required=True, help="Taipei date to page back to")
    parser.add_argument("--what", choices=["TRADES", "BID_ASK", "both"], default="both")
    parser.add_argument("--max-empty", type=int, default=6)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--lux-store", type=Path, default=LUX_STORE)
    return parser.parse_args(argv)


def page_back(ib, contract, what: str, since: pd.Timestamp, max_empty: int) -> pd.DataFrame:
    pause = SECONDS_TRADES if what == "TRADES" else SECONDS_BIDASK
    pieces: list[pd.DataFrame] = []
    end = pd.Timestamp.now(tz="UTC")
    empty_run = 0
    for i in range(200):
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end.strftime("%Y%m%d-%H:%M:%S"),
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
            empty_run += 1
            print(f"  {what} chunk {i + 1}: empty before {end} ({empty_run} in a row)", flush=True)
            if empty_run >= max_empty:
                break
            end = end - pd.Timedelta(days=7)
        else:
            empty_run = 0
            frame = to_frame(bars, what)
            pieces.append(frame)
            first = frame["timestamp"].min()
            print(f"  {what} chunk {i + 1}: {len(frame):,} bars back to {first}", flush=True)
            end = first.tz_convert("UTC")
        if end.tz_convert(TAIPEI_TZ) <= since:
            break
        time.sleep(pause)
    if not pieces:
        print(f"  {what}: IBKR returned no bars at all", flush=True)
        return pd.DataFrame()
    out = pd.concat(pieces, ignore_index=True)
    out = out[out["timestamp"] >= since]
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    return out.sort_values("timestamp").reset_index(drop=True)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    active = live_run_active(args.lux_store)
    if active and not args.force:
        print(f"ERROR: Project Lux is trading right now -- {active}.", file=sys.stderr)
        return 1
    since = pd.Timestamp(args.since, tz=TAIPEI_TZ)
    out_paths = {
        "TRADES": paths.ibkr_overnight(args.symbol, "trades"),
        "BID_ASK": paths.ibkr_overnight(args.symbol, "bidask"),
    }

    from ib_async import IB, Stock

    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=30)
    try:
        contract = Stock(args.symbol, "OVERNIGHT", "USD", primaryExchange=args.primary)
        ib.qualifyContracts(contract)
        print(f"Contract: {contract}", flush=True)
        whats = ["TRADES", "BID_ASK"] if args.what == "both" else [args.what]
        for what in whats:
            fresh = page_back(ib, contract, what, since, args.max_empty)
            if fresh.empty:
                continue
            print(f"{what}: {len(fresh):,} bars {fresh['timestamp'].min()} -> {fresh['timestamp'].max()}")
            columns = TRADES_COLUMNS if what == "TRADES" else BIDASK_COLUMNS
            merge_write(fresh, out_paths[what], columns)
            time.sleep(SECONDS_BIDASK)
    finally:
        ib.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
