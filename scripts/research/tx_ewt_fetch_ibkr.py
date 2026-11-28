"""EWT (TRADES + BID_ASK) and TSM (TRADES) 1-minute RTH bars from IBKR.

For the TX-vs-EWT study. Same paging and pacing as scripts/ingest/ibkr_umc.py
(one week of 1m bars per request, 11 s apart, epoch-second stamps), and the
same refusal to run while Project Lux is trading, because IBKR meters
historical requests per account.

BID_ASK bars are not prices: IBKR packs them as open = average bid, high = max
ask, low = min bid, close = average ask. They are stored under those names in
their own file so nothing can read them as trades.

    python scripts/research/tx_ewt_fetch_ibkr.py --weeks 49
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest.ibkr_umc import LUX_STORE, format_timestamps, live_run_active  # noqa: E402
from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

SECONDS_BETWEEN_REQUESTS = 11.0
OUT_DIR = paths.BARS / "ibkr"

# (symbol, primary exchange, what to show, file name, column names)
SERIES = [
    ("EWT", "ARCA", "TRADES", "ewt_1m.csv",
     ["open", "high", "low", "close", "volume"]),
    ("EWT", "ARCA", "BID_ASK", "ewt_1m_bidask.csv",
     ["avg_bid", "max_ask", "min_bid", "avg_ask", "volume"]),
    ("TSM", "NYSE", "TRADES", "tsm_1m.csv",
     ["open", "high", "low", "close", "volume"]),
]


def fetch_series(ib, symbol: str, primary: str, what: str, weeks: int,
                 columns: list[str]) -> pd.DataFrame:
    from ib_async import Stock

    contract = Stock(symbol, "SMART", "USD", primaryExchange=primary)
    ib.qualifyContracts(contract)
    pieces: list[pd.DataFrame] = []
    end = ""
    for i in range(weeks):
        bars = ib.reqHistoricalData(
            contract, endDateTime=end, durationStr="1 W", barSizeSetting="1 min",
            whatToShow=what, useRTH=True, formatDate=2, timeout=90,
        )
        if not bars:
            print(f"  {symbol} {what} chunk {i + 1}: empty, feed exhausted")
            break
        frame = pd.DataFrame({
            "timestamp": [b.date for b in bars],
            columns[0]: [float(b.open) for b in bars],
            columns[1]: [float(b.high) for b in bars],
            columns[2]: [float(b.low) for b in bars],
            columns[3]: [float(b.close) for b in bars],
            columns[4]: [float(b.volume) for b in bars],
        })
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
        pieces.append(frame)
        first = frame["timestamp"].min()
        print(f"  {symbol} {what} chunk {i + 1}/{weeks}: {len(frame):,} bars back to {first}",
              flush=True)
        end = first.tz_convert("UTC").strftime("%Y%m%d-%H:%M:%S")
        time.sleep(SECONDS_BETWEEN_REQUESTS)
    if not pieces:
        raise RuntimeError(f"IBKR returned no {what} bars for {symbol}")
    out = pd.concat(pieces, ignore_index=True).drop_duplicates("timestamp", keep="last")
    return out.sort_values("timestamp").reset_index(drop=True)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weeks", type=int, default=49)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4001)
    parser.add_argument("--client-id", type=int, default=17312)
    args = parser.parse_args(argv)

    active = live_run_active(LUX_STORE)
    if active:
        print(f"ERROR: Project Lux is trading right now -- {active}", file=sys.stderr)
        return 1

    from ib_async import IB

    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=30)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for symbol, primary, what, name, columns in SERIES:
            frame = fetch_series(ib, symbol, primary, what, args.weeks, columns)
            out = frame.copy()
            out["timestamp"] = format_timestamps(out["timestamp"])
            out.to_csv(OUT_DIR / name, index=False)
            print(f"{symbol} {what}: {len(frame):,} bars "
                  f"{frame['timestamp'].min()} -> {frame['timestamp'].max()} -> {name}",
                  flush=True)
    finally:
        ib.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
