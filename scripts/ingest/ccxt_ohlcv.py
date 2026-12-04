"""Download 1-minute OHLCV from a ccxt exchange into the canonical bar file.

    python scripts/ingest/ccxt_ohlcv.py --feed okx_tsmusdtp
    python scripts/ingest/ccxt_ohlcv.py --feed bitopro_usdttwd

Ported from Concept-Proof with two changes:

* An ``okx_tsmusdtp`` feed. The OKX TSM-USDT perpetual used to be fetched by a
  one-off script with a hard-coded end date; it is the canonical US leg of the
  QFF/TSM pair, so it belongs in the same updater as everything else.
* Incremental by default. OKX's history endpoint serves 100 candles per
  request, so re-fetching the whole reference range on every scheduled run
  would cost thousands of requests for zero new rows. When the output file
  already exists, the fetch starts a --overlap-hours safety margin before its
  last row; --full restores the old fetch-everything behaviour.

The fetch window's outer bound still comes from a reference bar file (the
TAIFEX leg), because the point of these legs is to cover it. Writing to the
canonical path keeps the append-merge in the loop; history the feed no longer
serves survives on disk.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import ccxt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402
from lib.barsio import write_bars_csv  # noqa: E402

TIMEFRAME = "1m"
ONE_MINUTE_MS = 60_000


@dataclass(frozen=True)
class Feed:
    exchange: str  # a ccxt exchange class name
    symbol: str
    out: Path
    limit: int  # candles per request, per that exchange's cap
    similar: list[str] = field(default_factory=list)  # substrings for a failed lookup


FEEDS: dict[str, Feed] = {
    "okx_tsmusdtp": Feed(
        exchange="okx",
        symbol="TSM/USDT:USDT",
        out=paths.OKX_TSMUSDTP_1M,
        limit=100,
        similar=["TSM"],
    ),
    # The same instrument on Binance's USD-M book, for the qff_tsm_binance pair.
    # Two studies want it: the sigma work re-runs on this series to rule out an
    # OKX artifact, and the funding work needs a leg whose bars and whose
    # settlements come from one venue, since OKX serves only ~3 months of
    # funding while Binance reaches back to listing. Listed 2026-04-03, later
    # than the QFF range starts, so the fetch simply returns nothing before
    # that. Exchange id matches ingest/funding.py's, so the venue is one name
    # in both ingests.
    "binance_tsmusdtp": Feed(
        exchange="binance",
        symbol="TSM/USDT:USDT",
        out=paths.BINANCE_TSMUSDTP_1M,
        limit=1000,
        similar=["TSM"],
    ),
    # Binance's TradFi perps on the two US index ETFs, listed 2026-04-06, the
    # overseas legs of unf_qqq / spf_spy (TAIFEX's Nasdaq-100 and S&P 500
    # futures). Fetch with --reference data/bars/taifex/unf1_1m.csv.
    "binance_qqqusdtp": Feed(
        exchange="binance",
        symbol="QQQ/USDT:USDT",
        out=paths.BINANCE / "qqqusdtp_1m.csv",
        limit=1000,
        similar=["QQQ"],
    ),
    "binance_spyusdtp": Feed(
        exchange="binance",
        symbol="SPY/USDT:USDT",
        out=paths.BINANCE / "spyusdtp_1m.csv",
        limit=1000,
        similar=["SPY"],
    ),
    "bitopro_usdttwd": Feed(
        exchange="bitopro",
        symbol="USDT/TWD",
        out=paths.USDTTWD_1M,
        limit=1000,
        similar=["USDT", "TWD"],
    ),
}


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feed", required=True, choices=sorted(FEEDS))
    parser.add_argument(
        "--reference",
        type=Path,
        default=paths.QFF1_1M,
        help="Bar file whose timestamp range bounds the fetch window.",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--symbol", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-ms", type=int, default=30_000)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Fetch the whole reference range even when the output file exists.",
    )
    parser.add_argument(
        "--overlap-hours",
        type=float,
        default=24.0,
        help="Incremental fetches start this far before the stored last row, "
        "so a partial earlier capture is repaired rather than trusted.",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Overwrite instead of append-merging. Loses history; see module docstring.",
    )
    return parser.parse_args(argv)


def reference_range(path: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    if not path.exists():
        raise FileNotFoundError(f"Reference CSV does not exist: {path}")
    frame = pd.read_csv(path, usecols=["timestamp"])
    if frame.empty:
        raise RuntimeError(f"Reference CSV has no rows: {path}")
    timestamps = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    return timestamps.iloc[0], timestamps.iloc[-1]


def existing_last_timestamp(path: Path) -> pd.Timestamp | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=["timestamp"])
    if frame.empty:
        return None
    timestamps = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    return timestamps.max()


def build_exchange(name: str, timeout_ms: int) -> ccxt.Exchange:
    exchange = getattr(ccxt, name)({"enableRateLimit": True, "timeout": timeout_ms})
    exchange.load_markets()
    return exchange


def fetch_with_retries(
    exchange: ccxt.Exchange,
    symbol: str,
    since_ms: int,
    limit: int,
    max_retries: int,
) -> list[list[float]]:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            return exchange.fetch_ohlcv(symbol, TIMEFRAME, since=since_ms, limit=limit)
        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable, ccxt.RequestTimeout) as exc:
            last_error = exc
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(
        f"Failed to fetch OHLCV after {max_retries} retries from since={since_ms}"
    ) from last_error


def fetch_range(
    exchange: ccxt.Exchange,
    feed: Feed,
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    limit: int,
    max_retries: int,
) -> pd.DataFrame:
    if symbol not in exchange.markets:
        matches = [
            market_symbol
            for market_symbol, market in exchange.markets.items()
            if any(
                token in market_symbol or token in market.get("id", "")
                for token in feed.similar
            )
        ]
        raise RuntimeError(f"Symbol {symbol} not found. Similar markets: {matches}")

    start_ms = int(start.tz_convert("UTC").timestamp() * 1000)
    end_ms = int(end.tz_convert("UTC").timestamp() * 1000)

    rows: list[list[float]] = []
    since_ms = start_ms
    requests = 0

    while since_ms <= end_ms:
        batch = fetch_with_retries(exchange, symbol, since_ms, limit, max_retries)
        requests += 1
        if not batch:
            break

        rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts < since_ms:
            raise RuntimeError(
                f"Exchange returned a non-advancing batch: since={since_ms}, "
                f"last_ts={last_ts}"
            )
        since_ms = last_ts + ONE_MINUTE_MS

        if requests % 10 == 0:
            current = pd.to_datetime(last_ts, unit="ms", utc=True).tz_convert(TAIPEI_TZ)
            print(f"Fetched through {current}")

    columns = ["timestamp", "open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame(
        rows, columns=["timestamp_ms", "open", "high", "low", "close", "volume"]
    )
    frame = frame.drop_duplicates(subset=["timestamp_ms"], keep="last").sort_values(
        "timestamp_ms"
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp_ms"], unit="ms", utc=True)
    frame["timestamp"] = frame["timestamp"].dt.tz_convert(TAIPEI_TZ)
    frame = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)].copy()
    return frame[columns]


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    feed = FEEDS[args.feed]
    symbol = args.symbol or feed.symbol
    out = args.out or feed.out
    limit = args.limit or feed.limit

    start, end = reference_range(args.reference)
    print(f"Reference range ({args.reference.name}): {start} to {end}")

    if not args.full:
        last = existing_last_timestamp(out)
        if last is not None:
            incremental_start = last - pd.Timedelta(hours=args.overlap_hours)
            if incremental_start > start:
                start = incremental_start
                print(
                    f"Incremental fetch from {start} "
                    f"(stored last row {last}, overlap {args.overlap_hours:g}h); "
                    "--full re-fetches the whole reference range"
                )

    exchange = build_exchange(feed.exchange, args.timeout_ms)
    market = exchange.market(symbol)
    print(f"Using {feed.exchange} market: {symbol} ({market['id']})")

    frame = fetch_range(exchange, feed, symbol, start, end, limit, args.max_retries)
    if frame.empty:
        raise RuntimeError(
            f"No OHLCV rows returned for {symbol} between {start} and {end}"
        )

    written = write_bars_csv(frame, out, symbol, merge=not args.no_merge)
    print(f"Fetched {len(frame):,} rows; {len(written):,} rows now in {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
