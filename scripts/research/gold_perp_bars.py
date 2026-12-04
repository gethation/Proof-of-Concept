"""Fetch PAXG and XAUT USDT-perp 1m bars and funding, one venue at a time.

    python scripts/research/gold_perp_bars.py --venue binance
    python scripts/research/gold_perp_bars.py --venue all

Both legs come from the same venue, so the pair is one margin account and one
fee schedule. Files land beside the repo's other perp legs:

    data/bars/<venue>/paxgusdtp_1m.csv, xautusdtp_1m.csv
    data/funding/<venue>_paxgusdtp.csv, <venue>_xautusdtp.csv

The fetch window starts at the later leg's first 1m bar the venue still
serves. That bound is a property of the venue's API, not of the listing:
measured 2026-11-20,

    binance  XAUT listed 2026-03-26 14:00 Taipei; PAXG reaches 2025-03-27
    bybit    XAUT from 2025-04-03 11:39; PAXG back to at least 2023-08
    bitget   1m history reaches roughly 365-600 days back
    mexc     1m history is only the last ~30 days (1d bars go to listing)

so MEXC's sample is a month, captured now or lost; re-running append-merges.
Reuses the repo's ingest paging (ingest/ccxt_ohlcv.fetch_range) and funding
walk (ingest/funding.fetch_all) so the files carry the same schema.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest import ccxt_ohlcv, funding  # noqa: E402
from lib import paths  # noqa: E402
from lib.barsio import merge_with_existing, write_bars_csv  # noqa: E402
from lib.timeutil import TAIPEI_TZ, format_taipei  # noqa: E402

LEGS = {"paxg": "PAXG/USDT:USDT", "xaut": "XAUT/USDT:USDT"}

_repo_fetch = ccxt_ohlcv.fetch_with_retries


def _fetch_with_retries(exchange, symbol, since_ms, limit, max_retries):
    """The repo's retry, plus venue-side 'service error' replies.

    Bybit answers some kline pages with retCode 10016 "svc error: Get kline
    failed" (2026-11-20, mid-way through a 19-month XAUT walk); ccxt maps it to
    a plain ExchangeError, which the repo's retry does not catch, so one bad
    page threw away every page before it.
    """
    import time

    import ccxt

    for attempt in range(6):
        try:
            return _repo_fetch(exchange, symbol, since_ms, limit, max_retries)
        except ccxt.ExchangeError as exc:
            if "10016" not in str(exc) and "svc error" not in str(exc):
                raise
            time.sleep(min(2**attempt, 30))
    return _repo_fetch(exchange, symbol, since_ms, limit, max_retries)


ccxt_ohlcv.fetch_with_retries = _fetch_with_retries
VENUES = {
    # venue: (1m candles per request, funding page size)
    "binance": (1500, 1000),
    "bybit": (1000, 200),
    "bitget": (200, 100),
    "mexc": (1000, 100),
}


def bars_path(venue: str, leg: str) -> Path:
    return paths.BARS / venue / f"{leg}usdtp_1m.csv"


def funding_path(venue: str, leg: str) -> Path:
    return paths.FUNDING / f"{venue}_{leg}usdtp.csv"


def first_bar(exchange, symbol: str, now_ms: int) -> int:
    """Earliest 1m bar this venue still serves for ``symbol``, in ms.

    Walks back in 30-day steps while a probe still returns rows, then forward
    from the last empty probe: some venues return nothing for a ``since``
    before their history bound instead of clamping to it.
    """
    day = 86_400_000
    good = None
    for back in range(30, 2000, 30):
        rows = ccxt_ohlcv.fetch_with_retries(exchange, symbol, now_ms - back * day, 5, 6)
        if not rows:
            break
        good = rows[0][0]
        if rows[0][0] > now_ms - back * day + 2 * day:  # clamped to the listing
            return int(rows[0][0])
    if good is None:
        raise RuntimeError(f"{symbol}: no 1m bars in the last 30 days")
    return int(good)


def fetch_venue(venue: str, start_override: str | None) -> None:
    limit, funding_limit = VENUES[venue]
    exchange = ccxt_ohlcv.build_exchange(venue, 30_000)
    now_ms = exchange.milliseconds()
    end = pd.Timestamp.now(tz=TAIPEI_TZ).floor("min") - pd.Timedelta(minutes=1)

    if start_override:
        start = pd.Timestamp(start_override, tz=TAIPEI_TZ)
    else:
        firsts = {leg: first_bar(exchange, sym, now_ms) for leg, sym in LEGS.items()}
        for leg, ms in firsts.items():
            print(f"{venue} {leg}: first served 1m bar {pd.to_datetime(ms, unit='ms', utc=True).tz_convert(TAIPEI_TZ)}")
        start = pd.to_datetime(max(firsts.values()), unit="ms", utc=True).tz_convert(TAIPEI_TZ)

    for leg, symbol in LEGS.items():
        out = bars_path(venue, leg)
        leg_start = start
        last = ccxt_ohlcv.existing_last_timestamp(out)
        if last is not None and last - pd.Timedelta(hours=6) > leg_start:
            leg_start = last - pd.Timedelta(hours=6)
        feed = ccxt_ohlcv.Feed(exchange=venue, symbol=symbol, out=out, limit=limit, similar=[leg.upper()])
        print(f"{venue} {leg}: bars {leg_start} .. {end}")
        frame = ccxt_ohlcv.fetch_range(exchange, feed, symbol, leg_start, end, limit, 5)
        written = write_bars_csv(frame, out, symbol)
        print(f"  {len(frame):,} fetched, {len(written):,} on disk -> {out}")

        ffeed = funding.Feed(
            exchange=venue, symbol=symbol, out=funding_path(venue, leg),
            horizon_note="probed per run", similar=[leg.upper()],
        )
        fr = funding.fetch_all(exchange, ffeed, symbol, start - pd.Timedelta(days=1), funding_limit, 5, 5000)
        if fr.empty:
            print(f"  {venue} {leg}: NO funding history returned")
            continue
        fr = fr.assign(symbol=symbol)[["timestamp", "symbol", "funding_rate"]]
        fr["timestamp"] = format_taipei(fr["timestamp"])
        fpath = funding_path(venue, leg)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        merged = merge_with_existing(fr, fpath)
        merged.to_csv(fpath, index=False)
        print(f"  funding: {len(fr):,} settlements fetched, {len(merged):,} on disk -> {fpath}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--venue", required=True, choices=[*VENUES, "all"])
    parser.add_argument("--start", default=None, help="Taipei start, overrides the probe")
    args = parser.parse_args(argv)
    for venue in VENUES if args.venue == "all" else [args.venue]:
        fetch_venue(venue, args.start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
