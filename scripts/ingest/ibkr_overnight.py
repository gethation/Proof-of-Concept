"""A US listing on IBKR's overnight venue (exchange OVERNIGHT) as 1-minute bars.

WHY A SEPARATE FILE. The overnight session -- 20:00-03:50 New York, which is
08:00-15:50 Taipei in EDT and 09:00-16:50 in EST -- is a different venue from
the NYSE RTH series in ``data/bars/nyse/umc_1m.csv``: IBKR's own overnight book
plus outside liquidity providers, quoted and printed separately from SMART. It
is also the only UMC price that exists while TAIFEX's day session trades. A
spread built on it is a new series, and merging it into the RTH file would
splice two venues into one history the existing runs were fitted on. So it
lives in its own directory, ``data/bars/ibkr_overnight/<symbol>_{trades,bidask}_1m.csv``.

Two series, two files, because they are two price definitions:

    TRADES   last-sale OHLCV. A minute with no print is simply absent.
    BID_ASK  IBKR's bid/ask bars: open = time-averaged bid, high = highest
             ask, low = lowest bid, close = time-averaged ask. Stored under
             those names, not as OHLC, so no reader mistakes them for prices.

PACING. Same account-wide budget as ``ibkr_umc.py`` and the same refusal to
start while Project Lux is quoting. IBKR counts a BID_ASK request as two, so
those are spaced twice as far apart.

AN EMPTY ANSWER IS NOT "NO DATA". ib_async answers a request that timed out,
or that IBKR refused (pacing, a dropped HMDS farm), with the same empty list
it gives for a week nobody traded. Reading the three alike is how a refresh
writes a file with a week missing and exits 0, after which the next refresh's
later ``--since`` never looks there again. So this script asks IBKR which it
was: an empty chunk counts as quiet only when IBKR said "no data" for that
request (error 162, HMDS query returned no data). Anything else -- a timeout
(no message at all), a pacing violation -- is retried, and a chunk that still
fails stops the walk: that series is NOT written and the exit code is 2.
``--max-empty`` quiet chunks in a row are the start of the feed.

    python scripts/ingest/ibkr_overnight.py --since 2025-12-28                      # UMC
    python scripts/ingest/ibkr_overnight.py --symbol ASX --primary NYSE --since 2025-12-28
    python scripts/ingest/ibkr_overnight.py --self-test                             # paging logic, no Gateway
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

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

TRADES_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "trade_count"]
BIDASK_COLUMNS = ["timestamp", "avg_bid", "max_ask", "min_bid", "avg_ask"]

DEFAULT_CLIENT_ID = 17312  # not Lux's 17002, not ibkr_umc's 17311
SECONDS_TRADES = 11.0
SECONDS_BIDASK = 22.0
CHUNK = "1 W"
CHUNK_SPAN = pd.Timedelta(days=7)
MAX_CHUNKS = 200


class PagingFailed(RuntimeError):
    """A chunk came back empty and IBKR did not say it was a quiet week."""


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", default="UMC")
    parser.add_argument("--primary", default="NYSE", help="primary listing, e.g. NYSE or NASDAQ")
    parser.add_argument("--since", help="Taipei date to page back to")
    parser.add_argument("--what", choices=["TRADES", "BID_ASK", "both"], default="both")
    parser.add_argument(
        "--max-empty", type=int, default=6,
        help="quiet chunks in a row (IBKR said 'no data') that end the walk as the start of the feed",
    )
    parser.add_argument(
        "--retries", type=int, default=2,
        help="extra attempts for a chunk that came back empty without IBKR saying 'no data'",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--lux-store", type=Path, default=LUX_STORE)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if not args.self_test and not args.since:
        parser.error("--since is required")
    return args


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


def said_no_data(error: str | None) -> bool:
    """IBKR's own word that the window holds nothing (error 162, 'HMDS query
    returned no data'). A pacing violation is also a 162 and says otherwise."""
    return error is not None and "no data" in error.lower()


# fetch(end) -> (frame, error): the chunk ending at ``end`` (UTC) as a frame
# with a ``timestamp`` column, and whatever IBKR said about the request (None
# when it said nothing -- which, with an empty frame, is a timeout).
Fetch = Callable[[pd.Timestamp], tuple[pd.DataFrame, str | None]]


def page_back(
    fetch: Fetch,
    what: str,
    since: pd.Timestamp,
    *,
    now: pd.Timestamp,
    max_empty: int,
    retries: int,
    pause: float,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame, str]:
    """Walk back from ``now`` to ``since`` a chunk at a time.

    Returns (bars, how_it_ended) with how_it_ended 'since' (the walk reached
    it) or 'feed_start' (``max_empty`` quiet chunks in a row). Raises
    PagingFailed when a chunk stays empty without IBKR calling it quiet, so
    the caller writes nothing rather than a file with a hole in it.
    """
    pieces: list[pd.DataFrame] = []
    end = now
    quiet_run = 0
    ended = None
    for i in range(MAX_CHUNKS):
        attempt = 0
        while True:
            frame, error = fetch(end)
            if len(frame) or said_no_data(error):
                break
            attempt += 1
            reason = error or "no answer (timeout)"
            if attempt > retries:
                raise PagingFailed(
                    f"{what} chunk {i + 1} ending {end}: empty after {attempt} attempts, "
                    f"and IBKR did not say 'no data' -- {reason}"
                )
            print(f"  {what} chunk {i + 1}: empty, {reason}; retry {attempt}/{retries}", flush=True)
            sleep(pause * 2)
        if len(frame):
            quiet_run = 0
            pieces.append(frame)
            first = frame["timestamp"].min()
            print(f"  {what} chunk {i + 1}: {len(frame):,} bars back to {first}", flush=True)
            end = first.tz_convert("UTC")
        else:
            quiet_run += 1
            print(f"  {what} chunk {i + 1}: IBKR has no data before {end} ({quiet_run} in a row)", flush=True)
            if quiet_run >= max_empty:
                ended = "feed_start"
                break
            end = end - CHUNK_SPAN
        if end.tz_convert(TAIPEI_TZ) <= since:
            ended = "since"
            break
        sleep(pause)
    if ended is None:
        raise PagingFailed(f"{what}: {MAX_CHUNKS} chunks did not reach {since}")
    if not pieces:
        return pd.DataFrame(), ended
    out = pd.concat(pieces, ignore_index=True)
    out = out[out["timestamp"] >= since]
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    return out.sort_values("timestamp").reset_index(drop=True), ended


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


def ib_fetch(ib, contract, what: str) -> Fetch:
    """One chunk from the Gateway, with what IBKR said about that request."""
    said: dict[int, str] = {}

    def on_error(req_id, code, message, *_rest) -> None:
        said[req_id] = f"{code}: {message}"

    ib.errorEvent += on_error

    def fetch(end: pd.Timestamp) -> tuple[pd.DataFrame, str | None]:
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
        error = said.pop(getattr(bars, "reqId", -1), None)
        if not bars:
            return pd.DataFrame(columns=["timestamp"]), error
        return to_frame(bars, what), error

    return fetch


def self_test() -> None:
    """The paging rules against a scripted Gateway: no connection needed."""
    since = pd.Timestamp("2026-01-01", tz=TAIPEI_TZ)
    now = pd.Timestamp("2026-02-01", tz="UTC")
    kw = dict(now=now, max_empty=3, retries=2, pause=0.0, sleep=lambda _s: None)

    def week(end: pd.Timestamp) -> pd.DataFrame:
        stamps = pd.date_range(end - CHUNK_SPAN, end, freq="12h", inclusive="left")
        return pd.DataFrame({"timestamp": stamps.tz_convert(TAIPEI_TZ)})

    empty = pd.DataFrame(columns=["timestamp"])
    no_data = "162: Historical Market Data Service error message:HMDS query returned no data"
    pacing = "162: Historical Market Data Service error message:API historical data query cancelled"

    def scripted(script: dict[int, list]):
        calls = {"n": 0, "per_chunk": {}}

        def fetch(end):
            calls["n"] += 1
            k = int(round((now - end) / CHUNK_SPAN))
            seen = calls["per_chunk"].get(k, 0)
            calls["per_chunk"][k] = seen + 1
            answers = script.get(k)
            if not answers:
                return week(end), None
            return answers[min(seen, len(answers) - 1)](end)

        return fetch, calls

    def check(name: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {name}: {exc}")
            raise SystemExit(1)
        print(f"  PASS {name}")

    def test_plain_walk():
        fetch, _ = scripted({})
        out, ended = page_back(fetch, "TRADES", since, **kw)
        assert ended == "since" and out["timestamp"].min() >= since
        gaps = out["timestamp"].diff().dropna()
        assert (gaps == pd.Timedelta(hours=12)).all(), "a plain walk leaves no hole"

    def test_quiet_week_is_stepped_over():
        fetch, _ = scripted({2: [lambda end: (empty, no_data)]})
        out, ended = page_back(fetch, "TRADES", since, **kw)
        assert ended == "since"
        assert out["timestamp"].min() < now.tz_convert(TAIPEI_TZ) - 3 * CHUNK_SPAN, (
            "the walk must continue past a week IBKR called quiet"
        )

    def test_timeout_recovers_on_retry():
        fetch, calls = scripted({1: [lambda end: (empty, None), lambda end: (week(end), None)]})
        out, ended = page_back(fetch, "BID_ASK", since, **kw)
        assert ended == "since" and calls["per_chunk"][1] == 2
        gaps = out["timestamp"].diff().dropna()
        assert (gaps == pd.Timedelta(hours=12)).all(), "the retried week is in the result"

    def test_timeout_that_stays_empty_fails():
        for said in (None, pacing):
            fetch, calls = scripted({1: [lambda end, said=said: (empty, said)]})
            try:
                page_back(fetch, "BID_ASK", since, **kw)
            except PagingFailed:
                assert calls["per_chunk"][1] == 3, "one attempt plus two retries"
            else:
                raise AssertionError("an unexplained empty chunk must not be read as a quiet week")

    def test_feed_start():
        fetch, _ = scripted({k: [lambda end: (empty, no_data)] for k in range(2, 60)})
        out, ended = page_back(fetch, "TRADES", since, **kw)
        assert ended == "feed_start" and len(out) > 0

    print("ibkr_overnight self-tests:")
    check("a plain walk reaches --since with no hole", test_plain_walk)
    check("a week IBKR calls quiet is stepped over", test_quiet_week_is_stepped_over)
    check("a timeout is retried and its week kept", test_timeout_recovers_on_retry)
    check("a chunk that stays empty unexplained stops the walk", test_timeout_that_stays_empty_fails)
    check("quiet chunks in a row are the start of the feed", test_feed_start)
    print("all self-tests passed")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    active = live_run_active(args.lux_store)
    if active and not args.force:
        print(f"ERROR: Project Lux is trading right now -- {active}.", file=sys.stderr)
        return 1
    since = pd.Timestamp(args.since, tz=TAIPEI_TZ)
    out_paths = {
        "TRADES": (paths.ibkr_overnight(args.symbol, "trades"), TRADES_COLUMNS),
        "BID_ASK": (paths.ibkr_overnight(args.symbol, "bidask"), BIDASK_COLUMNS),
    }

    from ib_async import IB, Stock

    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=30)
    failed = False
    try:
        contract = Stock(args.symbol, "OVERNIGHT", "USD", primaryExchange=args.primary)
        if not ib.qualifyContracts(contract) or not contract.conId:
            print(
                f"ERROR: IBKR does not know {args.symbol} on OVERNIGHT (primary {args.primary}).",
                file=sys.stderr,
            )
            return 2
        print(f"Contract: {contract}", flush=True)
        whats = ["TRADES", "BID_ASK"] if args.what == "both" else [args.what]
        for what in whats:
            pause = SECONDS_TRADES if what == "TRADES" else SECONDS_BIDASK
            path, columns = out_paths[what]
            try:
                fresh, ended = page_back(
                    ib_fetch(ib, contract, what),
                    what,
                    since,
                    now=pd.Timestamp.now(tz="UTC"),
                    max_empty=args.max_empty,
                    retries=args.retries,
                    pause=pause,
                )
            except PagingFailed as exc:
                print(f"ERROR: {exc}\n       {path.name} was NOT written.", file=sys.stderr)
                failed = True
                time.sleep(SECONDS_BIDASK)
                continue
            if fresh.empty:
                print(f"{what}: IBKR has no bars for {args.symbol} back to {since.date()}; nothing written")
                continue
            reach = "reached --since" if ended == "since" else "the feed starts here"
            print(
                f"{what}: {len(fresh):,} bars {fresh['timestamp'].min()} -> "
                f"{fresh['timestamp'].max()} ({reach})"
            )
            merge_write(fresh, path, columns)
            time.sleep(SECONDS_BIDASK)
    finally:
        ib.disconnect()
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
