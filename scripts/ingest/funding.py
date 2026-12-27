"""Download perpetual funding settlements into the canonical funding file.

    python scripts/ingest/funding.py --feed okx_tsmusdtp
    python scripts/ingest/funding.py --feed binance_tsmusdtp

A perpetual exchanges funding between longs and shorts at fixed settlement
times -- 00:00 / 08:00 / 16:00 UTC on both venues here -- charged on whatever
position is open at that instant. It is the one cost of holding the overseas
leg that no per-fill fee captures, and the engine ignored it entirely until
now.

**Capture urgency.** OKX's `fundingRateHistory` serves roughly the last three
months and nothing earlier: measured 2026-09-03, the oldest settlement it
would return was 2026-06-03, exactly 92 days back. Every day this updater
does not run is a day of OKX funding history that cannot be recovered by any
later run. Binance reaches back to the symbol's listing instead (2026-04-03
for TSM/USDT), so the two venues cover the backtest sample very differently
-- 52% and 89% of it respectively. That asymmetry is a fact about the data,
not a bug, and `--report` prints it.

So this fetches the whole available window every time and append-merges,
rather than fetching incrementally: the volume is a few hundred rows, and a
full re-fetch repairs a partial earlier capture instead of trusting it.

**Do not assume a settlement grid.** Binance has settlements off the 8-hour
grid in this sample (eight of them, at 04:00, 05:00, 06:00, 07:00, 09:00,
10:00, 11:00 and 12:00 Taipei), presumably from a funding-interval change.
The file therefore stores the exchange's own timestamps and nothing derived
from them; anything that needs to know when funding was charged must read
the stamps rather than generate them.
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
from lib.barsio import merge_with_existing  # noqa: E402
from lib.timeutil import TAIPEI_TZ, format_taipei  # noqa: E402

COLUMNS = ["timestamp", "symbol", "funding_rate"]
# A settlement beyond this is a data error, not a market: the venues cap
# funding well inside it, and the widest observed here is 65 bps.
SANE_ABS_RATE = 0.05  # 500 bps
# Except a dividend, which Binance settles as a funding past its own cap, always
# negative (longs receive it): EWT's on 2026-12-15 was -9.1649%. The bound for a
# feed that pays them.
SANE_DIVIDEND = 0.5


@dataclass(frozen=True)
class Feed:
    exchange: str
    symbol: str
    out: Path
    # Where the venue's history begins, for the coverage report only.
    horizon_note: str
    similar: list[str] = field(default_factory=list)
    # The underlying pays dividends that the venue settles as a funding.
    pays_dividends: bool = False

    @property
    def lowest_rate(self) -> float:
        return -SANE_DIVIDEND if self.pays_dividends else -SANE_ABS_RATE


FEEDS: dict[str, Feed] = {
    "okx_tsmusdtp": Feed(
        exchange="okx",
        symbol="TSM/USDT:USDT",
        out=paths.OKX_TSMUSDTP_FUNDING,
        horizon_note="about 3 months, rolling -- capture daily or lose it",
        similar=["TSM"],
    ),
    "binance_tsmusdtp": Feed(
        exchange="binance",
        symbol="TSM/USDT:USDT",
        out=paths.BINANCE_TSMUSDTP_FUNDING,
        horizon_note="back to listing (2026-04-03 for TSM/USDT)",
        similar=["TSM"],
    ),
    "binance_ewtusdtp": Feed(
        exchange="binance",
        symbol="EWT/USDT:USDT",
        out=paths.BINANCE_EWTUSDTP_FUNDING,
        horizon_note="back to listing (2026-06-01 for EWT/USDT)",
        similar=["EWT"],
        pays_dividends=True,
    ),
}


def build_exchange(name: str, timeout_ms: int) -> ccxt.Exchange:
    exchange = getattr(ccxt, name)({"enableRateLimit": True, "timeout": timeout_ms})
    exchange.load_markets()
    return exchange


def fetch_page(
    exchange: ccxt.Exchange, symbol: str, since_ms: int, limit: int, max_retries: int
) -> list[dict]:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            return exchange.fetch_funding_rate_history(symbol, since=since_ms, limit=limit)
        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable, ccxt.RequestTimeout) as exc:
            last_error = exc
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(
        f"Failed to fetch funding history after {max_retries} retries from since={since_ms}"
    ) from last_error


def fetch_all(
    exchange: ccxt.Exchange,
    feed: Feed,
    symbol: str,
    since: pd.Timestamp,
    limit: int,
    max_retries: int,
    max_pages: int,
) -> pd.DataFrame:
    """Walk forward from ``since``, collecting every settlement the venue serves.

    Pagination is by timestamp rather than page index, and a batch that does
    not advance past the cursor ends the walk -- a venue that keeps returning
    its oldest window would otherwise loop forever.
    """
    if symbol not in exchange.markets:
        matches = [
            s
            for s, m in exchange.markets.items()
            if any(t in s or t in m.get("id", "") for t in feed.similar)
        ]
        raise RuntimeError(f"Symbol {symbol} not found. Similar markets: {matches}")

    rows: list[dict] = []
    seen: set[int] = set()
    cursor = int(since.tz_convert("UTC").timestamp() * 1000)
    for page in range(max_pages):
        batch = fetch_page(exchange, symbol, cursor, limit, max_retries)
        fresh = [b for b in batch if b["timestamp"] not in seen]
        if not fresh:
            break
        for b in fresh:
            seen.add(b["timestamp"])
        rows.extend(fresh)
        newest = max(b["timestamp"] for b in fresh)
        if newest + 1 <= cursor:
            break
        cursor = newest + 1
        if (page + 1) % 5 == 0:
            through = pd.to_datetime(newest, unit="ms", utc=True).tz_convert(TAIPEI_TZ)
            print(f"  fetched through {through}")
    else:
        raise RuntimeError(
            f"Stopped after {max_pages} pages without exhausting the history; raise --max-pages"
        )

    if not rows:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([r["timestamp"] for r in rows], unit="ms", utc=True).tz_convert(
                TAIPEI_TZ
            ),
            "funding_rate": [float(r["fundingRate"]) for r in rows],
        }
    )
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    return collapse_amendments(frame)


def collapse_amendments(frame: pd.DataFrame) -> pd.DataFrame:
    """One settlement per second, the last record winning, said out loud.

    Binance stamps carry millisecond noise (.001 and .002 on almost every
    row), which is harmless. What is not harmless: on 2026-06-11 08:00 Taipei
    it returned two records 11 ms apart for the same settlement, 0.00 bps and
    then -23.39 bps. They are one funding event and an amendment to it, so
    the later record supersedes -- but the file's timestamps are written to
    second precision, so without collapsing them here they would land as two
    rows that later read back as a duplicate, and silently keeping the wrong
    one would understate a 23 bps charge.
    """
    out = frame.copy()
    out["timestamp"] = pd.DatetimeIndex(out["timestamp"]).floor("s")
    collided = out[out["timestamp"].duplicated(keep=False)]
    if not collided.empty:
        for stamp, group in collided.groupby("timestamp"):
            rates = ", ".join(f"{r * 1e4:+.2f} bps" for r in group["funding_rate"])
            kept = group["funding_rate"].iloc[-1] * 1e4
            print(f"  amended settlement at {stamp}: [{rates}] -> keeping the last, {kept:+.2f} bps")
    return out.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)


def validate(frame: pd.DataFrame, label: str, lowest_rate: float = -SANE_ABS_RATE) -> None:
    if frame.empty:
        raise RuntimeError(f"{label} returned no settlements")
    stamps = pd.DatetimeIndex(frame["timestamp"])
    if stamps.tz is None or str(stamps.tz) != TAIPEI_TZ:
        raise RuntimeError(f"{label} timestamps are not Asia/Taipei: {stamps.tz}")
    if not stamps.is_unique:
        raise RuntimeError(f"{label} has duplicate settlement timestamps")
    if not stamps.is_monotonic_increasing:
        raise RuntimeError(f"{label} settlements are not sorted")
    rate = pd.to_numeric(frame["funding_rate"], errors="coerce")
    if rate.isna().any():
        raise RuntimeError(f"{label} has non-numeric funding rates")
    outside = rate[(rate > SANE_ABS_RATE) | (rate < lowest_rate)]
    if not outside.empty:
        worst = outside.loc[outside.abs().idxmax()]
        raise RuntimeError(
            f"{label} has a funding rate of {worst:.4%}, outside the {lowest_rate:.0%} .. "
            f"{SANE_ABS_RATE:.0%} sanity bounds -- suspect a units or scaling error, not a "
            "market move"
        )
    for stamp, dividend in zip(stamps[rate < -SANE_ABS_RATE], rate[rate < -SANE_ABS_RATE]):
        print(f"  dividend settled at {stamp}: {dividend:.4%}")


def report(frame: pd.DataFrame, feed: Feed, sample: tuple[pd.Timestamp, pd.Timestamp]) -> None:
    stamps = pd.DatetimeIndex(frame["timestamp"])
    rate_bps = pd.to_numeric(frame["funding_rate"]) * 1e4
    print(f"  settlements on disk : {len(frame):,}")
    print(f"  span               : {stamps.min()} .. {stamps.max()}")
    print(f"  venue horizon      : {feed.horizon_note}")
    inside = frame[(stamps >= sample[0]) & (stamps <= sample[1])]
    expected = int((sample[1] - sample[0]).total_seconds() // (8 * 3600))
    print(
        f"  covers the backtest sample {sample[0].date()}..{sample[1].date()}: "
        f"{len(inside):,} of ~{expected:,} eight-hour stamps ({len(inside) / max(expected, 1):.0%})"
    )
    if not inside.empty:
        first = pd.DatetimeIndex(inside["timestamp"]).min()
        if first > sample[0]:
            print(
                f"  UNCOVERED at the start: {(first - sample[0]).days} days "
                f"({sample[0].date()} .. {first.date()}) have no settlements and never will"
            )
    gaps = pd.Series(stamps).diff().dropna()
    off_grid = int((gaps != pd.Timedelta(hours=8)).sum())
    print(f"  intervals          : {len(gaps) - off_grid:,} at 8h, {off_grid:,} off-grid")
    print(
        f"  rate bps           : mean {rate_bps.mean():+.2f}, median {rate_bps.median():+.2f}, "
        f"min {rate_bps.min():+.2f}, max {rate_bps.max():+.2f}"
    )
    print(
        f"  sign               : {(rate_bps == 0).mean():.0%} zero, "
        f"{(rate_bps > 0).mean():.0%} positive (longs pay), "
        f"{(rate_bps < 0).mean():.0%} negative (shorts pay)"
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feed", required=True, choices=sorted(FEEDS))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--symbol", default=None)
    parser.add_argument(
        "--since",
        default="2026-01-01",
        help="Taipei date to start the walk from; venues clamp it to their own horizon.",
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--timeout-ms", type=int, default=30_000)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--max-pages", type=int, default=200)
    parser.add_argument(
        "--sample",
        default="2026-03-12,2026-08-31",
        help="Backtest span the coverage report is measured against.",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Overwrite instead of append-merging. Loses history; see module docstring.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    feed = FEEDS[args.feed]
    out = args.out or feed.out
    symbol = args.symbol or feed.symbol
    since = pd.Timestamp(args.since, tz=TAIPEI_TZ)
    lo, hi = (pd.Timestamp(s, tz=TAIPEI_TZ) for s in args.sample.split(","))

    print(f"{args.feed}: {symbol} on {feed.exchange}, requesting from {since.date()}")
    exchange = build_exchange(feed.exchange, args.timeout_ms)
    fetched = fetch_all(
        exchange, feed, symbol, since, args.limit, args.max_retries, args.max_pages
    )
    validate(fetched, f"{args.feed} fetch", feed.lowest_rate)
    print(f"  fetched {len(fetched):,} settlements")

    output = fetched.copy()
    output.insert(1, "symbol", symbol)
    output = output[COLUMNS]
    output["timestamp"] = format_taipei(output["timestamp"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_merge:
        output = merge_with_existing(output, out)
    output.to_csv(out, index=False)

    on_disk = output.copy()
    on_disk["timestamp"] = pd.to_datetime(on_disk["timestamp"], utc=True, format="mixed").dt.tz_convert(
        TAIPEI_TZ
    )
    validate(on_disk, f"{out.name} on disk", feed.lowest_rate)
    report(on_disk, feed, (lo, hi))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
