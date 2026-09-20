"""Daily stock-loan borrow rate for the overseas leg, from Interactive Brokers.

WHY THIS EXISTS. The engine charges nothing for holding a position. For a perp
that is wrong and `funding` fixes it; for an ADR the omission hid behind "an
NYSE ADR pays no funding", which is true and beside the point -- a SHORT ADR
pays stock-loan fee every day it is open, and roughly half this strategy's
trades are short the overseas leg. That makes the omission DIRECTIONALLY
ASYMMETRIC: it flatters exactly one side of the book.

IT IS NOT A CONSTANT, AND THAT IS THE POINT. Measured 2026-09-20 over IBKR's
full two-year window for UMC: median 1.82%, p90 19.6%, max 188.9%, and 127 of
500 days above 5%. A constant fitted to the median would be wrong by two orders
of magnitude on the days that matter. So the rate is stored as a series and
charged per day held, the same way funding is.

UNITS. IBKR returns FEE_RATE as a FRACTION, not a percent. Cross-checked
2026-09-20 against names whose borrow is known: AAPL 0.0025, T 0.0025-0.0041,
GME 0.0031-0.0048. 0.0025 is IBKR's well-known general-collateral floor of
0.25%, so the series is read as 0.0025 == 0.25% p.a. Reading it as percent
would put AAPL at a quarter of a basis point, which no lender charges. This
file stores the fraction as received and the column says so.

HISTORY DEPTH IS FINITE. IBKR serves about two years of FEE_RATE and nothing
before it, so like the perp funding series, every day not captured is a day of
history gone. The file is append-merged forever.

    python scripts/ingest/ibkr_borrow.py                 # 2 years, merge
    python scripts/ingest/ibkr_borrow.py --dry-run
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

COLUMNS = ["date", "fee_rate"]

# Project Lux holds 17002/17003. Anything else avoids evicting its connection.
DEFAULT_CLIENT_ID = 17312
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 4001

LUX_STORE = Path(
    r"C:\Users\huang\workplace\Project-Lux\data\live_ccf_umc_execute.sqlite3"
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--symbol", default="UMC")
    parser.add_argument("--primary-exchange", default="NYSE")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--duration", default="2 Y",
                        help="IBKR duration string; it serves about 2 Y.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    parser.add_argument("--lux-store", type=Path, default=LUX_STORE)
    parser.add_argument("--force", action="store_true",
                        help="Run even while a Project Lux live session is active.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def live_run_active(store: Path, *, stale_minutes: float = 5.0) -> str | None:
    """Describe an in-progress Lux run, or None. Read-only and best effort."""
    if not store.exists():
        return None
    try:
        with sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True) as conn:
            row = conn.execute(
                "SELECT run_id, status FROM live_runs "
                "WHERE finished_at IS NULL ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            last_tick = conn.execute(
                "SELECT MAX(observed_at) FROM market_ticks"
            ).fetchone()[0]
    except sqlite3.Error:
        return None
    if not last_tick:
        return None
    age = (
        pd.Timestamp.now(tz=TAIPEI_TZ) - pd.Timestamp(last_tick)
    ).total_seconds() / 60.0
    if age > stale_minutes:
        return None
    return f"run {row[0]} ({row[1]}), last quote {age:.1f} minutes ago"


def fetch(args: argparse.Namespace) -> pd.DataFrame:
    from ib_async import IB, StartupFetch, Stock

    ib = IB()
    # readonly: this module has no business being able to send an order.
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=30,
               readonly=True, fetchFields=StartupFetch(0))
    try:
        matches = ib.reqContractDetails(
            Stock(args.symbol, "SMART", "USD",
                  primaryExchange=args.primary_exchange)
        )
        if len(matches) != 1:
            raise RuntimeError(
                f"{args.symbol} resolved to {len(matches)} contracts, expected 1"
            )
        bars = ib.reqHistoricalData(
            matches[0].contract,
            endDateTime="",
            durationStr=args.duration,
            barSizeSetting="1 day",
            whatToShow="FEE_RATE",
            useRTH=False,
        )
    finally:
        ib.disconnect()
    if not bars:
        raise RuntimeError(
            "IBKR returned no FEE_RATE bars. The account needs the underlying's "
            "market-data entitlement, and the Gateway must be past its login."
        )
    frame = pd.DataFrame(
        {"date": [pd.Timestamp(bar.date).date() for bar in bars],
         "fee_rate": [float(bar.close) for bar in bars]}
    )
    if (frame["fee_rate"] < 0).any():
        raise RuntimeError("negative borrow rate in the IBKR response")
    if (frame["fee_rate"] > 10.0).any():
        # 1000% p.a. is possible in a real squeeze, but it is also exactly what
        # a percent-vs-fraction unit slip looks like. Refuse to guess.
        raise RuntimeError(
            "a fee_rate above 10.0 came back; the series is supposed to be a "
            "FRACTION (0.0025 == 0.25%). Check the unit before storing it."
        )
    return frame.sort_values("date").reset_index(drop=True)


def describe(frame: pd.DataFrame, label: str) -> None:
    rates = frame["fee_rate"]
    print(
        f"  {label}: {len(frame):,} days {frame['date'].min()} -> "
        f"{frame['date'].max()}"
    )
    print(
        f"    median {rates.median():.2%}  p90 {rates.quantile(0.9):.2%}  "
        f"max {rates.max():.2%}  days>5% {int((rates > 0.05).sum())}"
    )


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    out_path = args.out or paths.borrow(args.symbol)

    active = live_run_active(args.lux_store)
    if active and not args.force:
        print(
            f"ERROR: Project Lux is trading right now -- {active}.\n"
            "IBKR meters historical requests per ACCOUNT, so this competes "
            "with the live session's market data. Wait, or pass --force.",
            file=sys.stderr,
        )
        return 1
    if active:
        print(f"WARNING: --force with a live run in progress -- {active}")

    print(f"Fetching {args.symbol} FEE_RATE ({args.duration}) from IBKR "
          f"{args.host}:{args.port}")
    fresh = fetch(args)
    describe(fresh, "fetched")

    existing = pd.DataFrame(columns=COLUMNS)
    if out_path.exists():
        existing = pd.read_csv(out_path)
        if list(existing.columns) != COLUMNS:
            raise RuntimeError(
                f"{out_path} has columns {list(existing.columns)}, "
                f"expected {COLUMNS}"
            )
        existing["date"] = pd.to_datetime(existing["date"]).dt.date
        describe(existing, "stored  ")
        overlap = existing.merge(fresh, on="date", suffixes=("_old", "_new"))
        if not overlap.empty:
            changed = int(
                ((overlap["fee_rate_old"] - overlap["fee_rate_new"]).abs() > 1e-9).sum()
            )
            print(f"  overlap {len(overlap):,} days, {changed:,} rates differ")

    if args.dry_run:
        print("--dry-run: nothing written")
        return 0

    combined = pd.concat([existing, fresh], ignore_index=True)
    combined = combined.drop_duplicates(subset=["date"], keep="last")
    combined = combined.sort_values("date").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    print(f"Wrote {len(combined):,} days -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
