"""IBKR 1-minute bars for UMC and its controls, for the close-volume study.

WHY A SECOND FETCHER. `scripts/ingest/ibkr_umc.py` fills the canonical UMC
series that every ccf_umc spread, z-score and backtest result is built on. This
study must not touch that file: it needs several symbols, a deeper history than
the pair needs, and a `barcount` column the canonical schema does not carry, and
merging any of that into `data/bars/nyse/umc_1m.csv` would redefine the history
under the tracked runs. Everything here writes under `data/bars/nyse/study_close/`
and nothing else reads from there.

WHAT A BAR HERE IS, EXACTLY -- this decides what the study is allowed to claim.

* `useRTH=True`, `whatToShow=TRADES`: 390 bars per session, 09:30-15:59 ET.
* **The closing cross is not in it.** A bar labelled 15:59 covers [15:59, 16:00),
  and the NYSE closing auction prints at 16:00:00. Verified by tick:
  `reqHistoricalTicks` over 15:58-16:05 ET on 2026-09-15 returned 673 prints,
  the last at 15:59:59, and zero size at or after 16:00:00. So what this study
  measures is the **ramp into the auction**, never the auction itself.
* **The denominator is IB intraday tape, not the consolidated tape.** For UMC
  the daily bar carries 1.8-2.5x the sum of that session minute bars
  (2,741,294 vs 1,507,493 on 2026-09-15; 6,799,346 vs 2,688,962 on 09-14), the
  difference being off-exchange prints, odd lots and the cross. The 1m and 30m
  bars agree with each other to the share, so the intraday series is internally
  consistent: shares computed inside it are comparable across days and across
  symbols, and are NOT comparable to a published "x% of volume at the close".
  `--daily` stores the daily bars so that ratio stays measured rather than
  assumed.
* `barcount` is kept beside `volume` deliberately. It counts prints, so it
  cannot be moved by one block trade or by a venue size-reporting rule; a surge
  that shows in volume but not in barcount is a different animal from one that
  shows in both.

PACING IS ACCOUNT-WIDE. Same story as `ibkr_umc.py`: historical requests are
metered per account, so this refuses to start while Project Lux is trading and
paces at 11s, inside the 60-per-10-minutes limit.

    python scripts/research/close_volume_fetch.py --symbols UMC --years 5 --daily
    python scripts/research/close_volume_fetch.py --symbols TSM,ASX,SPY --years 2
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

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "barcount"]
OUT_DIR = paths.NYSE / "study_close"

# Project Lux holds 17002, ibkr_umc.py 17311. This is a third, so a stuck study
# fetch can never evict either of them.
DEFAULT_CLIENT_ID = 17313
SECONDS_BETWEEN_REQUESTS = 11.0
CHUNK = "2 M"  # ~15,600 1m bars per request, so a year is six of them
CHUNK_MONTHS = 2

# Primary exchange per symbol. SPY is the market-wide baseline; TSM and ASX are
# the other two liquid Taiwan ADRs -- same ADR plumbing, same home market shut
# at the US close, three very different sizes.
EXCHANGES = {"UMC": "NYSE", "TSM": "NYSE", "ASX": "NYSE", "SPY": "ARCA"}


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--symbols", default="UMC")
    p.add_argument("--years", type=float, default=5.0)
    p.add_argument("--daily", action="store_true", help="also store daily bars")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=4001)
    p.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def _frame(bars) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamp": [b.date for b in bars],
            "open": [float(b.open) for b in bars],
            "high": [float(b.high) for b in bars],
            "low": [float(b.low) for b in bars],
            "close": [float(b.close) for b in bars],
            "volume": [float(b.volume) for b in bars],
            "barcount": [float(b.barCount) for b in bars],
        }
    )
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True
    ).dt.tz_convert(TAIPEI_TZ)
    return frame


def fetch_symbol(ib, symbol: str, chunks: int, bar_size: str,
                 duration: str) -> pd.DataFrame:
    from ib_async import Stock

    contract = Stock(symbol, EXCHANGES.get(symbol, "SMART"), "USD")
    ib.qualifyContracts(contract)
    pieces: list[pd.DataFrame] = []
    end = ""
    for i in range(chunks):
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end,
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow="TRADES",
            useRTH=True,
            # formatDate=2 is epoch seconds. Anything else hands back whatever
            # timezone the Gateway login screen is set to.
            formatDate=2,
            timeout=120,
        )
        if not bars:
            print(f"  {symbol} {bar_size} chunk {i + 1}: empty, feed exhausted")
            break
        frame = _frame(bars)
        pieces.append(frame)
        first = frame["timestamp"].min()
        print(
            f"  {symbol} {bar_size} chunk {i + 1}/{chunks}: {len(frame):,} bars "
            f"back to {first}",
            flush=True,
        )
        end = first.tz_convert("UTC").strftime("%Y%m%d-%H:%M:%S")
        if i + 1 < chunks:
            time.sleep(SECONDS_BETWEEN_REQUESTS)
    if not pieces:
        raise RuntimeError(f"IBKR returned no {bar_size} bars for {symbol}")
    out = pd.concat(pieces, ignore_index=True)
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    return out.sort_values("timestamp")[COLUMNS].reset_index(drop=True)


def write(frame: pd.DataFrame, path: Path) -> None:
    """Append-merge, the same contract the canonical updaters keep.

    Fresh rows win a collision: re-fetching a day IBKR has since revised is the
    only case this meets, and the revision is the better number.
    """
    out = frame.copy()
    out["timestamp"] = format_timestamps(out["timestamp"])
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, out], ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"], keep="last")
        order = pd.to_datetime(combined["timestamp"], utc=True, format="mixed")
        out = combined.iloc[order.argsort().to_numpy()].reset_index(drop=True)
        print(f"  merged with {len(existing):,} existing rows -> {len(out):,}")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"  wrote {len(out):,} rows to {path}")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    active = live_run_active(LUX_STORE)
    if active and not args.force:
        print(
            f"ERROR: Project Lux is trading right now -- {active}. IBKR meters "
            "historical requests per ACCOUNT; wait for the US session to close.",
            file=sys.stderr,
        )
        return 1

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    chunks = max(1, round(args.years * 12 / CHUNK_MONTHS))
    print(
        f"Fetching {symbols} 1m TRADES, {chunks} x {CHUNK} chunks "
        f"(~{args.years:g}y), pacing {SECONDS_BETWEEN_REQUESTS}s"
    )

    from ib_async import IB

    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=30)
    try:
        for symbol in symbols:
            minute = fetch_symbol(ib, symbol, chunks, "1 min", CHUNK)
            print(
                f"{symbol}: {len(minute):,} bars "
                f"{minute['timestamp'].min()} -> {minute['timestamp'].max()}"
            )
            write(minute, args.out_dir / f"{symbol.lower()}_1m.csv")
            time.sleep(SECONDS_BETWEEN_REQUESTS)
            if args.daily:
                daily = fetch_symbol(
                    ib, symbol, 1, "1 day", f"{max(1, round(args.years))} Y"
                )
                write(daily, args.out_dir / f"{symbol.lower()}_1d.csv")
                time.sleep(SECONDS_BETWEEN_REQUESTS)
    finally:
        ib.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
