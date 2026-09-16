"""What the two books look like in the minutes the volume surge happens.

The fourth question, and the only one the bar files cannot answer: **does
crossing get cheaper or dearer at the close?** `data/bars` carries traded
prices and no quotes at all -- TAIFEX publishes none, and the UMC series is
trades -- so the engine charges one displacement constant per pair
(`lib/pairs.py`: 0.2317 spread units for ccf_umc, measured at CCF 121.50).
If the book behaves differently in the ramp window, a close-window rule's
economics are not the ones the backtest would charge it.

Project Lux stores every quote it ever acted on. This reads those stores
**read-only** and never writes to them.

    python scripts/research/close_book.py
    python scripts/research/close_book.py --self-test

DISPLACEMENT, IN THE REGISTRY'S OWN UNITS. The spread is
`(fair - ccf) / (fair + ccf) * 200`, so one spread unit is about 1% of leg
notional and a 1% move in either leg moves the spread by about one unit. The
one-way cost of crossing both books is therefore

    d = 100 * (0.5 * (umc_ask - umc_bid) / umc_mid
               + 0.5 * (ccf_ask - ccf_bid) / ccf_mid)

which is the same quantity `PairSpec.displacement` holds. Sanity: CCF's
0.5 TWD tick at 121.50 is 0.206 units for half a tick, plus roughly 0.013 for
UMC's half-cent at $20, which lands on the registry's 0.2317. That agreement is
the check that this is measuring the registry's number and not a different one.

THE SAMPLE IS SHORT AND IT IS THE ONLY ONE THERE IS. These stores begin when
the live system began; there is no archive of quotes before it. Every table
prints its session count.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

ET = "America/New_York"
LUX_DATA = Path(r"C:\Users\huang\workplace\Project-Lux\data")
STORES = (
    "live_ccf_umc_execute.sqlite3",
    "live_ccf_umc_execute.pre-master-20260905.sqlite3",
)
OUT = paths.RUNS / "study_umc_close"
# Quote rows arrive several times a minute; one row per leg per minute (the
# last) is what a minute bar would see, and keeps the two legs alignable. The
# reduction happens in SQL rather than in pandas because raw_json -- which is
# where the sizes are -- is a kilobyte a row and there are nearly a million of
# them. substr(observed_at, 1, 16) is 'YYYY-MM-DDTHH:MM': every row is stored
# with the same +08:00 offset, so the prefix is a Taipei minute key.
QUERY = """
    SELECT observed_at, source, symbol, price, bid, ask, raw_json
    FROM (
        SELECT *, ROW_NUMBER() OVER (
            PARTITION BY source, substr(observed_at, 1, 16)
            ORDER BY observed_at DESC
        ) AS rn
        FROM market_ticks
        WHERE bid IS NOT NULL AND ask IS NOT NULL
    )
    WHERE rn = 1
"""


def read_quotes(stores: list[Path]) -> pd.DataFrame:
    """Every quote both legs ever showed, one row per leg per minute.

    Opened `mode=ro` -- a live run may hold these files, and a study has no
    business writing to a trading store.
    """
    pieces = []
    for store in stores:
        if not store.exists():
            print(f"  (missing, skipped) {store}")
            continue
        uri = f"file:{store.as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            frame = pd.read_sql_query(QUERY, conn)
        frame["store"] = store.name
        pieces.append(frame)
        print(f"  {store.name}: {len(frame):,} quoted ticks")
    if not pieces:
        raise RuntimeError("no Project Lux stores found")
    quotes = pd.concat(pieces, ignore_index=True)
    quotes["ts"] = pd.to_datetime(
        quotes["observed_at"], utc=True, format="mixed"
    ).dt.tz_convert(TAIPEI_TZ)
    quotes["leg"] = quotes["source"].map(
        {"ibkr_umc": "umc", "fubon_ccf": "ccf"}
    )
    quotes = quotes[quotes["leg"].notna()].copy()
    quotes["mid"] = (quotes["bid"] + quotes["ask"]) / 2.0
    quotes["half_spread_pct"] = (
        100.0 * 0.5 * (quotes["ask"] - quotes["bid"]) / quotes["mid"]
    )
    # A crossed or zero-width quote is a feed artifact, not a book.
    quotes = quotes[(quotes["ask"] > quotes["bid"]) & (quotes["mid"] > 0)]
    quotes["minute"] = quotes["ts"].dt.floor("min")
    quotes["touch_size"] = [
        touch_size(leg, raw)
        for leg, raw in zip(quotes["leg"], quotes["raw_json"])
    ]
    last = (
        quotes.sort_values("ts")
        .groupby(["leg", "minute"], as_index=False)
        .last()
    )
    return last.drop(columns=["raw_json"])


def touch_size(leg: str, raw: str) -> float:
    """Size resting at the touch, averaged over the two sides.

    A one-tick spread says nothing about how much can be done at it, and the
    surge question is precisely whether the close brings size. UMC's feed gives
    top of book only; CCF's gives five levels and the top one is taken, so the
    two are the same measurement -- in their own units, shares against
    contracts, which is why they are never added together.
    """
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return np.nan
    if leg == "umc":
        bid, ask = payload.get("bid_size"), payload.get("ask_size")
    else:
        books = payload.get("books") or {}
        bids, asks = books.get("bids") or [], books.get("asks") or []
        bid = bids[0].get("size") if bids else None
        ask = asks[0].get("size") if asks else None
    if bid is None or ask is None:
        return np.nan
    return (float(bid) + float(ask)) / 2.0


def to_session_grid(quotes: pd.DataFrame) -> pd.DataFrame:
    """One row per minute with both legs' half-spreads and minutes-to-close.

    The session key is the New York date, and the close is that session's last
    quoted minute -- the live system stops at the close, so its own last minute
    is the honest anchor and needs no DST arithmetic.
    """
    wide = quotes.pivot(index="minute", columns="leg",
                        values="half_spread_pct")
    wide.columns = [f"half_{c}" for c in wide.columns]
    prices = quotes.pivot(index="minute", columns="leg", values="mid")
    prices.columns = [f"mid_{c}" for c in prices.columns]
    sizes = quotes.pivot(index="minute", columns="leg", values="touch_size")
    sizes.columns = [f"size_{c}" for c in sizes.columns]
    grid = wide.join(prices).join(sizes).reset_index()
    grid = grid.dropna(subset=["half_umc", "half_ccf"])
    et = grid["minute"].dt.tz_convert(ET)
    grid["date"] = et.dt.date
    grid["et_minute"] = et.dt.hour * 60 + et.dt.minute
    grid = grid.sort_values("minute")
    last_minute = grid.groupby("date")["et_minute"].transform("max")
    grid["to_close"] = last_minute - grid["et_minute"]
    grid["displacement"] = grid["half_umc"] + grid["half_ccf"]
    return grid


def by_window(grid: pd.DataFrame, spec) -> pd.DataFrame:
    """The registry's displacement against the observed one, window by window."""
    bands = [
        ("last 1 min", grid["to_close"] < 1),
        ("last 5 min", grid["to_close"] < 5),
        ("last 15 min", grid["to_close"] < 15),
        ("last 30 min", grid["to_close"] < 30),
        ("30-60 min out", (grid["to_close"] >= 30) & (grid["to_close"] < 60)),
        ("60+ min out", grid["to_close"] >= 60),
        ("whole session", pd.Series(True, index=grid.index)),
    ]
    regime = spec.regimes[-1]
    rows = []
    for label, mask in bands:
        part = grid[mask]
        if part.empty:
            continue
        # The registry's constant scales 1/price, exactly as the engine does
        # per bar; comparing it at its reference price would flatter or damn it
        # for nothing but where CCF happens to be trading.
        scaled = regime.displacement * regime.displacement_ref_price / part["mid_ccf"]
        rows.append(
            {
                "window": label,
                "minutes": int(len(part)),
                "half_umc": float(part["half_umc"].median()),
                "half_ccf": float(part["half_ccf"].median()),
                "displacement": float(part["displacement"].median()),
                "size_umc": float(part["size_umc"].median()),
                "size_ccf": float(part["size_ccf"].median()),
                "registry_scaled": float(scaled.median()),
                "observed_over_registry": float(
                    (part["displacement"] / scaled).median()
                ),
            }
        )
    return pd.DataFrame(rows)


def per_minute(grid: pd.DataFrame, limit: int = 45) -> pd.DataFrame:
    tail = grid[grid["to_close"] <= limit]
    grouped = tail.groupby("to_close")
    return pd.DataFrame(
        {
            "minutes": grouped.size(),
            "half_umc": grouped["half_umc"].median(),
            "half_ccf": grouped["half_ccf"].median(),
            "displacement": grouped["displacement"].median(),
            "size_umc": grouped["size_umc"].median(),
            "size_ccf": grouped["size_ccf"].median(),
        }
    ).reset_index()


def self_test() -> None:
    minutes = pd.date_range("2026-09-10 21:30", periods=6, freq="min",
                            tz=TAIPEI_TZ)
    rows = []
    for leg, bid, ask in (("umc", 20.0, 20.01), ("ccf", 120.0, 120.5)):
        for minute in minutes:
            rows.append(
                {"leg": leg, "minute": minute, "bid": bid, "ask": ask,
                 "mid": (bid + ask) / 2, "touch_size": 100.0,
                 "half_spread_pct": 100 * 0.5 * (ask - bid) / ((bid + ask) / 2)}
            )
    grid = to_session_grid(pd.DataFrame(rows))
    assert len(grid) == 6, grid
    # UMC: half a cent on 20.005 = 0.0250%. CCF: 0.25 on 120.25 = 0.2079%.
    assert np.isclose(grid["half_umc"].iloc[0], 0.024994, atol=1e-5), grid
    assert np.isclose(grid["half_ccf"].iloc[0], 0.207900, atol=1e-5), grid
    assert np.isclose(grid["displacement"].iloc[0], 0.232894, atol=1e-5)
    # The last minute of the session must be to_close 0, the first 5.
    assert grid["to_close"].iloc[-1] == 0 and grid["to_close"].iloc[0] == 5
    table = by_window(grid, get_pair("ccf_umc"))
    assert set(table["window"]) >= {"last 1 min", "whole session"}
    print("close_book self-test: ok")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lux-data", type=Path, default=LUX_DATA)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--self-test", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    args.out.mkdir(parents=True, exist_ok=True)

    print("Reading Project Lux quote archives (read-only):")
    quotes = read_quotes([args.lux_data / name for name in STORES])
    grid = to_session_grid(quotes)
    grid.to_csv(args.out / "book_grid.csv", index=False)

    spec = get_pair("ccf_umc")
    windows = by_window(grid, spec)
    windows.to_csv(args.out / "book_windows.csv", index=False)
    minutes = per_minute(grid)
    minutes.to_csv(args.out / "book_per_minute.csv", index=False)

    sessions = grid["date"].nunique()
    print(
        f"\n{len(grid):,} minutes with both legs quoted, over {sessions} "
        f"sessions ({grid['date'].min()} to {grid['date'].max()})\n"
    )
    print("Half-spreads and the one-way cost of crossing both books, in spread "
          "units (1 unit ~ 1% of leg notional):\n")
    print(windows.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(
        f"\nThe registry charges {spec.regimes[-1].displacement:.4f} at CCF "
        f"{spec.regimes[-1].displacement_ref_price:.2f}, rescaled 1/price per "
        "bar. observed_over_registry above 1 means the engine is charging too "
        "little in that window."
    )
    print("\nThe last 45 minutes, minute by minute (median):\n")
    print(
        minutes.to_string(index=False, float_format=lambda v: f"{v:,.4f}")
    )
    print(f"\nWrote tables to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
