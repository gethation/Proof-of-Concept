"""Overseas legs for TAIFEX's US index futures against Binance's ETF perps.

    python scripts/research/us_index_perp_bars.py

Writes, for each pair in PAIRS below:

    data/bars/us_index_perp/<name>_leg_1m.csv   perp OHLC x k_t, in index points
    data/bars/us_index_perp/fx_one_1m.csv       a constant 1.0 "FX" series
    data/bars/us_index_perp/<name>_rolls.csv    each roll, its k step and evidence

**Why a scaled leg and a unit FX.** The spread formula everywhere is
``fair = overseas * fx / share_ratio``. UNF and SPF are quoted in index points
(TWD 50 / 200 per point); QQQ and SPY perps in USDT per ETF share. Both legs
reference a USD index, so the TWD rate has no place in their relation: put it
in and a 0.3% move in USD/TWD reads as a 0.3% mispricing. The leg is
therefore the perp multiplied into index points (NDX ~= 41.3 x QQQ,
SPX ~= 10.07 x SPY) and FX is 1. The engine's sizing (qty = notional / leg
price) and funding (rate x qty x leg price) stay right in TWD; the perp's PnL
is booked without the USD->TWD conversion, an error of (perp move) x (FX move),
~0.003% of notional on a 1% / 0.3% pair of moves.

**Why k steps at each roll.** A future's price carries the index's financing
to expiry, ~1% a quarter here, so the futures/ETF ratio decays inside a
contract and jumps back when the front month rolls. A rolling-window z-score
would read the jump as a 1% mispricing. At each roll k is multiplied by the
calendar ratio new/old, measured BEFORE the roll from each contract's own
prints against the perp at the same minute (median over the last
CAL_DAYS trade dates on which the old contract was front), so the step uses
nothing the market had not shown by then. The spread stays continuous; the
engine force-closes at each roll (PairSpec.roll_breaks), so no position books
the calendar spread as profit.

Dividends are NOT adjusted: QQQ goes ex on the Monday after the March/June/
September/December expiry (~0.13%), SPY on the expiry Friday itself (~0.3%).
Whether Binance's perp index drops with them is not documented; the spread
carries whatever happened.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lib import paths  # noqa: E402
from lib.barsio import read_ohlcv, write_bars_csv  # noqa: E402
from taifex_ticks import normalize_time_sales, read_csv_from_zip  # noqa: E402

OUT = paths.BARS / "us_index_perp"
CAL_DAYS = 5


@dataclass(frozen=True)
class LegSpec:
    name: str
    product: str
    fut_bars: Path
    perp_bars: Path


PAIRS = [
    LegSpec("unf_qqq", "UNF", paths.TAIFEX / "unf1_1m.csv", paths.BINANCE / "qqqusdtp_1m.csv"),
    LegSpec("spf_spy", "SPF", paths.TAIFEX / "spf1_1m.csv", paths.BINANCE / "spyusdtp_1m.csv"),
]


def read_fut(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["contract_month"] = frame["contract_month"].astype(str)
    return frame


def all_month_ticks(product: str, dates: list[str]) -> pd.DataFrame:
    """Every outright print of `product` on the given source trade dates."""
    parts = []
    for date in dates:
        path = paths.TAIFEX_RAW / f"Daily_{date.replace('-', '_')}.zip"
        part = normalize_time_sales(read_csv_from_zip(path), path, date, product)
        if not part.empty:
            parts.append(part[part["leg_order"].eq(0)])
    ticks = pd.concat(parts, ignore_index=True)
    ticks["minute"] = ticks["timestamp"].dt.floor("min")
    return ticks


def calendar_ratio(
    spec: LegSpec, fut: pd.DataFrame, perp_close: pd.Series, old: str, new: str, switch: pd.Timestamp
) -> dict:
    """new/old, each contract's own prints over the perp at the same minute."""
    before = fut[(fut["timestamp"] < switch) & fut["contract_month"].eq(old)]
    zip_dates = sorted(
        p.stem[6:].replace("_", "-") for p in paths.TAIFEX_RAW.glob("Daily_*.zip")
    )
    last_day = before["timestamp"].iloc[-1]
    # source trade dates whose zip can hold pre-switch prints: the last
    # CAL_DAYS zips dated on or before the old contract's last front print
    eligible = [d for d in zip_dates if d <= (last_day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
    dates = eligible[-CAL_DAYS:]
    ticks = all_month_ticks(spec.product, dates)
    ticks = ticks[ticks["timestamp"] < switch]
    ratios = {}
    counts = {}
    for month in (old, new):
        mine = ticks[ticks["contract_month"].eq(month)]
        per_minute = mine.groupby("minute")["price"].last()
        joined = per_minute.to_frame("fut").join(perp_close.rename("perp"), how="inner")
        ratios[month] = float((joined["fut"] / joined["perp"]).median())
        counts[month] = len(joined)
    return {
        "switch": switch,
        "old": old,
        "new": new,
        "dates": f"{dates[0]}..{dates[-1]}",
        "old_minutes": counts[old],
        "new_minutes": counts[new],
        "old_ratio": ratios[old],
        "new_ratio": ratios[new],
        "step": ratios[new] / ratios[old],
    }


def build(spec: LegSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    fut = read_fut(spec.fut_bars)
    perp = read_ohlcv(spec.perp_bars, "perp leg")
    perp = perp.set_index(pd.DatetimeIndex(perp["timestamp"]))
    fut = fut[fut["timestamp"] >= perp.index[0]].reset_index(drop=True)

    # k of the first contract: its median ratio on the first trade date
    first_day = fut["timestamp"].iloc[0].normalize()
    head = fut[fut["timestamp"] < first_day + pd.Timedelta(days=1, hours=5)]
    head = head.set_index("timestamp")[["close"]].join(perp["close"].rename("perp"), how="inner")
    k0 = float((head["close"] / head["perp"]).median())

    switches = fut.index[fut["contract_month"].ne(fut["contract_month"].shift())][1:]
    rolls = []
    for pos in switches:
        rolls.append(
            calendar_ratio(
                spec,
                fut,
                perp["close"],
                fut.loc[pos - 1, "contract_month"],
                fut.loc[pos, "contract_month"],
                fut.loc[pos, "timestamp"],
            )
        )
    roll_frame = pd.DataFrame(rolls)

    k = pd.Series(k0, index=perp.index)
    level = k0
    for roll in rolls:
        level *= roll["step"]
        k[k.index >= roll["switch"]] = level
    if not roll_frame.empty:
        roll_frame["k_after"] = k0 * roll_frame["step"].cumprod()
    roll_frame.attrs["k0"] = k0

    leg = pd.DataFrame(
        {
            "timestamp": perp.index,
            "open": perp["open"].to_numpy() * k.to_numpy(),
            "high": perp["high"].to_numpy() * k.to_numpy(),
            "low": perp["low"].to_numpy() * k.to_numpy(),
            "close": perp["close"].to_numpy() * k.to_numpy(),
            "volume": perp["volume"].to_numpy(),
        }
    )
    return leg, roll_frame


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    span_start, span_end = None, None
    for spec in PAIRS:
        leg, rolls = build(spec)
        write_bars_csv(leg, OUT / f"{spec.name}_leg_1m.csv", f"{spec.name} leg", merge=False)
        rolls.to_csv(OUT / f"{spec.name}_rolls.csv", index=False)
        print(f"\n{spec.name}: k0 {rolls.attrs['k0']:.4f}, {len(leg):,} bars")
        if not rolls.empty:
            print(rolls.to_string(index=False))
        span_start = leg["timestamp"].iloc[0] if span_start is None else min(span_start, leg["timestamp"].iloc[0])
        span_end = leg["timestamp"].iloc[-1] if span_end is None else max(span_end, leg["timestamp"].iloc[-1])

    stamps = pd.date_range(span_start, span_end, freq="min")
    one = pd.DataFrame(
        {"timestamp": stamps, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 0.0}
    )
    write_bars_csv(one, OUT / "fx_one_1m.csv", "unit FX", merge=False)
    print(f"\nunit FX: {len(one):,} minutes {stamps[0]} -> {stamps[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
