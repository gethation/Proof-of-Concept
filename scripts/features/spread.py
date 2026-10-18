"""Build a pair's 1-minute spread file from the canonical bar series.

    python scripts/features/spread.py --pair qff_tsm
    python scripts/features/spread.py --pair ccf_umc

The spread is one formula everywhere:

    fair   = overseas_close * fx_close / share_ratio     # TWD per share
    spread = (fair - tw_close) / (fair + tw_close) * 200

A ratio, not a difference, so the series is comparable across price levels;
the x200 makes one spread unit ~= 1% of leg notional, which keeps the
book-crossing cost and the signal in the same units downstream.

Two market structures decide what index the formula is evaluated on:

``taifex_grid`` (qff_tsm)  The index is TAIFEX's session clock -- day
    08:45-13:45, night 17:25-05:00 -- synthesised from the clock so a minute
    with no futures trade still gets a row (forward-filled and flagged) rather
    than silently vanishing. The perp and FX legs trade continuously, so they
    are required to cover every index minute: a missing minute there is broken
    data, not a closed market.

``us_rth`` (ccf_umc)  The index is the NYSE UMC bars themselves -- the ADR
    only trades in RTH, so that is the binding window and the DST shift comes
    for free. The TAIFEX leg is aligned as-of (last close at or before each
    minute, staleness recorded); FX is the FX_IDC splice aligned on known-time
    so a coarse bar cannot leak hindsight.

Data contract (one row per minute, sorted, unique, tz-aware Taipei):

    timestamp, tw_close, tw_close_filled, tw_was_filled, tw_open,
    overseas_open, overseas_close, fx_open, fx_close, fair, spread,
    tw_high, tw_low, overseas_high, overseas_low
    [, tw_staleness_minutes, fx_staleness_minutes]        # us_rth only

``tw_open`` is the native futures bar's open where one exists and NaN where it
does not: it is the honest next-bar-open fill price, and its absence must stay
visible so the engine can label a close-basis fill instead of silently
substituting one (the old engine's worst shipped bug). ``tw_high`` /
``tw_low`` follow the same rule; ``overseas_high`` / ``overseas_low`` are the
overseas bar's own. Nothing in the default engine reads the four: they exist
for the intrabar-touch trigger (engine ``Params.trigger="hl"``), which builds
the spread bar leg by leg -- O-O, H-H, L-L, C-C. **No mask columns**:
session masks are derived by the engine from lib.pairs, deliberately -- the old
file-carried masks are how a weekend rule wrong for one pair reached it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lib import paths  # noqa: E402
from lib.barsio import read_ohlcv, write_frame_csv  # noqa: E402
from lib.fx import asof_fx, build_fx_series  # noqa: E402
from lib.pairs import PairSpec, get_pair  # noqa: E402
from lib.timeutil import parse_taipei  # noqa: E402

# TAIFEX equity-futures clock, Taipei local minutes past midnight.
DAY_START_MINUTE = 8 * 60 + 45
DAY_END_MINUTE = 13 * 60 + 45
NIGHT_START_MINUTE = 17 * 60 + 25
NIGHT_END_MINUTE = 5 * 60

# us_rth alignment quality gates (values inherited from the measured system).
MIN_TW_BARS_PER_SESSION = 30
TW_STALENESS_WARN_MINUTES = 15.0
TW_STALENESS_MAX_MINUTES = 240.0
MAX_FX_STALENESS_MINUTES = 720.0

REQUIRED_NON_NULL = [
    "tw_close_filled",
    "overseas_open",
    "overseas_close",
    "fx_open",
    "fx_close",
    "fair",
    "spread",
]


def fair_and_spread(
    overseas_close: np.ndarray,
    fx_close: np.ndarray,
    tw_close: np.ndarray,
    ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    fair = overseas_close * fx_close / ratio
    spread = (fair - tw_close) / (fair + tw_close) * 200
    return fair, spread


# --------------------------------------------------------------------------
# validation shared by both builders
# --------------------------------------------------------------------------


def check_output(frame: pd.DataFrame, ratio: float) -> None:
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    if not timestamps.is_unique:
        raise RuntimeError("Output timestamps are not unique")
    if not timestamps.is_monotonic_increasing:
        raise RuntimeError("Output timestamps are not sorted")

    counts = frame[REQUIRED_NON_NULL].isna().sum()
    bad = counts[counts > 0]
    if not bad.empty:
        raise RuntimeError(f"Output has unexpected missing values:\n{bad}")

    expected_filled = frame["tw_close"].isna()
    if not frame["tw_was_filled"].astype(bool).equals(expected_filled):
        raise RuntimeError("tw_was_filled must match missing tw_close rows")

    # tw_open exists exactly where a native bar printed, so it may never be
    # present on a forward-filled row. tw_high / tw_low follow the same rule.
    if bool((frame["tw_open"].notna() & frame["tw_was_filled"]).any()):
        raise RuntimeError("tw_open present on a forward-filled row")
    for column in ("tw_high", "tw_low"):
        if not frame[column].notna().equals(frame["tw_open"].notna()):
            raise RuntimeError(f"{column} must exist exactly where tw_open does")
    # A bar's high and low must bracket its open and close, on both legs.
    native = ~frame["tw_was_filled"].astype(bool)
    for leg, rows in (("tw", native), ("overseas", slice(None))):
        o, c = frame.loc[rows, f"{leg}_open"], frame.loc[rows, f"{leg}_close"]
        h, lo = frame.loc[rows, f"{leg}_high"], frame.loc[rows, f"{leg}_low"]
        if h.isna().any() or lo.isna().any():
            raise RuntimeError(f"{leg} high/low missing on a row that has a bar")
        bad = (h < np.maximum(o, c) - 1e-9) | (lo > np.minimum(o, c) + 1e-9)
        if bool(bad.any()):
            raise RuntimeError(
                f"{leg} high/low do not bracket open/close on {int(bad.sum())} rows, "
                f"first at {frame.loc[bad[bad].index[0], 'timestamp']}"
            )

    # Recompute the formula on three rows and insist the file agrees.
    for position in sorted({0, len(frame) // 2, len(frame) - 1}):
        row = frame.iloc[position]
        fair = row["overseas_close"] * row["fx_close"] / ratio
        expected = (
            (fair - row["tw_close_filled"]) / (fair + row["tw_close_filled"]) * 200
        )
        if abs(fair - row["fair"]) > 1e-9:
            raise RuntimeError(f"Fair-value check failed at row {position}")
        if abs(expected - row["spread"]) > 1e-9:
            raise RuntimeError(f"Spread check failed at row {position}")


# --------------------------------------------------------------------------
# taifex_grid: TAIFEX session clock, complete external legs
# --------------------------------------------------------------------------


def build_taifex_session_index(
    observed: pd.DatetimeIndex,
) -> pd.DatetimeIndex:
    """Every TAIFEX 1m session bar-start spanned by the observed bars.

    Built from the clock rather than from the observed bars, so a bar with no
    trade still gets a row. Day sessions are emitted for each local day with an
    observed day-session bar; night sessions for each observed night bar
    (bars 00:00-05:00 belong to the night session that started the previous
    calendar day).
    """
    minute = observed.hour * 60 + observed.minute
    local_day = observed.normalize()

    day_clock = (minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)
    night_clock = (minute >= NIGHT_START_MINUTE) | (minute <= NIGHT_END_MINUTE)

    night_start_day = pd.Series(local_day, index=observed)
    early = minute <= NIGHT_END_MINUTE
    night_start_day.loc[early] = night_start_day.loc[early] - pd.Timedelta(days=1)

    ranges: list[pd.DatetimeIndex] = []
    for session_day in sorted(set(local_day[day_clock])):
        start = session_day + pd.Timedelta(minutes=DAY_START_MINUTE)
        end = session_day + pd.Timedelta(minutes=DAY_END_MINUTE)
        ranges.append(pd.date_range(start, end, freq="min"))
    for session_day in sorted(set(night_start_day.loc[night_clock])):
        start = session_day + pd.Timedelta(minutes=NIGHT_START_MINUTE)
        end = session_day + pd.Timedelta(days=1, minutes=NIGHT_END_MINUTE)
        ranges.append(pd.date_range(start, end, freq="min"))

    if not ranges:
        raise RuntimeError("TW leg contains no recognized trading-session bars")

    index = pd.DatetimeIndex(ranges[0].append(ranges[1:]).sort_values().unique())
    return index[(index >= observed[0]) & (index <= observed[-1])]


def assert_covers(series: pd.Series, index: pd.DatetimeIndex, label: str) -> None:
    aligned = series.reindex(index)
    missing = aligned[aligned.isna()]
    if not missing.empty:
        raise RuntimeError(
            f"{label} is missing {len(missing)} of {len(index)} minutes in the "
            f"session index; first missing timestamp is {missing.index[0]}. "
            "A continuously-traded leg must cover the TAIFEX session clock -- "
            "this is broken data, not a closed market."
        )


def build_taifex_grid(spec: PairSpec, args: argparse.Namespace) -> pd.DataFrame:
    tw = read_ohlcv(spec.tw_bars, "TW leg")
    overseas = read_ohlcv(spec.overseas_bars, "overseas leg")
    fx = read_ohlcv(spec.fx_bars, "FX leg")

    # The engine can only trade minutes every leg covers, so the index is the
    # TAIFEX clock restricted to the intersection of coverage.
    start = max(t["timestamp"].iloc[0] for t in (tw, overseas, fx))
    end = min(t["timestamp"].iloc[-1] for t in (tw, overseas, fx))
    if args.start:
        start = max(start, parse_taipei(args.start))
    if args.end:
        end = min(end, parse_taipei(args.end))
    if start >= end:
        raise RuntimeError(f"Legs have no overlapping range ({start} >= {end})")
    print(f"Range: {start} -> {end}")

    tw_in = tw[(tw["timestamp"] >= start) & (tw["timestamp"] <= end)]
    observed = pd.DatetimeIndex(tw_in["timestamp"])
    index = build_taifex_session_index(observed)

    tw_close = pd.Series(tw_in["close"].to_numpy(), index=observed)
    tw_open = pd.Series(tw_in["open"].to_numpy(), index=observed)
    tw_high = pd.Series(tw_in["high"].to_numpy(), index=observed)
    tw_low = pd.Series(tw_in["low"].to_numpy(), index=observed)
    os_close = pd.Series(
        overseas["close"].to_numpy(), index=pd.DatetimeIndex(overseas["timestamp"])
    )
    os_open = pd.Series(
        overseas["open"].to_numpy(), index=pd.DatetimeIndex(overseas["timestamp"])
    )
    os_high = pd.Series(
        overseas["high"].to_numpy(), index=pd.DatetimeIndex(overseas["timestamp"])
    )
    os_low = pd.Series(
        overseas["low"].to_numpy(), index=pd.DatetimeIndex(overseas["timestamp"])
    )
    fx_close = pd.Series(fx["close"].to_numpy(), index=pd.DatetimeIndex(fx["timestamp"]))
    fx_open = pd.Series(fx["open"].to_numpy(), index=pd.DatetimeIndex(fx["timestamp"]))

    assert_covers(os_close, index, "overseas leg")
    assert_covers(fx_close, index, "FX leg")

    tw_aligned = tw_close.reindex(index)
    tw_filled = tw_aligned.ffill()
    if tw_filled.isna().any():
        raise RuntimeError("TW close still has missing values after forward-fill")

    fair, spread = fair_and_spread(
        os_close.reindex(index).to_numpy(),
        fx_close.reindex(index).to_numpy(),
        tw_filled.to_numpy(),
        spec.share_ratio,
    )

    return pd.DataFrame(
        {
            "timestamp": index,
            "tw_close": tw_aligned.to_numpy(),
            "tw_close_filled": tw_filled.to_numpy(),
            "tw_was_filled": tw_aligned.isna().to_numpy(),
            "tw_open": tw_open.reindex(index).to_numpy(),
            "overseas_open": os_open.reindex(index).to_numpy(),
            "overseas_close": os_close.reindex(index).to_numpy(),
            "fx_open": fx_open.reindex(index).to_numpy(),
            "fx_close": fx_close.reindex(index).to_numpy(),
            "fair": fair,
            "spread": spread,
            "tw_high": tw_high.reindex(index).to_numpy(),
            "tw_low": tw_low.reindex(index).to_numpy(),
            "overseas_high": os_high.reindex(index).to_numpy(),
            "overseas_low": os_low.reindex(index).to_numpy(),
        }
    )


# --------------------------------------------------------------------------
# us_rth: NYSE RTH index, as-of TAIFEX leg, spliced FX
# --------------------------------------------------------------------------


def us_session_day(timestamps: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Group a 21:30->04:00 (or 22:30->05:00) Taipei session onto one key."""
    return (timestamps - pd.Timedelta(hours=12)).normalize()


def build_us_rth(spec: PairSpec, args: argparse.Namespace) -> pd.DataFrame:
    tw = read_ohlcv(spec.tw_bars, "TW leg")
    us = read_ohlcv(spec.overseas_bars, "overseas leg")
    fx = build_fx_series(paths.FX_IDC_SPLICE)

    # The two equity legs bound the range; FX does not (its 1h series reaches
    # further back than either leg, and outages are handled below).
    start = max(tw["timestamp"].iloc[0], us["timestamp"].iloc[0])
    end = min(tw["timestamp"].iloc[-1], us["timestamp"].iloc[-1])
    if args.start:
        start = max(start, parse_taipei(args.start))
    if args.end:
        end = min(end, parse_taipei(args.end))
    print(f"Range: {start} -> {end}")

    us_in = us[(us["timestamp"] >= start) & (us["timestamp"] <= end)].copy()
    if us_in.empty:
        raise RuntimeError("No overseas bars inside the requested range")
    us_in["session_day"] = us_session_day(pd.DatetimeIndex(us_in["timestamp"]))

    # Drop US sessions during which the TAIFEX leg barely traded: the as-of
    # close would be hours stale and the spread would be built on a price from
    # another session (TAIFEX holiday, typically).
    kept_days = []
    for day, group in us_in.groupby("session_day"):
        first = group["timestamp"].iloc[0]
        last = group["timestamp"].iloc[-1]
        native = tw[
            (tw["timestamp"] >= first)
            & (tw["timestamp"] < last + pd.Timedelta(minutes=1))
        ]
        if len(native) >= MIN_TW_BARS_PER_SESSION:
            kept_days.append(day)
        else:
            print(
                f"Excluding session {day.date()}: {len(group)} US bars but only "
                f"{len(native)} native TAIFEX bars (TAIFEX likely closed)"
            )
    us_kept = us_in[us_in["session_day"].isin(kept_days)].copy()
    if us_kept.empty:
        raise RuntimeError("No sessions left after the TAIFEX-coverage filter")
    index = pd.DatetimeIndex(us_kept["timestamp"])

    # Drop whole sessions whose FX staleness exceeds the hard cap. (The old 1m
    # configuration defined this cap and never applied it -- an accident it
    # preserved for reproducibility. Applied deliberately here; expect a small
    # session-count difference against the old spread file.)
    probe = asof_fx(fx, index, 1)
    probe_days = us_session_day(pd.DatetimeIndex(probe["timestamp"]))
    worst = (
        pd.Series(probe["fx_close_staleness_minutes"].to_numpy(), index=probe_days)
        .groupby(level=0)
        .max()
    )
    bad = set(worst[worst > MAX_FX_STALENESS_MINUTES].index)
    if bad:
        for day in sorted(bad):
            print(
                f"Excluding session {day.date()}: FX staleness {worst[day]:.0f}min "
                f"exceeds {MAX_FX_STALENESS_MINUTES:.0f}min (FX feed outage)"
            )
        us_kept = us_kept[~us_kept["session_day"].isin(bad)].copy()
        index = pd.DatetimeIndex(us_kept["timestamp"])
        if index.empty:
            raise RuntimeError("No sessions left after the FX-staleness filter")

    # TAIFEX close as of each minute: exact match where a native bar printed,
    # forward-fill across no-trade minutes, staleness recorded.
    tw_closes = pd.Series(tw["close"].to_numpy(), index=pd.DatetimeIndex(tw["timestamp"]))
    tw_opens = pd.Series(tw["open"].to_numpy(), index=pd.DatetimeIndex(tw["timestamp"]))
    tw_highs = pd.Series(tw["high"].to_numpy(), index=pd.DatetimeIndex(tw["timestamp"]))
    tw_lows = pd.Series(tw["low"].to_numpy(), index=pd.DatetimeIndex(tw["timestamp"]))
    tw_exact = tw_closes.reindex(index)
    union = tw_closes.index.union(index)
    tw_filled = tw_closes.reindex(union).sort_index().ffill().reindex(index)
    matched = pd.merge_asof(
        pd.DataFrame({"session_start": index}),
        tw[["timestamp"]].assign(tw_start=lambda d: d["timestamp"]),
        left_on="session_start",
        right_on="timestamp",
        direction="backward",
    )["tw_start"]
    tw_staleness = (index - pd.DatetimeIndex(matched)).total_seconds() / 60.0

    fx_aligned = asof_fx(fx, index, 1)

    fair, spread = fair_and_spread(
        us_kept["close"].to_numpy(),
        fx_aligned["close"].to_numpy(),
        tw_filled.to_numpy(),
        spec.share_ratio,
    )

    frame = pd.DataFrame(
        {
            "timestamp": index,
            "tw_close": tw_exact.to_numpy(),
            "tw_close_filled": tw_filled.to_numpy(),
            "tw_was_filled": tw_exact.isna().to_numpy(),
            "tw_staleness_minutes": np.asarray(tw_staleness),
            "tw_open": tw_opens.reindex(index).to_numpy(),
            "overseas_open": us_kept["open"].to_numpy(),
            "overseas_close": us_kept["close"].to_numpy(),
            "fx_open": fx_aligned["open"].to_numpy(),
            "fx_close": fx_aligned["close"].to_numpy(),
            "fx_staleness_minutes": fx_aligned["fx_close_staleness_minutes"].to_numpy(),
            "fair": fair,
            "spread": spread,
            "tw_high": tw_highs.reindex(index).to_numpy(),
            "tw_low": tw_lows.reindex(index).to_numpy(),
            "overseas_high": us_kept["high"].to_numpy(),
            "overseas_low": us_kept["low"].to_numpy(),
        }
    )

    max_stale = float(frame["tw_staleness_minutes"].max())
    if max_stale > TW_STALENESS_MAX_MINUTES:
        raise RuntimeError(
            f"TAIFEX staleness {max_stale:.0f}min exceeds "
            f"{TW_STALENESS_MAX_MINUTES:.0f}min - the session filter is broken"
        )
    stale = int((frame["tw_staleness_minutes"] > TW_STALENESS_WARN_MINUTES).sum())
    if stale:
        print(
            f"WARNING: {stale} bars ({stale / len(frame):.1%}) use TAIFEX closes "
            f"older than {TW_STALENESS_WARN_MINUTES:.0f}min (max {max_stale:.0f}min)"
        )
    return frame


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def summarise(frame: pd.DataFrame, out_path: Path) -> None:
    print(
        f"\nRows: {len(frame):,} "
        f"({frame['timestamp'].iloc[0]} -> {frame['timestamp'].iloc[-1]})"
    )
    filled = frame["tw_was_filled"]
    print(
        f"TW-leg forward-filled rows: {int(filled.sum()):,} "
        f"({filled.mean():.1%}); native tw_open coverage "
        f"{frame['tw_open'].notna().mean():.1%}"
    )
    print(
        f"Spread: mean {frame['spread'].mean():.4f}, std {frame['spread'].std():.4f}, "
        f"min {frame['spread'].min():.4f}, max {frame['spread'].max():.4f}"
    )
    print(f"Wrote {out_path}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair", required=True)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    spec = get_pair(args.pair)
    out_path = args.out or paths.feature(spec.name, "spread_1m")

    if spec.session_model == "taifex_grid":
        frame = build_taifex_grid(spec, args)
    elif spec.session_model == "us_rth":
        frame = build_us_rth(spec, args)
    else:
        raise RuntimeError(f"Unknown session model: {spec.session_model}")

    check_output(frame, spec.share_ratio)
    write_frame_csv(frame, out_path)
    summarise(frame, out_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
