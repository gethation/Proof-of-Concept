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

``us_rth_ovn`` (ccf_umc_ovn)  The us_rth rows, verbatim, plus an overnight
    window: TAIFEX day-session minutes (08:45-13:45) while UMC's overnight
    session (IBKR OVERNIGHT, 20:00-03:50 New York) is open. The roles swap
    there -- CCF is the liquid leg and prints nearly every minute, the ADR is
    a quoted book that rarely trades -- so the ADR price is the quote mid
    (IBKR BID_ASK bars: time-averaged bid and ask over the minute) and the
    file carries ``overseas_half_spread`` (USD) for the engine's cost. NaN on
    RTH rows, whose cost stays the registry's measured displacement.

``us_ovn``  The us_rth_ovn window and nothing else, over the span both the
    futures file and the quote file cover: for a futures leg with no night
    session, TAIFEX's day session against the ADR's overnight quote is the
    only time both legs exist. Every row carries ``overseas_half_spread``.
    No pair on main is declared on it; the model is here so a branch that
    studies such a pair adds a registry entry and nothing else.

Data contract (one row per minute, sorted, unique, tz-aware Taipei):

    timestamp, tw_close, tw_close_filled, tw_was_filled, tw_open,
    overseas_open, overseas_close, fx_open, fx_close, fair, spread
    [, tw_staleness_minutes, fx_staleness_minutes]        # us_rth only

``tw_open`` is the native futures bar's open where one exists and NaN where it
does not: it is the honest next-bar-open fill price, and its absence must stay
visible so the engine can label a close-basis fill instead of silently
substituting one (the old engine's worst shipped bug). **No mask columns**:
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
from lib.timeutil import TAIPEI_TZ, parse_taipei  # noqa: E402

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
    # present on a forward-filled row.
    if bool((frame["tw_open"].notna() & frame["tw_was_filled"]).any()):
        raise RuntimeError("tw_open present on a forward-filled row")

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
    night_start: int = NIGHT_START_MINUTE,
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
    night_clock = (minute >= night_start) | (minute <= NIGHT_END_MINUTE)

    night_start_day = pd.Series(local_day, index=observed)
    early = minute <= NIGHT_END_MINUTE
    night_start_day.loc[early] = night_start_day.loc[early] - pd.Timedelta(days=1)

    ranges: list[pd.DatetimeIndex] = []
    for session_day in sorted(set(local_day[day_clock])):
        start = session_day + pd.Timedelta(minutes=DAY_START_MINUTE)
        end = session_day + pd.Timedelta(minutes=DAY_END_MINUTE)
        ranges.append(pd.date_range(start, end, freq="min"))
    for session_day in sorted(set(night_start_day.loc[night_clock])):
        start = session_day + pd.Timedelta(minutes=night_start)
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
    index = build_taifex_session_index(observed, spec.night_start_minute)

    tw_close = pd.Series(tw_in["close"].to_numpy(), index=observed)
    tw_open = pd.Series(tw_in["open"].to_numpy(), index=observed)
    os_close = pd.Series(
        overseas["close"].to_numpy(), index=pd.DatetimeIndex(overseas["timestamp"])
    )
    os_open = pd.Series(
        overseas["open"].to_numpy(), index=pd.DatetimeIndex(overseas["timestamp"])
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
# us_rth_ovn: the us_rth rows plus TAIFEX's day session against UMC overnight
# --------------------------------------------------------------------------

# UMC's overnight session, New York local minutes: 20:00 to 03:50 (exclusive).
OVN_ET_START_MINUTE = 20 * 60
OVN_ET_END_MINUTE = 3 * 60 + 50
# A day's overnight window is kept only if a two-sided quote stood on at least
# this share of its minutes. A US holiday shuts the session while TAIFEX
# trades, and the venue then shows a stale pre-session book, not a market.
MIN_OVN_QUOTED_SHARE = 0.5
# An overnight row is kept only while the futures price it stands on is this
# fresh. The live system builds no window bar once CCF's last print is older
# than its carry ceiling (tw_leg_forward_fill_max_seconds = 900), so neither
# does this: the RTH rows' 240-minute cap is for a futures leg that is thin by
# nature at night, and the day session is not.
OVN_TW_STALENESS_MAX_MINUTES = 15.0
# The two whole-day filters below (a day's count of futures bars, its quoted
# share) are known only when the day is over. That is fine for what they are
# for -- a US holiday's stale book, a closed exchange -- and wrong as a way to
# pick active days out of a thin product: a pair that loses more than this
# share of its days to them would be backtested on a sample chosen in
# hindsight, so the build refuses it.
MAX_OVN_DAYS_DROPPED_SHARE = 0.10


def in_overnight_session(index: pd.DatetimeIndex) -> np.ndarray:
    et = index.tz_convert("America/New_York")
    minute = np.asarray(et.hour) * 60 + np.asarray(et.minute)
    return (minute >= OVN_ET_START_MINUTE) | (minute < OVN_ET_END_MINUTE)


def read_bidask(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Overnight quotes do not exist: {path}. Run "
            "scripts/ingest/ibkr_overnight.py first."
        )
    q = pd.read_csv(path)
    q["timestamp"] = pd.to_datetime(q["timestamp"], utc=True, format="mixed").dt.tz_convert(
        TAIPEI_TZ
    )
    if q["timestamp"].duplicated().any():
        raise RuntimeError(f"{path} has duplicate timestamps")
    q = q.sort_values("timestamp").reset_index(drop=True)
    # A two-sided book or nothing: a zero or crossed quote is not a price.
    ok = (q["avg_bid"] > 0) & (q["avg_ask"] > q["avg_bid"])
    return q[ok].reset_index(drop=True)


def build_overnight_rows(
    spec: PairSpec,
    tw: pd.DataFrame,
    fx: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    quotes = read_bidask(spec.overseas_ovn_bidask)
    quotes = quotes[(quotes["timestamp"] >= start) & (quotes["timestamp"] <= end)]

    tw_ts = pd.DatetimeIndex(tw["timestamp"])
    tw_minute = np.asarray(tw_ts.hour) * 60 + np.asarray(tw_ts.minute)
    day_bar = (tw_minute >= DAY_START_MINUTE) & (tw_minute <= DAY_END_MINUTE)
    # Only the days the frame spans: a day outside it has no quotes here by
    # construction, and must not be counted as a day that lost its session.
    day_tw = tw[day_bar & (tw_ts >= start) & (tw_ts <= end)]
    day_key = pd.DatetimeIndex(day_tw["timestamp"]).normalize()

    q_ts = pd.DatetimeIndex(quotes["timestamp"])
    q_minute = np.asarray(q_ts.hour) * 60 + np.asarray(q_ts.minute)
    q_window = (
        (q_minute >= DAY_START_MINUTE)
        & (q_minute <= DAY_END_MINUTE)
        & in_overnight_session(q_ts)
    )
    quotes = quotes[q_window]
    q_day = pd.DatetimeIndex(quotes["timestamp"]).normalize()

    pieces = []
    days_seen = days_dropped = 0
    for day, group in day_tw.groupby(day_key):
        days_seen += 1
        if len(group) < MIN_TW_BARS_PER_SESSION:
            print(f"Overnight {day.date()}: only {len(group)} TAIFEX day bars, skipped")
            days_dropped += 1
            continue
        # The window opens at the day session's first trade: before it, the
        # as-of CCF price would be last night's.
        first = group["timestamp"].iloc[0]
        close = day + pd.Timedelta(minutes=DAY_END_MINUTE)
        clock = pd.date_range(first, close, freq="min")
        clock = clock[in_overnight_session(clock)]
        if clock.empty:
            continue
        day_q = quotes[(q_day == day)]
        day_q = day_q[(day_q["timestamp"] >= first) & (day_q["timestamp"] <= close)]
        share = len(day_q) / len(clock)
        if share < MIN_OVN_QUOTED_SHARE:
            print(
                f"Overnight {day.date()}: two-sided quotes on {share:.0%} of "
                f"{len(clock)} window minutes, skipped (session closed?)"
            )
            days_dropped += 1
            continue
        pieces.append(day_q)
    if not pieces:
        raise RuntimeError("No overnight window survived the coverage filters")
    if days_dropped > MAX_OVN_DAYS_DROPPED_SHARE * days_seen:
        raise RuntimeError(
            f"{spec.name}: {days_dropped} of {days_seen} day sessions fail the whole-day "
            f"filters (more than {MAX_OVN_DAYS_DROPPED_SHARE:.0%}). Those filters are judged "
            "after the day is over; a sample that leans on them this much is selected in "
            "hindsight, and a backtest on it trades only the days that turned out active."
        )
    q = pd.concat(pieces, ignore_index=True)
    index = pd.DatetimeIndex(q["timestamp"])

    # FX staleness is cut by the minute here, not by the session as on RTH:
    # a Monday window opens before the onshore TWD market does, so its first
    # minutes carry Friday's rate -- a weekend, not an outage. A day that
    # loses most of its window to stale FX is an outage and goes whole.
    probe = asof_fx(fx, index, 1)
    stale = probe["fx_close_staleness_minutes"].to_numpy() > MAX_FX_STALENESS_MINUTES
    lost = pd.Series(stale, index=index.normalize()).groupby(level=0).mean()
    gone = set(lost[lost > 1 - MIN_OVN_QUOTED_SHARE].index)
    for day in sorted(gone):
        print(f"Overnight {day.date()}: FX stale on {lost[day]:.0%} of the window, skipped")
    trimmed = lost[(lost > 0) & ~lost.index.isin(list(gone))]
    if len(trimmed):
        print(
            f"Overnight: stale-FX minutes cut from {len(trimmed)} days "
            f"(median {trimmed.median():.1%} of a window)"
        )
    keep = ~stale & ~index.normalize().isin(list(gone))
    q = q[keep].reset_index(drop=True)
    index = pd.DatetimeIndex(q["timestamp"])

    tw_closes = pd.Series(tw["close"].to_numpy(), index=tw_ts)
    tw_opens = pd.Series(tw["open"].to_numpy(), index=tw_ts)
    tw_exact = tw_closes.reindex(index)
    union = tw_closes.index.union(index)
    tw_filled = tw_closes.reindex(union).sort_index().ffill().reindex(index)
    matched = pd.merge_asof(
        pd.DataFrame({"t": index}),
        tw[["timestamp"]].assign(tw_start=lambda d: d["timestamp"]),
        left_on="t",
        right_on="timestamp",
        direction="backward",
    )["tw_start"]
    tw_staleness = np.asarray((index - pd.DatetimeIndex(matched)).total_seconds() / 60.0)

    fresh = tw_staleness <= OVN_TW_STALENESS_MAX_MINUTES
    if not fresh.all():
        print(
            f"Overnight: {int((~fresh).sum()):,} rows dropped, futures price older than "
            f"{OVN_TW_STALENESS_MAX_MINUTES:.0f} minutes"
        )
        q = q[fresh].reset_index(drop=True)
        index = pd.DatetimeIndex(q["timestamp"])
        tw_exact, tw_filled = tw_exact[fresh], tw_filled[fresh]
        tw_staleness = tw_staleness[fresh]

    fx_aligned = asof_fx(fx, index, 1)
    mid = ((q["avg_bid"] + q["avg_ask"]) / 2).to_numpy()
    fair, spread = fair_and_spread(
        mid, fx_aligned["close"].to_numpy(), tw_filled.to_numpy(), spec.share_ratio
    )
    return pd.DataFrame(
        {
            "timestamp": index,
            "tw_close": tw_exact.to_numpy(),
            "tw_close_filled": tw_filled.to_numpy(),
            "tw_was_filled": tw_exact.isna().to_numpy(),
            "tw_staleness_minutes": np.asarray(tw_staleness),
            "tw_open": tw_opens.reindex(index).to_numpy(),
            # The BID_ASK bar is a time average over its minute, so the fill
            # price "at the open" is that minute's average mid -- a price
            # strictly after the signal bar, and the half-spread is charged on
            # top of it.
            "overseas_open": mid,
            "overseas_close": mid,
            "fx_open": fx_aligned["open"].to_numpy(),
            "fx_close": fx_aligned["close"].to_numpy(),
            "fx_staleness_minutes": fx_aligned["fx_close_staleness_minutes"].to_numpy(),
            "fair": fair,
            "spread": spread,
            "overseas_half_spread": ((q["avg_ask"] - q["avg_bid"]) / 2).to_numpy(),
        }
    )


def build_us_ovn(spec: PairSpec, args: argparse.Namespace) -> pd.DataFrame:
    """The overnight window alone: for a futures leg with no night session,
    the only minutes both legs trade. Same rows as build_us_rth_ovn's window,
    over the span both files cover -- a futures day past the quote file's
    end is outside the frame, not a day that lost its session."""
    tw = read_ohlcv(spec.tw_bars, "TW leg")
    fx = build_fx_series(paths.FX_IDC_SPLICE)
    quotes = read_bidask(spec.overseas_ovn_bidask)["timestamp"]
    start = max(tw["timestamp"].iloc[0], quotes.iloc[0].normalize())
    end = min(
        tw["timestamp"].iloc[-1],
        quotes.iloc[-1].normalize() + pd.Timedelta(days=1, minutes=-1),
    )
    if args.start:
        start = max(start, parse_taipei(args.start))
    if args.end:
        end = min(end, parse_taipei(args.end))
    tw = tw[(tw["timestamp"] >= start) & (tw["timestamp"] <= end)].reset_index(drop=True)
    frame = build_overnight_rows(spec, tw, fx, start, end)
    print(
        f"Overnight window: {len(frame):,} rows on "
        f"{pd.DatetimeIndex(frame['timestamp']).normalize().nunique()} days; "
        f"median half-spread {np.nanmedian(frame['overseas_half_spread']):.4f} USD"
    )
    return frame


def build_us_rth_ovn(spec: PairSpec, args: argparse.Namespace) -> pd.DataFrame:
    rth = build_us_rth(spec, args)
    rth["overseas_half_spread"] = np.nan
    tw = read_ohlcv(spec.tw_bars, "TW leg")
    fx = build_fx_series(paths.FX_IDC_SPLICE)
    # The RTH rows must not outlive the overnight file. Past its last day the
    # frame would be us_rth rows alone -- B0 wearing this pair's name, with
    # statistics still half made of a window that has stopped arriving. So the
    # frame ends with the RTH session that follows the file's last window.
    quotes_end = read_bidask(spec.overseas_ovn_bidask)["timestamp"].iloc[-1]
    cut = quotes_end.normalize() + pd.Timedelta(days=1, minutes=DAY_START_MINUTE)
    beyond = rth["timestamp"] >= cut
    if beyond.any():
        print(
            f"Overnight quotes end {quotes_end}: {int(beyond.sum()):,} later RTH rows "
            f"(to {rth['timestamp'].iloc[-1]}) are left out. Refresh the file with "
            "scripts/ingest/ibkr_overnight.py to extend this frame."
        )
        rth = rth[~beyond].reset_index(drop=True)
    # The overnight rows live inside the RTH frame's span, so a difference
    # between the two runs is the window, not a longer sample.
    start, end = rth["timestamp"].iloc[0], rth["timestamp"].iloc[-1]
    ovn = build_overnight_rows(spec, tw, fx, start, end)
    clash = set(rth["timestamp"]).intersection(ovn["timestamp"])
    if clash:
        raise RuntimeError(f"{len(clash)} overnight minutes collide with RTH minutes")
    frame = pd.concat([rth, ovn], ignore_index=True)
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    print(
        f"Overnight window: {len(ovn):,} rows on "
        f"{pd.DatetimeIndex(ovn['timestamp']).normalize().nunique()} days; "
        f"median half-spread {np.nanmedian(ovn['overseas_half_spread']):.4f} USD"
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
    elif spec.session_model == "us_rth_ovn":
        frame = build_us_rth_ovn(spec, args)
    elif spec.session_model == "us_ovn":
        frame = build_us_ovn(spec, args)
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
