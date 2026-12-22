"""Clocks, sessions and the masks a run trades under.

Derived here from lib.pairs and the bar's own timestamp, never read from a
data file: the old file-carried masks are how a weekend rule wrong for one
pair reached it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib.pairs import PairSpec
from lib.timeutil import TAIPEI_TZ

# TAIFEX equity-futures clock, Taipei local minutes past midnight.
DAY_START_MINUTE = 8 * 60 + 45
DAY_END_MINUTE = 13 * 60 + 45
NIGHT_START_MINUTE = 17 * 60 + 25
NIGHT_END_MINUTE = 5 * 60

DAY_NS = 86_400_000_000_000


def asi8_ns(index: pd.DatetimeIndex) -> np.ndarray:
    """Epoch nanoseconds regardless of the index's storage resolution.

    pandas 3.0 stores many indexes at microsecond resolution, so a bare
    ``.asi8`` against nanosecond constants is silently off by 1000x -- enough
    to disable every time-gap rule in this engine while looking plausible.
    """
    return index.as_unit("ns").asi8


TAIPEI_OFFSET_MINUTES = 8 * 60  # the year round: Taiwan has kept no summer time since 1979


def minute_of_day(index: pd.DatetimeIndex) -> np.ndarray:
    """Minutes past local midnight, per bar.

    Every session rule asks this of every bar, and on a Taipei index the
    fixed offset answers it with integer arithmetic, some twenty times faster
    than index.hour, which consults the timezone's rules a bar at a time.
    """
    if str(index.tz) == TAIPEI_TZ and (len(index) == 0 or index[0].year >= 1980):
        a_minute = 60 * {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}[index.unit]
        return (index.asi8 // a_minute + TAIPEI_OFFSET_MINUTES) % 1440
    return np.asarray(index.hour) * 60 + np.asarray(index.minute)


def taifex_session_keys(
    index: pd.DatetimeIndex, night_start: int = NIGHT_START_MINUTE
) -> np.ndarray:
    """Session key per bar: the session's start date + day/night half."""
    minute = minute_of_day(index)
    day = (minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)
    night_late = minute >= night_start
    night_early = minute <= NIGHT_END_MINUTE
    outside = ~(day | night_late | night_early)
    if outside.any():
        raise RuntimeError(
            f"{int(outside.sum())} bars sit outside the TAIFEX session clock, "
            f"first at {index[outside][0]}"
        )
    start_day = asi8_ns(index.normalize()).copy()
    start_day[night_early] -= DAY_NS
    # day session sorts before the night session that starts the same date
    half = np.where(day, 0, 1)
    return (start_day // DAY_NS) * 2 + half


def taifex_night_bars(
    index: pd.DatetimeIndex, night_start: int = NIGHT_START_MINUTE
) -> np.ndarray:
    """True on TAIFEX night-session bars (night_start through 05:00 Taipei;
    17:25 for stock futures, the pair's own ``night_start_minute`` otherwise)."""
    minute = minute_of_day(index)
    return (minute >= night_start) | (minute <= NIGHT_END_MINUTE)


def after_close_bars(spec: PairSpec, index: pd.DatetimeIndex) -> np.ndarray:
    """True on the rows TAIFEX no longer trades on: 13:45 and 05:00.

    The clock runs to them inclusive, as the live system's does, so the minute
    feeds the statistics and marks the book. But trading stops at 13:45:00 and
    05:00:00. A few of these rows hold a print, the auction's last; on the rest
    a signal of the minute before "fills" at a forward-filled futures price
    after the close. NYSE's own sessions end before either.
    """
    if spec.session_model == "us_rth":
        return np.zeros(len(index), dtype=bool)
    minute = minute_of_day(index)
    closed = minute == DAY_END_MINUTE
    if spec.session_model == "taifex_grid":
        closed |= minute == NIGHT_END_MINUTE
    return closed


def roll_bars(
    spec: PairSpec, index: pd.DatetimeIndex, tw_native: np.ndarray, contract: pd.Series | None
) -> tuple[np.ndarray, np.ndarray]:
    """(roll_close, roll_block) per bar, from the contract each bar's futures
    price belongs to (the spread file's ``tw_contract``; None = not known).

    The next month trades at another price: on the twelve rolls of 2026 it was
    above the old one every time, by up to 1.8%. A position held across books
    that step as profit or loss, so the book is flat at each roll.

    ``roll_close`` marks the last bar on which the old contract PRINTED: the
    forced close happens there, at a futures price and an overseas price of
    the same minute. The bar just before the new contract's first is the wrong
    place on a grid that forward-fills -- a thin contract's last print can be
    hours old by then, and closing against it books the overseas leg's move
    since as profit or loss. ``roll_block`` covers that bar through the last
    one before the new contract: no entry signal and no entry fill, so nothing
    opens on the old contract's dying price and no order signalled on one
    contract fills on the other.
    """
    n = len(index)
    roll_close = np.zeros(n, dtype=bool)
    roll_block = np.zeros(n, dtype=bool)
    if contract is None:
        return roll_close, roll_block
    known = contract.reset_index(drop=True).ffill()
    before = known.shift()
    native = np.flatnonzero(np.asarray(tw_native, dtype=bool) & ~after_close_bars(spec, index))
    for pos in np.flatnonzero((before.notna() & (known != before)).to_numpy(dtype=bool)):
        printed = native[native < pos]
        if len(printed) == 0:
            continue  # the old contract never printed here: nothing to close
        last = int(printed[-1])
        roll_close[last] = True
        roll_block[last:pos] = True
    return roll_close, roll_block


def us_session_keys(index: pd.DatetimeIndex) -> np.ndarray:
    return asi8_ns((index - pd.Timedelta(hours=12)).normalize()) // DAY_NS


def ovn_bars(index: pd.DatetimeIndex) -> np.ndarray:
    """True on an overnight-window bar: the TAIFEX day clock.

    NYSE RTH is 21:30-05:00 Taipei at its widest, so it never touches
    08:45-13:45 and the clock alone tells the two windows apart.
    """
    minute = minute_of_day(index)
    return (minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)


def us_rth_ovn_session_keys(index: pd.DatetimeIndex) -> np.ndarray:
    """Session key per bar, in time order: RTH of US date X is 2X+1, the
    overnight window on Taipei date D is 2D -- after RTH(D-1), which ends at
    04:00/05:00 on D, and before RTH(D), which starts at 21:30/22:30 on D."""
    ovn = ovn_bars(index)
    rth_key = us_session_keys(index) * 2 + 1
    ovn_key = (asi8_ns(index.normalize()) // DAY_NS) * 2
    return np.where(ovn, ovn_key, rth_key)


def sharpe_sample_bars(
    spec: PairSpec, index: pd.DatetimeIndex, session_id: np.ndarray
) -> np.ndarray:
    """The bars ``sharpe_daily`` samples equity on: one a trading day.

    The ratio is annualised by 252 days, so every model has to be sampled on
    days, and two of the three hold two sessions in one. Sampling each session
    halves the horizon of every return and still multiplies by the square root
    of 252: qff_tsm read 3.32 that way and 4.83 by the day, next to a ccf_umc
    figure that was daily all along.

    * us_rth: each session's last bar; a session is a day.
    * us_rth_ovn: the same bars, the NYSE closes, so it compares with us_rth.
    * taifex_grid: the last bar of each date's day session and the night
      session that opens that evening.

    The frame's final bar is always one, so no PnL is left out.
    """
    if len(index) == 0:
        return np.zeros(0, dtype=bool)
    day = session_id
    if spec.session_model == "taifex_grid":
        day = taifex_session_keys(index, spec.night_start_minute) // 2
    last = np.append(day[1:] != day[:-1], True)
    if spec.session_model == "us_rth_ovn":
        last &= ~ovn_bars(index)
        last[-1] = True
    return last


def build_masks(
    spec: PairSpec, index: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(session_id, entry_allowed, close_allowed, force_close, is_halt) per bar.

    ``entry_allowed`` is False throughout any session whose following session
    starts more than ``halt_gap_hours`` later, when the pair carries the
    weekend/halt rule; the session's last bar gets ``force_close``. The final
    bar of the data always force-closes so no position dangles, labelled
    end-of-data rather than halt. Session policies (``entry_sessions`` /
    ``exit_sessions``) further restrict which bars may open or close a
    position; ``entry_allowed`` is always a subset of ``close_allowed``.
    """
    if spec.session_model == "taifex_grid":
        keys = taifex_session_keys(index, spec.night_start_minute)
    elif spec.session_model == "us_rth":
        keys = us_session_keys(index)
    elif spec.session_model == "us_rth_ovn":
        keys = us_rth_ovn_session_keys(index)
    else:
        raise RuntimeError(f"Unknown session model: {spec.session_model}")

    n = len(index)
    session_id = np.zeros(n, dtype=np.int64)
    session_id[1:] = np.cumsum(keys[1:] != keys[:-1])

    entry_allowed = np.ones(n, dtype=bool)
    close_allowed = np.ones(n, dtype=bool)
    force_close = np.zeros(n, dtype=bool)
    is_halt = np.zeros(n, dtype=bool)

    after_close = after_close_bars(spec, index)
    entry_allowed &= ~after_close
    close_allowed &= ~after_close
    policy = (spec.entry_sessions, spec.exit_sessions)
    if policy != ("all", "all"):
        if spec.session_model != "us_rth_ovn":
            raise RuntimeError(f"{spec.session_model} has one kind of session: there is none to choose")
        if policy not in (("rth", "all"), ("rth", "rth")):
            raise RuntimeError(
                f"entry_sessions / exit_sessions {policy} is none of all/all, rth/all, rth/rth; "
                "a position opened in the window could not be closed promptly under exits 'rth'"
            )
        ovn = ovn_bars(index)
        entry_allowed &= ~ovn
        if spec.exit_sessions == "rth":
            close_allowed &= ~ovn

    last_of_session = np.zeros(n, dtype=bool)
    last_of_session[:-1] = session_id[1:] != session_id[:-1]
    last_of_session[-1] = True

    if spec.weekend_force_close:
        ts_ns = asi8_ns(index)
        halt_gap_ns = int(spec.halt_gap_hours * 3600 * 1e9)
        last_positions = np.flatnonzero(last_of_session)
        for pos in last_positions[:-1]:
            if (ts_ns[pos + 1] - ts_ns[pos]) > halt_gap_ns:
                entry_allowed[session_id == session_id[pos]] = False
                # A row after the close takes no fill, a forced one included:
                # the close lands on the bar before it.
                at = pos
                if after_close[pos] and pos > 0 and session_id[pos - 1] == session_id[pos]:
                    at = pos - 1
                force_close[at] = True
                is_halt[at] = True

    force_close[-1] = True  # end of data
    return session_id, entry_allowed, close_allowed, force_close, is_halt
