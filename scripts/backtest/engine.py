"""The backtest engine: executable-price mean reversion on a pair spread.

    python scripts/backtest/engine.py --pair qff_tsm --window 1950 --entry-z 2 --exit-z 0.25
    python scripts/backtest/engine.py --self-test

Everything here follows one discipline: the edge and the cost of crossing two
order books are the same order of magnitude, so any place where cost is
modelled casually produces a profitable-looking strategy that does not exist.

The one idea that must not come apart -- **displacement** (half the round-trip
book width, in spread units) is applied in two places that must move together:

1. the entry/exit thresholds shift: ``z_short = z - disp/std`` and
   ``z_long = z + disp/std``; a short entry is judged on z_short, and closing
   flips the side, so a short exits on ``z_long < -exit_z``;
2. every fill is charged ``notional * displacement / 100`` per side
   (a spread unit is already a percent, hence /100).

Both live in this file, a few lines apart, so they cannot drift.

Other rules carried from the measured system (see docs and lib.pairs):

* Signal at a bar's close, fill at the next tradable bar's open. If a leg has
  no native open at the fill bar, the fill is taken at the forward-filled
  close and **labelled** ``close`` -- never silently substituted.
* An entry that cannot fill within ``max_entry_delay_minutes`` is cancelled.
* Rolling windows count bars, not time: a window spanning a data hole wider
  than the widest legitimate weekend is invalid and takes no entries.
* The mean and sigma behind the z-score are pluggable (``Params.mean_kind``,
  ``sigma_kind``, ``sigma_window``); the defaults are the original rolling
  mean and sample std over ``window``, bit for bit. The session-anchored
  means (``session_close`` / ``session_mean`` over ``mean_sessions``) hold
  one level for a whole session, built from completed sessions only.
* The entry threshold can depend on the phase of the session
  (``open_minutes`` / ``open_entry_z`` for the first minutes, ``close_minutes``
  / ``close_entry_z`` for the last); None inherits, so the default is the
  previous engine bit for bit.
* Session masks are derived here from lib.pairs, not read from data files.
  For a pair whose overseas leg trades through a TAIFEX halt (qff_tsm), the
  last session before any halt longer than ``halt_gap_hours`` takes no new
  entries and force-closes on its final bar.
* Displacement is guarded on the **resolved per-bar value**, not on any input
  parameter.
* Results are reported in ticks per contract, using the tick in force at the
  trade's ENTRY time.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.ibkr_fees import (  # noqa: E402
    DAYS_PER_YEAR,
    carry_rate_annual,
    ibkr_adr_fee_usd,
    ibkr_cfd_fee_usd,
)
from lib.pairs import PairSpec, Regime, get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ, format_taipei  # noqa: E402

# TAIFEX equity-futures clock, Taipei local minutes past midnight.
DAY_START_MINUTE = 8 * 60 + 45
DAY_END_MINUTE = 13 * 60 + 45
NIGHT_START_MINUTE = 17 * 60 + 25
NIGHT_END_MINUTE = 5 * 60

TRADING_DAYS_PER_YEAR = 252

REQUIRED_COLUMNS = [
    "timestamp",
    "tw_close",
    "tw_close_filled",
    "tw_was_filled",
    "tw_open",
    "overseas_open",
    "overseas_close",
    "fx_open",
    "fx_close",
    "fair",
    "spread",
]
NON_NULL_COLUMNS = [
    "tw_close_filled",
    "overseas_open",
    "overseas_close",
    "fx_open",
    "fx_close",
    "spread",
]


@dataclass(frozen=True)
class Params:
    window: int  # bars
    entry_z: float
    exit_z: float
    # Session-specific thresholds (taifex_grid pairs only). None inherits the
    # base value, so a Params with both None is the single-threshold engine
    # bit for bit. A signal on a night bar is judged against night_entry_z;
    # a position OPENED on a night signal exits on night_exit_z wherever the
    # exit lands -- the exit threshold follows the entry, not the clock.
    night_entry_z: float | None = None
    night_exit_z: float | None = None
    # Signal estimators. The defaults are the rolling mean and sample std of
    # the spread over ``window`` -- the original engine bit for bit. Any other
    # choice keeps the z-score's units (a deviation over a scale in spread
    # units, so displacement/sigma still converts the book width into z) and
    # changes only how the two statistics are estimated:
    #   mean_kind    "sma"  rolling mean over window
    #                "ewm"  exponentially weighted mean, span = window
    #   sigma_kind   "sma"            sample std of the spread LEVEL over sigma_window
    #                "dev_rms"        RMS of (spread - mean) over sigma_window
    #                "dev_ewm"        EWMA RMS of (spread - mean), span = sigma_window
    #                "dev_expanding"  RMS of (spread - mean) since the start of the
    #                                 data, once sigma_window deviations exist
    #                "session_rms"    RMS of (spread - mean) over the last sigma_window
    #                                 bars OF THE SAME TAIFEX SESSION TYPE (day/night)
    #   sigma_window bars for the sigma estimator; None inherits window
    #   mean_kind    "session_close"  average of the previous mean_sessions COMPLETED
    #                                 sessions' closing spreads, held for the whole
    #                                 current session
    #                "session_mean"   the same over every bar of those sessions
    #   mean_sessions  sessions for the two session-anchored means; None otherwise
    mean_kind: str = "sma"
    sigma_kind: str = "sma"
    sigma_window: int | None = None
    mean_sessions: int | None = None
    # A counterfactual multiplier on the pair's measured book width. 1.0 is the
    # measured book, and the default path bit for bit. Displacement is a
    # percentage of a price -- a fixed TWD tick over the price level -- so
    # scaling it by 1/k is exactly "the same instrument quoted at k times the
    # price". That is how a price level is swept without touching the spread
    # series, which stays whatever the market actually did.
    displacement_scale: float = 1.0
    # Charge the overseas leg's perpetual funding. Off by default, so every
    # result predating it stands unchanged and the self-test can prove the
    # off path is bit-identical. Leaving it off is knowingly understating
    # cost; see docs in load_funding and --funding.
    funding: bool = False
    # Charge the overseas leg's CARRY -- what it costs to hold the position
    # rather than to open it. "none" is the previous engine bit for bit.
    # "ibkr_adr" charges stock-loan fee on a short and Reg T margin interest
    # on a long; "ibkr_cfd" charges financing on the whole notional of a long
    # and CREDITS it on a short, less the borrow. See lib/ibkr_fees.py.
    #
    # Unlike funding, which settles at the venue's own instants, carry accrues
    # per day the position is held past a session close, so a round trip
    # inside one session carries nothing at all.
    carry: str = "none"
    # Phase thresholds: an entry threshold for the first ``open_minutes`` of
    # every session and for the last ``close_minutes`` of one. None inherits
    # entry_z (or night_entry_z on a TAIFEX night bar), so all-None is the
    # previous engine bit for bit; where both apply, the phase wins over the
    # night rule. Minutes count from the session's first bar and to its last
    # bar -- the latter is an exchange-calendar fact (early closes), known in
    # advance, not a lookahead.
    open_minutes: float | None = None
    open_entry_z: float | None = None
    close_minutes: float | None = None
    close_entry_z: float | None = None

    @property
    def session_specific(self) -> bool:
        return self.night_entry_z is not None or self.night_exit_z is not None

    @property
    def phase_specific(self) -> bool:
        return self.open_entry_z is not None or self.close_entry_z is not None

    def phase_label(self) -> str:
        """Tag suffix for phase thresholds, e.g. ``_o15z2_c60z1``; '' when none."""
        parts = []
        if self.open_entry_z is not None:
            parts.append(f"o{self.open_minutes:g}z{self.open_entry_z:g}")
        if self.close_entry_z is not None:
            parts.append(f"c{self.close_minutes:g}z{self.close_entry_z:g}")
        return "".join(f"_{p}" for p in parts)

    @property
    def sigma_bars(self) -> int:
        return self.window if self.sigma_window is None else int(self.sigma_window)

    @property
    def estimator_default(self) -> bool:
        return (
            self.mean_kind == "sma"
            and self.sigma_kind == "sma"
            and self.sigma_bars == self.window
        )

    def estimator_label(self) -> str:
        """Tag suffix for a non-default estimator, e.g. ``_mewm_sdev_ewm780``; '' on the default path."""
        parts = []
        if self.mean_kind != "sma":
            sessions = "" if self.mean_sessions is None else f"{self.mean_sessions}"
            parts.append(f"m{self.mean_kind}{sessions}")
        if self.sigma_kind != "sma" or self.sigma_bars != self.window:
            parts.append(f"s{self.sigma_kind}{self.sigma_bars}")
        return "".join(f"_{p}" for p in parts)


SESSION_MEAN_KINDS = ("session_close", "session_mean")
MEAN_KINDS = ("sma", "ewm") + SESSION_MEAN_KINDS
SIGMA_KINDS = ("sma", "dev_rms", "dev_ewm", "dev_expanding", "session_rms")


def recorded_extras(params: Params) -> dict:
    """Params fields recorded in a summary only when in use, so every run that
    predates them keeps its summary byte for byte."""
    out: dict = {}
    if params.mean_sessions is not None:
        out["mean_sessions"] = params.mean_sessions
    if params.phase_specific:
        out["phase"] = {
            "open_minutes": params.open_minutes,
            "open_entry_z": params.open_entry_z,
            "close_minutes": params.close_minutes,
            "close_entry_z": params.close_entry_z,
        }
    return out


# --------------------------------------------------------------------------
# input loading
# --------------------------------------------------------------------------


def load_spread_frame(path: Path, spec: PairSpec) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Spread file does not exist: {path}")
    frame = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(
        TAIPEI_TZ
    )
    frame["tw_was_filled"] = frame["tw_was_filled"].astype(bool)
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    if not timestamps.is_unique:
        raise RuntimeError(f"{path} has duplicate timestamps")
    if not timestamps.is_monotonic_increasing:
        raise RuntimeError(f"{path} is not sorted")
    nulls = frame[NON_NULL_COLUMNS].isna().sum()
    bad = nulls[nulls > 0]
    if not bad.empty:
        raise RuntimeError(f"{path} has missing values:\n{bad}")

    # Trust but verify: the file's fair/spread must be reproducible from its
    # own leg columns, or the engine is trading a formula it cannot see.
    for position in sorted({0, len(frame) // 2, len(frame) - 1}):
        row = frame.iloc[position]
        fair = row["overseas_close"] * row["fx_close"] / spec.share_ratio
        expected = (
            (fair - row["tw_close_filled"]) / (fair + row["tw_close_filled"]) * 200
        )
        if abs(expected - row["spread"]) > 1e-9:
            raise RuntimeError(
                f"{path} spread at row {position} does not match its own legs"
            )
    return frame


# --------------------------------------------------------------------------
# sessions and masks (derived, never read from data files)
# --------------------------------------------------------------------------


DAY_NS = 86_400_000_000_000


def asi8_ns(index: pd.DatetimeIndex) -> np.ndarray:
    """Epoch nanoseconds regardless of the index's storage resolution.

    pandas 3.0 stores many indexes at microsecond resolution, so a bare
    ``.asi8`` against nanosecond constants is silently off by 1000x -- enough
    to disable every time-gap rule in this engine while looking plausible.
    """
    return index.as_unit("ns").asi8


def taifex_session_keys(index: pd.DatetimeIndex) -> np.ndarray:
    """Session key per bar: the session's start date + day/night half."""
    minute = index.hour * 60 + index.minute
    day = (minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)
    night_late = minute >= NIGHT_START_MINUTE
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


def taifex_night_bars(index: pd.DatetimeIndex) -> np.ndarray:
    """True on TAIFEX night-session bars (17:25 through 05:00 Taipei)."""
    minute = np.asarray(index.hour) * 60 + np.asarray(index.minute)
    return (minute >= NIGHT_START_MINUTE) | (minute <= NIGHT_END_MINUTE)


def us_session_keys(index: pd.DatetimeIndex) -> np.ndarray:
    return asi8_ns((index - pd.Timedelta(hours=12)).normalize()) // DAY_NS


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
        keys = taifex_session_keys(index)
    elif spec.session_model == "us_rth":
        keys = us_session_keys(index)
    else:
        raise RuntimeError(f"Unknown session model: {spec.session_model}")

    n = len(index)
    session_id = np.zeros(n, dtype=np.int64)
    session_id[1:] = np.cumsum(keys[1:] != keys[:-1])

    entry_allowed = np.ones(n, dtype=bool)
    close_allowed = np.ones(n, dtype=bool)
    force_close = np.zeros(n, dtype=bool)
    is_halt = np.zeros(n, dtype=bool)

    if spec.entry_sessions != "all" or spec.exit_sessions != "all":
        if spec.session_model != "taifex_grid":
            raise RuntimeError(
                "session policies refer to the TAIFEX clock, which has no "
                f"overlap with the {spec.session_model} trading window"
            )
        minute = index.hour * 60 + index.minute
        day_bar = (minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)
        night_bar = (minute >= NIGHT_START_MINUTE) | (minute <= NIGHT_END_MINUTE)
        if spec.entry_sessions == "day":
            entry_allowed &= day_bar
        elif spec.entry_sessions == "night":
            entry_allowed &= night_bar
        elif spec.entry_sessions != "all":
            raise RuntimeError(f"Unknown entry_sessions: {spec.entry_sessions!r}")
        if spec.exit_sessions == "night":
            if spec.entry_sessions != "night":
                raise RuntimeError(
                    "exit_sessions='night' requires entry_sessions='night': a "
                    "position opened elsewhere could not be closed promptly"
                )
            close_allowed &= night_bar
        elif spec.exit_sessions != "all":
            raise RuntimeError(f"Unknown exit_sessions: {spec.exit_sessions!r}")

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
                force_close[pos] = True
                is_halt[pos] = True

    force_close[-1] = True  # end of data
    return session_id, entry_allowed, close_allowed, force_close, is_halt


def session_bounds(session_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(first bar, last bar) of every session, by session number."""
    n = len(session_id)
    starts = np.flatnonzero(np.r_[True, session_id[1:] != session_id[:-1]])
    ends = np.r_[starts[1:] - 1, n - 1]
    return starts, ends


def session_phase_minutes(
    index: pd.DatetimeIndex, session_id: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per bar: minutes since the session's first bar, and minutes to its last."""
    ts = asi8_ns(index)
    starts, ends = session_bounds(session_id)
    return (ts - ts[starts[session_id]]) / 60e9, (ts[ends[session_id]] - ts) / 60e9


def entry_thresholds(
    params: Params,
    spec: PairSpec,
    index: pd.DatetimeIndex,
    session_id: np.ndarray,
    is_night: np.ndarray,
) -> np.ndarray:
    """The per-bar entry threshold: entry_z, the night rule on TAIFEX night
    bars, then the phase thresholds on top of either."""
    if params.session_specific and spec.session_model != "taifex_grid":
        raise RuntimeError(
            "night_entry_z / night_exit_z refer to the TAIFEX clock, which has "
            f"no overlap with the {spec.session_model} trading window"
        )
    for minutes, z, name in (
        (params.open_minutes, params.open_entry_z, "open"),
        (params.close_minutes, params.close_entry_z, "close"),
    ):
        if (z is None) != (minutes is None):
            raise ValueError(f"{name}_minutes and {name}_entry_z must be given together")
        if minutes is not None and not minutes > 0:
            raise ValueError(f"{name}_minutes must be positive")
    thr = np.full(len(index), float(params.entry_z))
    if params.night_entry_z is not None:
        thr[is_night] = float(params.night_entry_z)
    if params.phase_specific:
        from_open, to_close = session_phase_minutes(index, session_id)
        if params.open_entry_z is not None:
            thr[from_open < params.open_minutes] = float(params.open_entry_z)
        if params.close_entry_z is not None:
            thr[to_close < params.close_minutes] = float(params.close_entry_z)
    return thr


# --------------------------------------------------------------------------
# signals
# --------------------------------------------------------------------------


def resolve_regimes(
    spec: PairSpec, index: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(displacement, displacement_ref_price, tick_size) arrays per bar."""
    regime_idx = np.zeros(len(index), dtype=np.int64)
    for k, regime in enumerate(spec.regimes[1:], start=1):
        regime_idx[index >= regime.effective_ts] = k
    disp = np.array([r.displacement for r in spec.regimes])[regime_idx]
    ref = np.array([r.displacement_ref_price for r in spec.regimes])[regime_idx]
    tick = np.array([r.tick_size_twd for r in spec.regimes])[regime_idx]
    return disp, ref, tick


def session_level(
    spread: np.ndarray, index: pd.DatetimeIndex, spec: PairSpec, kind: str, sessions: int
) -> tuple[np.ndarray, np.ndarray]:
    """(level, first_used) per bar for the session-anchored means.

    The level at any bar of session s is the average of sessions s-k .. s-1
    -- their closing spreads (``session_close``) or all their bars
    (``session_mean``) -- so it is fixed for the whole of session s and uses
    completed sessions only. ``first_used`` is the first bar of session s-k,
    or -1 while fewer than k sessions have completed.
    """
    n = len(spread)
    session_id = build_masks(spec, index)[0]
    starts, ends = session_bounds(session_id)
    n_sess = len(starts)
    s = np.arange(n_sess)
    level_s = np.full(n_sess, np.nan)
    ok = s >= sessions
    if kind == "session_close":
        csum = np.concatenate([[0.0], np.cumsum(spread[ends])])
        level_s[ok] = (csum[s[ok]] - csum[s[ok] - sessions]) / sessions
    else:
        csum = np.concatenate([[0.0], np.cumsum(np.add.reduceat(spread, starts))])
        ccount = np.concatenate([[0], np.cumsum(ends - starts + 1)])
        level_s[ok] = (csum[s[ok]] - csum[s[ok] - sessions]) / (
            ccount[s[ok]] - ccount[s[ok] - sessions]
        )
    first_s = session_id - sessions
    first_used = np.where(first_s >= 0, starts[np.maximum(first_s, 0)], -1)
    return level_s[session_id], first_used


def signal_stats(
    spread: np.ndarray, index: pd.DatetimeIndex, spec: PairSpec, params: Params
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, sigma, first_used) per bar for the configured estimators.

    The default pair -- rolling mean and sample std of the spread over
    ``window`` -- is the original engine's exact call. Every other kind keeps
    the z-score's units and changes only how the statistics are estimated;
    all are causal (bar i uses bars <= i). ``first_used[i]`` is the earliest
    bar the two statistics at bar i reach back to, or -1 while they are not
    yet defined; the hole rule in compute_signals invalidates any bar whose
    reach straddles a data hole. A ``dev_*`` sigma at bar i is built from
    deviations whose own means reach further back, so its reach is the
    mean's reach at bar ``i - sigma_window + 1``.
    """
    n = len(spread)
    w = params.window
    sw = params.sigma_bars
    if params.mean_kind not in MEAN_KINDS:
        raise ValueError(f"mean_kind must be one of {MEAN_KINDS}, got {params.mean_kind!r}")
    if params.sigma_kind not in SIGMA_KINDS:
        raise ValueError(f"sigma_kind must be one of {SIGMA_KINDS}, got {params.sigma_kind!r}")
    if sw < 2:
        raise ValueError("sigma_window must be at least 2 bars")
    if sw > n:
        raise ValueError(f"sigma_window {sw} exceeds {n} available bars")
    session_kind = params.mean_kind in SESSION_MEAN_KINDS
    if session_kind and (params.mean_sessions is None or params.mean_sessions < 1):
        raise ValueError(f"mean_kind={params.mean_kind!r} needs mean_sessions >= 1")
    if not session_kind and params.mean_sessions is not None:
        raise ValueError("mean_sessions applies to the session-anchored means only")

    position = np.arange(n)
    series = pd.Series(spread)
    if params.mean_kind == "sma":
        mean = series.rolling(w, min_periods=w).mean().to_numpy()
        mean_first = np.where(position >= w - 1, position - w + 1, -1)
    elif params.mean_kind == "ewm":
        mean = series.ewm(span=w, min_periods=w, adjust=True).mean().to_numpy()
        mean_first = np.where(position >= w - 1, position - w + 1, -1)
    else:
        mean, mean_first = session_level(spread, index, spec, params.mean_kind, params.mean_sessions)

    if params.sigma_kind == "sma":
        std = series.rolling(sw, min_periods=sw).std(ddof=1).to_numpy()
        sigma_first = np.where(position >= sw - 1, position - sw + 1, -1)
        first_used = np.where((mean_first >= 0) & (sigma_first >= 0), np.minimum(mean_first, sigma_first), -1)
        return mean, std, first_used

    dev2 = pd.Series((spread - mean) ** 2)
    # the deviations a dev_* sigma uses at bar i start at bar i - sw + 1
    oldest = position - sw + 1
    first_used = np.where(oldest >= 0, mean_first[np.maximum(oldest, 0)], -1)
    if params.sigma_kind == "dev_rms":
        var = dev2.rolling(sw, min_periods=sw).mean().to_numpy()
    elif params.sigma_kind == "dev_ewm":
        var = dev2.ewm(span=sw, min_periods=sw, adjust=True).mean().to_numpy()
    elif params.sigma_kind == "dev_expanding":
        # Anchored at the start of the data: this estimate is meant to span
        # everything, so only the mean's reach counts toward the hole rule.
        var = dev2.expanding(min_periods=sw).mean().to_numpy()
        first_used = mean_first
    else:  # session_rms: the last sw bars of the SAME session type
        if spec.session_model != "taifex_grid":
            raise RuntimeError("sigma_kind='session_rms' refers to the TAIFEX clock")
        night = taifex_night_bars(index)
        var = np.full(n, np.nan)
        for mask in (night, ~night):
            if mask.any():
                var[mask] = dev2[mask].rolling(sw, min_periods=sw).mean().to_numpy()
    return mean, np.sqrt(var), first_used


def compute_signals(frame: pd.DataFrame, spec: PairSpec, params: Params) -> dict:
    index = pd.DatetimeIndex(frame["timestamp"])
    spread = frame["spread"].to_numpy(dtype=float)
    tw_close_filled = frame["tw_close_filled"].to_numpy(dtype=float)
    n = len(frame)
    if params.window < 2:
        raise ValueError("window must be at least 2 bars")
    if params.window > n:
        raise ValueError(f"window {params.window} exceeds {n} available bars")

    mean, std, first_used = signal_stats(spread, index, spec, params)
    defined = first_used >= 0
    if not defined.any():
        raise ValueError(f"the estimators' footprint exceeds the {n} available bars")

    # A rolling window counts bars, not time. Any window that straddles a hole
    # wider than the widest legitimate weekend averages across a market that
    # did not exist, so it is invalid for entries. The reach is the window
    # itself on the default path and the estimators' combined reach otherwise.
    ts_ns = asi8_ns(index)
    hole = np.zeros(n, dtype=bool)
    max_gap_ns = int(spec.max_window_gap_days * 24 * 3600 * 1e9)
    hole[1:] = np.diff(ts_ns) > max_gap_ns
    hole_cum = np.cumsum(hole)
    spans_hole = np.zeros(n, dtype=bool)
    # the statistics at bar i cover rows [first_used[i], i]; the gaps inside
    # are hole[first_used+1 .. i], i.e. hole_cum[i] - hole_cum[first_used]
    spans_hole[defined] = (hole_cum[defined] - hole_cum[first_used[defined]]) > 0

    with np.errstate(invalid="ignore", divide="ignore"):
        z = (spread - mean) / std

    disp_base, disp_ref, tick_size = resolve_regimes(spec, index)
    if not np.isfinite(params.displacement_scale) or params.displacement_scale <= 0:
        raise ValueError("displacement_scale must be finite and > 0")
    # Scale the BASE, not the resolved value: disp_base is what the fill sites
    # read back out of this dict, so one multiply here reaches the entry gate
    # and the crossing charge alike. Scaling only one of them would price a
    # book the engine did not trade against.
    disp_base = disp_base * params.displacement_scale
    # A tick is a fixed number of TWD; a spread unit is a percentage. The same
    # book width is a different number of spread units at a different price.
    displacement = disp_base * disp_ref / tw_close_filled

    # Guard the RESOLVED value: the previous engine guarded an input parameter
    # and let a zero-displacement frame run displaced past every check.
    if not np.isfinite(displacement).all() or (displacement <= 0).any():
        raise RuntimeError("Resolved per-bar displacement must be finite and > 0")

    with np.errstate(invalid="ignore", divide="ignore"):
        gap_z = displacement / std
        z_short = z - gap_z
        z_long = z + gap_z

    valid = np.isfinite(z) & np.isfinite(gap_z) & (std > 0) & ~spans_hole

    return {
        "index": index,
        "spread": spread,
        "mean": mean,
        "std": std,
        "z": z,
        "z_short": z_short,
        "z_long": z_long,
        "valid": valid,
        "displacement": displacement,
        "disp_base": disp_base,
        "disp_ref": disp_ref,
        "tick_size": tick_size,
    }


# --------------------------------------------------------------------------
# fills and costs
# --------------------------------------------------------------------------


def load_funding(spec: PairSpec, index: pd.DatetimeIndex) -> dict:
    """Funding settlements mapped onto the bars that can book them.

    A perpetual exchanges funding at fixed settlement times on whatever
    position is open at that instant, so unlike every other cost here it
    accrues over a holding period rather than at a fill. Three facts shape
    how it is applied:

    * **The settlement times are the venue's, not a grid.** Binance has ten
      settlements off the 8-hour schedule in this sample. The file's stamps
      are read as given; nothing is generated.
    * **Most settlements have no bar.** Two of the three daily stamps (16:00
      and 08:00 Taipei) fall in TAIFEX's gaps, so the charge is booked at the
      first bar at or after the settlement -- the position was open through
      it either way, and this keeps the ledger identity intact.
    * **A settlement past the last bar is dropped**, since no bar can book
      it. That only bites a position still open at the end of the data,
      which the engine force-closes anyway.

    Returns per-bar arrays: ``rate`` summed over the settlements that bar
    books, and ``count`` of them.
    """
    n = len(index)
    empty = {"rate": np.zeros(n), "count": np.zeros(n, dtype=int), "settlements": 0, "booked": 0}
    if spec.funding_bars is None:
        return empty
    if not spec.funding_bars.exists():
        raise FileNotFoundError(
            f"{spec.name} declares funding at {spec.funding_bars}, which does not exist. "
            "Run scripts/ingest/funding.py -- and note OKX only serves ~3 months, so a "
            "gap at the start of the sample cannot be backfilled."
        )
    table = pd.read_csv(spec.funding_bars)
    for column in ("timestamp", "funding_rate"):
        if column not in table.columns:
            raise RuntimeError(f"{spec.funding_bars} is missing column {column!r}")
    stamps = pd.DatetimeIndex(
        pd.to_datetime(table["timestamp"], utc=True, format="mixed")
    ).tz_convert(TAIPEI_TZ)
    rates = pd.to_numeric(table["funding_rate"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(rates).all():
        raise RuntimeError(f"{spec.funding_bars} has non-numeric funding rates")
    if not stamps.is_monotonic_increasing or stamps.has_duplicates:
        raise RuntimeError(f"{spec.funding_bars} is not sorted and unique by timestamp")

    # searchsorted "left" gives the first bar at or after each settlement.
    slot = index.searchsorted(stamps, side="left")
    inside = slot < n
    rate = np.zeros(n)
    count = np.zeros(n, dtype=int)
    np.add.at(rate, slot[inside], rates[inside])
    np.add.at(count, slot[inside], 1)
    return {
        "rate": rate,
        "count": count,
        "settlements": int(len(stamps)),
        "booked": int(inside.sum()),
        "first": stamps[0] if len(stamps) else None,
        "last": stamps[-1] if len(stamps) else None,
    }


def load_carry(
    spec: PairSpec,
    params: Params,
    index: pd.DatetimeIndex,
    session_id: np.ndarray,
) -> dict:
    """Per-bar carry days and borrow rate, for a cash-equity overseas leg.

    Carry is not funding. A perpetual settles at the venue's own instants on
    whoever holds it then; borrow and financing accrue per DAY a position is
    held past a session close. So the charge lands on the first bar of every
    session after the entry's, and it carries the number of CALENDAR days
    since the previous session started -- a Friday-to-Monday hold accrues
    three days, not one, because a lender does not stop charging for the
    weekend. A round trip inside one session crosses no boundary and accrues
    nothing at all, which is the right answer and not an approximation: IBKR
    computes financing on positions open at the close of the session.

    The borrow rate is read at the SESSION's date, not the bar's. A US RTH
    session for market date D runs from Taipei D 21:30 to D+1 04:00, so half
    its bars carry the wrong Taipei date and looking the rate up per bar would
    read tomorrow's rate for the second half of every night.

    Missing dates -- weekends, holidays -- forward-fill from the last quoted
    rate, which is what a lender does. A sample that starts BEFORE the series
    is refused rather than back-filled with zero: the whole reason this series
    exists is that the rate is not a constant, so inventing one at the start
    of the sample would defeat it.
    """
    n = len(index)
    if params.carry == "none":
        return {
            "days": np.zeros(n),
            "borrow": np.zeros(n),
            "model": "none",
            "boundaries": 0,
            "borrow_median": float("nan"),
            "borrow_max": float("nan"),
        }
    if spec.borrow_bars is None:
        raise RuntimeError(
            f"--carry {params.carry} needs a borrow series and {spec.name} "
            "declares none. A short cash-equity leg pays stock-loan fee every "
            "day it is open; run scripts/ingest/ibkr_borrow.py."
        )
    if not spec.borrow_bars.exists():
        raise FileNotFoundError(
            f"{spec.name} declares borrow rates at {spec.borrow_bars}, which "
            "does not exist. Run scripts/ingest/ibkr_borrow.py -- and note "
            "IBKR serves only about two years of FEE_RATE, so a gap at the "
            "start of the sample cannot be backfilled."
        )
    table = pd.read_csv(spec.borrow_bars)
    for column in ("date", "fee_rate"):
        if column not in table.columns:
            raise RuntimeError(f"{spec.borrow_bars} is missing column {column!r}")
    dates = pd.DatetimeIndex(pd.to_datetime(table["date"]))
    rates = pd.to_numeric(table["fee_rate"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(rates).all():
        raise RuntimeError(f"{spec.borrow_bars} has non-numeric borrow rates")
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise RuntimeError(f"{spec.borrow_bars} is not sorted and unique by date")

    # First bar of each session, and the session's own START DATE -- taken
    # from the same key function the masks use, not from the bar's Taipei
    # date. A US RTH session for market date D opens on Taipei D and closes on
    # Taipei D+1, and the TAIFEX night session likewise belongs to the date it
    # opened on; reading the bar's own date would split one session across two
    # and charge a phantom day in the middle of every night.
    starts = np.flatnonzero(np.r_[True, session_id[1:] != session_id[:-1]])
    first_bars = index[starts]
    if spec.session_model == "taifex_grid":
        # A TAIFEX session's first bar is already on its own date -- 08:45 for
        # the day half, 17:25 for the night one -- and both halves of date D
        # give D, so the day-to-night boundary is a zero-day span and a
        # calendar day is charged exactly once.
        local = first_bars
    else:
        # A US RTH session for market date D opens at Taipei D 21:30. Twelve
        # hours back lands mid-session on D whatever the DST offset, which is
        # the same shift us_session_keys uses to group the bars. Do NOT reuse
        # that key as a date: it floors a Taipei midnight in UTC and so runs a
        # day early, which is invisible in a span and one day wrong in a rate
        # lookup.
        local = first_bars - pd.Timedelta(hours=12)
    session_dates = local.tz_localize(None).normalize()
    if session_dates[0] < dates[0]:
        raise RuntimeError(
            f"the sample starts {session_dates[0].date()} but "
            f"{spec.borrow_bars} starts {dates[0].date()}. Charging zero for "
            "the uncovered head would understate exactly the cost this series "
            "was added to stop understating."
        )

    days = np.zeros(n)
    if len(starts) > 1:
        spans = (session_dates[1:] - session_dates[:-1]).days.to_numpy(dtype=float)
        days[starts[1:]] = spans

    # searchsorted "right" - 1 is the last quoted date at or before each
    # session, i.e. the forward fill.
    slot = np.searchsorted(dates.to_numpy(), session_dates.to_numpy(), side="right") - 1
    per_session = rates[slot]
    # session_id is a dense 0..K-1 counter, so it indexes per_session directly
    # and every bar gets its own session's rate with no fill loop.
    borrow = per_session[session_id]
    return {
        "days": days,
        "borrow": borrow,
        "model": params.carry,
        "boundaries": int((days > 0).sum()),
        "borrow_median": float(np.median(per_session)),
        "borrow_max": float(per_session.max()),
    }


def taifex_tax_twd(price: float, spec: PairSpec, contracts: int) -> float:
    return round(price * spec.multiplier * spec.taifex_tax_rate) * contracts


def overseas_fee_twd(
    spec: PairSpec,
    qty: float,
    price: float,
    fx: float,
    notional_twd: float,
    *,
    is_sell: bool,
) -> float:
    if spec.overseas_fee_model == "ibkr_adr":
        return ibkr_adr_fee_usd(qty, price, is_sell=is_sell) * fx
    if spec.overseas_fee_model == "ibkr_cfd":
        return ibkr_cfd_fee_usd(qty, price, is_sell=is_sell) * fx
    if spec.overseas_fee_model == "bps":
        return notional_twd * spec.overseas_fee_bps / 10_000
    raise RuntimeError(f"Unknown overseas fee model: {spec.overseas_fee_model}")


def fill_prices(arrays: dict, i: int) -> tuple[float, str, float, float]:
    """(tw_price, tw_basis, overseas_price, fx_rate) at bar i's open.

    The overseas and FX legs always carry an open. The futures leg only has
    one where a native bar printed; otherwise the fill takes the last known
    close and says so -- never both substitute and mislabel.
    """
    tw_open = arrays["tw_open"][i]
    if np.isfinite(tw_open):
        tw_price, tw_basis = float(tw_open), "open"
    else:
        tw_price, tw_basis = float(arrays["tw_close_filled"][i]), "close"
    return tw_price, tw_basis, float(arrays["overseas_open"][i]), float(
        arrays["fx_open"][i]
    )


def leg_costs(
    spec: PairSpec,
    *,
    tw_price: float,
    overseas_price: float,
    fx: float,
    contracts: int,
    qty: float,
    disp_base: float,
    disp_ref: float,
    overseas_is_sell: bool,
) -> dict:
    """All costs of one fill (one side), in TWD, itemised.

    ``overseas_crossing`` is zero unless the pair declares a width for the
    overseas book, and a zero item is kept rather than dropped so every run's
    trades.csv has the same columns whether or not the knob is on.
    """
    notional = contracts * spec.multiplier * tw_price
    displacement = disp_base * disp_ref / tw_price
    return {
        "crossing": notional * displacement / 100,
        "overseas_crossing": notional * spec.overseas_crossing_bps / 10_000,
        "taifex_fee": spec.taifex_fee_twd * contracts,
        "taifex_tax": taifex_tax_twd(tw_price, spec, contracts),
        "overseas_fee": overseas_fee_twd(
            spec, qty, overseas_price, fx, notional, is_sell=overseas_is_sell
        ),
    }


# --------------------------------------------------------------------------
# the backtest
# --------------------------------------------------------------------------


def run_backtest(frame: pd.DataFrame, spec: PairSpec, params: Params) -> dict:
    sig = compute_signals(frame, spec, params)
    index = sig["index"]
    n = len(frame)
    session_id, entry_allowed, close_allowed, force_close, force_is_halt = build_masks(
        spec, index
    )

    arrays = {
        "tw_open": frame["tw_open"].to_numpy(dtype=float),
        "tw_close_filled": frame["tw_close_filled"].to_numpy(dtype=float),
        "overseas_open": frame["overseas_open"].to_numpy(dtype=float),
        "overseas_close": frame["overseas_close"].to_numpy(dtype=float),
        "fx_open": frame["fx_open"].to_numpy(dtype=float),
        "fx_close": frame["fx_close"].to_numpy(dtype=float),
    }
    ts_ns = asi8_ns(index)
    max_delay_ns = int(spec.max_entry_delay_minutes * 60 * 1e9)
    z_short, z_long, valid = sig["z_short"], sig["z_long"], sig["valid"]
    disp_base, disp_ref, tick_size = sig["disp_base"], sig["disp_ref"], sig["tick_size"]

    # Session-specific and phase thresholds: the entry threshold is per bar;
    # the exit threshold is resolved once, at open, from the SIGNAL bar's
    # session. The night mask is always real on the TAIFEX clock (it labels
    # every trade's entry_session); only the thresholds depend on the params.
    is_night = (
        taifex_night_bars(index)
        if spec.session_model == "taifex_grid"
        else np.zeros(n, dtype=bool)
    )
    entry_thr = entry_thresholds(params, spec, index, session_id, is_night)

    if params.funding and spec.funding_bars is None:
        raise RuntimeError(
            f"--funding was asked for but {spec.name} declares no funding series. "
            "Its overseas leg is not a perpetual, or the registry is incomplete."
        )
    funding = load_funding(spec, index) if params.funding else None
    carry = load_carry(spec, params, index, session_id)
    carry_on = params.carry != "none"

    trades: list[dict] = []
    equity = np.empty(n, dtype=float)
    realized = 0.0
    position: dict | None = None
    pending_entry: dict | None = None
    pending_exit: dict | None = None
    cancelled_delay = 0
    cancelled_size = 0
    cancelled_exits = 0

    def open_position(i: int, side: int, signal_i: int) -> dict | None:
        tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i)
        contracts = int(round(spec.leg_notional_twd / (spec.multiplier * tw_price)))
        if contracts < 1:
            return None
        notional = contracts * spec.multiplier * tw_price
        qty = notional / (os_price * fx_rate)
        # short the spread = spread too high = overseas leg rich: short
        # overseas, long TW futures. Long spread is the mirror.
        tw_dir, os_dir = (1, -1) if side < 0 else (-1, 1)
        costs = leg_costs(
            spec,
            tw_price=tw_price,
            overseas_price=os_price,
            fx=fx_rate,
            contracts=contracts,
            qty=qty,
            disp_base=float(disp_base[i]),
            disp_ref=float(disp_ref[i]),
            overseas_is_sell=os_dir < 0,
        )
        return {
            "side": side,
            "signal_i": signal_i,
            "entry_i": i,
            "entry_night": bool(is_night[signal_i]),
            "exit_z": (
                float(params.night_exit_z)
                if is_night[signal_i] and params.night_exit_z is not None
                else float(params.exit_z)
            ),
            "tw_dir": tw_dir,
            "os_dir": os_dir,
            "contracts": contracts,
            "qty": qty,
            "tw_entry": tw_price,
            "tw_entry_basis": tw_basis,
            "os_entry": os_price,
            "fx_entry": fx_rate,
            "entry_notional": notional,
            "entry_costs": costs,
            "tick_value": float(tick_size[i]) * spec.multiplier,
            "funding_twd": 0.0,
            "funding_settlements": 0,
            "carry_twd": 0.0,
            "carry_days": 0.0,
        }

    def close_position(
        pos: dict,
        i: int,
        *,
        at_close: bool,
        reason: str,
        exit_signal_i: int | None,
    ) -> None:
        nonlocal realized
        if at_close:
            tw_price, tw_basis = float(arrays["tw_close_filled"][i]), "close"
            os_price = float(arrays["overseas_close"][i])
            fx_rate = float(arrays["fx_close"][i])
        else:
            tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i)
        costs = leg_costs(
            spec,
            tw_price=tw_price,
            overseas_price=os_price,
            fx=fx_rate,
            contracts=pos["contracts"],
            qty=pos["qty"],
            disp_base=float(disp_base[i]),
            disp_ref=float(disp_ref[i]),
            overseas_is_sell=pos["os_dir"] > 0,  # closing flips the side
        )
        tw_pnl = (
            (tw_price - pos["tw_entry"])
            * spec.multiplier
            * pos["contracts"]
            * pos["tw_dir"]
        )
        os_pnl = pos["os_dir"] * pos["qty"] * (
            os_price * fx_rate - pos["os_entry"] * pos["fx_entry"]
        )
        gross = tw_pnl + os_pnl
        entry_costs = sum(pos["entry_costs"].values())
        exit_costs = sum(costs.values())
        # Funding was already taken out of `realized` at each settlement, so
        # it is subtracted here only to make the trade's own net honest.
        net = gross - entry_costs - exit_costs - pos["funding_twd"] - pos["carry_twd"]
        realized += gross - exit_costs  # entry costs were charged at entry

        trades.append(
            {
                "side": "short" if pos["side"] < 0 else "long",
                "entry_signal_ts": index[pos["signal_i"]],
                "entry_ts": index[pos["entry_i"]],
                "exit_signal_ts": (
                    index[exit_signal_i] if exit_signal_i is not None else pd.NaT
                ),
                "exit_ts": index[i],
                "exit_reason": reason,
                "entry_session": (
                    ("night" if pos["entry_night"] else "day")
                    if spec.session_model == "taifex_grid"
                    else "rth"
                ),
                "exit_z_used": pos["exit_z"],
                "contracts": pos["contracts"],
                "qty": pos["qty"],
                "tw_entry": pos["tw_entry"],
                "tw_exit": tw_price,
                "tw_entry_basis": pos["tw_entry_basis"],
                "tw_exit_basis": tw_basis,
                "os_entry": pos["os_entry"],
                "os_exit": os_price,
                "fx_entry": pos["fx_entry"],
                "fx_exit": fx_rate,
                "entry_notional": pos["entry_notional"],
                "gross_pnl": gross,
                "entry_cost_crossing": pos["entry_costs"]["crossing"],
                "entry_cost_overseas_crossing": pos["entry_costs"]["overseas_crossing"],
                "entry_cost_taifex_fee": pos["entry_costs"]["taifex_fee"],
                "entry_cost_taifex_tax": pos["entry_costs"]["taifex_tax"],
                "entry_cost_overseas": pos["entry_costs"]["overseas_fee"],
                "exit_cost_crossing": costs["crossing"],
                "exit_cost_overseas_crossing": costs["overseas_crossing"],
                "exit_cost_taifex_fee": costs["taifex_fee"],
                "exit_cost_taifex_tax": costs["taifex_tax"],
                "exit_cost_overseas": costs["overseas_fee"],
                "funding_twd": pos["funding_twd"],
                "funding_settlements": pos["funding_settlements"],
                "carry_twd": pos["carry_twd"],
                "carry_days": pos["carry_days"],
                "net_pnl": net,
                "tick_value_twd": pos["tick_value"],
                "ticks": net / pos["contracts"] / pos["tick_value"],
                "entry_delay_minutes": (
                    (ts_ns[pos["entry_i"]] - ts_ns[pos["signal_i"]]) / 60e9
                ),
            }
        )

    for i in range(n):
        # 0. funding settled since the previous bar, on a position that was
        # already open across it. Strictly after the entry FILL bar (a
        # settlement at or before the fill belongs to whoever held the perp
        # then, not to us) and up to and including the exit fill bar, which
        # is why this runs before the exit fills below. Charged on the
        # position's perp notional marked at this bar -- the settlement's own
        # instant usually has no bar, since two of the three daily stamps
        # fall in TAIFEX's gaps.
        if (
            funding is not None
            and position is not None
            and i > position["entry_i"]
            and funding["count"][i]
        ):
            rate = float(funding["rate"][i])
            perp_notional = (
                position["qty"] * arrays["overseas_close"][i] * arrays["fx_close"][i]
            )
            # Positive rate: longs pay shorts. os_dir is +1 long, -1 short.
            paid = position["os_dir"] * rate * perp_notional
            realized -= paid
            position["funding_twd"] += paid
            position["funding_settlements"] += int(funding["count"][i])

        # 0b. carry for every session close the position was held past. Same
        # window as funding -- strictly after the entry fill, up to and
        # including the exit fill bar -- for the same reason: the boundary bar
        # is the first bar of the NEXT session, so a position that exits at
        # that bar's open was still open across the close before it.
        #
        # Charged on the overseas notional marked at this bar, because that is
        # the leg being financed or borrowed; the TAIFEX leg's own margin is
        # posted, not borrowed, and costs nothing to hold.
        if (
            carry_on
            and position is not None
            and i > position["entry_i"]
            and carry["days"][i] > 0
        ):
            days = float(carry["days"][i])
            rate = carry_rate_annual(
                carry["model"],
                is_short=position["os_dir"] < 0,
                borrow_rate=float(carry["borrow"][i]),
            )
            overseas_notional = (
                position["qty"] * arrays["overseas_close"][i] * arrays["fx_close"][i]
            )
            paid = rate * overseas_notional * days / DAYS_PER_YEAR
            realized -= paid
            position["carry_twd"] += paid
            position["carry_days"] += days

        # 1. fill a pending exit at this bar's open, where exits are allowed.
        # A pending exit that cannot fill within the delay budget is dropped
        # rather than filled stale hours later: exit signals are re-evaluated
        # on every actionable bar, so a still-true condition re-fires.
        if position is not None and pending_exit is not None:
            if close_allowed[i]:
                close_position(
                    position,
                    i,
                    at_close=False,
                    reason="signal",
                    exit_signal_i=pending_exit["signal_i"],
                )
                position = None
                pending_exit = None
            elif (ts_ns[i] - ts_ns[pending_exit["signal_i"]]) > max_delay_ns:
                pending_exit = None
                cancelled_exits += 1

        # 2. fill or cancel a pending entry at this bar's open
        if pending_entry is not None:
            delay_ok = (ts_ns[i] - ts_ns[pending_entry["signal_i"]]) <= max_delay_ns
            if not delay_ok:
                pending_entry = None
                cancelled_delay += 1
            elif entry_allowed[i]:
                position = open_position(i, pending_entry["side"], pending_entry["signal_i"])
                if position is None:
                    cancelled_size += 1
                else:
                    # entry costs hit the ledger at the entry fill
                    realized -= sum(position["entry_costs"].values())
                pending_entry = None

        # 3. signals at this bar's close
        if position is None and pending_entry is None and valid[i]:
            if z_short[i] > entry_thr[i]:
                pending_entry = {"side": -1, "signal_i": i}  # short the spread
            elif z_long[i] < -entry_thr[i]:
                pending_entry = {"side": 1, "signal_i": i}
        elif (
            position is not None
            and pending_exit is None
            and not force_close[i]
            and close_allowed[i]  # only watch where the next bar can act
        ):
            zs, zl = z_short[i], z_long[i]
            exit_thr = position["exit_z"]
            if position["side"] < 0 and np.isfinite(zl) and zl < -exit_thr:
                pending_exit = {"signal_i": i}
            elif position["side"] > 0 and np.isfinite(zs) and zs > exit_thr:
                pending_exit = {"signal_i": i}

        # 4. forced close at this bar's end
        if position is not None and force_close[i]:
            close_position(
                position,
                i,
                at_close=True,
                reason="halt" if force_is_halt[i] else "end_of_data",
                exit_signal_i=None,
            )
            position = None
            pending_exit = None

        # 5. mark to market (entry costs are already in `realized`)
        eq = spec.capital_twd + realized
        if position is not None:
            eq += (
                (arrays["tw_close_filled"][i] - position["tw_entry"])
                * spec.multiplier
                * position["contracts"]
                * position["tw_dir"]
            ) + position["os_dir"] * position["qty"] * (
                arrays["overseas_close"][i] * arrays["fx_close"][i]
                - position["os_entry"] * position["fx_entry"]
            )
        equity[i] = eq

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame({"timestamp": index, "equity": equity})
    summary = summarise(
        trades_df,
        equity,
        index,
        session_id,
        spec,
        params,
        cancelled_delay,
        cancelled_size,
        cancelled_exits,
    )
    return {"trades": trades_df, "equity": equity_df, "summary": summary}


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------


def summarise(
    trades: pd.DataFrame,
    equity: np.ndarray,
    index: pd.DatetimeIndex,
    session_id: np.ndarray,
    spec: PairSpec,
    params: Params,
    cancelled_delay: int,
    cancelled_size: int,
    cancelled_exits: int = 0,
) -> dict:
    n_trades = len(trades)
    last_of_session = np.zeros(len(index), dtype=bool)
    last_of_session[:-1] = session_id[1:] != session_id[:-1]
    last_of_session[-1] = True
    session_equity = equity[last_of_session]
    session_returns = np.diff(session_equity) / session_equity[:-1]
    if len(session_returns) > 1 and session_returns.std(ddof=1) > 0:
        sharpe = float(
            session_returns.mean()
            / session_returns.std(ddof=1)
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )
    else:
        sharpe = float("nan")

    running_max = np.maximum.accumulate(equity)
    max_drawdown = float(((equity - running_max) / running_max).min())

    summary = {
        "pair": spec.name,
        "entry_sessions": spec.entry_sessions,
        "exit_sessions": spec.exit_sessions,
        "overseas_fee_model": spec.overseas_fee_model,
        "params": {
            "window": params.window,
            "entry_z": params.entry_z,
            "exit_z": params.exit_z,
            "night_entry_z": params.night_entry_z,
            "night_exit_z": params.night_exit_z,
            "mean_kind": params.mean_kind,
            "sigma_kind": params.sigma_kind,
            "sigma_window": params.sigma_bars,
            "funding": params.funding,
            "carry": params.carry,
            "overseas_crossing_bps": spec.overseas_crossing_bps,
        },
        "bars": int(len(index)),
        "sessions": int(session_id[-1] + 1) if len(index) else 0,
        "period_start": str(index[0]) if len(index) else None,
        "period_end": str(index[-1]) if len(index) else None,
        "period_days": (
            float((index[-1] - index[0]).total_seconds() / 86400) if len(index) else 0.0
        ),
        "n_trades": n_trades,
        "cancelled_entries_delay": cancelled_delay,
        "cancelled_entries_size": cancelled_size,
        "cancelled_exits_window": cancelled_exits,
        "displacement_provenance": spec.displacement_provenance,
    }
    summary["params"].update(recorded_extras(params))
    if params.phase_specific:
        if n_trades:
            from_open, to_close = session_phase_minutes(index, session_id)
            at = index.get_indexer(pd.DatetimeIndex(trades["entry_signal_ts"]))
            phase = np.full(n_trades, "mid", dtype=object)
            if params.close_entry_z is not None:
                phase[to_close[at] < params.close_minutes] = "close"
            if params.open_entry_z is not None:
                phase[from_open[at] < params.open_minutes] = "open"
            summary["entries_by_phase"] = pd.Series(phase).value_counts().to_dict()
    if n_trades == 0:
        summary.update(
            {
                "net_pnl_twd": 0.0,
                "period_return": 0.0,
                "sharpe_session": sharpe,
                "max_drawdown": max_drawdown,
            }
        )
        return summary

    net = trades["net_pnl"]
    ticks = trades["ticks"]
    cost_columns = [c for c in trades.columns if c.startswith(("entry_cost_", "exit_cost_"))]
    # Funding and carry are costs of HOLDING, not of crossing, and either can
    # be negative (received -- a short CFD is paid its financing). Both are
    # counted in the total but kept out of crossing_cost_share, whose whole
    # job is to say whether crossing dominates the FILL costs.
    total_costs = float(trades[cost_columns].sum().sum())
    crossing = float(
        trades[
            [
                "entry_cost_crossing",
                "exit_cost_crossing",
                "entry_cost_overseas_crossing",
                "exit_cost_overseas_crossing",
            ]
        ]
        .sum()
        .sum()
    )
    carry_total = float(trades["carry_twd"].sum())
    summary.update(
        {
            "net_pnl_twd": float(net.sum()),
            "gross_pnl_twd": float(trades["gross_pnl"].sum()),
            "total_costs_twd": (
                total_costs + float(trades["funding_twd"].sum()) + carry_total
            ),
            "fill_costs_twd": total_costs,
            "carry_model": params.carry,
            "carry_twd": carry_total,
            "carry_days": float(trades["carry_days"].sum()),
            "carry_trades": int((trades["carry_days"] > 0).sum()),
            "carry_paid_twd": float(
                trades.loc[trades["carry_twd"] > 0, "carry_twd"].sum()
            ),
            "carry_received_twd": float(
                -trades.loc[trades["carry_twd"] < 0, "carry_twd"].sum()
            ),
            "funding_twd": float(trades["funding_twd"].sum()),
            "funding_settlements": int(trades["funding_settlements"].sum()),
            "funding_trades": int((trades["funding_settlements"] > 0).sum()),
            "funding_paid_twd": float(trades.loc[trades["funding_twd"] > 0, "funding_twd"].sum()),
            "funding_received_twd": float(
                -trades.loc[trades["funding_twd"] < 0, "funding_twd"].sum()
            ),
            "crossing_cost_share": crossing / total_costs if total_costs else float("nan"),
            "period_return": float(net.sum() / spec.capital_twd),
            "win_rate": float((net > 0).mean()),
            "median_ticks": float(ticks.median()),
            "mean_ticks": float(ticks.mean()),
            "pct_trades_under_1_tick": float((ticks < 1).mean()),
            "sharpe_session": sharpe,
            "max_drawdown": max_drawdown,
            "tw_entry_fill_close_basis": float((trades["tw_entry_basis"] == "close").mean()),
            "tw_exit_fill_close_basis": float((trades["tw_exit_basis"] == "close").mean()),
            "exit_reasons": trades["exit_reason"].value_counts().to_dict(),
            "entries_by_session": trades["entry_session"].value_counts().to_dict(),
            "median_entry_delay_minutes": float(trades["entry_delay_minutes"].median()),
        }
    )
    return summary


# --------------------------------------------------------------------------
# independent audit: recompute every trade from the input frame
# --------------------------------------------------------------------------


def audit_trades(
    frame: pd.DataFrame,
    spec: PairSpec,
    trades: pd.DataFrame,
    *,
    displacement_scale: float = 1.0,
    carry: str = "none",
) -> None:
    """Re-derive each trade's fills, costs and PnL from the input frame at the
    trade's own fill timestamps -- independently of the fields the run recorded.

    The previous system's validator re-derived fees from values the engine had
    recorded on the trade, so a run charging the wrong bar's displacement
    reproduced its own error and passed. This one looks the bars up fresh.
    """
    if trades.empty:
        return
    index = pd.DatetimeIndex(frame["timestamp"])
    disp_base, disp_ref, tick_size = resolve_regimes(spec, index)
    disp_base = disp_base * displacement_scale
    # Whether funding was charged is read off the run's own settlement counts
    # rather than passed in, so the audit cannot be pointed at the wrong mode
    # by a caller. The rates themselves are re-read from the funding file --
    # deriving them from trade["funding_twd"] would reproduce any error the
    # run made, which is exactly the trap this function exists to avoid.
    funding_on = (
        "funding_settlements" in trades.columns
        and int(trades["funding_settlements"].fillna(0).sum()) > 0
    )
    audit_funding = load_funding(spec, index) if funding_on else None
    # Carry's MODEL cannot be read off a trade -- "1.3 days of something" does
    # not say which schedule charged it -- so the caller names it, the way it
    # names displacement_scale. What stops a caller naming the wrong one is
    # that the DAYS are re-derived here from the session boundaries alone,
    # independently of the model, and a mode that was not run leaves a
    # contradiction between the days and the amount.
    audit_carry = load_carry(
        spec,
        Params(window=1, entry_z=0.0, exit_z=0.0, carry=carry),
        index,
        build_masks(spec, index)[0],
    )
    arrays = {
        "tw_open": frame["tw_open"].to_numpy(dtype=float),
        "tw_close_filled": frame["tw_close_filled"].to_numpy(dtype=float),
        "overseas_open": frame["overseas_open"].to_numpy(dtype=float),
        "overseas_close": frame["overseas_close"].to_numpy(dtype=float),
        "fx_open": frame["fx_open"].to_numpy(dtype=float),
        "fx_close": frame["fx_close"].to_numpy(dtype=float),
    }

    for t, trade in trades.iterrows():
        entry_i = index.get_loc(trade["entry_ts"])
        exit_i = index.get_loc(trade["exit_ts"])

        tw_entry, entry_basis, os_entry, fx_entry = fill_prices(arrays, entry_i)
        if trade["exit_reason"] == "signal":
            tw_exit, exit_basis, os_exit, fx_exit = fill_prices(arrays, exit_i)
        else:
            tw_exit, exit_basis = float(arrays["tw_close_filled"][exit_i]), "close"
            os_exit = float(arrays["overseas_close"][exit_i])
            fx_exit = float(arrays["fx_close"][exit_i])

        checks = {
            "tw_entry": (tw_entry, trade["tw_entry"]),
            "tw_exit": (tw_exit, trade["tw_exit"]),
            "os_entry": (os_entry, trade["os_entry"]),
            "os_exit": (os_exit, trade["os_exit"]),
            "fx_entry": (fx_entry, trade["fx_entry"]),
            "fx_exit": (fx_exit, trade["fx_exit"]),
        }
        for name, (expected, recorded) in checks.items():
            if abs(expected - recorded) > 1e-9:
                raise RuntimeError(
                    f"AUDIT: trade {t} {name} mismatch: frame says {expected}, "
                    f"run recorded {recorded}"
                )
        if entry_basis != trade["tw_entry_basis"] or exit_basis != trade["tw_exit_basis"]:
            raise RuntimeError(f"AUDIT: trade {t} fill basis mislabelled")

        contracts = int(round(spec.leg_notional_twd / (spec.multiplier * tw_entry)))
        if contracts != trade["contracts"]:
            raise RuntimeError(f"AUDIT: trade {t} contracts mismatch")
        notional = contracts * spec.multiplier * tw_entry
        qty = notional / (os_entry * fx_entry)
        tw_dir, os_dir = (1, -1) if trade["side"] == "short" else (-1, 1)

        entry_costs = leg_costs(
            spec,
            tw_price=tw_entry,
            overseas_price=os_entry,
            fx=fx_entry,
            contracts=contracts,
            qty=qty,
            disp_base=float(disp_base[entry_i]),
            disp_ref=float(disp_ref[entry_i]),
            overseas_is_sell=os_dir < 0,
        )
        exit_costs = leg_costs(
            spec,
            tw_price=tw_exit,
            overseas_price=os_exit,
            fx=fx_exit,
            contracts=contracts,
            qty=qty,
            disp_base=float(disp_base[exit_i]),
            disp_ref=float(disp_ref[exit_i]),
            overseas_is_sell=os_dir > 0,
        )
        gross = (
            (tw_exit - tw_entry) * spec.multiplier * contracts * tw_dir
            + os_dir * qty * (os_exit * fx_exit - os_entry * fx_entry)
        )
        funding_paid = 0.0
        if audit_funding is not None:
            for j in range(entry_i + 1, exit_i + 1):
                if audit_funding["count"][j]:
                    funding_paid += (
                        os_dir
                        * float(audit_funding["rate"][j])
                        * qty
                        * arrays["overseas_close"][j]
                        * arrays["fx_close"][j]
                    )
            if abs(funding_paid - trade["funding_twd"]) > 1e-6:
                raise RuntimeError(
                    f"AUDIT: trade {t} funding mismatch: recomputed {funding_paid:.4f}, "
                    f"recorded {trade['funding_twd']:.4f}"
                )
        elif "funding_twd" in trades.columns and abs(trade["funding_twd"]) > 0:
            raise RuntimeError(
                f"AUDIT: trade {t} recorded funding {trade['funding_twd']:.4f} but no "
                "settlements were counted -- the two fields disagree"
            )
        carry_paid = 0.0
        carry_days = 0.0
        for j in range(entry_i + 1, exit_i + 1):
            days = float(audit_carry["days"][j])
            if days <= 0:
                continue
            carry_days += days
            carry_paid += (
                carry_rate_annual(
                    audit_carry["model"],
                    is_short=os_dir < 0,
                    borrow_rate=float(audit_carry["borrow"][j]),
                )
                * qty
                * arrays["overseas_close"][j]
                * arrays["fx_close"][j]
                * days
                / DAYS_PER_YEAR
            )
        if "carry_days" in trades.columns:
            if abs(carry_days - float(trade["carry_days"])) > 1e-9:
                raise RuntimeError(
                    f"AUDIT: trade {t} carry days mismatch: session boundaries "
                    f"give {carry_days:g}, run recorded {trade['carry_days']:g}"
                )
            if abs(carry_paid - float(trade["carry_twd"])) > 1e-6:
                raise RuntimeError(
                    f"AUDIT: trade {t} carry mismatch: recomputed "
                    f"{carry_paid:.4f}, recorded {trade['carry_twd']:.4f}"
                )
        net = (
            gross
            - sum(entry_costs.values())
            - sum(exit_costs.values())
            - funding_paid
            - carry_paid
        )
        if abs(net - trade["net_pnl"]) > 1e-6:
            raise RuntimeError(
                f"AUDIT: trade {t} net PnL mismatch: recomputed {net:.4f}, "
                f"recorded {trade['net_pnl']:.4f}"
            )
        expected_tick_value = spec.tick_value_twd(trade["entry_ts"])
        if abs(expected_tick_value - trade["tick_value_twd"]) > 1e-9:
            raise RuntimeError(
                f"AUDIT: trade {t} tick value is not the one in force at entry"
            )
        expected_ticks = net / contracts / expected_tick_value
        if abs(expected_ticks - trade["ticks"]) > 1e-9:
            raise RuntimeError(f"AUDIT: trade {t} ticks mismatch")


# --------------------------------------------------------------------------
# self-tests on synthetic frames
# --------------------------------------------------------------------------


def _synthetic_spec(**overrides) -> PairSpec:
    from dataclasses import replace

    base = PairSpec(
        name="synthetic",
        session_model="us_rth",
        share_ratio=1.0,
        multiplier=1000,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.5,
                displacement=0.0001,
                displacement_ref_price=100.0,
            ),
        ),
        tw_bars=Path("synthetic"),
        overseas_bars=Path("synthetic"),
        fx_mode="bars",
        fx_bars=None,
        funding_bars=None,
        overseas_fee_model="bps",
        displacement_provenance="synthetic",
        weekend_force_close=False,
    )
    return replace(base, **overrides)


def _synthetic_frame(
    spread_values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    *,
    tw_price: float = 100.0,
    fx: float = 1.0,
    ratio: float = 1.0,
    tw_open_missing: frozenset = frozenset(),
) -> pd.DataFrame:
    s = np.asarray(spread_values, dtype=float)
    if len(s) != len(timestamps):
        raise ValueError("spread values and timestamps must be the same length")
    tw = np.full(len(s), tw_price)
    fair = tw * (200 + s) / (200 - s)
    overseas = fair * ratio / fx
    tw_open = tw.copy()
    for i in tw_open_missing:
        tw_open[i] = np.nan
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "tw_close": tw,
            "tw_close_filled": tw,
            "tw_was_filled": False,
            "tw_open": tw_open,
            "overseas_open": overseas,
            "overseas_close": overseas,
            "fx_open": fx,
            "fx_close": fx,
            "fair": fair,
            "spread": (fair - tw) / (fair + tw) * 200,
        }
    )


def _minutes(start: str, count: int) -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=count, freq="min", tz=TAIPEI_TZ)


def _synthetic_funding(stamps: pd.DatetimeIndex, rates: list[float], directory: Path) -> Path:
    """Write a funding file the loader will accept, for the self-tests."""
    path = directory / "synthetic_funding.csv"
    frame = pd.DataFrame(
        {
            "timestamp": format_taipei(pd.Series(stamps)),
            "symbol": "SYN/USDT:USDT",
            "funding_rate": rates,
        }
    )
    frame.to_csv(path, index=False)
    return path


def _base_spread(n: int) -> np.ndarray:
    """Alternating +/-0.1: mean 0, std ~0.1, no accidental threshold crossing."""
    s = np.full(n, 0.1)
    s[1::2] = -0.1
    return s


def self_test() -> None:
    failures: list[str] = []

    def check(name: str, fn) -> None:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failures.append(name)
            print(f"  FAIL {name}: {exc}")

    def expected_first_signal(spread: np.ndarray, spec, params) -> int:
        """Recompute the first entry-signal bar independently of the engine."""
        series = pd.Series(spread)
        mean = series.rolling(params.window, min_periods=params.window).mean()
        std = series.rolling(params.window, min_periods=params.window).std(ddof=1)
        disp = (
            spec.regimes[0].displacement
            * spec.regimes[0].displacement_ref_price
            / 100.0
        )
        z_short = (series - mean) / std - disp / std
        z_long = (series - mean) / std + disp / std
        hits = ((z_short > params.entry_z) | (z_long < -params.entry_z)).to_numpy()
        return int(np.flatnonzero(hits)[0])

    def test_one_trade():
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(60)
        s[30:36] = 3.0  # spike: short-the-spread entry
        s[36:] = -3.0  # hard reversion: exit
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        result = run_backtest(frame, spec, params)
        trades = result["trades"]
        assert len(trades) == 1, f"expected 1 trade, got {len(trades)}"
        first = expected_first_signal(s, spec, params)
        assert trades.iloc[0]["entry_signal_ts"] == frame["timestamp"][first]
        assert trades.iloc[0]["entry_ts"] == frame["timestamp"][first + 1], (
            "fill must be the first bar after the signal"
        )
        assert trades.iloc[0]["side"] == "short"
        assert trades.iloc[0]["tw_entry_basis"] == "open"
        assert trades.iloc[0]["exit_reason"] == "signal"
        audit_trades(frame, spec, trades)

    def test_displacement_gates_entry():
        # Same tape, but displacement so wide that z_short never clears the
        # threshold: the executable spread cannot reach the plain spread's z.
        spec = _synthetic_spec(
            regimes=(
                Regime(
                    effective="2000-01-01",
                    tick_size_twd=0.5,
                    displacement=1.0,
                    displacement_ref_price=100.0,
                ),
            )
        )
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(60)
        s[30:36] = 1.0  # crosses plain z, not z_short
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        result = run_backtest(frame, spec, params)
        assert len(result["trades"]) == 0, "displacement must gate this entry"

    def test_entry_delay_cancel():
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = np.concatenate([_base_spread(30), [3.0], _base_spread(10)])
        stamps = _minutes("2026-01-05 09:00", 31).append(
            _minutes("2026-01-05 09:51", 10)  # next bar 20 minutes after signal
        )
        frame = _synthetic_frame(s, stamps)
        result = run_backtest(frame, spec, params)
        assert len(result["trades"]) == 0, "delayed entry must cancel, not chase"
        assert result["summary"]["cancelled_entries_delay"] == 1

    def test_fill_basis_labelled():
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        first = expected_first_signal(s, spec, params)
        frame = _synthetic_frame(
            s,
            _minutes("2026-01-05 09:00", 60),
            tw_open_missing=frozenset({first + 1}),
        )
        result = run_backtest(frame, spec, params)
        trades = result["trades"]
        assert len(trades) == 1
        assert trades.iloc[0]["tw_entry_basis"] == "close", (
            "a missing native open must be labelled a close-basis fill"
        )
        audit_trades(frame, spec, trades)

    def test_weekend_force_close():
        spec = _synthetic_spec(
            session_model="taifex_grid", weekend_force_close=True
        )
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        # Friday day session, Friday night session, Monday day session.
        fri_day = _minutes("2026-01-09 08:45", 100)
        fri_night = _minutes("2026-01-09 17:25", 100)
        mon_day = _minutes("2026-01-12 08:45", 60)
        stamps = fri_day.append([fri_night, mon_day])
        s = _base_spread(len(stamps))
        s[50:] = 3.0  # entry mid Friday-day; never reverts, so only the halt closes it
        frame = _synthetic_frame(s, stamps)
        result = run_backtest(frame, spec, params)
        trades = result["trades"]
        assert len(trades) >= 1
        first = trades.iloc[0]
        assert first["exit_reason"] == "halt"
        assert first["exit_ts"] == fri_night[-1], (
            "forced close must land on the last bar before the halt"
        )
        # No entries inside the close-only Friday night session: any later
        # trade must have been entered on Monday.
        for _, trade in trades.iloc[1:].iterrows():
            assert trade["entry_ts"] >= mon_day[0]
        audit_trades(frame, spec, trades)

    def test_weekend_rule_off_rides_through():
        # Same tape as test_weekend_force_close, rule off: the position must
        # survive the halt and the close-only session must accept entries.
        spec_on = _synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
        spec_off = _synthetic_spec(session_model="taifex_grid", weekend_force_close=False)
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        fri_day = _minutes("2026-01-09 08:45", 100)
        fri_night = _minutes("2026-01-09 17:25", 100)
        mon_day = _minutes("2026-01-12 08:45", 60)
        stamps = fri_day.append([fri_night, mon_day])
        s = _base_spread(len(stamps))
        s[50:] = 3.0
        s[240:] = -3.0  # reversion only on Monday
        s[241::2] = -2.9
        frame = _synthetic_frame(s, stamps)
        on = run_backtest(frame, spec_on, params)["trades"]
        off = run_backtest(frame, spec_off, params)["trades"]
        assert on.iloc[0]["exit_reason"] == "halt"
        assert off.iloc[0]["exit_reason"] != "halt", "rule off must not force-close"
        assert off.iloc[0]["exit_ts"] >= mon_day[0], "the position must ride into Monday"
        assert off.iloc[0]["entry_ts"] == on.iloc[0]["entry_ts"], "entries unchanged"
        assert not (off["exit_reason"] == "halt").any()
        audit_trades(frame, spec_off, off)

    def test_tick_regime_at_entry():
        regimes = (
            Regime("2000-01-01", tick_size_twd=5.0, displacement=0.0001,
                   displacement_ref_price=100.0),
            Regime("2026-02-01", tick_size_twd=1.0, displacement=0.0001,
                   displacement_ref_price=100.0),
        )
        spec = _synthetic_spec(regimes=regimes)
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        for start, expected_tick_value in (
            ("2026-01-05 09:00", 5.0 * spec.multiplier),
            ("2026-03-02 09:00", 1.0 * spec.multiplier),
        ):
            frame = _synthetic_frame(s, _minutes(start, 60))
            trades = run_backtest(frame, spec, params)["trades"]
            assert len(trades) == 1
            assert trades.iloc[0]["tick_value_twd"] == expected_tick_value, (
                "ticks must use the tick in force at the trade's ENTRY time"
            )
            audit_trades(frame, spec, trades)

    def test_window_hole_invalidates():
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        early = _minutes("2026-01-05 09:00", 15)
        late = _minutes("2026-01-12 09:00", 20)  # 7-day hole
        stamps = early.append(late)
        s = _base_spread(len(stamps))
        s[20:26] = 3.0  # spike 5 bars after the hole: window spans it
        frame = _synthetic_frame(s, stamps)
        result = run_backtest(frame, spec, params)
        assert len(result["trades"]) == 0, (
            "a window spanning a data hole must not produce entries"
        )

    def test_day_only_entries():
        spec = _synthetic_spec(session_model="taifex_grid", entry_sessions="day")
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        thu_night = _minutes("2026-01-08 17:25", 100)
        fri_day = _minutes("2026-01-09 08:45", 100)
        stamps = thu_night.append(fri_day)
        s = _base_spread(len(stamps))
        s[50:56] = 3.0  # night spike: signal fires, fill is blocked, cancels
        s[150:] = 3.0  # day spike: fills normally
        frame = _synthetic_frame(s, stamps)
        result = run_backtest(frame, spec, params)
        trades = result["trades"]
        assert result["summary"]["cancelled_entries_delay"] >= 1, (
            "the night-session signal must cancel, not fill"
        )
        assert len(trades) >= 1, "the day-session signal must still trade"
        minutes = pd.DatetimeIndex(trades["entry_ts"])
        entry_minute = minutes.hour * 60 + minutes.minute
        assert (
            (entry_minute >= DAY_START_MINUTE) & (entry_minute <= DAY_END_MINUTE)
        ).all(), "every entry must sit inside the day session"
        assert trades.iloc[0]["entry_ts"] == stamps[151]
        audit_trades(frame, spec, trades)

    def test_night_only_trading():
        spec = _synthetic_spec(
            session_model="taifex_grid",
            entry_sessions="night",
            exit_sessions="night",
            weekend_force_close=True,
        )
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        mon_night = _minutes("2026-01-05 17:25", 120)
        tue_day = _minutes("2026-01-06 08:45", 100)
        tue_night = _minutes("2026-01-06 17:25", 120)
        stamps = mon_night.append([tue_day, tue_night])
        s = _base_spread(len(stamps))
        s[50:] = 3.0  # Monday-night spike: short entry at a night bar
        # Reversion arrives during the Tuesday DAY session; keep it wiggling
        # so the rolling std never collapses to zero.
        s[150:] = -3.0
        s[151::2] = -2.9
        frame = _synthetic_frame(s, stamps)
        result = run_backtest(frame, spec, params)
        trades = result["trades"]
        assert len(trades) >= 1
        first = trades.iloc[0]
        entry = pd.Timestamp(first["entry_ts"])
        entry_minute = entry.hour * 60 + entry.minute
        assert (
            entry_minute >= NIGHT_START_MINUTE or entry_minute <= NIGHT_END_MINUTE
        ), "entry must sit inside the night session"
        assert first["exit_ts"] >= tue_night[0], (
            "the exit condition holds all Tuesday day session, but the fill "
            "must wait for the night session"
        )
        audit_trades(frame, spec, trades)

    def test_no_lookahead_fill_index():
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        trades = run_backtest(frame, spec, params)["trades"]
        for _, trade in trades.iterrows():
            assert trade["entry_ts"] > trade["entry_signal_ts"], "lookahead entry"
            if trade["exit_reason"] == "signal":
                assert trade["exit_ts"] > trade["exit_signal_ts"], "lookahead exit"

    def test_session_thresholds_inherit():
        # Night params of None must be the single-threshold engine bit for
        # bit, and explicit night params equal to the day ones likewise.
        spec = _synthetic_spec(session_model="taifex_grid")
        mon_night = _minutes("2026-01-05 17:25", 120)
        tue_day = _minutes("2026-01-06 08:45", 200)
        stamps = mon_night.append(tue_day)
        s = _base_spread(len(stamps))
        s[50:56] = 3.0  # night spike
        s[56:120] = -3.0
        s[57:120:2] = -2.9
        s[170:176] = 3.0  # day spike
        s[176:] = -3.0
        s[177::2] = -2.9
        frame = _synthetic_frame(s, stamps)
        base = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
        assert len(base) >= 2 and set(base["entry_session"]) == {"day", "night"}
        same_none = run_backtest(frame, spec, Params(10, 2.0, 0.0, None, None))["trades"]
        same_explicit = run_backtest(frame, spec, Params(10, 2.0, 0.0, 2.0, 0.0))["trades"]
        assert base.equals(same_none), "None night params must not change a trade"
        assert base.equals(same_explicit), "equal night params must not change a trade"
        try:
            run_backtest(frame, _synthetic_spec(), Params(10, 2.0, 0.0, 2.5, None))
        except RuntimeError:
            pass
        else:
            raise AssertionError("night params on a us_rth pair must be refused")

    def test_night_threshold_applies_to_night_signals():
        spec = _synthetic_spec(session_model="taifex_grid")
        mon_night = _minutes("2026-01-05 17:25", 120)
        tue_day = _minutes("2026-01-06 08:45", 200)
        stamps = mon_night.append(tue_day)
        s = _base_spread(len(stamps))
        s[50:56] = 0.3  # night spike: z ~ 3 on its first bar, then decays
        s[170:176] = 3.0  # day spike: z >> 4
        s[176:] = -3.0
        s[177::2] = -2.9
        frame = _synthetic_frame(s, stamps)
        loose = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
        assert loose.iloc[0]["entry_session"] == "night", "z~3 must clear entry 2.0 at night"
        strict = run_backtest(frame, spec, Params(10, 2.0, 0.0, night_entry_z=4.0))["trades"]
        assert len(strict) >= 1
        assert (strict["entry_session"] == "day").all(), (
            "night_entry_z=4.0 must block the z~3 night signal; day signals unchanged"
        )
        assert strict.iloc[0]["entry_ts"] == stamps[171]
        audit_trades(frame, spec, strict)

    def test_exit_threshold_follows_entry_session():
        spec = _synthetic_spec(session_model="taifex_grid")
        # Night-entered short: with exit 0.0 the first negative wiggle exits;
        # with night_exit_z=5.0 nothing ever does, so only the end of data
        # closes it.
        mon_night = _minutes("2026-01-05 17:25", 120)
        tue_day = _minutes("2026-01-06 08:45", 100)
        stamps = mon_night.append(tue_day)
        s = _base_spread(len(stamps))
        s[50:56] = 3.0
        s[56:] = -3.0
        s[57::2] = -2.9
        frame = _synthetic_frame(s, stamps)
        loose = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
        strict = run_backtest(frame, spec, Params(10, 2.0, 0.0, night_exit_z=5.0))["trades"]
        assert loose.iloc[0]["entry_session"] == "night"
        assert loose.iloc[0]["exit_reason"] == "signal"
        assert strict.iloc[0]["entry_session"] == "night"
        assert strict.iloc[0]["exit_reason"] == "end_of_data", (
            "a night-opened position must use night_exit_z"
        )
        assert strict.iloc[0]["exit_z_used"] == 5.0
        # The same tape in the DAY session: night_exit_z is irrelevant.
        day_stamps = _minutes("2026-01-06 08:45", 220)
        day_frame = _synthetic_frame(s[:220], day_stamps)
        a = run_backtest(day_frame, spec, Params(10, 2.0, 0.0))["trades"]
        b = run_backtest(day_frame, spec, Params(10, 2.0, 0.0, night_exit_z=5.0))["trades"]
        assert a.iloc[0]["entry_session"] == "day"
        assert a.equals(b), "night_exit_z must not touch a day-opened position"

    def test_estimator_defaults_identical():
        # Explicit default estimator fields are the original engine bit for
        # bit, in every trade and every equity mark.
        spec = _synthetic_spec(session_model="taifex_grid")
        stamps = _minutes("2026-01-05 17:25", 120).append(_minutes("2026-01-06 08:45", 200))
        s = _base_spread(len(stamps))
        s[50:56] = 3.0
        s[56:120] = -3.0
        s[57:120:2] = -2.9
        s[170:176] = 3.0
        s[176:] = -3.0
        s[177::2] = -2.9
        frame = _synthetic_frame(s, stamps)
        base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
        explicit = run_backtest(
            frame, spec, Params(10, 2.0, 0.0, mean_kind="sma", sigma_kind="sma", sigma_window=10)
        )
        assert len(base["trades"]) >= 2
        assert base["trades"].equals(explicit["trades"]), "explicit defaults changed a trade"
        assert np.array_equal(
            base["equity"]["equity"].to_numpy(), explicit["equity"]["equity"].to_numpy()
        ), "explicit defaults changed the equity curve"
        assert Params(10, 2.0, 0.0).estimator_default
        assert Params(10, 2.0, 0.0).estimator_label() == ""
        assert not Params(10, 2.0, 0.0, sigma_window=5).estimator_default
        assert (
            Params(10, 2.0, 0.0, mean_kind="ewm", sigma_kind="dev_ewm", sigma_window=5).estimator_label()
            == "_mewm_sdev_ewm5"
        )
        for bad in (Params(10, 2.0, 0.0, mean_kind="median"), Params(10, 2.0, 0.0, sigma_kind="atr")):
            try:
                run_backtest(frame, spec, bad)
            except ValueError:
                pass
            else:
                raise AssertionError("an unknown estimator kind must be refused")

    def test_estimators_match_reference():
        # Every estimator against a plain loop that does not use pandas'
        # rolling/ewm machinery, on a noisy tape with both session types.
        spec = _synthetic_spec(session_model="taifex_grid")
        stamps = _minutes("2026-01-05 17:25", 150).append(_minutes("2026-01-06 08:45", 150))
        index = pd.DatetimeIndex(stamps)
        night = taifex_night_bars(index)
        rng = np.random.default_rng(3)
        s = rng.normal(0, 1.0, len(stamps)).cumsum() * 0.1 + rng.normal(0, 0.5, len(stamps))
        n, w, sw = len(s), 20, 8
        pos = np.arange(n)
        ref_mean = np.full(n, np.nan)
        for i in range(w - 1, n):
            ref_mean[i] = s[i - w + 1 : i + 1].mean()
        dev = s - ref_mean

        def loop_sigma(kind: str) -> np.ndarray:
            ref = np.full(n, np.nan)
            for i in range(n):
                if kind == "sma" and i >= sw - 1:
                    ref[i] = s[i - sw + 1 : i + 1].std(ddof=1)
                elif kind == "dev_rms" and i >= w + sw - 2:
                    ref[i] = np.sqrt(np.mean(dev[i - sw + 1 : i + 1] ** 2))
                elif kind == "dev_expanding" and i >= w + sw - 2:
                    ref[i] = np.sqrt(np.mean(dev[w - 1 : i + 1] ** 2))
                elif kind == "session_rms":
                    same = pos[(night == night[i]) & (pos <= i)]
                    if len(same) >= sw and np.isfinite(dev[same[-sw:]]).all():
                        ref[i] = np.sqrt(np.mean(dev[same[-sw:]] ** 2))
                elif kind == "dev_ewm" and i >= w + sw - 2:
                    ages = np.arange(i - (w - 1) + 1)  # every valid deviation, newest first
                    wts = (1 - 2.0 / (sw + 1)) ** ages
                    ref[i] = np.sqrt(np.sum(wts * dev[i - ages] ** 2) / np.sum(wts))
            return ref

        for kind in ("sma", "dev_rms", "dev_expanding", "session_rms", "dev_ewm"):
            params = Params(w, 2.0, 0.0, sigma_kind=kind, sigma_window=sw)
            mean, std, _ = signal_stats(s, index, spec, params)
            assert np.allclose(mean, ref_mean, equal_nan=True)
            assert np.allclose(std, loop_sigma(kind), equal_nan=True), f"{kind} sigma differs from the loop"
        mean, _, _ = signal_stats(s, index, spec, Params(w, 2.0, 0.0, mean_kind="ewm"))
        ref = np.full(n, np.nan)
        for i in range(w - 1, n):
            ages = np.arange(i + 1)
            wts = (1 - 2.0 / (w + 1)) ** ages
            ref[i] = np.sum(wts * s[i - ages]) / np.sum(wts)
        assert np.allclose(mean, ref, equal_nan=True), "ewm mean differs from the loop"

    def test_session_sigma_scales_per_session():
        # Night noise 3x day noise: the session estimator sees two scales
        # where the mixed one sees their blend.
        spec = _synthetic_spec(session_model="taifex_grid")
        pieces = []
        for day in pd.date_range("2026-01-05", periods=6, freq="D"):
            d = day.strftime("%Y-%m-%d")
            pieces += [_minutes(f"{d} 08:45", 60), _minutes(f"{d} 17:25", 60)]
        stamps = pieces[0].append(pieces[1:])
        night = taifex_night_bars(stamps)
        rng = np.random.default_rng(5)
        s = np.where(night, 3.0, 1.0) * rng.normal(0, 1, len(stamps))
        w, sw = 30, 240  # sigma spans four sessions of its own type
        by_session = signal_stats(
            s, stamps, spec, Params(w, 2.0, 0.0, sigma_kind="session_rms", sigma_window=sw)
        )[1]
        mixed = signal_stats(s, stamps, spec, Params(w, 2.0, 0.0, sigma_kind="dev_rms", sigma_window=sw))[1]

        def ratio(std: np.ndarray) -> float:
            ok = np.isfinite(std)
            return float(np.median(std[night & ok]) / np.median(std[~night & ok]))

        assert 2.4 < ratio(by_session) < 3.6, f"session sigma night/day {ratio(by_session):.2f}, expected ~3"
        assert 0.8 < ratio(mixed) < 1.25, f"mixed sigma night/day {ratio(mixed):.2f}, expected ~1"
        try:
            signal_stats(s, stamps, _synthetic_spec(), Params(w, 2.0, 0.0, sigma_kind="session_rms"))
        except RuntimeError:
            pass
        else:
            raise AssertionError("session_rms on a us_rth pair must be refused")

    def test_estimator_footprint_spans_hole():
        spec = _synthetic_spec()
        early = _minutes("2026-01-05 09:00", 20)
        late = _minutes("2026-01-12 09:00", 40)  # 7-day hole before position 20
        stamps = early.append(late)
        s = _base_spread(len(stamps))
        s[31:35] = 3.0  # 11 bars after the hole: a 10-bar window has cleared it
        frame = _synthetic_frame(s, stamps)
        base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
        assert len(base["trades"]) == 1, "the plain window has cleared the hole"
        # dev_rms over 8 bars reaches 10 + 8 - 1 = 17 bars back: still across it
        wide = run_backtest(frame, spec, Params(10, 2.0, 0.0, sigma_kind="dev_rms", sigma_window=8))
        assert len(wide["trades"]) == 0, "a sigma footprint spanning the hole must block the entry"
    def test_displacement_scale_default_identical():
        # The knob must not be a new code path: the scale left implicit and the
        # scale spelled out as 1.0 must produce the same trades bit for bit.
        spec = _synthetic_spec()
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        implicit = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
        explicit = run_backtest(
            frame, spec, Params(10, 2.0, 0.0, displacement_scale=1.0)
        )["trades"]
        assert not implicit.empty, "this tape must trade"
        assert implicit.equals(explicit), "scale 1.0 must be the default path"

    def test_displacement_scale_prices_and_gates():
        # One multiply has to reach BOTH channels: the per-bar book width the
        # entry gate is shifted by, and the TWD charged at every fill. A knob
        # that moved only the charge would price a book it did not trade against.
        spec = _synthetic_spec()
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        k = 3.0
        base = compute_signals(frame, spec, Params(10, 2.0, 0.0))
        scaled = compute_signals(
            frame, spec, Params(10, 2.0, 0.0, displacement_scale=k)
        )
        assert np.allclose(scaled["displacement"], base["displacement"] * k), (
            "the resolved per-bar book width must scale exactly"
        )
        one = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
        three = run_backtest(
            frame, spec, Params(10, 2.0, 0.0, displacement_scale=k)
        )["trades"]
        assert len(one) == len(three) == 1, "this tape must trade at both scales"
        for column in ("entry_cost_crossing", "exit_cost_crossing"):
            assert abs(three.iloc[0][column] - one.iloc[0][column] * k) < 1e-9, (
                f"{column} must scale with the book width"
            )
        # The independent re-derivation must agree at the scaled width too.
        audit_trades(frame, spec, three, displacement_scale=k)
        # Widened far enough the same tape is untradeable: the gate follows the
        # scale, not just the charge.
        wide = run_backtest(
            frame, spec, Params(10, 2.0, 0.0, displacement_scale=1e6)
        )["trades"]
        assert wide.empty, "a book this wide must gate every entry"
    def _funding_case(rates_at: dict[int, float], *, side_up: bool, extra_stamps=None):
        """One trade on a 60-bar tape, with funding at the given bar offsets.

        ``side_up`` picks a long-spread trade (which is LONG the perp) or a
        short-spread one (SHORT the perp), so the sign convention can be
        tested from both sides. Returns (trades_off, trades_on, frame, spec).
        """
        import tempfile

        stamps = _minutes("2026-01-05 09:00", 60)
        s = _base_spread(60)
        if side_up:
            s[30:36] = -3.0  # spread far below the mean: long the spread, long the perp
            s[36:] = 3.0
        else:
            s[30:36] = 3.0
            s[36:] = -3.0
        frame = _synthetic_frame(s, stamps)
        params_off = Params(window=10, entry_z=2.0, exit_z=0.0)
        params_on = Params(window=10, entry_z=2.0, exit_z=0.0, funding=True)
        tmp = Path(tempfile.mkdtemp())
        fstamps = [stamps[i] for i in rates_at] + list(extra_stamps or [])
        frates = list(rates_at.values()) + [0.001] * len(extra_stamps or [])
        order = np.argsort([t.value for t in fstamps])
        path = _synthetic_funding(
            pd.DatetimeIndex([fstamps[k] for k in order]),
            [frates[k] for k in order],
            tmp,
        )
        spec = _synthetic_spec(funding_bars=path)
        off = run_backtest(frame, spec, params_off)["trades"]
        on = run_backtest(frame, spec, params_on)
        audit_trades(frame, spec, off)
        audit_trades(frame, spec, on["trades"])
        return off, on, frame, spec

    def test_funding_off_is_identical():
        # A pair that declares funding, run with the flag off, must produce
        # exactly what a pair declaring none produces.
        off, on, frame, spec = _funding_case({35: 0.001}, side_up=False)
        plain = run_backtest(frame, _synthetic_spec(), Params(10, 2.0, 0.0))["trades"]
        shared = [c for c in plain.columns if c in off.columns]
        assert off[shared].equals(plain[shared]), "declaring funding changed the off path"
        assert (off["funding_twd"] == 0).all()
        assert (off["funding_settlements"] == 0).all()

    def test_funding_sign_long_pays_short_receives():
        for side_up, expect_sign in ((True, +1.0), (False, -1.0)):
            off, on, _, _ = _funding_case({35: 0.001}, side_up=side_up)
            trades = on["trades"]
            assert len(trades) == 1 and trades.iloc[0]["funding_settlements"] == 1
            paid = trades.iloc[0]["funding_twd"]
            assert np.sign(paid) == expect_sign, (
                f"long-perp must pay and short-perp must receive positive funding; "
                f"side_up={side_up} gave {paid}"
            )
            # net moves the other way from what was paid
            assert abs((trades.iloc[0]["net_pnl"] - off.iloc[0]["net_pnl"]) + paid) < 1e-6
            assert abs(on["summary"]["funding_twd"] - paid) < 1e-9

    def test_funding_boundaries():
        # Settlements at the entry fill bar and after the exit must not count;
        # only the one inside the hold does. Entry signals at 30, fills at 31.
        off, on, _, _ = _funding_case({31: 0.001, 35: 0.001, 59: 0.001}, side_up=False)
        trade = on["trades"].iloc[0]
        exit_i = 37  # signal at 36, fill at 37
        assert trade["funding_settlements"] == 1, (
            f"only the settlement strictly inside the hold counts, got "
            f"{trade['funding_settlements']}"
        )
        assert on["summary"]["funding_settlements"] == 1
        assert exit_i < 59

    def test_funding_booked_at_next_bar():
        # A settlement between two bars -- which is where two of the three
        # daily stamps land on the TAIFEX clock -- books at the later bar.
        stamps = _minutes("2026-01-05 09:00", 60)
        between = stamps[34] + pd.Timedelta(seconds=30)
        off, on, _, _ = _funding_case({}, side_up=False, extra_stamps=[between])
        trade = on["trades"].iloc[0]
        assert trade["funding_settlements"] == 1, "a settlement between bars must still be booked"
        assert abs(trade["funding_twd"]) > 0

    def test_funding_ledger_and_zero_rate():
        off, on, frame, spec = _funding_case({35: 0.001, 36: -0.002}, side_up=False)
        equity = on["equity"]["equity"].to_numpy()
        total = float(on["trades"]["net_pnl"].sum())
        assert abs(equity[-1] - spec.capital_twd - total) < 1e-6, (
            "the ledger identity must survive funding: final equity - capital = sum of net"
        )
        # a zero rate is a settlement that counts but costs nothing
        off0, on0, _, _ = _funding_case({35: 0.0}, side_up=False)
        assert on0["trades"].iloc[0]["funding_settlements"] == 1
        assert on0["trades"].iloc[0]["funding_twd"] == 0.0
        assert abs(on0["trades"].iloc[0]["net_pnl"] - off0.iloc[0]["net_pnl"]) < 1e-9

    def test_funding_requires_a_series():
        try:
            run_backtest(
                _synthetic_frame(_base_spread(40), _minutes("2026-01-05 09:00", 40)),
                _synthetic_spec(),
                Params(10, 2.0, 0.0, funding=True),
            )
        except RuntimeError as exc:
            assert "declares no funding series" in str(exc)
        else:
            raise AssertionError("--funding on a pair with no funding series must be refused")

    # -- carry ------------------------------------------------------------
    #
    # A carry tape needs SESSIONS, not just bars: the charge lands on session
    # boundaries. Each block below is 20 minutes at 22:00 Taipei, which the
    # us_rth key (Taipei minus 12h) puts on that block's own date, so three
    # blocks on three dates are three sessions.

    def _carry_tape(days: list[str], *, side_up: bool, spike=(12, 20), revert_at=20):
        stamps = _minutes(f"{days[0]} 22:00", 20)
        for day in days[1:]:
            stamps = stamps.append(_minutes(f"{day} 22:00", 20))
        n = len(stamps)
        s = _base_spread(n)
        # Signal inside the first block; revert at `revert_at`, which decides
        # whether the exit lands in the same session or a later one.
        up, down = (-3.0, 3.0) if side_up else (3.0, -3.0)
        s[spike[0]:spike[1]] = up
        s[revert_at:] = down
        return _synthetic_frame(s, stamps), stamps

    def _carry_spec(days: list[str], rates: list[float], **overrides):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        path = tmp / "synthetic_borrow.csv"
        pd.DataFrame({"date": days, "fee_rate": rates}).to_csv(path, index=False)
        return _synthetic_spec(borrow_bars=path, **overrides)

    def _carry_run(days, rates, *, carry, side_up=False, **tape_kw):
        spec_kw = {k: tape_kw.pop(k) for k in list(tape_kw) if k == "overseas_crossing_bps"}
        frame, stamps = _carry_tape(days, side_up=side_up, **tape_kw)
        spec = _carry_spec(days, rates, **spec_kw)
        result = run_backtest(frame, spec, Params(10, 2.0, 0.0, carry=carry))
        audit_trades(frame, spec, result["trades"], carry=carry)
        return result, frame, spec, stamps

    def test_carry_off_is_identical():
        # Declaring a borrow series must not move the default path one digit.
        days = ["2026-01-05", "2026-01-06"]
        off, frame, spec, _ = _carry_run(days, [0.05, 0.05], carry="none")
        plain = run_backtest(frame, _synthetic_spec(), Params(10, 2.0, 0.0))
        shared = [c for c in plain["trades"].columns if c in off["trades"].columns]
        assert off["trades"][shared].equals(plain["trades"][shared]), (
            "declaring a borrow series changed the carry-off path"
        )
        assert (off["trades"]["carry_twd"] == 0).all()
        assert (off["trades"]["carry_days"] == 0).all()
        assert off["summary"]["carry_model"] == "none"

    def test_carry_intraday_round_trip_is_free():
        # Entry and exit inside one session cross no close, so nothing accrues
        # -- the whole reason carry is not just "days between fills".
        days = ["2026-01-05", "2026-01-06"]
        res, *_ = _carry_run(
            days, [0.9, 0.9], carry="ibkr_adr", spike=(10, 15), revert_at=15
        )
        trade = res["trades"].iloc[0]
        assert trade["entry_ts"].date() == trade["exit_ts"].date()
        assert trade["carry_days"] == 0 and trade["carry_twd"] == 0.0, (
            f"an intraday round trip carried {trade['carry_twd']}"
        )

    def test_carry_counts_calendar_days_across_a_weekend():
        # Friday to Monday is three days of borrow, not one of trading.
        days = ["2026-01-09", "2026-01-12"]  # Fri, Mon
        res, *_ = _carry_run(days, [0.9, 0.9], carry="ibkr_adr")
        trade = res["trades"].iloc[0]
        assert trade["carry_days"] == 3.0, (
            f"Fri->Mon must accrue 3 calendar days, got {trade['carry_days']}"
        )

    def test_carry_adr_short_pays_and_cfd_short_is_paid():
        # The point of the whole exercise: the CFD flips the sign of the
        # directional asymmetry. Short ADR pays borrow; short CFD is credited
        # benchmark - spread and still charged the borrow, which at a normal
        # rate is a net credit. side_up=False is short the spread = SHORT the
        # overseas leg.
        days = ["2026-01-05", "2026-01-06"]
        cheap = [0.005, 0.005]  # 0.5% p.a., a general-collateral name
        adr, *_ = _carry_run(days, cheap, carry="ibkr_adr", side_up=False)
        cfd, *_ = _carry_run(days, cheap, carry="ibkr_cfd", side_up=False)
        assert adr["trades"].iloc[0]["carry_twd"] > 0, "a short ADR pays borrow"
        assert cfd["trades"].iloc[0]["carry_twd"] < 0, (
            "a short CFD at a cheap borrow must be a net CREDIT"
        )
        long_adr, *_ = _carry_run(days, cheap, carry="ibkr_adr", side_up=True)
        long_cfd, *_ = _carry_run(days, cheap, carry="ibkr_cfd", side_up=True)
        assert 0 < long_adr["trades"].iloc[0]["carry_twd"] < long_cfd["trades"].iloc[0]["carry_twd"], (
            "a long CFD finances the whole notional and a long ADR only the "
            "borrowed half, so the CFD must cost strictly more"
        )

    def test_carry_expensive_borrow_dominates_the_cfd_credit():
        # Not a constant: at a squeeze rate the short CFD's credit is swamped.
        days = ["2026-01-05", "2026-01-06"]
        cfd, *_ = _carry_run(days, [0.60, 0.60], carry="ibkr_cfd", side_up=False)
        assert cfd["trades"].iloc[0]["carry_twd"] > 0, (
            "a 60% borrow must overwhelm a 2.4% financing credit"
        )

    def test_carry_ledger_identity_and_zero_rate():
        days = ["2026-01-05", "2026-01-06"]
        res, frame, spec, _ = _carry_run(days, [0.9, 0.9], carry="ibkr_adr")
        equity = res["equity"]["equity"].to_numpy()
        total = float(res["trades"]["net_pnl"].sum())
        assert abs(equity[-1] - spec.capital_twd - total) < 1e-6, (
            "the ledger identity must survive carry"
        )
        assert res["summary"]["carry_twd"] == res["trades"]["carry_twd"].sum()
        free, *_ = _carry_run(days, [0.0, 0.0], carry="ibkr_adr", side_up=False)
        assert free["trades"].iloc[0]["carry_twd"] == 0.0, (
            "a zero borrow on a short ADR must be exactly free"
        )

    def test_carry_requires_a_series():
        frame, _ = _carry_tape(["2026-01-05", "2026-01-06"], side_up=False)
        try:
            run_backtest(frame, _synthetic_spec(), Params(10, 2.0, 0.0, carry="ibkr_adr"))
        except RuntimeError as exc:
            assert "declares none" in str(exc)
        else:
            raise AssertionError("--carry on a pair with no borrow series must be refused")

    def test_carry_refuses_an_uncovered_head():
        frame, _ = _carry_tape(["2026-01-05", "2026-01-06"], side_up=False)
        spec = _carry_spec(["2026-02-01"], [0.9])
        try:
            run_backtest(frame, spec, Params(10, 2.0, 0.0, carry="ibkr_adr"))
        except RuntimeError as exc:
            assert "starts" in str(exc)
        else:
            raise AssertionError("a sample starting before the borrow series must be refused")

    def test_overseas_crossing_default_is_free_and_scales():
        days = ["2026-01-05", "2026-01-06"]
        frame, _ = _carry_tape(days, side_up=False)
        base = run_backtest(frame, _synthetic_spec(), Params(10, 2.0, 0.0))["trades"]
        assert (base["entry_cost_overseas_crossing"] == 0).all(), (
            "the overseas book must be free by default"
        )
        wide = run_backtest(
            frame, _synthetic_spec(overseas_crossing_bps=10.0), Params(10, 2.0, 0.0)
        )["trades"]
        notional = base.iloc[0]["entry_notional"]
        assert abs(wide.iloc[0]["entry_cost_overseas_crossing"] - notional * 10.0 / 1e4) < 1e-9
        assert wide.iloc[0]["net_pnl"] < base.iloc[0]["net_pnl"], (
            "widening the overseas book must cost the trade money"
        )

    def test_cfd_fee_drops_the_regulatory_charge_on_sells():
        from lib.ibkr_fees import ibkr_adr_fee_usd as adr, ibkr_cfd_fee_usd as cfd

        shares, price = 1_000, 24.61
        assert cfd(shares, price, is_sell=True) == cfd(shares, price, is_sell=False), (
            "a CFD has no seller-only fee"
        )
        assert adr(shares, price, is_sell=False) == cfd(shares, price, is_sell=False), (
            "the commission itself is the same schedule"
        )
        assert adr(shares, price, is_sell=True) > cfd(shares, price, is_sell=True), (
            "the ADR's sell must carry SEC and TAF that the CFD's does not"
        )

    def test_phase_thresholds():
        # All-None and phase thresholds equal to entry_z are the previous
        # engine bit for bit; a high open threshold blocks the open-window
        # signal only; a low close threshold admits a late signal only.
        spec = _synthetic_spec()  # us_rth: one session per calendar day
        stamps = _minutes("2026-01-05 09:00", 120).append(_minutes("2026-01-06 09:00", 120))
        s = _base_spread(len(stamps))
        s[40:46] = 3.0  # mid-session spike on day 1
        s[46:71] = -3.0  # its reversion
        s[47:71:2] = -2.9
        # day 1's last 10 minutes: z ~ 1.7, between 1.0 and 2.0; the plateau
        # runs into day 2's first bars so the session boundary is not a jump
        s[110:123] = 0.22
        s[123:129] = 3.0  # day 2, minutes 3-8: an open-window spike
        s[129:200] = -3.0
        s[130:200:2] = -2.9
        frame = _synthetic_frame(s, stamps)
        base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
        same = run_backtest(
            frame, spec,
            Params(10, 2.0, 0.0, open_minutes=15, open_entry_z=2.0, close_minutes=15, close_entry_z=2.0),
        )
        assert base["trades"].equals(same["trades"]), "phase thresholds equal to entry_z changed a trade"
        assert np.array_equal(base["equity"]["equity"].to_numpy(), same["equity"]["equity"].to_numpy())
        signals = pd.DatetimeIndex(base["trades"]["entry_signal_ts"])
        assert stamps[40] in signals and stamps[123] in signals, "base must take the mid and the open spike"
        assert not ((signals >= stamps[110]) & (signals < stamps[120])).any(), "z~1.6 must not clear 2.0"
        blocked = pd.DatetimeIndex(
            run_backtest(frame, spec, Params(10, 2.0, 0.0, open_minutes=15, open_entry_z=10.0))["trades"]["entry_signal_ts"]
        )
        assert stamps[40] in blocked, "the mid-session spike is outside the open window"
        assert not ((blocked >= stamps[120]) & (blocked < stamps[135])).any(), "open threshold 10 must block the open window"
        loose = run_backtest(frame, spec, Params(10, 2.0, 0.0, close_minutes=15, close_entry_z=1.0))
        late = pd.DatetimeIndex(loose["trades"]["entry_signal_ts"])
        assert stamps[110] in late, "close threshold 1.0 must admit the late z~1.6 signal"
        assert loose["summary"]["entries_by_phase"].get("close", 0) >= 1
        assert loose["summary"]["params"]["phase"]["close_entry_z"] == 1.0
        assert "phase" not in base["summary"]["params"], "the default run must not record a phase block"
        assert Params(10, 2.0, 0.0, open_minutes=15, open_entry_z=2.5).phase_label() == "_o15z2.5"
        for bad in (
            Params(10, 2.0, 0.0, open_minutes=15),
            Params(10, 2.0, 0.0, close_entry_z=1.0),
            Params(10, 2.0, 0.0, open_minutes=-5, open_entry_z=1.0),
        ):
            try:
                run_backtest(frame, spec, bad)
            except ValueError:
                pass
            else:
                raise AssertionError("phase fields must come in pairs with positive minutes")

    def test_session_means_match_reference():
        # The two session-anchored means against a plain loop, frozen within
        # each session, defined only once k sessions have completed.
        spec = _synthetic_spec()
        pieces = [_minutes(f"2026-01-{d:02d} 09:00", 30) for d in range(5, 12)]
        stamps = pieces[0].append(pieces[1:])
        rng = np.random.default_rng(11)
        s = rng.normal(0, 1, len(stamps)).cumsum() * 0.2 + rng.normal(0, 0.5, len(stamps))
        n, k, w = len(s), 3, 20
        position = np.arange(n)
        for kind in ("session_close", "session_mean"):
            mean, _, first_used = signal_stats(s, stamps, spec, Params(w, 2.0, 0.0, mean_kind=kind, mean_sessions=k))
            ref = np.full(n, np.nan)
            ref_first = np.full(n, -1)
            for i in range(n):
                sess = i // 30
                if sess >= k:
                    prev = [np.arange(30 * j, 30 * (j + 1)) for j in range(sess - k, sess)]
                    ref[i] = (
                        np.mean([s[r[-1]] for r in prev]) if kind == "session_close"
                        else np.mean(np.concatenate([s[r] for r in prev]))
                    )
                    ref_first[i] = 30 * (sess - k)
            assert np.allclose(mean, ref, equal_nan=True), f"{kind} level differs from the loop"
            for j in range(k, 7):
                assert np.ptp(mean[30 * j : 30 * (j + 1)]) == 0.0, f"{kind} must hold still within a session"
            sigma_first = np.where(position >= w - 1, position - w + 1, -1)
            expected = np.where((ref_first >= 0) & (sigma_first >= 0), np.minimum(ref_first, sigma_first), -1)
            assert np.array_equal(first_used, expected), f"{kind} first_used differs from the loop"
        assert Params(w, 2.0, 0.0, mean_kind="session_close", mean_sessions=4).estimator_label() == "_msession_close4"
        for bad in (
            Params(w, 2.0, 0.0, mean_kind="session_close"),
            Params(w, 2.0, 0.0, mean_kind="session_mean", mean_sessions=0),
            Params(w, 2.0, 0.0, mean_sessions=3),
        ):
            try:
                signal_stats(s, stamps, spec, bad)
            except ValueError:
                pass
            else:
                raise AssertionError("mean_sessions must go with a session mean, and be >= 1")

    def test_session_mean_reach_spans_hole():
        # A session mean reaches back k completed sessions; if that reach
        # straddles a data hole the bar is invalid, exactly like a window.
        spec = _synthetic_spec()
        days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-19", "2026-01-20", "2026-01-21"]
        pieces = [_minutes(f"{d} 09:00", 30) for d in days]
        stamps = pieces[0].append(pieces[1:])
        frame = _synthetic_frame(_base_spread(len(stamps)), stamps)
        sig = compute_signals(frame, spec, Params(10, 2.0, 0.0, mean_kind="session_close", mean_sessions=2))
        valid = sig["valid"]
        sid = build_masks(spec, pd.DatetimeIndex(stamps))[0]
        assert not valid[sid <= 1].any(), "no level before two sessions have completed"
        assert valid[sid == 2].all(), "session 3 uses sessions 1-2, no hole between"
        assert not valid[sid == 3].any() and not valid[sid == 4].any(), "a reach across the 12-day hole is invalid"
        assert valid[sid == 5].all(), "session 6 uses sessions 4-5, both after the hole"

    print("engine self-tests:")
    check("one trade at the expected bar", test_one_trade)
    check("displacement gates entry", test_displacement_gates_entry)
    check("entry delay cancels", test_entry_delay_cancel)
    check("missing open is labelled close-basis", test_fill_basis_labelled)
    check("weekend halt force-close (taifex grid)", test_weekend_force_close)
    check("weekend rule off: position rides through the halt", test_weekend_rule_off_rides_through)
    check("tick regime resolved at entry", test_tick_regime_at_entry)
    check("window spanning a hole takes no entries", test_window_hole_invalidates)
    check("day-only entries: night signal cancels, day fills", test_day_only_entries)
    check("night-only trading: day exit waits for the night session", test_night_only_trading)
    check("no lookahead in fill indices", test_no_lookahead_fill_index)
    check("session thresholds: None/equal inherit bit for bit", test_session_thresholds_inherit)
    check("night_entry_z judges night signals only", test_night_threshold_applies_to_night_signals)
    check("exit threshold follows the entry session", test_exit_threshold_follows_entry_session)
    check("estimator defaults are the original engine bit for bit", test_estimator_defaults_identical)
    check("every estimator matches an independent loop", test_estimators_match_reference)
    check("session sigma scales each session on its own", test_session_sigma_scales_per_session)
    check("estimator footprint spanning a hole takes no entries", test_estimator_footprint_spans_hole)
    check("displacement scale 1.0 is the default path", test_displacement_scale_default_identical)
    check("displacement scale moves gate and charge together", test_displacement_scale_prices_and_gates)
    check("funding off is bit-identical to declaring none", test_funding_off_is_identical)
    check("funding sign: long perp pays, short perp receives", test_funding_sign_long_pays_short_receives)
    check("funding counts only settlements inside the hold", test_funding_boundaries)
    check("a settlement between bars books at the later bar", test_funding_booked_at_next_bar)
    check("ledger identity survives funding; zero rate is free", test_funding_ledger_and_zero_rate)
    check("funding on a pair with no series is refused", test_funding_requires_a_series)
    check("carry off is bit-identical to declaring no borrow series", test_carry_off_is_identical)
    check("an intraday round trip carries nothing", test_carry_intraday_round_trip_is_free)
    check("carry counts calendar days across a weekend", test_carry_counts_calendar_days_across_a_weekend)
    check("short ADR pays borrow, short CFD is paid", test_carry_adr_short_pays_and_cfd_short_is_paid)
    check("a squeeze borrow overwhelms the CFD credit", test_carry_expensive_borrow_dominates_the_cfd_credit)
    check("ledger identity survives carry; zero rate is free", test_carry_ledger_identity_and_zero_rate)
    check("carry on a pair with no borrow series is refused", test_carry_requires_a_series)
    check("a sample starting before the borrow series is refused", test_carry_refuses_an_uncovered_head)
    check("overseas crossing is free by default and scales", test_overseas_crossing_default_is_free_and_scales)
    check("the CFD schedule drops the seller-only fees", test_cfd_fee_drops_the_regulatory_charge_on_sells)
    check("phase thresholds: None/equal inherit, open blocks, close admits", test_phase_thresholds)
    check("session-anchored means match an independent loop", test_session_means_match_reference)
    check("a session mean's reach across a hole takes no entries", test_session_mean_reach_spans_hole)
    if failures:
        raise SystemExit(f"{len(failures)} self-test(s) failed: {failures}")
    print("all self-tests passed")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pair")
    parser.add_argument("--window", type=int)
    parser.add_argument("--entry-z", type=float)
    parser.add_argument("--exit-z", type=float)
    parser.add_argument(
        "--night-entry-z",
        type=float,
        default=None,
        help="Entry threshold for signals on TAIFEX night bars (default: --entry-z).",
    )
    parser.add_argument(
        "--night-exit-z",
        type=float,
        default=None,
        help="Exit threshold for positions OPENED on a night signal (default: --exit-z).",
    )
    parser.add_argument(
        "--mean-kind",
        choices=list(MEAN_KINDS),
        default="sma",
        help="Mean estimator: sma (rolling, the default) or ewm (span = --window).",
    )
    parser.add_argument(
        "--sigma-kind",
        choices=list(SIGMA_KINDS),
        default="sma",
        help="Sigma estimator (default sma: sample std over --sigma-window); the "
        "dev_* kinds scale the deviation from the mean, session_rms per TAIFEX session type.",
    )
    parser.add_argument(
        "--sigma-window",
        type=int,
        default=None,
        help="Bars for the sigma estimator (default: --window).",
    )
    parser.add_argument(
        "--mean-sessions",
        type=int,
        default=None,
        help="Completed sessions behind a session_close / session_mean mean.",
    )
    parser.add_argument("--open-minutes", type=float, default=None, help="Length of the open phase, minutes from the session's first bar.")
    parser.add_argument("--open-entry-z", type=float, default=None, help="Entry threshold inside the open phase (default: --entry-z).")
    parser.add_argument("--close-minutes", type=float, default=None, help="Length of the close phase, minutes to the session's last bar.")
    parser.add_argument("--close-entry-z", type=float, default=None, help="Entry threshold inside the close phase (default: --entry-z).")
    parser.add_argument("--spread-file", type=Path, default=None)
    parser.add_argument(
        "--entry-sessions",
        choices=["all", "day", "night"],
        default=None,
        help="Restrict which sessions may OPEN a position; taifex_grid pairs only.",
    )
    parser.add_argument(
        "--exit-sessions",
        choices=["all", "night"],
        default=None,
        help="Restrict which sessions may CLOSE a position. 'night' requires "
        "--entry-sessions night.",
    )
    parser.add_argument(
        "--funding",
        action="store_true",
        help="Charge the overseas leg's perpetual funding at every settlement the "
        "position is open across. Off by default so earlier results stand, but "
        "off is knowingly understating cost. Needs the pair to declare a funding "
        "series (scripts/ingest/funding.py); note OKX serves only ~3 months, so "
        "settlements missing from the start of a sample are charged as zero.",
    )
    parser.add_argument(
        "--weekend-close",
        choices=["on", "off"],
        default=None,
        help="Override the halt/weekend rule. 'off' lets positions ride through "
        "a TAIFEX halt with the perp leg live and unmanageable -- a research "
        "switch, not a trading option; the frame has no bars inside the gap, so "
        "nothing that happens there is visible to the backtest.",
    )
    parser.add_argument(
        "--overseas-fee",
        choices=["bps", "ibkr", "cfd"],
        default=None,
        help="Override the overseas-leg fee model: 'bps' (taker bps of "
        "notional, Binance/OKX style), 'ibkr' (per-share IBKR schedule) or "
        "'cfd' (the same per-share commission with no SEC fee and no FINRA "
        "TAF, because a CFD is not a security).",
    )
    parser.add_argument(
        "--carry",
        choices=["none", "ibkr_adr", "ibkr_cfd"],
        default="none",
        help="Charge what it costs to HOLD the overseas leg, per day held "
        "past a session close. 'none' (default) charges nothing, which is "
        "what every result before this switch assumed and is knowingly wrong "
        "for a short cash equity. 'ibkr_adr' charges stock-loan fee on a "
        "short and Reg T margin interest on a long; 'ibkr_cfd' charges "
        "financing on the whole notional of a long and credits it on a "
        "short, less the borrow.",
    )
    parser.add_argument(
        "--overseas-crossing-bps",
        type=float,
        default=None,
        help="Half-spread crossed on the OVERSEAS leg, bps of its notional "
        "per fill. The registry's default is 0 because the ADR's book is "
        "about 2 bps against a TAIFEX book measured at 23; set it to ask what "
        "a wider overseas quote -- a CFD's, say -- would cost.",
    )
    parser.add_argument(
        "--displacement-scale",
        type=float,
        default=1.0,
        help=(
            "Counterfactual multiplier on the measured book width. 1.0 (default) "
            "is the measured book. Because displacement scales as 1/price, a "
            "scale of 1/k asks 'what if this contract were quoted at k times "
            "the price'."
        ),
    )
    parser.add_argument("--tag", default=None, help="Run directory name under data/runs/")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not (args.pair and args.window and args.entry_z is not None and args.exit_z is not None):
        raise SystemExit("--pair, --window, --entry-z and --exit-z are required")

    spec = get_pair(args.pair)
    if args.entry_sessions:
        spec = replace(spec, entry_sessions=args.entry_sessions)
    if args.exit_sessions:
        spec = replace(spec, exit_sessions=args.exit_sessions)
    if args.weekend_close:
        spec = replace(spec, weekend_force_close=args.weekend_close == "on")
    if args.overseas_fee:
        spec = replace(
            spec,
            overseas_fee_model={
                "bps": "bps",
                "ibkr": "ibkr_adr",
                "cfd": "ibkr_cfd",
            }[args.overseas_fee],
        )
    if args.overseas_crossing_bps is not None:
        spec = replace(spec, overseas_crossing_bps=args.overseas_crossing_bps)
    params = Params(
        window=args.window,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        night_entry_z=args.night_entry_z,
        night_exit_z=args.night_exit_z,
        mean_kind=args.mean_kind,
        sigma_kind=args.sigma_kind,
        sigma_window=args.sigma_window,
        mean_sessions=args.mean_sessions,
        displacement_scale=args.displacement_scale,
        funding=args.funding,
        carry=args.carry,
        open_minutes=args.open_minutes,
        open_entry_z=args.open_entry_z,
        close_minutes=args.close_minutes,
        close_entry_z=args.close_entry_z,
    )
    spread_path = args.spread_file or paths.feature(spec.name, "spread_1m")
    frame = load_spread_frame(spread_path, spec)
    result = run_backtest(frame, spec, params)
    audit_trades(
        frame,
        spec,
        result["trades"],
        displacement_scale=params.displacement_scale,
        carry=params.carry,
    )
    print("independent trade audit passed")

    summary = result["summary"]
    print(json.dumps(summary, indent=2, default=str))

    tag = args.tag or (
        f"{spec.name}_w{params.window}_e{params.entry_z:g}_x{params.exit_z:g}"
        + (f"_ne{params.night_entry_z:g}" if params.night_entry_z is not None else "")
        + (f"_nx{params.night_exit_z:g}" if params.night_exit_z is not None else "")
        + params.estimator_label()
        + params.phase_label()
        + ("_funding" if params.funding else "")
        + (f"_carry{params.carry}" if params.carry != "none" else "")
        + (
            f"_oxb{spec.overseas_crossing_bps:g}"
            if spec.overseas_crossing_bps
            else ""
        )
        + ("_day" if spec.entry_sessions == "day" else "")
        + ("_night" if spec.exit_sessions == "night" else "")
        + (f"_fee{args.overseas_fee}" if args.overseas_fee else "")
        + (
            f"_disp{params.displacement_scale:g}"
            if params.displacement_scale != 1.0
            else ""
        )
    )
    out_dir = paths.run_dir(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    trades = result["trades"].copy()
    for column in ("entry_signal_ts", "entry_ts", "exit_signal_ts", "exit_ts"):
        if column in trades and not trades.empty:
            trades[column] = format_taipei(trades[column])
    trades.to_csv(out_dir / "trades.csv", index=False)
    equity = result["equity"].copy()
    equity["timestamp"] = format_taipei(equity["timestamp"])
    equity.to_csv(out_dir / "equity.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
