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
* The trigger can be the bar's intrabar extreme instead of its close
  (``Params.trigger="hl"``): the spread bar is built leg by leg -- O-O, H-H,
  L-L, C-C -- so a threshold touched inside the minute counts. ``Params.fill``
  says where such a signal fills: the next bar's open (the default), the
  signal bar's own close, or its own extreme -- the last a ceiling, not a
  price anyone could have traded.
* Session masks are derived here from lib.pairs, not read from data files.
  For a pair whose overseas leg trades through a TAIFEX halt (qff_tsm), the
  last session before any halt longer than ``halt_gap_hours`` takes no new
  entries and force-closes on its final bar.
* Displacement is guarded on the **resolved per-bar value**, not on any input
  parameter.
* Results are reported in ticks per contract, using the tick in force at the
  trade's ENTRY time.
* FX is booked one of two ways (``Params.fx_accounting``). The default,
  ``notional``, marks the overseas leg as price x FX on its whole notional --
  as if TWD were converted at every entry and back at every exit, for free --
  which makes every trade FX-neutral. ``accounts`` keeps the two cash
  accounts a live book actually has: TWD at the futures broker, USD at the
  overseas venue funded once at the first bar. The overseas leg's PnL stays in
  USD and only becomes TWD at a conversion, so the trade carries the FX
  exposure its USD-priced leg really has and the USD principal is marked too.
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
from lib.ibkr_fees import ibkr_adr_fee_usd  # noqa: E402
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
    # FX accounting. "notional" is the original engine bit for bit: the
    # overseas leg is marked as os_price * fx on its whole entry notional,
    # which is the same as converting the notional at entry and back at exit
    # on every trade, free. "accounts" holds two cash accounts instead --
    # TWD (futures) and USD (overseas venue). usd_capital_twd of the capital is
    # converted to USD once, at the first bar's FX open (None: one leg's
    # notional, i.e. half of the default capital). The overseas leg's PnL,
    # fees and funding are USD flows; the USD account is marked at each bar's
    # FX close; USD becomes TWD only at a conversion:
    #   fx_sweep "end"      everything comes home at the last bar's FX close
    #            "monthly"  also, at each month's last bar, the USD balance is
    #                       brought back to the starting USD principal (a
    #                       realised gain goes home, a loss is topped up)
    # fx_cost_bps is charged on the TWD amount of every conversion.
    fx_accounting: str = "notional"
    usd_capital_twd: float | None = None
    fx_sweep: str = "end"
    fx_cost_bps: float = 0.0
    # Intrabar touch. trigger "close" judges every signal on the bar's closing
    # spread -- the original engine. "hl" builds the spread bar leg by leg
    # (spread_bar_legs: C-C, O-O, H-H, L-L) and judges a short entry or a long
    # exit on the bar's highest spread, a long entry or a short exit on its
    # lowest, so a threshold touched inside the minute fires even when the
    # close is back inside. fill says where a signal fills:
    #   "next_open"  the next tradable bar's open -- the original engine
    #   "close"      the signal bar's own close: zero latency
    #   "extreme"    the signal bar's own high (short entry, long exit) or low,
    #                at the legs of the combination that made it. A ceiling,
    #                not an executable price: the extreme is known only once
    #                the bar has closed. Needs trigger "hl".
    # A same-bar fill opens on the signal bar, so nothing exits on the bar it
    # entered and nothing re-enters on the bar it exited: the order of a
    # minute's high and low is unknown.
    trigger: str = "close"
    fill: str = "next_open"

    @property
    def fx_accounts(self) -> bool:
        return self.fx_accounting == "accounts"

    @property
    def same_bar_fill(self) -> bool:
        return self.fill != "next_open"

    def touch_label(self) -> str:
        """Tag suffix for the trigger and fill, e.g. ``_thl_fclose``; '' on the default path."""
        if self.trigger == "close" and self.fill == "next_open":
            return ""
        return f"_t{self.trigger}_f{self.fill}"

    def fx_label(self) -> str:
        """Tag suffix for account-level FX, e.g. ``_fxacct_c764k_sweepm``; '' on the default path."""
        if not self.fx_accounts:
            return ""
        out = "_fxacct"
        if self.usd_capital_twd is not None:
            out += f"_c{self.usd_capital_twd / 1000:g}k"
        if self.fx_sweep != "end":
            out += "_sweepm"
        if self.fx_cost_bps:
            out += f"_fxc{self.fx_cost_bps:g}"
        return out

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
FX_ACCOUNTINGS = ("notional", "accounts")
FX_SWEEPS = ("end", "monthly")
TRIGGERS = ("close", "hl")
FILLS = ("next_open", "close", "extreme")


def resolve_usd_capital(spec: PairSpec, params: Params) -> float | None:
    """The TWD amount converted to USD at the first bar, or None in notional mode.

    Refuses account-level knobs set without ``fx_accounting="accounts"``: they
    would do nothing, and a run that silently ignores its own flags reports
    numbers for a book nobody asked about.
    """
    if params.fx_accounting not in FX_ACCOUNTINGS:
        raise ValueError(f"Unknown fx_accounting {params.fx_accounting!r}; expected {FX_ACCOUNTINGS}")
    if params.fx_sweep not in FX_SWEEPS:
        raise ValueError(f"Unknown fx_sweep {params.fx_sweep!r}; expected {FX_SWEEPS}")
    if not params.fx_accounts:
        if params.usd_capital_twd is not None or params.fx_sweep != "end" or params.fx_cost_bps:
            raise ValueError(
                "usd_capital_twd / fx_sweep / fx_cost_bps only apply with fx_accounting='accounts'"
            )
        return None
    capital = spec.leg_notional_twd if params.usd_capital_twd is None else float(params.usd_capital_twd)
    if not 0.0 <= capital <= spec.capital_twd:
        raise ValueError(
            f"usd_capital_twd {capital:,.0f} must lie in [0, capital {spec.capital_twd:,.0f}]"
        )
    if params.fx_cost_bps < 0:
        raise ValueError("fx_cost_bps cannot be negative")
    return capital


def recorded_extras(params: Params) -> dict:
    """Params fields recorded in a summary only when in use, so every run that
    predates them keeps its summary byte for byte."""
    out: dict = {}
    if params.fx_accounts:
        out["fx"] = {
            "accounting": params.fx_accounting,
            "usd_capital_twd": params.usd_capital_twd,
            "sweep": params.fx_sweep,
            "cost_bps": params.fx_cost_bps,
        }
    if params.mean_sessions is not None:
        out["mean_sessions"] = params.mean_sessions
    if params.phase_specific:
        out["phase"] = {
            "open_minutes": params.open_minutes,
            "open_entry_z": params.open_entry_z,
            "close_minutes": params.close_minutes,
            "close_entry_z": params.close_entry_z,
        }
    if params.touch_label():
        out["touch"] = {"trigger": params.trigger, "fill": params.fill}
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


# The spread bar's leg combinations, in tie-break order: on a tie the earlier
# one is the bar's extreme, so a bar whose close IS its extreme fills there.
BAR_COMBOS = ("CC", "OO", "HH", "LL")
# The futures leg's fill basis at each combination, where it traded that bar.
COMBO_TW_BASIS = {"CC": "bar_close", "OO": "open", "HH": "high", "LL": "low"}
HL_COLUMNS = ["tw_high", "tw_low", "overseas_high", "overseas_low"]


def check_touch(params: Params) -> None:
    if params.trigger not in TRIGGERS:
        raise ValueError(f"trigger must be one of {TRIGGERS}, got {params.trigger!r}")
    if params.fill not in FILLS:
        raise ValueError(f"fill must be one of {FILLS}, got {params.fill!r}")
    if params.fill == "extreme" and params.trigger != "hl":
        raise ValueError("fill='extreme' needs trigger='hl': a close signal has no extreme to fill at")


def spread_bar_legs(frame: pd.DataFrame, spec: PairSpec) -> dict:
    """The spread bar, built leg by leg: four price combinations per bar.

    Each combination applies the spread formula to the same field of both
    legs -- C-C, O-O, H-H, L-L -- so each is a pair of prices both legs really
    printed inside the minute, though not necessarily at the same instant.
    Where the futures leg did not trade, every combination uses its
    forward-filled close, the price the close-based spread uses; FX is the
    bar's open for O-O and its close for the rest.

    H-H is not always above L-L: when the futures leg's range is wider, in
    percent, than the overseas leg's, the H-H spread is the LOWER of the two.
    So the bar's high and low are the max and min over all four combinations,
    and since C-C is the frame's own spread the close always lies inside.

    Returns (n, 4) arrays ``tw``, ``os``, ``fx`` and ``spread`` in BAR_COMBOS
    order, and ``tw_native`` per bar.
    """
    missing = [c for c in HL_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError(
            f"trigger='hl' needs the legs' highs and lows; the spread frame has no {missing}. "
            "Rebuild it with scripts/features/spread.py."
        )
    filled = frame["tw_close_filled"].to_numpy(dtype=float)
    native = np.isfinite(frame["tw_open"].to_numpy(dtype=float))  # fill_prices' rule

    def tw_field(column: str) -> np.ndarray:
        x = frame[column].to_numpy(dtype=float)
        if not np.array_equal(np.isfinite(x), native):
            raise RuntimeError(f"{column} must exist exactly where tw_open does")
        return np.where(native, x, filled)

    tw = np.column_stack([filled, tw_field("tw_open"), tw_field("tw_high"), tw_field("tw_low")])
    os_ = np.column_stack(
        [frame[c].to_numpy(dtype=float) for c in ("overseas_close", "overseas_open", "overseas_high", "overseas_low")]
    )
    if not np.isfinite(os_).all():
        raise RuntimeError("the overseas leg's high/low has missing values")
    fx_close = frame["fx_close"].to_numpy(dtype=float)
    fx = np.column_stack([fx_close, frame["fx_open"].to_numpy(dtype=float), fx_close, fx_close])
    fair = os_ * fx / spec.share_ratio
    spread = (fair - tw) / (fair + tw) * 200
    if np.abs(spread[:, 0] - frame["spread"].to_numpy(dtype=float)).max() > 1e-9:
        raise RuntimeError("the C-C combination does not reproduce the frame's spread")
    return {"tw": tw, "os": os_, "fx": fx, "spread": spread, "tw_native": native}


def compute_signals(frame: pd.DataFrame, spec: PairSpec, params: Params) -> dict:
    check_touch(params)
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

    out = {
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
    if params.trigger == "hl":
        # The bar's own statistics, as for the close: a signal is decided once
        # the bar has closed, which is when its high and low are known.
        bar = spread_bar_legs(frame, spec)
        rows = np.arange(n)
        hi_src = bar["spread"].argmax(axis=1)
        lo_src = bar["spread"].argmin(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["z_short_hi"] = (bar["spread"][rows, hi_src] - mean) / std - gap_z
            out["z_long_lo"] = (bar["spread"][rows, lo_src] - mean) / std + gap_z
        out.update(bar=bar, hi_src=hi_src, lo_src=lo_src)
    return out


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
    """All costs of one fill (one side), in TWD, itemised."""
    notional = contracts * spec.multiplier * tw_price
    displacement = disp_base * disp_ref / tw_price
    return {
        "crossing": notional * displacement / 100,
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
    # Intrabar trigger: the short side is judged on the bar's high and the long
    # side on its low, entries and exits alike -- exactly where the close-based
    # engine reads z_short and z_long.
    hl = params.trigger == "hl"
    if hl:
        z_short, z_long = sig["z_short_hi"], sig["z_long_lo"]
    same_bar = params.same_bar_fill
    ambiguous = 0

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

    trades: list[dict] = []
    equity = np.empty(n, dtype=float)
    realized = 0.0
    position: dict | None = None
    pending_entry: dict | None = None
    pending_exit: dict | None = None
    cancelled_delay = 0
    cancelled_size = 0
    cancelled_exits = 0

    # Account-level FX (fx_accounting="accounts"); untouched on the default
    # path. `realized` is then the TWD account's cash change alone and
    # fxa["usd"] the USD account's cash. Every USD flow is valued in TWD once,
    # at its own bar's FX, when a trade's net books it ("valued_in"; the
    # principal at its conversion); conversions record the TWD they actually
    # returned ("twd_out"). The gap between the two is the FX revaluation no
    # trade owns.
    usd_capital_twd = resolve_usd_capital(spec, params)
    accounts = usd_capital_twd is not None
    fxa: dict = {}
    if accounts:
        month = np.asarray(index.year) * 12 + np.asarray(index.month)
        month_end = np.zeros(n, dtype=bool)
        month_end[:-1] = month[1:] != month[:-1]
        fx_start = float(arrays["fx_open"][0])
        principal_usd = usd_capital_twd / fx_start
        fxa = {
            "usd": principal_usd,
            "valued_in": usd_capital_twd,
            "twd_out": 0.0,
            "cost": usd_capital_twd * params.fx_cost_bps / 10_000,
            "conversions": 1,
        }
        realized = -usd_capital_twd - fxa["cost"]
        usd_low = usd_high = principal_usd

    def convert_home(i: int, usd_amount: float) -> None:
        """USD -> TWD at bar i's FX close; a negative amount tops the USD account up."""
        nonlocal realized
        twd = usd_amount * float(arrays["fx_close"][i])
        cost = abs(twd) * params.fx_cost_bps / 10_000
        fxa["usd"] -= usd_amount
        fxa["twd_out"] += twd
        fxa["cost"] += cost
        fxa["conversions"] += 1
        realized += twd - cost

    def fill_at(i: int, want_high: bool) -> tuple[float, str, float, float]:
        """(tw_price, tw_basis, overseas_price, fx_rate) of a signal fill at bar i.

        ``want_high``: the fill sells the spread (short entry, long exit), so
        an extreme fill takes the bar's highest combination, else its lowest.
        """
        if params.fill == "next_open":
            return fill_prices(arrays, i)
        if params.fill == "close":
            native = np.isfinite(arrays["tw_open"][i])
            return (
                float(arrays["tw_close_filled"][i]),
                "bar_close" if native else "close",
                float(arrays["overseas_close"][i]),
                float(arrays["fx_close"][i]),
            )
        bar = sig["bar"]
        j = int(sig["hi_src"][i] if want_high else sig["lo_src"][i])
        basis = COMBO_TW_BASIS[BAR_COMBOS[j]] if bar["tw_native"][i] else "close"
        return float(bar["tw"][i, j]), basis, float(bar["os"][i, j]), float(bar["fx"][i, j])

    def open_position(i: int, side: int, signal_i: int) -> dict | None:
        tw_price, tw_basis, os_price, fx_rate = fill_at(i, want_high=side < 0)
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
            tw_price, tw_basis, os_price, fx_rate = fill_at(i, want_high=pos["side"] > 0)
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
        if accounts:
            # The USD leg's PnL is USD, valued at the exit's FX; nothing
            # converts the notional, so FX on it is not this trade's.
            os_pnl_usd = pos["os_dir"] * pos["qty"] * (os_price - pos["os_entry"])
            os_pnl = os_pnl_usd * fx_rate
        else:
            os_pnl = pos["os_dir"] * pos["qty"] * (
                os_price * fx_rate - pos["os_entry"] * pos["fx_entry"]
            )
        gross = tw_pnl + os_pnl
        entry_costs = sum(pos["entry_costs"].values())
        exit_costs = sum(costs.values())
        # Funding was already taken out of `realized` at each settlement, so
        # it is subtracted here only to make the trade's own net honest.
        net = gross - entry_costs - exit_costs - pos["funding_twd"]
        if accounts:
            realized += tw_pnl - (costs["crossing"] + costs["taifex_fee"] + costs["taifex_tax"])
            fxa["usd"] += os_pnl_usd - costs["overseas_fee"] / fx_rate
            fxa["valued_in"] += os_pnl - costs["overseas_fee"]
        else:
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
                "entry_cost_taifex_fee": pos["entry_costs"]["taifex_fee"],
                "entry_cost_taifex_tax": pos["entry_costs"]["taifex_tax"],
                "entry_cost_overseas": pos["entry_costs"]["overseas_fee"],
                "exit_cost_crossing": costs["crossing"],
                "exit_cost_taifex_fee": costs["taifex_fee"],
                "exit_cost_taifex_tax": costs["taifex_tax"],
                "exit_cost_overseas": costs["overseas_fee"],
                "funding_twd": pos["funding_twd"],
                "funding_settlements": pos["funding_settlements"],
                "net_pnl": net,
                "tick_value_twd": pos["tick_value"],
                "ticks": net / pos["contracts"] / pos["tick_value"],
                "entry_delay_minutes": (
                    (ts_ns[pos["entry_i"]] - ts_ns[pos["signal_i"]]) / 60e9
                ),
            }
        )
        if accounts:
            # fx_term_twd is what notional accounting would have added on top:
            # FX on the whole entry notional. Recorded so the two books
            # reconcile trade by trade (notional net = net + fx_term_twd).
            trades[-1]["os_pnl_usd"] = os_pnl_usd
            trades[-1]["fx_term_twd"] = (
                pos["os_dir"] * pos["qty"] * pos["os_entry"] * (fx_rate - pos["fx_entry"])
            )

    def book_entry(pos: dict | None) -> None:
        """Entry costs hit the ledger at the entry fill; None is a size cancel."""
        nonlocal realized, cancelled_size
        if pos is None:
            cancelled_size += 1
        elif accounts:
            # the overseas fee is paid from the USD account
            c = pos["entry_costs"]
            realized -= c["crossing"] + c["taifex_fee"] + c["taifex_tax"]
            fxa["usd"] -= c["overseas_fee"] / pos["fx_entry"]
            fxa["valued_in"] -= c["overseas_fee"]
        else:
            realized -= sum(pos["entry_costs"].values())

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
            if accounts:
                # settled in the perp's margin currency, valued at this bar
                fxa["usd"] -= paid / arrays["fx_close"][i]
                fxa["valued_in"] -= paid
            else:
                realized -= paid
            position["funding_twd"] += paid
            position["funding_settlements"] += int(funding["count"][i])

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
                book_entry(position)
                pending_entry = None

        # 3. signals at this bar's close. A same-bar fill acts on them here,
        # at this bar's close or extreme, instead of leaving them pending.
        if position is None and pending_entry is None and valid[i]:
            fire_short = z_short[i] > entry_thr[i]
            fire_long = z_long[i] < -entry_thr[i]
            side = 0
            if hl and fire_short and fire_long:
                # only an intrabar trigger can see both thresholds in one bar,
                # and it cannot say which came first: no entry
                ambiguous += 1
            elif fire_short:
                side = -1  # short the spread
            elif fire_long:
                side = 1
            if side and not same_bar:
                pending_entry = {"side": side, "signal_i": i}
            elif side and entry_allowed[i] and not force_close[i]:
                position = open_position(i, side, i)
                book_entry(position)
        elif (
            position is not None
            and pending_exit is None
            and not force_close[i]
            and close_allowed[i]  # only watch where the next bar can act
        ):
            zs, zl = z_short[i], z_long[i]
            exit_thr = position["exit_z"]
            fire = (position["side"] < 0 and np.isfinite(zl) and zl < -exit_thr) or (
                position["side"] > 0 and np.isfinite(zs) and zs > exit_thr
            )
            if fire and not same_bar:
                pending_exit = {"signal_i": i}
            elif fire:
                close_position(position, i, at_close=False, reason="signal", exit_signal_i=i)
                position = None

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

        # 4b. conversions (accounts mode): everything home at the last bar,
        # which the forced close above has already left flat; realised USD
        # back to the principal at a month's last bar if sweeping monthly.
        if accounts:
            usd_low = min(usd_low, fxa["usd"])  # cash held, before any conversion
            usd_high = max(usd_high, fxa["usd"])
            if i == n - 1:
                convert_home(i, fxa["usd"])
            elif params.fx_sweep == "monthly" and month_end[i]:
                convert_home(i, fxa["usd"] - principal_usd)

        # 5. mark to market (entry costs are already in `realized`)
        eq = spec.capital_twd + realized
        if accounts:
            usd = fxa["usd"]
            if position is not None:
                eq += (
                    (arrays["tw_close_filled"][i] - position["tw_entry"])
                    * spec.multiplier
                    * position["contracts"]
                    * position["tw_dir"]
                )
                usd += position["os_dir"] * position["qty"] * (
                    arrays["overseas_close"][i] - position["os_entry"]
                )
            eq += usd * arrays["fx_close"][i]
        elif position is not None:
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
    if hl and len(trades_df):
        # Which leg combination made the touched extreme at each signal, and
        # whether the close alone would have fired there too.
        combos = np.array(BAR_COMBOS)
        short = (trades_df["side"] == "short").to_numpy()
        e = index.get_indexer(pd.DatetimeIndex(trades_df["entry_signal_ts"]))
        trades_df["entry_signal_combo"] = np.where(short, combos[sig["hi_src"][e]], combos[sig["lo_src"][e]])
        trades_df["entry_close_fired"] = np.where(
            short, sig["z_short"][e] > entry_thr[e], sig["z_long"][e] < -entry_thr[e]
        )
        x = index.get_indexer(pd.DatetimeIndex(trades_df["exit_signal_ts"]))
        has = x >= 0
        xs = np.maximum(x, 0)
        thr = trades_df["exit_z_used"].to_numpy(dtype=float)
        combo_x = np.where(short, combos[sig["lo_src"][xs]], combos[sig["hi_src"][xs]])
        fired_x = np.where(short, sig["z_long"][xs] < -thr, sig["z_short"][xs] > thr)
        trades_df["exit_signal_combo"] = np.where(has, combo_x, "")
        trades_df["exit_close_fired"] = np.where(has, np.where(fired_x, "yes", "no"), "")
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
    if params.touch_label():
        summary["touch"] = {"trigger": params.trigger, "fill": params.fill, "ambiguous_bars": ambiguous}
    if accounts:
        fx_end = float(arrays["fx_close"][n - 1])
        revaluation = fxa["twd_out"] - fxa["valued_in"]
        on_principal = principal_usd * (fx_end - fx_start)
        account_pnl = float(equity[-1] - spec.capital_twd)
        summary["fx_accounts"] = {
            "usd_capital_twd": usd_capital_twd,
            "usd_capital_usd": principal_usd,
            "fx_start": fx_start,
            "fx_end": fx_end,
            "sweep": params.fx_sweep,
            "cost_bps": params.fx_cost_bps,
            "conversions": fxa["conversions"],
            "conversion_cost_twd": fxa["cost"],
            # account PnL = trade net + revaluation - conversion cost
            "trade_net_twd": float(trades_df["net_pnl"].sum()) if len(trades_df) else 0.0,
            "fx_revaluation_twd": revaluation,
            "fx_revaluation_principal_twd": on_principal,
            "fx_revaluation_usd_pnl_twd": revaluation - on_principal,
            # what notional accounting books on the same trades and this one does not
            "notional_fx_term_twd": (
                float(trades_df["fx_term_twd"].sum()) if len(trades_df) else 0.0
            ),
            "usd_cash_min": usd_low,
            "usd_cash_max": usd_high,
        }
        summary["account_pnl_twd"] = account_pnl
        summary["period_return"] = account_pnl / spec.capital_twd
    return {"trades": trades_df, "equity": equity_df, "summary": summary}


def audit_fx_ledger(result: dict, spec: PairSpec) -> None:
    """Account mode: the marked equity must close on the trade and FX ledgers.

    final equity - capital == sum(trade net) + FX revaluation - conversion cost.
    The equity side comes from the bar loop's two cash balances and marks; the
    right side from each trade's own valuation and the conversions' TWD. They
    are booked by different code, so a flow charged to the wrong account or
    valued at the wrong bar's FX breaks the identity.
    """
    fx = result["summary"].get("fx_accounts")
    if fx is None:
        return
    equity = result["equity"]["equity"].to_numpy()
    lhs = float(equity[-1] - spec.capital_twd)
    rhs = fx["trade_net_twd"] + fx["fx_revaluation_twd"] - fx["conversion_cost_twd"]
    if abs(lhs - rhs) > 1e-6 * max(1.0, abs(spec.capital_twd) / 1e6):
        raise RuntimeError(
            f"FX LEDGER: final equity - capital {lhs:.6f} != trade net + revaluation "
            f"- conversion cost {rhs:.6f}"
        )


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
    # Funding is a cost of holding, not of crossing, and it can be negative
    # (received). It is counted in the total but kept out of
    # crossing_cost_share, whose whole job is to say whether crossing
    # dominates the FILL costs.
    total_costs = float(trades[cost_columns].sum().sum())
    crossing = float(
        trades[["entry_cost_crossing", "exit_cost_crossing"]].sum().sum()
    )
    summary.update(
        {
            "net_pnl_twd": float(net.sum()),
            "gross_pnl_twd": float(trades["gross_pnl"].sum()),
            "total_costs_twd": total_costs + float(trades["funding_twd"].sum()),
            "fill_costs_twd": total_costs,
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
    fill: str = "next_open",
) -> None:
    """Re-derive each trade's fills, costs and PnL from the input frame at the
    trade's own fill timestamps -- independently of the fields the run recorded.

    ``fill`` is the run's Params.fill: where a signal filled. An extreme fill
    is re-derived by rebuilding the fill bar's four leg combinations here,
    from the frame's columns, not through spread_bar_legs.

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
    # Account-level FX is likewise read off the run's own columns: those
    # trades value the USD leg's PnL at exit FX and leave the notional's FX
    # out, so their net is the notional net minus fx_term_twd.
    fx_accounts = "fx_term_twd" in trades.columns
    arrays = {
        "tw_open": frame["tw_open"].to_numpy(dtype=float),
        "tw_close_filled": frame["tw_close_filled"].to_numpy(dtype=float),
        "overseas_open": frame["overseas_open"].to_numpy(dtype=float),
        "overseas_close": frame["overseas_close"].to_numpy(dtype=float),
        "fx_open": frame["fx_open"].to_numpy(dtype=float),
        "fx_close": frame["fx_close"].to_numpy(dtype=float),
    }
    if fill not in FILLS:
        raise ValueError(f"fill must be one of {FILLS}, got {fill!r}")

    def signal_fill(i: int, sells_spread: bool) -> tuple[float, str, float, float]:
        if fill == "next_open":
            return fill_prices(arrays, i)
        native = bool(np.isfinite(arrays["tw_open"][i]))
        stale = float(arrays["tw_close_filled"][i])
        if fill == "close":
            return (
                stale,
                "bar_close" if native else "close",
                float(arrays["overseas_close"][i]),
                float(arrays["fx_close"][i]),
            )
        row = frame.iloc[i]
        candidates = []  # (spread, tw basis, tw, overseas, fx), CC first so it wins a tie
        for tw_col, os_col, fx_col, basis in (
            ("tw_close_filled", "overseas_close", "fx_close", "bar_close"),
            ("tw_open", "overseas_open", "fx_open", "open"),
            ("tw_high", "overseas_high", "fx_close", "high"),
            ("tw_low", "overseas_low", "fx_close", "low"),
        ):
            tw = float(row[tw_col]) if native else stale
            os_price, fx_rate = float(row[os_col]), float(row[fx_col])
            fair = os_price * fx_rate / spec.share_ratio
            candidates.append(
                ((fair - tw) / (fair + tw) * 200, basis if native else "close", tw, os_price, fx_rate)
            )
        pick = (max if sells_spread else min)(candidates, key=lambda c: c[0])
        return pick[2], pick[1], pick[3], pick[4]

    for t, trade in trades.iterrows():
        entry_i = index.get_loc(trade["entry_ts"])
        exit_i = index.get_loc(trade["exit_ts"])

        tw_entry, entry_basis, os_entry, fx_entry = signal_fill(
            entry_i, sells_spread=trade["side"] == "short"
        )
        if trade["exit_reason"] == "signal":
            tw_exit, exit_basis, os_exit, fx_exit = signal_fill(
                exit_i, sells_spread=trade["side"] == "long"
            )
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
        if fx_accounts:
            os_pnl_usd = os_dir * qty * (os_exit - os_entry)
            fx_term = os_dir * qty * os_entry * (fx_exit - fx_entry)
            for name, expected in (("os_pnl_usd", os_pnl_usd), ("fx_term_twd", fx_term)):
                if abs(expected - trade[name]) > 1e-6:
                    raise RuntimeError(
                        f"AUDIT: trade {t} {name} mismatch: recomputed {expected:.6f}, "
                        f"recorded {trade[name]:.6f}"
                    )
            gross -= fx_term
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
        net = gross - sum(entry_costs.values()) - sum(exit_costs.values()) - funding_paid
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

    def with_fx(frame: pd.DataFrame, fx) -> pd.DataFrame:
        """Re-quote the overseas leg under an FX path, holding parity: fair (and
        so the spread and every signal) is unchanged; the USD price moves
        inversely to FX, as the ADR does against a TWD-priced share."""
        out = frame.copy()
        fx = np.asarray(fx, dtype=float)
        out["fx_open"] = fx
        out["fx_close"] = fx
        out["overseas_open"] = out["fair"] / fx
        out["overseas_close"] = out["fair"] / fx
        return out

    def one_trade_tape(side_up: bool, fx_path) -> pd.DataFrame:
        # Signal at bar 30, fill 31; exit signal 36, fill 37 (the funding tape).
        s = _base_spread(60)
        s[30:36], s[36:] = (-3.0, 3.0) if side_up else (3.0, -3.0)
        return with_fx(_synthetic_frame(s, _minutes("2026-01-05 09:00", 60)), fx_path)

    def accounts(**kw) -> Params:
        return Params(10, 2.0, 0.0, fx_accounting="accounts", **kw)

    def test_fx_notional_default_identical():
        # Explicit "notional" is the original engine bit for bit; account-level
        # knobs without "accounts" are refused, not ignored.
        spec = _synthetic_spec()
        fx = np.where(np.arange(60) < 34, 30.0, 30.3)
        frame = one_trade_tape(False, fx)
        base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
        explicit = run_backtest(frame, spec, Params(10, 2.0, 0.0, fx_accounting="notional"))
        assert len(base["trades"]) == 1
        assert base["trades"].equals(explicit["trades"]), "explicit notional changed a trade"
        assert np.array_equal(
            base["equity"]["equity"].to_numpy(), explicit["equity"]["equity"].to_numpy()
        ), "explicit notional changed the equity curve"
        assert json.dumps(base["summary"], default=str) == json.dumps(explicit["summary"], default=str)
        assert "fx_accounts" not in base["summary"] and "fx" not in base["summary"]["params"]
        assert "fx_term_twd" not in base["trades"].columns
        assert Params(10, 2.0, 0.0).fx_label() == ""
        # Under parity, notional accounting cannot see FX at all: the same
        # trade on a flat FX path nets the same.
        flat = run_backtest(one_trade_tape(False, np.full(60, 30.0)), spec, Params(10, 2.0, 0.0))
        assert abs(flat["trades"]["net_pnl"].iloc[0] - base["trades"]["net_pnl"].iloc[0]) < 1e-6
        for bad in (
            Params(10, 2.0, 0.0, usd_capital_twd=1e5),
            Params(10, 2.0, 0.0, fx_sweep="monthly"),
            Params(10, 2.0, 0.0, fx_cost_bps=5.0),
            Params(10, 2.0, 0.0, fx_accounting="usd"),
            accounts(fx_sweep="weekly"),
            accounts(usd_capital_twd=spec.capital_twd + 1),
            accounts(fx_cost_bps=-1.0),
        ):
            try:
                run_backtest(frame, spec, bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{bad} must be refused")

    def test_fx_accounts_flat_fx_is_notional():
        # With FX constant there is nothing for the two books to disagree on.
        spec = _synthetic_spec()
        for side_up in (True, False):
            frame = one_trade_tape(side_up, np.full(60, 30.0))
            notional = run_backtest(frame, spec, Params(10, 2.0, 0.0))
            acct = run_backtest(frame, spec, accounts(usd_capital_twd=7e5))
            assert len(acct["trades"]) == 1
            assert abs(acct["trades"]["net_pnl"].iloc[0] - notional["trades"]["net_pnl"].iloc[0]) < 1e-6
            assert acct["trades"]["fx_term_twd"].iloc[0] == 0.0
            assert np.allclose(
                acct["equity"]["equity"].to_numpy(), notional["equity"]["equity"].to_numpy(), atol=1e-6
            ), "flat FX: the account equity must be the notional equity"
            audit_trades(frame, spec, acct["trades"])
            audit_fx_ledger(acct, spec)

    def test_fx_accounts_trade_carries_fx():
        # TWD weakens 1% (30 -> 30.3) inside the hold. The long-spread trade is
        # long the USD-priced leg, which parity marks 1% lower in USD: the
        # account book loses 1% of the notional that notional accounting hands
        # back; the short-spread trade gains it. Contracts 10 x 1000 x 100 =
        # 1,000,000 TWD of notional.
        spec = _synthetic_spec()
        fx = np.where(np.arange(60) < 34, 30.0, 30.3)
        for side_up, sign in ((True, 1.0), (False, -1.0)):
            frame = one_trade_tape(side_up, fx)
            notional = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"].iloc[0]
            acct = run_backtest(frame, spec, accounts(usd_capital_twd=5e5, fx_cost_bps=10.0))
            t = acct["trades"].iloc[0]
            assert t["fx_entry"] == 30.0 and t["fx_exit"] == 30.3
            assert abs(t["fx_term_twd"] - sign * 10_000.0) < 1e-6, t["fx_term_twd"]
            assert abs(t["net_pnl"] - (notional["net_pnl"] - t["fx_term_twd"])) < 1e-6
            # The whole account by hand: TWD flows, USD flows converted once at
            # the last bar, the principal converted out at 30.0 and back at 30.3.
            tw_costs = sum(t[f"{w}_cost_{k}"] for w in ("entry", "exit") for k in ("crossing", "taifex_fee", "taifex_tax"))
            usd_flows = t["os_pnl_usd"] - t["entry_cost_overseas"] / 30.0 - t["exit_cost_overseas"] / 30.3
            tw_pnl = (t["tw_exit"] - t["tw_entry"]) * spec.multiplier * t["contracts"] * (-sign)
            home = (5e5 / 30.0 + usd_flows) * 30.3
            cost = (5e5 + abs(home)) * 10.0 / 10_000
            expected = spec.capital_twd - 5e5 + tw_pnl - tw_costs + home - cost
            final = acct["equity"]["equity"].iloc[-1]
            assert abs(final - expected) < 1e-6, f"final equity {final} vs by hand {expected}"
            fxs = acct["summary"]["fx_accounts"]
            assert fxs["conversions"] == 2 and abs(fxs["conversion_cost_twd"] - cost) < 1e-9
            assert abs(fxs["fx_revaluation_principal_twd"] - 5e5 / 30.0 * 0.3) < 1e-6
            assert abs(acct["summary"]["period_return"] - (final - spec.capital_twd) / spec.capital_twd) < 1e-15
            audit_trades(frame, spec, acct["trades"])
            audit_fx_ledger(acct, spec)
            # The audit reads the mode off the columns: a trade stripped of its
            # FX columns is judged as notional and no longer reconciles.
            try:
                audit_trades(frame, spec, acct["trades"].drop(columns=["fx_term_twd", "os_pnl_usd"]))
            except RuntimeError:
                pass
            else:
                raise AssertionError("the audit must catch an account-mode net read as notional")

    def test_fx_accounts_principal_marked():
        # No trades: the USD principal alone is the position. 600k TWD out at
        # 30.0, home at 31.5 = +5%, marked on the way; notional sees nothing.
        spec = _synthetic_spec()
        stamps = _minutes("2026-01-05 09:00", 60)
        frame = with_fx(_synthetic_frame(_base_spread(60), stamps), np.where(np.arange(60) < 30, 30.0, 31.5))
        acct = run_backtest(frame, spec, accounts(usd_capital_twd=6e5))
        notional = run_backtest(frame, spec, Params(10, 2.0, 0.0))
        assert len(acct["trades"]) == 0
        eq = acct["equity"]["equity"].to_numpy()
        assert abs(eq[29] - spec.capital_twd) < 1e-6 and abs(eq[30] - spec.capital_twd - 30_000.0) < 1e-6
        assert abs(eq[-1] - spec.capital_twd - 30_000.0) < 1e-6
        assert (notional["equity"]["equity"] == spec.capital_twd).all()
        assert abs(acct["summary"]["fx_accounts"]["fx_revaluation_twd"] - 30_000.0) < 1e-6
        audit_fx_ledger(acct, spec)

    def test_fx_accounts_monthly_sweep():
        # One trade each side of a month end (bar 180 is 2026-02-01 00:00).
        # The sweep at bar 179 brings trade 1's USD home at that bar's FX and
        # restores the principal; trade 2's USD comes home at the last bar.
        spec = _synthetic_spec()
        stamps = _minutes("2026-01-31 21:00", 240)
        s = _base_spread(240)
        s[40:46] = 3.0
        s[46:] = -3.0
        s[47::2] = -2.9
        s[200:206] = 3.0
        s[206:] = -3.0
        s[207::2] = -2.9
        bar = np.arange(240)
        fx = np.select([bar < 44, bar < 120, bar < 204], [30.0, 30.6, 30.3], 29.7)
        frame = with_fx(_synthetic_frame(s, stamps), fx)
        c, bps = 4e5, 5.0
        acct = run_backtest(frame, spec, accounts(usd_capital_twd=c, fx_sweep="monthly", fx_cost_bps=bps))
        trades = acct["trades"]
        assert len(trades) == 2
        assert trades["exit_ts"].iloc[0] < stamps[179] and trades["entry_ts"].iloc[1] > stamps[180]
        assert (trades["fx_term_twd"].abs() > 0).all(), "FX must move inside both holds"

        def flows(t):
            usd = t["os_pnl_usd"] - t["entry_cost_overseas"] / t["fx_entry"] - t["exit_cost_overseas"] / t["fx_exit"]
            twd = (t["tw_exit"] - t["tw_entry"]) * spec.multiplier * t["contracts"] * (1 if t["side"] == "short" else -1)
            twd -= sum(t[f"{w}_cost_{k}"] for w in ("entry", "exit") for k in ("crossing", "taifex_fee", "taifex_tax"))
            return twd, usd

        (twd1, usd1), (twd2, usd2) = flows(trades.iloc[0]), flows(trades.iloc[1])
        sweep = usd1 * 30.3  # bar 179 sits in the 30.3 stretch
        home = (c / 30.0 + usd2) * 29.7
        cost = (c + abs(sweep) + abs(home)) * bps / 10_000
        expected = spec.capital_twd - c + twd1 + twd2 + sweep + home - cost
        final = acct["equity"]["equity"].iloc[-1]
        assert abs(final - expected) < 1e-6, f"final equity {final} vs by hand {expected}"
        fxs = acct["summary"]["fx_accounts"]
        assert fxs["conversions"] == 3
        assert abs(fxs["conversion_cost_twd"] - cost) < 1e-9
        assert abs(fxs["fx_revaluation_principal_twd"] - c / 30.0 * (29.7 - 30.0)) < 1e-6
        # Each trade's USD was valued in its net at its own fills' FX and went
        # home at the sweep's (trade 1) or the last bar's (trade 2).
        def valued(t):
            return t["os_pnl_usd"] * t["fx_exit"] - t["entry_cost_overseas"] - t["exit_cost_overseas"]

        on_pnl = usd1 * 30.3 - valued(trades.iloc[0]) + usd2 * 29.7 - valued(trades.iloc[1])
        assert abs(fxs["fx_revaluation_usd_pnl_twd"] - on_pnl) < 1e-6
        audit_trades(frame, spec, trades)
        audit_fx_ledger(acct, spec)

    def with_hl(frame: pd.DataFrame, *, os_high=None, os_low=None, tw_high=None, tw_low=None) -> pd.DataFrame:
        """Add the legs' highs and lows -- each bar's own open/close bracket
        unless the frame already has them -- then the given {bar: price}
        overrides. tw_* stay NaN where the futures leg did not trade, as
        spread.py writes them."""
        out = frame.copy()
        native = out["tw_open"].notna()
        for leg, close, hi, lo in (
            ("tw", "tw_close_filled", tw_high, tw_low),
            ("overseas", "overseas_close", os_high, os_low),
        ):
            if f"{leg}_high" not in out.columns:
                out[f"{leg}_high"] = np.maximum(out[f"{leg}_open"], out[close])
                out[f"{leg}_low"] = np.minimum(out[f"{leg}_open"], out[close])
            for bar, price in (hi or {}).items():
                out.loc[bar, f"{leg}_high"] = price
            for bar, price in (lo or {}).items():
                out.loc[bar, f"{leg}_low"] = price
        out.loc[~native, ["tw_high", "tw_low"]] = np.nan
        return out

    def overseas_at(spread_value: float, tw: float = 100.0) -> float:
        """The overseas price that puts the synthetic frame's spread at a value."""
        return tw * (200 + spread_value) / (200 - spread_value)

    def touch_tape() -> pd.DataFrame:
        # Every close stays in the +/-0.1 band. Bar 30's overseas HIGH reaches
        # spread 3.0 (short entry) and bar 40's overseas LOW reaches -3.0.
        frame = _synthetic_frame(_base_spread(60), _minutes("2026-01-05 09:00", 60))
        return with_hl(frame, os_high={30: overseas_at(3.0)}, os_low={40: overseas_at(-3.0)})

    def touch(**kw) -> Params:
        return Params(window=10, entry_z=2.0, exit_z=0.0, trigger="hl", **kw)

    def test_hl_columns_ignored_by_default():
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        plain = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        hl_frame = with_hl(plain, os_high={20: overseas_at(5.0)})
        a, b = run_backtest(plain, spec, params), run_backtest(hl_frame, spec, params)
        explicit = run_backtest(hl_frame, spec, replace(params, trigger="close", fill="next_open"))
        for other in (b, explicit):
            pd.testing.assert_frame_equal(a["trades"], other["trades"])
            pd.testing.assert_frame_equal(a["equity"], other["equity"])
            # via JSON, where a NaN Sharpe equals itself
            assert json.dumps(a["summary"], default=str) == json.dumps(other["summary"], default=str)
        assert "touch" not in a["summary"] and "touch" not in a["summary"]["params"]

    def test_spread_bar_inverted_and_stale():
        # Bar 0: the futures range is wider than the overseas one, so H-H is
        # BELOW L-L and the bar's high is L-L. Bar 1 has no futures print:
        # every combination uses the forward-filled close.
        spec = _synthetic_spec()
        frame = _synthetic_frame(np.array([0.0, 0.0]), _minutes("2026-01-05 09:00", 2), tw_open_missing=frozenset({1}))
        frame = with_hl(frame, tw_high={0: 101.0}, tw_low={0: 99.0}, os_high={1: overseas_at(1.0)})
        bar = spread_bar_legs(frame, spec)
        hh, ll = BAR_COMBOS.index("HH"), BAR_COMBOS.index("LL")
        assert bar["spread"][0, hh] < bar["spread"][0, ll], "a wide futures bar inverts H-H and L-L"
        assert bar["spread"][0].argmax() == ll and bar["spread"][0].argmin() == hh
        assert np.all(bar["tw"][1] == 100.0), "a stale futures leg uses its filled close everywhere"
        assert abs(bar["spread"][1, hh] - 1.0) < 1e-12
        assert not bar["tw_native"][1] and bar["tw_native"][0]
        try:
            spread_bar_legs(frame.drop(columns=["overseas_low"]), spec)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a frame without highs/lows must be refused")

    def test_touch_fires_where_close_does_not():
        spec = _synthetic_spec()
        frame = touch_tape()
        close_run = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))
        assert len(close_run["trades"]) == 0, "no close leaves the band"
        trades = run_backtest(frame, spec, touch())["trades"]
        assert len(trades) == 2
        first, second = trades.iloc[0], trades.iloc[1]
        assert first["side"] == "short" and first["entry_signal_ts"] == frame["timestamp"][30]
        assert first["entry_ts"] == frame["timestamp"][31], "next_open fills the bar after the touch"
        assert first["tw_entry_basis"] == "open"
        assert first["entry_signal_combo"] == "HH" and not first["entry_close_fired"]
        assert second["side"] == "long" and second["entry_signal_ts"] == frame["timestamp"][40]
        assert second["entry_signal_combo"] == "LL"
        audit_trades(frame, spec, trades)

    def test_same_bar_fill_prices():
        spec = _synthetic_spec()
        frame = touch_tape()
        ts = frame["timestamp"]
        # close: the touch bar's own close legs, labelled bar_close
        c = run_backtest(frame, spec, touch(fill="close"))["trades"]
        assert c.iloc[0]["entry_ts"] == c.iloc[0]["entry_signal_ts"] == ts[30]
        assert c.iloc[0]["os_entry"] == frame["overseas_close"][30]
        assert c.iloc[0]["tw_entry"] == 100.0 and c.iloc[0]["tw_entry_basis"] == "bar_close"
        assert c.iloc[0]["entry_delay_minutes"] == 0.0
        audit_trades(frame, spec, c, fill="close")
        # extreme: the touch bar's H-H legs; the exit at the next bar's low,
        # which on this tape is its close (a tie goes to C-C)
        x = run_backtest(frame, spec, touch(fill="extreme"))["trades"]
        assert x.iloc[0]["entry_ts"] == ts[30]
        assert x.iloc[0]["os_entry"] == overseas_at(3.0) and x.iloc[0]["tw_entry_basis"] == "high"
        assert x.iloc[0]["exit_ts"] == x.iloc[0]["exit_signal_ts"] == ts[31]
        assert x.iloc[0]["tw_exit_basis"] == "bar_close"
        assert x.iloc[1]["os_entry"] == overseas_at(-3.0) and x.iloc[1]["tw_entry_basis"] == "low"
        audit_trades(frame, spec, x, fill="extreme")
        # the extreme beats the close by construction, on the same trades
        assert (x["net_pnl"].to_numpy() > c["net_pnl"].to_numpy()).all()

    def test_same_bar_no_exit_on_entry_bar():
        # Bar 30's low also touches the short's exit level, but a same-bar
        # entry cannot exit on its own bar: the order of high and low is unknown.
        spec = _synthetic_spec()
        frame = with_hl(touch_tape(), os_low={30: overseas_at(-0.1)})
        for fill in ("close", "extreme"):
            t = run_backtest(frame, spec, touch(fill=fill))["trades"]
            assert t.iloc[0]["entry_ts"] == frame["timestamp"][30]
            assert t.iloc[0]["exit_ts"] == frame["timestamp"][31], fill
            # ...and the exit bar does not re-enter: the next trade is bar 40's
            assert t.iloc[1]["entry_signal_ts"] == frame["timestamp"][40], fill
            audit_trades(frame, spec, t, fill=fill)

    def test_ambiguous_bar_skipped():
        spec = _synthetic_spec()
        frame = with_hl(touch_tape(), os_low={30: overseas_at(-3.0)})
        result = run_backtest(frame, spec, touch())
        assert result["summary"]["touch"]["ambiguous_bars"] == 1
        assert result["trades"].iloc[0]["entry_signal_ts"] == frame["timestamp"][40]

    def test_touch_modes_refused():
        spec = _synthetic_spec()
        frame = touch_tape()
        for bad in (
            Params(window=10, entry_z=2.0, exit_z=0.0, fill="extreme"),  # close has no extreme
            Params(window=10, entry_z=2.0, exit_z=0.0, trigger="touch"),
            Params(window=10, entry_z=2.0, exit_z=0.0, fill="limit"),
        ):
            try:
                run_backtest(frame, spec, bad)
            except ValueError:
                continue
            raise AssertionError(f"{bad.trigger}/{bad.fill} must be refused")
        no_hl = frame.drop(columns=["tw_high", "tw_low", "overseas_high", "overseas_low"])
        try:
            run_backtest(no_hl, spec, touch())
        except RuntimeError:
            pass
        else:
            raise AssertionError("trigger hl on a frame without highs/lows must be refused")

    def test_close_trigger_close_fill():
        # The zero-latency control: the close-based signal, filled at its own close.
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0, fill="close")
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        first = expected_first_signal(s, spec, params)
        trades = run_backtest(frame, spec, params)["trades"]
        assert len(trades) == 1
        assert trades.iloc[0]["entry_ts"] == trades.iloc[0]["entry_signal_ts"] == frame["timestamp"][first]
        assert trades.iloc[0]["os_entry"] == frame["overseas_close"][first]
        audit_trades(frame, spec, trades, fill="close")

    def test_same_bar_not_on_last_bar():
        # A touch on the final bar, which force-closes, opens nothing.
        spec = _synthetic_spec()
        frame = with_hl(
            _synthetic_frame(_base_spread(60), _minutes("2026-01-05 09:00", 60)),
            os_high={59: overseas_at(3.0)},
        )
        for fill in ("close", "extreme"):
            assert len(run_backtest(frame, spec, touch(fill=fill))["trades"]) == 0, fill

    def test_audit_catches_wrong_fill():
        spec = _synthetic_spec()
        frame = touch_tape()
        trades = run_backtest(frame, spec, touch(fill="extreme"))["trades"]
        for wrong in ("close", "next_open"):
            try:
                audit_trades(frame, spec, trades, fill=wrong)
            except RuntimeError:
                continue
            raise AssertionError(f"an extreme-fill run must not pass a {wrong} audit")
        tampered = trades.copy()
        tampered.loc[0, "os_entry"] += 0.01
        try:
            audit_trades(frame, spec, tampered, fill="extreme")
        except RuntimeError:
            pass
        else:
            raise AssertionError("a tampered extreme fill must fail the audit")

    def test_touch_on_taifex_grid_with_halt():
        # The halt rule still governs a same-bar run: no entries in the
        # close-only session, the forced close lands before the halt.
        spec = _synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
        fri_day = _minutes("2026-01-09 08:45", 100)
        fri_night = _minutes("2026-01-09 17:25", 100)
        mon_day = _minutes("2026-01-12 08:45", 60)
        stamps = fri_day.append([fri_night, mon_day])
        frame = _synthetic_frame(_base_spread(len(stamps)), stamps)
        frame = with_hl(frame, os_high={50: overseas_at(3.0), 150: overseas_at(3.0), 230: overseas_at(3.0)})
        t = run_backtest(frame, spec, touch(fill="close"))["trades"]
        assert list(t["entry_ts"]) == [stamps[50], stamps[230]], "the Friday-night touch is close-only"
        audit_trades(frame, spec, t, fill="close")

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
    check("phase thresholds: None/equal inherit, open blocks, close admits", test_phase_thresholds)
    check("session-anchored means match an independent loop", test_session_means_match_reference)
    check("a session mean's reach across a hole takes no entries", test_session_mean_reach_spans_hole)
    check("fx notional is the default path bit for bit; stray fx knobs refused", test_fx_notional_default_identical)
    check("fx accounts on a flat FX path is the notional book", test_fx_accounts_flat_fx_is_notional)
    check("fx accounts: a trade carries its USD leg's FX, by hand", test_fx_accounts_trade_carries_fx)
    check("fx accounts: the USD principal is marked and repatriated", test_fx_accounts_principal_marked)
    check("fx accounts: monthly sweep restores the principal, by hand", test_fx_accounts_monthly_sweep)
    check("touch: high/low columns are ignored by the default path", test_hl_columns_ignored_by_default)
    check("touch: the spread bar's high is the max over the leg combinations", test_spread_bar_inverted_and_stale)
    check("touch: an intrabar high fires where the close does not", test_touch_fires_where_close_does_not)
    check("touch: same-bar fills at the bar's close and its extreme", test_same_bar_fill_prices)
    check("touch: no exit on the entry bar, no re-entry on the exit bar", test_same_bar_no_exit_on_entry_bar)
    check("touch: a bar touching both thresholds takes no entry", test_ambiguous_bar_skipped)
    check("touch: bad trigger/fill and missing columns are refused", test_touch_modes_refused)
    check("touch: close trigger with close fill is zero latency", test_close_trigger_close_fill)
    check("touch: the final bar opens nothing", test_same_bar_not_on_last_bar)
    check("touch: the audit re-derives the fill mode", test_audit_catches_wrong_fill)
    check("touch: the halt rule still governs same-bar fills", test_touch_on_taifex_grid_with_halt)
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
        choices=["bps", "ibkr"],
        default=None,
        help="Override the overseas-leg fee model: 'bps' (taker bps of "
        "notional, Binance/OKX style) or 'ibkr' (per-share IBKR schedule).",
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
    parser.add_argument(
        "--fx-accounting",
        choices=list(FX_ACCOUNTINGS),
        default="notional",
        help="'notional' (default): the overseas leg is marked as price x FX on its "
        "whole notional, i.e. converted in and out on every trade for free. "
        "'accounts': a TWD and a USD cash account; the USD leg's PnL stays USD and "
        "converts only at --fx-sweep points.",
    )
    parser.add_argument(
        "--usd-capital-twd",
        type=float,
        default=None,
        help="TWD of the capital converted to USD at the first bar (accounts mode; "
        "default: one leg's notional).",
    )
    parser.add_argument(
        "--fx-sweep",
        choices=list(FX_SWEEPS),
        default="end",
        help="When USD comes home (accounts mode): 'end' (last bar only, default) or "
        "'monthly' (also rebalance the USD account to its principal at each month's last bar).",
    )
    parser.add_argument(
        "--fx-cost-bps",
        type=float,
        default=0.0,
        help="Cost of each conversion, bps of its TWD amount (accounts mode; default 0).",
    )
    parser.add_argument(
        "--trigger",
        choices=list(TRIGGERS),
        default="close",
        help="'close' (default): signals on the bar's closing spread. 'hl': on the "
        "spread bar's high/low, built leg by leg (O-O, H-H, L-L, C-C) -- an intrabar "
        "touch fires. Needs a spread file with the legs' highs and lows.",
    )
    parser.add_argument(
        "--fill",
        choices=list(FILLS),
        default="next_open",
        help="Where a signal fills: 'next_open' (default), 'close' (the signal bar's "
        "own close, zero latency) or 'extreme' (the signal bar's own high/low -- a "
        "ceiling, not an executable price; needs --trigger hl).",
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
            overseas_fee_model={"bps": "bps", "ibkr": "ibkr_adr"}[args.overseas_fee],
        )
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
        open_minutes=args.open_minutes,
        open_entry_z=args.open_entry_z,
        close_minutes=args.close_minutes,
        close_entry_z=args.close_entry_z,
        fx_accounting=args.fx_accounting,
        usd_capital_twd=args.usd_capital_twd,
        fx_sweep=args.fx_sweep,
        fx_cost_bps=args.fx_cost_bps,
        trigger=args.trigger,
        fill=args.fill,
    )
    spread_path = args.spread_file or paths.feature(spec.name, "spread_1m")
    frame = load_spread_frame(spread_path, spec)
    result = run_backtest(frame, spec, params)
    audit_trades(
        frame,
        spec,
        result["trades"],
        displacement_scale=params.displacement_scale,
        fill=params.fill,
    )
    print("independent trade audit passed")
    if params.fx_accounts:
        audit_fx_ledger(result, spec)
        print("FX account ledger closes")

    summary = result["summary"]
    print(json.dumps(summary, indent=2, default=str))

    tag = args.tag or (
        f"{spec.name}_w{params.window}_e{params.entry_z:g}_x{params.exit_z:g}"
        + (f"_ne{params.night_entry_z:g}" if params.night_entry_z is not None else "")
        + (f"_nx{params.night_exit_z:g}" if params.night_exit_z is not None else "")
        + params.estimator_label()
        + params.phase_label()
        + ("_funding" if params.funding else "")
        + ("_day" if spec.entry_sessions == "day" else "")
        + ("_night" if spec.exit_sessions == "night" else "")
        + (f"_fee{args.overseas_fee}" if args.overseas_fee else "")
        + (
            f"_disp{params.displacement_scale:g}"
            if params.displacement_scale != 1.0
            else ""
        )
        + params.fx_label()
        + params.touch_label()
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
