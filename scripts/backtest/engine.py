"""The backtest engine: executable-price mean reversion on a pair spread.

    python scripts/backtest/engine.py --pair qff_tsm --window 1950 --entry-z 2 --exit-z 0.25
    python tests/run.py                              # the checks (--self-test runs engine's alone)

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
* A pair may carry a price-tier schedule (``PairSpec.price_tiers``), because
  TAIFEX's stock-futures tick steps by price, not by date. The signal gate at
  a bar reads the tier holding that bar's own TW close -- what is known when
  the signal is judged -- and a fill reads the tier holding its own fill
  price (``fill_book``): a bar that opens at 99.9 and closes at 100.0 fills
  in the 0.1 tier. Empty by default, which is the date schedule bit for bit.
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
from dataclasses import dataclass, fields, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.ibkr_fees import ibkr_adr_fee_usd  # noqa: E402
from lib.pairs import PairSpec, get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ, format_taipei, parse_taipei, read_taipei  # noqa: E402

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
    # us_rth_ovn only: the exit threshold for exit signals judged on an
    # overnight bar, whatever window the position opened in. None inherits
    # the position's own exit threshold, so the default is unchanged. It may
    # be negative: -1.0 exits once the displaced z is back inside +1, i.e.
    # near the mean net of the overnight book, rather than past it.
    ovn_exit_z: float | None = None
    # Close any open position at the end of every session, at the close of
    # the session's last bar that can take a fill, labelled "session_end";
    # that bar takes no entry either. False is the previous engine bit for
    # bit. For a pair whose overseas leg trades through the futures leg's
    # halt every day, this is the version that never carries it unhedged.
    session_flat: bool = False
    # Where the book width comes from. "regime" (the default, the engine bit
    # for bit): the pair's regimes, tiers and overnight quote -- one width
    # for both sides. "frame": the spread file carries the width bar by bar
    # and side by side, in spread units, as measured on the two books:
    #   disp_sell  sell the overseas leg, buy the TW leg (a short spread's
    #              entry, a long spread's exit)
    #   disp_buy   buy the overseas leg, sell the TW leg
    # The two channels read the same numbers: z_short = z - disp_sell / std,
    # z_long = z + disp_buy / std, and every fill is charged the side it
    # trades, at its own bar. displacement_scale multiplies both. It replaces
    # the whole width, the overnight quote and the tier's included: what the
    # frame says is what the fill met.
    book_cost: str = "regime"
    # --- what the live system does differently; each default is this engine
    # as it was. lib/profiles.py turns them on together. ---
    # Degrees of freedom of the level sigma (sigma_kind="sma"): 1 is the
    # sample std, 0 the population std the live indicator keeps as running
    # sums. z differs by sqrt(w / (w - 1)).
    sigma_ddof: int = 1
    # Invalidate a bar whose statistics reach across a data hole wider than
    # the pair's max_window_gap_days. The live system has no such rule: its
    # window counts bars whatever the calendar did between them.
    hole_guard: bool = True
    # Where the mean and sigma come from. "rolling": computed here from the
    # spread, by mean_kind / sigma_kind. "frame": read from the spread file's
    # stat_mean / stat_std columns -- statistics somebody else kept, bar by
    # bar: a live system's own record (which was re-seeded at every restart
    # and contract switch, and so cannot be recomputed from the bars alone),
    # or a builder's per-contract windows. A bar with no finite statistic is
    # invalid; the hole rule does not apply to statistics this engine did
    # not build.
    stats_source: str = "rolling"

    @property
    def fx_accounts(self) -> bool:
        return self.fx_accounting == "accounts"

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
BOOK_COSTS = ("regime", "frame")
STATS_SOURCES = ("rolling", "frame")
FRAME_STATS_COLUMNS = ("stat_mean", "stat_std")
FRAME_BOOK_COLUMNS = ("disp_sell", "disp_buy")


def frame_book_cost(frame: pd.DataFrame, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """(disp_sell, disp_buy) per bar from the spread file, times ``scale``.

    Guarded like the regime's resolved displacement: a missing, zero or
    non-finite width would let a bar trade against no book at all.
    """
    missing = [c for c in FRAME_BOOK_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError(f"book_cost='frame' needs the spread file to carry {missing}")
    out = []
    for column in FRAME_BOOK_COLUMNS:
        values = frame[column].to_numpy(dtype=float) * scale
        if not np.isfinite(values).all() or (values <= 0).any():
            raise RuntimeError(f"{column} must be finite and > 0 on every bar")
        out.append(values)
    return out[0], out[1]


def frame_book_record(frame: pd.DataFrame) -> dict:
    """What a run on a measured book says about the book it used.

    The registry's provenance line describes a width this run never read, so
    the summary carries this instead: the two columns' medians and a
    fingerprint of their bytes. Two measurements of the same pair are then
    two different records -- and two different default tags.
    """
    import hashlib

    sell = np.ascontiguousarray(frame["disp_sell"].to_numpy(dtype=np.float64))
    buy = np.ascontiguousarray(frame["disp_buy"].to_numpy(dtype=np.float64))
    digest = hashlib.sha1(sell.tobytes() + buy.tobytes()).hexdigest()[:8]
    return {
        "source": "frame",
        "bars": int(len(frame)),
        "median_disp_sell": float(np.median(sell)),
        "median_disp_buy": float(np.median(buy)),
        "fingerprint": digest,
    }


def frame_stats(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(mean, sigma) per bar as the spread file carries them.

    NaN is allowed and means "no statistic on this bar" -- a live system
    still warming up. A zero sigma is a flat window: the bar is invalid, as
    it is on this engine's own statistics. A negative one is a broken file.
    """
    missing = [c for c in FRAME_STATS_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError(f"stats_source='frame' needs the spread file to carry {missing}")
    mean = frame["stat_mean"].to_numpy(dtype=float)
    std = frame["stat_std"].to_numpy(dtype=float)
    if (std[np.isfinite(std)] < 0).any():
        raise RuntimeError("stat_std is negative on some bars")
    if not (np.isfinite(mean) & np.isfinite(std) & (std > 0)).any():
        raise RuntimeError("the spread file's statistics are empty")
    return mean, std


def frame_stats_record(frame: pd.DataFrame) -> dict:
    """What a run on somebody else's statistics says about them: how many
    bars carry one, and a fingerprint of the two columns' bytes."""
    import hashlib

    mean = np.ascontiguousarray(frame["stat_mean"].to_numpy(dtype=np.float64))
    std = np.ascontiguousarray(frame["stat_std"].to_numpy(dtype=np.float64))
    return {
        "source": "frame",
        "bars_with_statistics": int((np.isfinite(mean) & np.isfinite(std)).sum()),
        "fingerprint": hashlib.sha1(mean.tobytes() + std.tobytes()).hexdigest()[:8],
    }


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
    if params.ovn_exit_z is not None:
        out["ovn_exit_z"] = params.ovn_exit_z
    if params.session_flat:
        out["session_flat"] = True
    if params.book_cost != "regime":
        out["book_cost"] = params.book_cost
    if params.displacement_scale != 1.0:
        out["displacement_scale"] = params.displacement_scale
    if params.sigma_ddof != 1:
        out["sigma_ddof"] = params.sigma_ddof
    if not params.hole_guard:
        out["hole_guard"] = False
    if params.stats_source != "rolling":
        out["stats_source"] = params.stats_source
    if params.phase_specific:
        out["phase"] = {
            "open_minutes": params.open_minutes,
            "open_entry_z": params.open_entry_z,
            "close_minutes": params.close_minutes,
            "close_entry_z": params.close_entry_z,
        }
    return out


def recorded_params(params: Params) -> dict:
    """The ``params`` block of a run's summary: everything about the Params
    that the run's results depend on. reproduce.py rebuilds the command line
    from this block alone, so a knob left out of it is a run that silently
    re-runs as something else."""
    out = {
        "window": params.window,
        "entry_z": params.entry_z,
        "exit_z": params.exit_z,
        "night_entry_z": params.night_entry_z,
        "night_exit_z": params.night_exit_z,
        "mean_kind": params.mean_kind,
        "sigma_kind": params.sigma_kind,
        "sigma_window": params.sigma_bars,
        "funding": params.funding,
    }
    out.update(recorded_extras(params))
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
    frame["timestamp"] = read_taipei(frame["timestamp"])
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


def roll_bars(
    spec: PairSpec, index: pd.DatetimeIndex, tw_native: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(roll_close, roll_block) per bar for the pair's ``roll_breaks``.

    A break is the first bar on a new front contract. ``roll_close`` marks,
    for each, the last bar before it on which the old contract PRINTED: the
    forced close happens there, at a futures price and an overseas price of
    the same minute. The bar just before the break is the wrong place on a
    grid that forward-fills -- a thin contract's last print can be hours
    old by then, and closing against it books the overseas leg's move since
    as profit or loss. ``roll_block`` covers that bar through the last one
    before the break: no entry signal and no entry fill, so nothing opens on
    the old contract's dying price and no order signalled on one contract
    fills on the other.
    """
    n = len(index)
    roll_close = np.zeros(n, dtype=bool)
    roll_block = np.zeros(n, dtype=bool)
    if not spec.roll_breaks:
        return roll_close, roll_block
    ts_ns = asi8_ns(index)
    native = np.flatnonzero(np.asarray(tw_native, dtype=bool))
    for text in spec.roll_breaks:
        stamp = asi8_ns(pd.DatetimeIndex([parse_taipei(text)]))[0]
        pos = int(np.searchsorted(ts_ns, stamp))  # first bar at or after the break
        if not 0 < pos < n:
            continue  # the roll is outside this frame
        before = native[native < pos]
        if len(before) == 0:
            continue  # the old contract never printed here: nothing to close
        last = int(before[-1])
        roll_close[last] = True
        roll_block[last:pos] = True
    return roll_close, roll_block


def us_session_keys(index: pd.DatetimeIndex) -> np.ndarray:
    return asi8_ns((index - pd.Timedelta(hours=12)).normalize()) // DAY_NS


# Session models whose frames carry overnight-window bars, priced off the
# bar's own quoted ADR book. us_ovn is the window alone: a pair whose futures
# leg has no night session, so the window is the only time both legs trade.
OVN_MODELS = ("us_rth_ovn", "us_ovn")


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
    """The bars ``sharpe_session`` samples equity on: each session's last bar.

    us_rth_ovn is the exception. It has two sessions a trading day -- the RTH
    one and the overnight window -- and sampling both would halve the horizon
    of every return while still annualising by 252: the same curve read 1.97
    sampled per session and 4.70 sampled per day. The model exists to be
    compared with us_rth on the same pair, so it samples where us_rth does,
    at each RTH session's last bar (and at the final bar, so no PnL is left
    out when the data ends inside a window).
    """
    last = np.zeros(len(index), dtype=bool)
    if len(index) == 0:
        return last
    last[:-1] = session_id[1:] != session_id[:-1]
    last[-1] = True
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
    elif spec.session_model == "us_ovn":
        outside = ~ovn_bars(index)
        if outside.any():
            raise RuntimeError(
                f"{int(outside.sum())} bars sit outside the overnight window, "
                f"first at {index[outside][0]}"
            )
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

    after_close = np.zeros(n, dtype=bool)
    if spec.session_model in OVN_MODELS:
        ovn = ovn_bars(index)
        # The window's clock runs to 13:45 inclusive, as the live system's
        # does, so that minute's quote feeds the statistics -- but TAIFEX's
        # day session stops trading at 13:45:00. Nothing fills on that row: a
        # 13:44 signal would otherwise "fill" there at a forward-filled
        # futures price after the close.
        after_close = ovn & (minute_of_day(index) >= DAY_END_MINUTE)
        entry_allowed &= ~after_close
        close_allowed &= ~after_close
    if spec.session_model == "us_ovn":
        if spec.entry_sessions != "all" or spec.exit_sessions != "all":
            raise RuntimeError("us_ovn is one window a day: there is no session to choose")
    elif spec.session_model == "us_rth_ovn":
        if spec.entry_sessions == "rth":
            entry_allowed &= ~ovn
        elif spec.entry_sessions == "ovn":
            entry_allowed &= ovn
        elif spec.entry_sessions != "all":
            raise RuntimeError(f"Unknown entry_sessions for us_rth_ovn: {spec.entry_sessions!r}")
        if spec.exit_sessions == "rth":
            if spec.entry_sessions != "rth":
                raise RuntimeError(
                    "exit_sessions='rth' requires entry_sessions='rth': a "
                    "position opened elsewhere could not be closed promptly"
                )
            close_allowed &= ~ovn
        elif spec.exit_sessions != "all":
            raise RuntimeError(f"Unknown exit_sessions for us_rth_ovn: {spec.exit_sessions!r}")
    elif spec.entry_sessions != "all" or spec.exit_sessions != "all":
        if spec.session_model != "taifex_grid":
            raise RuntimeError(
                "session policies refer to the TAIFEX clock, which has no "
                f"overlap with the {spec.session_model} trading window"
            )
        minute = minute_of_day(index)
        day_bar = (minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)
        night_bar = (minute >= spec.night_start_minute) | (minute <= NIGHT_END_MINUTE)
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
                # A window's 13:45 row takes no fill, a forced one included:
                # the close lands on the bar before it. Every other model's
                # last bar is its own, so this is `pos` there.
                at = pos
                if after_close[pos] and pos > 0 and session_id[pos - 1] == session_id[pos]:
                    at = pos - 1
                force_close[at] = True
                is_halt[at] = True

    force_close[-1] = True  # end of data
    return session_id, entry_allowed, close_allowed, force_close, is_halt


def session_flat_bars(session_id: np.ndarray, close_allowed: np.ndarray) -> np.ndarray:
    """The bars ``session_flat`` closes on: each session's last bar that may
    take a close. That is the session's last bar, except where the masks say
    otherwise -- an overnight window ends on its 13:45 row, which takes no
    fill, so there it is 13:44; a session with no bar that may close (the
    window under exit_sessions="rth") has none."""
    out = np.zeros(len(session_id), dtype=bool)
    idx = np.flatnonzero(close_allowed)
    if len(idx):
        last = np.ones(len(idx), dtype=bool)
        last[:-1] = session_id[idx][1:] != session_id[idx][:-1]
        out[idx[last]] = True
    return out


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
    spec: PairSpec, index: pd.DatetimeIndex, price: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(displacement, displacement_ref_price, tick_size) arrays per bar.

    By date from ``spec.regimes``, or -- when the pair carries a price-tier
    schedule -- by the tier holding each bar's own TW close, which is why the
    per-bar ``price`` is required then. The date path is the previous engine
    bit for bit and never reads ``price``.
    """
    if spec.price_tiers:
        if price is None:
            raise ValueError(
                f"{spec.name} has a price-tier schedule; the per-bar TW price is required"
            )
        if len(spec.regimes) != 1:
            raise RuntimeError(
                f"{spec.name}: a price-tier schedule and more than one date regime "
                "cannot both decide a bar"
            )
        floors = np.array([t.price_floor for t in spec.price_tiers], dtype=float)
        if len(floors) > 1 and not (np.diff(floors) > 0).all():
            raise RuntimeError(f"{spec.name}: price tiers must ascend by floor")
        price = np.asarray(price, dtype=float)
        tier_idx = np.searchsorted(floors, price, side="right") - 1
        if not np.isfinite(price).all() or (tier_idx < 0).any():
            raise RuntimeError(
                f"{spec.name}: a bar's TW price is below the lowest tier floor"
            )
        disp = np.array([t.displacement for t in spec.price_tiers])[tier_idx]
        ref = np.array([t.displacement_ref_price for t in spec.price_tiers])[tier_idx]
        tick = np.array([t.tick_size_twd for t in spec.price_tiers])[tier_idx]
        return disp, ref, tick
    regime_idx = np.zeros(len(index), dtype=np.int64)
    for k, regime in enumerate(spec.regimes[1:], start=1):
        regime_idx[index >= regime.effective_ts] = k
    disp = np.array([r.displacement for r in spec.regimes])[regime_idx]
    ref = np.array([r.displacement_ref_price for r in spec.regimes])[regime_idx]
    tick = np.array([r.tick_size_twd for r in spec.regimes])[regime_idx]
    return disp, ref, tick


def resolve_displacement(
    spec: PairSpec, frame: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """resolve_regimes, plus the overnight window's quoted book (OVN_MODELS).

    On an overnight bar the book width is not a measured constant: the ADR
    half is that bar's own quoted half-spread (USD per ADR), the futures half
    is half the regime's tick. Expressed in the (base, ref) form every fill
    site already reads -- displacement = base * ref / tw_price, in percent --
    with ref = 1 and base = 100 * TWD-per-share half-book. Every other model
    returns resolve_regimes unchanged, so their runs cannot move.
    """
    index = pd.DatetimeIndex(frame["timestamp"])
    price = frame["tw_close_filled"].to_numpy(dtype=float)
    disp, ref, tick = resolve_regimes(spec, index, price)
    quote = overnight_quote(spec, frame)
    if quote is None:
        return disp, ref, tick
    ovn = np.isfinite(quote)
    disp = disp.astype(float).copy()
    ref = ref.astype(float).copy()
    disp[ovn] = 100.0 * tick[ovn] / 2.0 + quote[ovn]
    ref[ovn] = 1.0
    return disp, ref, tick


def overnight_quote(spec: PairSpec, frame: pd.DataFrame) -> np.ndarray | None:
    """The overseas half of an overnight bar's book, as a displacement base:
    100 * TWD-per-share of that bar's quoted half-spread. NaN off the window;
    None on a model that has no window.

    Kept apart from the futures half (half a tick) because the tick can
    depend on the price a fill actually gets (``fill_book``), while the quote
    is the bar's own.
    """
    if spec.session_model not in OVN_MODELS:
        return None
    if "overseas_half_spread" not in frame.columns:
        raise RuntimeError(f"a {spec.session_model} frame must carry overseas_half_spread")
    index = pd.DatetimeIndex(frame["timestamp"])
    ovn = ovn_bars(index)
    half = frame["overseas_half_spread"].to_numpy(dtype=float)
    if not (np.isfinite(half[ovn]).all() and (half[ovn] > 0).all()):
        raise RuntimeError("every overnight bar needs a finite, positive quoted half-spread")
    fx = frame["fx_open"].to_numpy(dtype=float)
    quote = np.full(len(index), np.nan)
    quote[ovn] = 100.0 * half[ovn] * fx[ovn] / spec.share_ratio
    return quote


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
    if params.sigma_ddof not in (0, 1):
        raise ValueError("sigma_ddof must be 0 (population) or 1 (sample)")
    if params.sigma_ddof != 1 and params.sigma_kind != "sma":
        raise ValueError(
            "sigma_ddof applies to the level sigma (sigma_kind='sma'); a deviation "
            "RMS has no degrees of freedom to choose"
        )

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
        std = series.rolling(sw, min_periods=sw).std(ddof=params.sigma_ddof).to_numpy()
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
        night = taifex_night_bars(index, spec.night_start_minute)
        var = np.full(n, np.nan)
        for mask in (night, ~night):
            if mask.any():
                var[mask] = dev2[mask].rolling(sw, min_periods=sw).mean().to_numpy()
    return mean, np.sqrt(var), first_used


# Params fields compute_signals does not read. Prepared.signals is keyed on every
# other field, so a new knob is part of the key until it is listed here:
# forgetting to list one costs time, never a stale signal.
NOT_IN_SIGNALS = frozenset(
    {
        "entry_z", "exit_z", "night_entry_z", "night_exit_z", "ovn_exit_z",
        "open_minutes", "open_entry_z", "close_minutes", "close_entry_z",
        "session_flat", "funding",
        "fx_accounting", "usd_capital_twd", "fx_sweep", "fx_cost_bps",
    }
)
SIGNAL_FIELDS = tuple(f.name for f in fields(Params) if f.name not in NOT_IN_SIGNALS)


class Prepared:
    """What a run needs that depends on the frame and the pair alone.

    One run builds its own and never shows it. A sweep builds one and hands
    it to every run, so the session masks, the clock and the book are read
    once, and the rolling statistics once per estimator setting:

        prepared = Prepared(frame, spec)
        for params in cells:
            run_backtest(frame, spec, params, prepared)

    Each part is computed when first asked for. The frame must not change
    under it. What it hands out is shared, so the arrays are read-only: a
    run that writes into one fails there and then.
    """

    SIGNALS_KEPT = 4  # a sweep walks one estimator setting at a time

    def __init__(self, frame: pd.DataFrame, spec: PairSpec) -> None:
        self.frame = frame
        self.spec = spec
        self._signals: dict[tuple, dict] = {}

    @staticmethod
    def _shared(arrays):
        for array in arrays:
            if isinstance(array, np.ndarray):
                array.flags.writeable = False
        return arrays

    def column(self, name: str) -> np.ndarray:
        return self.frame[name].to_numpy(dtype=float)

    @cached_property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.frame["timestamp"])

    @cached_property
    def ts_ns(self) -> np.ndarray:
        return asi8_ns(self.index)

    @cached_property
    def arrays(self) -> dict[str, np.ndarray]:
        names = ("tw_open", "tw_close_filled", "overseas_open", "overseas_close", "fx_open", "fx_close")
        return {name: self.column(name) for name in names}

    @cached_property
    def masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._shared(build_masks(self.spec, self.index))

    @cached_property
    def roll(self) -> tuple[np.ndarray, np.ndarray]:
        native = ~self.frame["tw_was_filled"].to_numpy(dtype=bool)
        return self._shared(roll_bars(self.spec, self.index, native))

    @cached_property
    def is_night(self) -> np.ndarray:
        if self.spec.session_model != "taifex_grid":
            return np.zeros(len(self.frame), dtype=bool)
        return taifex_night_bars(self.index, self.spec.night_start_minute)

    @cached_property
    def is_ovn(self) -> np.ndarray:
        if self.spec.session_model not in OVN_MODELS:
            return np.zeros(len(self.frame), dtype=bool)
        return ovn_bars(self.index)

    @cached_property
    def month_end(self) -> np.ndarray:
        month = np.asarray(self.index.year) * 12 + np.asarray(self.index.month)
        last = np.zeros(len(month), dtype=bool)
        last[:-1] = month[1:] != month[:-1]
        return last

    @cached_property
    def book(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return resolve_displacement(self.spec, self.frame)

    @cached_property
    def ovn_quote(self) -> np.ndarray | None:
        return overnight_quote(self.spec, self.frame)

    @cached_property
    def holes_before(self) -> np.ndarray:
        """Per bar, the number of data holes up to it: gaps wider than the
        widest legitimate weekend."""
        hole = np.zeros(len(self.frame), dtype=bool)
        hole[1:] = np.diff(self.ts_ns) > int(self.spec.max_window_gap_days * 24 * 3600 * 1e9)
        return np.cumsum(hole)

    @cached_property
    def funding(self) -> dict:
        return load_funding(self.spec, self.index)

    def signals(self, params: Params) -> dict:
        key = tuple(getattr(params, name) for name in SIGNAL_FIELDS)
        if key not in self._signals:
            if len(self._signals) >= self.SIGNALS_KEPT:
                self._signals.pop(next(iter(self._signals)))
            signals = compute_signals(self.frame, self.spec, params, self)
            self._shared(signals.values())
            self._signals[key] = signals
        return self._signals[key]


def compute_signals(
    frame: pd.DataFrame, spec: PairSpec, params: Params, prepared: Prepared | None = None
) -> dict:
    prepared = Prepared(frame, spec) if prepared is None else prepared
    index = prepared.index
    spread = prepared.column("spread")
    tw_close_filled = prepared.arrays["tw_close_filled"]
    n = len(frame)
    if params.window < 2:
        raise ValueError("window must be at least 2 bars")
    if params.window > n:
        raise ValueError(f"window {params.window} exceeds {n} available bars")

    if params.stats_source not in STATS_SOURCES:
        raise ValueError(f"Unknown stats_source {params.stats_source!r}; expected {STATS_SOURCES}")
    frame_statistics = params.stats_source == "frame"
    if frame_statistics:
        # Statistics somebody else kept. Their reach is not known here, so
        # the hole rule has nothing to test (each bar reaches only itself); a
        # bar with no statistic has no finite z and is invalid below.
        mean, std = frame_stats(frame)
        first_used = np.arange(n)
    else:
        mean, std, first_used = signal_stats(spread, index, spec, params)
    defined = first_used >= 0
    if not defined.any():
        raise ValueError(f"the estimators' footprint exceeds the {n} available bars")

    # A rolling window counts bars, not time. Any window that straddles a hole
    # wider than the widest legitimate weekend averages across a market that
    # did not exist, so it is invalid for entries. The reach is the window
    # itself on the default path and the estimators' combined reach otherwise.
    # The statistics at bar i cover rows [first_used[i], i]; the holes inside
    # are the ones counted at i and not yet at first_used.
    spans_hole = np.zeros(n, dtype=bool)
    if params.hole_guard:  # the live system's window counts bars, not time
        holes = prepared.holes_before
        spans_hole[defined] = (holes[defined] - holes[first_used[defined]]) > 0

    with np.errstate(invalid="ignore", divide="ignore"):
        z = (spread - mean) / std

    disp_base, disp_ref, tick_size = prepared.book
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

    # The width each side trades against. On the default path both are the
    # resolved displacement, so the two gaps below are the one gap they were.
    if params.book_cost not in BOOK_COSTS:
        raise ValueError(f"Unknown book_cost {params.book_cost!r}; expected {BOOK_COSTS}")
    disp_sell = disp_buy = displacement
    if params.book_cost == "frame":
        disp_sell, disp_buy = frame_book_cost(frame, params.displacement_scale)

    with np.errstate(invalid="ignore", divide="ignore"):
        gap_short = disp_sell / std
        gap_long = disp_buy / std
        z_short = z - gap_short
        z_long = z + gap_long

    valid = (
        np.isfinite(z) & np.isfinite(gap_short) & np.isfinite(gap_long) & (std > 0) & ~spans_hole
    )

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
        "disp_sell": disp_sell,
        "disp_buy": disp_buy,
        "disp_base": disp_base,
        "disp_ref": disp_ref,
        "tick_size": tick_size,
        "ovn_quote": prepared.ovn_quote,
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
    stamps = pd.DatetimeIndex(read_taipei(table["timestamp"], format="mixed"))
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


def fill_book(
    spec: PairSpec,
    i: int,
    tw_price: float,
    disp_base: np.ndarray,
    disp_ref: np.ndarray,
    tick_size: np.ndarray,
    displacement_scale: float,
    ovn_quote: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """(disp_base, disp_ref, tick) the fill at bar ``i`` at ``tw_price`` meets.

    By date the bar decides, and these are its resolved values unchanged. By
    price the FILL decides. The per-bar arrays hold the tier of the bar's
    close, which is right for the signal gate and wrong for a fill at the
    bar's open: it would charge a bar that opens at 99.9 and closes at 100.0
    the 0.5-tick book and report it in 0.5 ticks, from a price the fill had
    not seen yet.
    """
    if spec.price_tiers:
        tier = spec.tier_at(tw_price)
        if ovn_quote is not None and np.isfinite(ovn_quote[i]):
            # An overnight bar: half the fill's own tick plus the bar's quote.
            base = 100.0 * tier.tick_size_twd / 2.0 + float(ovn_quote[i])
            return base * displacement_scale, 1.0, tier.tick_size_twd
        return (
            tier.displacement * displacement_scale,
            tier.displacement_ref_price,
            tier.tick_size_twd,
        )
    return float(disp_base[i]), float(disp_ref[i]), float(tick_size[i])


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
    displacement: float | None = None,
) -> dict:
    """All costs of one fill (one side), in TWD, itemised.

    ``displacement`` is the measured width of the side this fill trades
    (book_cost="frame"); None resolves the regime's, as it always did.
    """
    notional = contracts * spec.multiplier * tw_price
    if displacement is None:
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


NO_BAR = -1  # an exit no signal asked for


def trades_table(trades: list[dict], index: pd.DatetimeIndex) -> pd.DataFrame:
    """The trade records as a frame, their bar numbers turned into timestamps."""
    table = pd.DataFrame(trades)
    if trades:
        for name in ("entry_signal_ts", "entry_ts", "exit_signal_ts", "exit_ts"):
            bars = table[name].to_numpy()
            if (bars == NO_BAR).all():
                table[name] = pd.Series([pd.NaT] * len(bars))  # pandas' own dtype for no timestamps at all
            else:
                table[name] = index.take(bars, allow_fill=True, fill_value=pd.NaT)
    return table


def run_backtest(
    frame: pd.DataFrame,
    spec: PairSpec,
    params: Params,
    prepared: Prepared | None = None,
    *,
    every_bar: bool = False,
) -> dict:
    """One run: ``trades``, ``equity`` per bar, and ``summary``.

    ``prepared`` is a Prepared for this same frame and spec, shared between
    the runs of a sweep. ``every_bar`` steps through each bar instead of only
    the ones that can matter (see "the bars that can matter" below): the same
    answer, slowly, which is how the tests hold the skipping to account.
    """
    if prepared is None:
        prepared = Prepared(frame, spec)
    elif prepared.frame is not frame or prepared.spec != spec:
        raise ValueError("prepared belongs to another frame or another pair spec")
    sig = prepared.signals(params)
    index = prepared.index
    n = len(frame)
    session_id, entry_allowed, close_allowed, force_close, force_is_halt = prepared.masks
    # Flat by every session's end. Off by default, which leaves the masks
    # exactly as build_masks made them. The closing bar takes no entry: one
    # filled at its open would be closed at its close, a one-minute round
    # trip through two books.
    session_end = np.zeros(n, dtype=bool)
    if params.session_flat:
        session_end = session_flat_bars(session_id, close_allowed) & ~force_close
        force_close = force_close | session_end
        entry_allowed = entry_allowed & ~session_end
    # Contract rolls: flat on the old contract's last print, nothing opened
    # from there to the break (a pending entry is cancelled on a blocked bar
    # and no signal is taken on one, below). No roll_breaks leaves every
    # mask as it was.
    roll_close, roll_block = prepared.roll
    if spec.roll_breaks:
        force_close = force_close | roll_close

    arrays = prepared.arrays
    ts_ns = prepared.ts_ns
    max_delay_ns = int(spec.max_entry_delay_minutes * 60 * 1e9)
    z_short, z_long, valid = sig["z_short"], sig["z_long"], sig["valid"]
    if spec.roll_breaks:
        valid = valid & ~roll_block  # `valid` gates entry signals only
    disp_base, disp_ref, tick_size = sig["disp_base"], sig["disp_ref"], sig["tick_size"]
    ovn_quote = sig["ovn_quote"]
    frame_book = params.book_cost == "frame"
    disp_sell, disp_buy = sig["disp_sell"], sig["disp_buy"]

    def side_width(i: int, overseas_is_sell: bool) -> float | None:
        """The measured width of the side a fill at bar i trades; None = regime."""
        if not frame_book:
            return None
        return float(disp_sell[i]) if overseas_is_sell else float(disp_buy[i])

    # Session-specific and phase thresholds: the entry threshold is per bar;
    # the exit threshold is resolved once, at open, from the SIGNAL bar's
    # session. The night mask is always real on the TAIFEX clock (it labels
    # every trade's entry_session); only the thresholds depend on the params.
    is_night, is_ovn = prepared.is_night, prepared.is_ovn
    entry_thr = entry_thresholds(params, spec, index, session_id, is_night)
    if params.ovn_exit_z is not None and spec.session_model not in OVN_MODELS:
        raise RuntimeError("ovn_exit_z refers to an overnight window")
    if params.ovn_exit_z is not None and spec.exit_sessions == "rth":
        raise RuntimeError(
            "ovn_exit_z judges exits on overnight bars, and exit_sessions='rth' "
            "allows none there: the two together would record a threshold that "
            "never applied"
        )

    if params.funding and spec.funding_bars is None:
        raise RuntimeError(
            f"--funding was asked for but {spec.name} declares no funding series. "
            "Its overseas leg is not a perpetual, or the registry is incomplete."
        )
    funding = prepared.funding if params.funding else None

    trades: list[dict] = []  # bars by number until trades_table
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

    def open_position(i: int, side: int, signal_i: int) -> dict | None:
        tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i)
        contracts = spec.contracts_at(tw_price)
        if contracts < 1:
            return None
        notional = contracts * spec.multiplier * tw_price
        qty = notional / (os_price * fx_rate)
        # short the spread = spread too high = overseas leg rich: short
        # overseas, long TW futures. Long spread is the mirror.
        tw_dir, os_dir = (1, -1) if side < 0 else (-1, 1)
        book_base, book_ref, book_tick = fill_book(
            spec, i, tw_price, disp_base, disp_ref, tick_size, params.displacement_scale, ovn_quote
        )
        costs = leg_costs(
            spec,
            tw_price=tw_price,
            overseas_price=os_price,
            fx=fx_rate,
            contracts=contracts,
            qty=qty,
            disp_base=book_base,
            disp_ref=book_ref,
            overseas_is_sell=os_dir < 0,
            displacement=side_width(i, os_dir < 0),
        )
        return {
            "side": side,
            "signal_i": signal_i,
            "entry_i": i,
            "entry_night": bool(is_night[signal_i]),
            "entry_ovn": bool(is_ovn[signal_i]),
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
            "tick_value": book_tick * spec.multiplier,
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
            tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i)
        book_base, book_ref, _ = fill_book(
            spec, i, tw_price, disp_base, disp_ref, tick_size, params.displacement_scale, ovn_quote
        )
        costs = leg_costs(
            spec,
            tw_price=tw_price,
            overseas_price=os_price,
            fx=fx_rate,
            contracts=pos["contracts"],
            qty=pos["qty"],
            disp_base=book_base,
            disp_ref=book_ref,
            overseas_is_sell=pos["os_dir"] > 0,  # closing flips the side
            displacement=side_width(i, pos["os_dir"] > 0),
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
                "entry_signal_ts": pos["signal_i"],
                "entry_ts": pos["entry_i"],
                "exit_signal_ts": NO_BAR if exit_signal_i is None else exit_signal_i,
                "exit_ts": i,
                "exit_reason": reason,
                "entry_session": (
                    ("night" if pos["entry_night"] else "day")
                    if spec.session_model == "taifex_grid"
                    else ("ovn" if pos["entry_ovn"] else "rth")
                ),
                # The threshold the exit signal actually crossed: the position's
                # own, unless an overnight bar's ovn_exit_z fired it.
                "exit_z_used": pos.get("exit_z_fired", pos["exit_z"]),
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
        if spec.session_model in OVN_MODELS:
            # recorded only on these models, so every other run's trades.csv
            # keeps its columns byte for byte
            trades[-1]["exit_session"] = "ovn" if is_ovn[i] else "rth"
        if accounts:
            # fx_term_twd is what notional accounting would have added on top:
            # FX on the whole entry notional. Recorded so the two books
            # reconcile trade by trade (notional net = net + fx_term_twd).
            trades[-1]["os_pnl_usd"] = os_pnl_usd
            trades[-1]["fx_term_twd"] = (
                pos["os_dir"] * pos["qty"] * pos["os_entry"] * (fx_rate - pos["fx_entry"])
            )

    # ---- the bars that can matter ----
    # The loop below is a small state machine -- flat, entry pending, holding,
    # exit pending -- and each state waits for certain bars. On every other
    # bar nothing changes but the marks, so the loop steps from one that can
    # matter to the next and fills the equity between them in one go. A run
    # visits a few hundred bars of a hundred thousand.
    #
    # The lists say where a step MIGHT act; the loop's own conditions still
    # decide. A bar too many costs a little time, a bar too few is a wrong
    # answer: a rule added to the loop needs its bars in here.
    # tests/test_events.py compares this with every_bar=True.
    flat_mask = np.zeros(n, dtype=bool)  # act on a flat book
    held_mask = force_close.copy()  # act on a position
    if funding is not None:
        held_mask |= funding["count"] > 0
    if accounts:
        flat_mask[n - 1] = True  # the last bar's conversion
        if params.fx_sweep == "monthly":
            flat_mask |= prepared.month_end
            held_mask |= prepared.month_end
    flat_bars, held_bars = np.flatnonzero(flat_mask), np.flatnonzero(held_mask)
    entry_signal_bars = np.flatnonzero(valid & ((z_short > entry_thr) | (z_long < -entry_thr)))
    entry_fill_bars = np.flatnonzero(entry_allowed | roll_block)
    exit_fill_bars = np.flatnonzero(close_allowed)
    exit_signal_bars: dict[tuple[int, float], np.ndarray] = {}

    def exit_signals(side: int, exit_z: float) -> np.ndarray:
        """The bars whose close would signal this position's exit."""
        if (side, exit_z) not in exit_signal_bars:
            thr = exit_z if params.ovn_exit_z is None else np.where(is_ovn, float(params.ovn_exit_z), exit_z)
            crossed = z_long < -thr if side < 0 else z_short > thr
            exit_signal_bars[side, exit_z] = np.flatnonzero(crossed & close_allowed & ~force_close)
        return exit_signal_bars[side, exit_z]

    def after(bars: np.ndarray, i: int) -> int:
        k = bars.searchsorted(i, side="right")
        return int(bars[k]) if k < len(bars) else n

    def expiry(signal_i: int) -> int:
        """The first bar past the delay budget of an order signalled at signal_i."""
        return int(ts_ns.searchsorted(ts_ns[signal_i] + max_delay_ns, side="right"))

    def next_event(i: int) -> int:
        """The next bar after i that can change anything in the present state; n when none can."""
        if every_bar:
            return i + 1
        if position is None:
            always = flat_bars
            if pending_entry is None:
                own = after(entry_signal_bars, i)
            else:
                own = min(after(entry_fill_bars, i), expiry(pending_entry["signal_i"]))
        else:
            always = held_bars
            if pending_exit is None:
                own = after(exit_signals(position["side"], position["exit_z"]), i)
            else:
                own = min(after(exit_fill_bars, i), expiry(pending_exit["signal_i"]))
        # at least one bar on: an order the loop kept past its expiry is
        # followed bar by bar rather than waited for at a bar already gone
        return max(i + 1, min(own, after(always, i)))

    def mark(a: int, b: int) -> None:
        """Equity on bars [a, b), over which cash and position stand still
        (entry costs are already in `realized`)."""
        tw_close, overseas_close, fx_close = (
            arrays[name][a:b] for name in ("tw_close_filled", "overseas_close", "fx_close")
        )
        eq = spec.capital_twd + realized
        if accounts:
            usd = fxa["usd"]
            if position is not None:
                eq = eq + (
                    (tw_close - position["tw_entry"])
                    * spec.multiplier
                    * position["contracts"]
                    * position["tw_dir"]
                )
                usd = usd + position["os_dir"] * position["qty"] * (
                    overseas_close - position["os_entry"]
                )
            eq = eq + usd * fx_close
        elif position is not None:
            eq = eq + (
                (
                    (tw_close - position["tw_entry"])
                    * spec.multiplier
                    * position["contracts"]
                    * position["tw_dir"]
                )
                + position["os_dir"] * position["qty"] * (
                    overseas_close * fx_close - position["os_entry"] * position["fx_entry"]
                )
            )
        equity[a:b] = eq

    i = next_event(-1)
    mark(0, i)
    while i < n:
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

        # 1. fill a pending exit at this bar's open, where exits are allowed --
        # however late this bar is: the first bar that may close a position
        # does. The delay budget counts only on a bar that may not. One that
        # finds the signal older than that drops it, and a condition still
        # true at the next bar that can act fires again.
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
            # An order signalled on the old contract dies at the roll (it is
            # counted with the delay cancellations); roll_block is all False
            # on a pair with no roll_breaks.
            if not delay_ok or roll_block[i]:
                pending_entry = None
                cancelled_delay += 1
            elif entry_allowed[i]:
                position = open_position(i, pending_entry["side"], pending_entry["signal_i"])
                if position is None:
                    cancelled_size += 1
                elif accounts:
                    # the overseas fee is paid from the USD account
                    c = position["entry_costs"]
                    realized -= c["crossing"] + c["taifex_fee"] + c["taifex_tax"]
                    fxa["usd"] -= c["overseas_fee"] / position["fx_entry"]
                    fxa["valued_in"] -= c["overseas_fee"]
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
            by_ovn = params.ovn_exit_z is not None and is_ovn[i]
            if by_ovn:
                exit_thr = float(params.ovn_exit_z)
            if (position["side"] < 0 and np.isfinite(zl) and zl < -exit_thr) or (
                position["side"] > 0 and np.isfinite(zs) and zs > exit_thr
            ):
                pending_exit = {"signal_i": i}
                if by_ovn:
                    position["exit_z_fired"] = exit_thr
                else:
                    position.pop("exit_z_fired", None)

        # 4. forced close at this bar's end
        if position is not None and force_close[i]:
            close_position(
                position,
                i,
                at_close=True,
                reason=(
                    "halt"
                    if force_is_halt[i]
                    else "roll"
                    if roll_close[i]
                    else ("session_end" if session_end[i] else "end_of_data")
                ),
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
            elif params.fx_sweep == "monthly" and prepared.month_end[i]:
                convert_home(i, fxa["usd"] - principal_usd)

        # 5. mark to market from here to the next bar that can matter
        next_i = next_event(i)
        mark(i, next_i)
        if accounts and next_i > i + 1:  # the bars skipped hold the cash step 4b left
            usd_low = min(usd_low, fxa["usd"])
            usd_high = max(usd_high, fxa["usd"])
        i = next_i

    trades_df = trades_table(trades, index)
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
    if spec.tw_lots is not None:
        summary["tw_lots"] = int(spec.tw_lots)
    if params.stats_source == "frame":
        summary["statistics"] = frame_stats_record(frame)
    if frame_book:
        record = frame_book_record(frame)
        summary["book"] = record
        summary["displacement_provenance"] = (
            "measured: the spread file's disp_sell / disp_buy, bar by bar and side by "
            f"side (median {record['median_disp_sell']:.5f} / {record['median_disp_buy']:.5f} "
            f"spread units, fingerprint {record['fingerprint']}); the registry's width is not read"
        )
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
    session_equity = equity[sharpe_sample_bars(spec, index, session_id)]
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
        "params": recorded_params(params),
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
    if spec.session_model == "us_rth_ovn":
        # An overnight bar marks the ADR at its quote mid, and that book is
        # sometimes absurdly wide (2026-03-09 08:45: 9.09 bid, 11.30 ask) --
        # the mark then moves equity by a move that never happened. The
        # drawdown over RTH bars alone is the one comparable with us_rth's.
        rth_equity = equity[~ovn_bars(index)]
        if len(rth_equity):
            rth_max = np.maximum.accumulate(rth_equity)
            summary["max_drawdown_rth"] = float(((rth_equity - rth_max) / rth_max).min())
    if spec.price_tiers:
        # Recorded only where a schedule is in force, so every summary that
        # predates the capability stays byte for byte.
        summary["tick_schedule"] = [
            {
                "price_floor": tier.price_floor,
                "tick_size_twd": tier.tick_size_twd,
                "displacement": tier.displacement,
                "displacement_ref_price": tier.displacement_ref_price,
            }
            for tier in spec.price_tiers
        ]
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


class Auditor:
    """Re-derives each trade's fills, costs and PnL from the input frame at the
    trade's own fill timestamps -- independently of the fields the run recorded
    and of the functions the run used.

    The previous system's validator re-derived fees from values the engine had
    recorded on the trade, so a run charging the wrong bar's displacement
    reproduced its own error and passed. This one looks the bars up fresh and
    writes every formula out again, a column at a time where the engine goes a
    fill at a time: nothing here calls fill_prices, fill_book or leg_costs, or
    reads a run's Prepared, so a mistake in one of them cannot be repeated by
    the check on it. Only the IBKR fee table (lib.ibkr_fees) is read by both.

    ``audit_trades`` checks one run. A sweep builds one Auditor and checks
    every run of it, so the frame's lookups are made once.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        spec: PairSpec,
        *,
        displacement_scale: float = 1.0,
        book_cost: str = "regime",
    ) -> None:
        self.spec = spec
        self.scale = displacement_scale
        self.index = pd.DatetimeIndex(frame["timestamp"])
        names = ("tw_open", "tw_close_filled", "overseas_open", "overseas_close", "fx_open", "fx_close")
        self.columns = {name: frame[name].to_numpy(dtype=float) for name in names}
        self.disp_base, self.disp_ref, self.tick_size = resolve_displacement(spec, frame)
        self.quote = overnight_quote(spec, frame)
        self.measured = frame_book_cost(frame, displacement_scale) if book_cost == "frame" else None

    def crossing_and_tick(
        self, i: np.ndarray, price: np.ndarray, selling: np.ndarray, contracts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The book each fill met: by date the fill bar's; by price the tier
        that holds the fill's own price (never the bar's close, which a fill
        at the open has not seen); as measured, the bar's width on the side
        it traded."""
        tiers = self.spec.price_tiers
        if tiers:
            tier = np.searchsorted([t.price_floor for t in tiers], price, side="right") - 1
            tick = np.array([t.tick_size_twd for t in tiers])[tier]
            percent = np.array([t.displacement * t.displacement_ref_price for t in tiers])[tier] / price
            if self.quote is not None:
                # an overnight bar: half the fill's own tick plus the bar's quote
                overnight = (50.0 * tick + self.quote[i]) / price
                percent = np.where(np.isfinite(self.quote[i]), overnight, percent)
        else:
            tick = self.tick_size[i]
            percent = self.disp_base[i] * self.disp_ref[i] / price
        percent = percent * self.scale
        if self.measured is not None:
            sell, buy = self.measured
            percent = np.where(selling, sell[i], buy[i])
        return contracts * self.spec.multiplier * price * percent / 100, tick

    def overseas_fee(
        self, notional: np.ndarray, qty: np.ndarray, price: np.ndarray, fx: np.ndarray, selling: np.ndarray
    ) -> np.ndarray:
        if self.spec.overseas_fee_model == "bps":
            return notional * self.spec.overseas_fee_bps / 10_000
        usd = [ibkr_adr_fee_usd(q, p, is_sell=bool(s)) for q, p, s in zip(qty, price, selling)]
        return np.array(usd) * fx

    def check(self, trades: pd.DataFrame) -> None:
        """Raise on the first field of the first trade that does not re-derive."""
        if trades.empty:
            return
        spec, col = self.spec, self.columns

        def same(name: str, expected: np.ndarray, tolerance: float) -> None:
            recorded = trades[name].to_numpy(dtype=float)
            # written so that a NaN on either side fails
            bad = np.flatnonzero(~(np.abs(expected - recorded) <= tolerance))
            if len(bad):
                t = bad[0]
                raise RuntimeError(
                    f"AUDIT: trade {t} {name} mismatch: recomputed {expected[t]}, "
                    f"run recorded {recorded[t]}"
                )

        entry_i = self.index.get_indexer(pd.DatetimeIndex(trades["entry_ts"]))
        exit_i = self.index.get_indexer(pd.DatetimeIndex(trades["exit_ts"]))
        if (entry_i < 0).any() or (exit_i < 0).any():
            raise RuntimeError("AUDIT: a trade is stamped at a minute the frame does not have")

        # Fill prices: the bar's open, except that a forced close takes the
        # close and a futures leg with no print of its own takes the last
        # known close.
        tw_open, tw_close = col["tw_open"], col["tw_close_filled"]
        at_open = (trades["exit_reason"] == "signal").to_numpy()
        entry_native = np.isfinite(tw_open[entry_i])
        exit_native = at_open & np.isfinite(tw_open[exit_i])
        tw_entry = np.where(entry_native, tw_open[entry_i], tw_close[entry_i])
        tw_exit = np.where(exit_native, tw_open[exit_i], tw_close[exit_i])
        os_entry, fx_entry = col["overseas_open"][entry_i], col["fx_open"][entry_i]
        os_exit = np.where(at_open, col["overseas_open"][exit_i], col["overseas_close"][exit_i])
        fx_exit = np.where(at_open, col["fx_open"][exit_i], col["fx_close"][exit_i])
        for name, expected in (
            ("tw_entry", tw_entry), ("tw_exit", tw_exit), ("os_entry", os_entry),
            ("os_exit", os_exit), ("fx_entry", fx_entry), ("fx_exit", fx_exit),
        ):
            same(name, expected, 1e-9)
        for name, native in (("tw_entry_basis", entry_native), ("tw_exit_basis", exit_native)):
            if (np.where(native, "open", "close") != trades[name].to_numpy()).any():
                raise RuntimeError(f"AUDIT: {name} mislabels a fill")

        # Size, from the registry's own terms.
        if spec.tw_lots is not None:
            contracts = np.full(len(trades), float(spec.tw_lots))
        else:
            contracts = np.round(spec.leg_notional_twd / (spec.multiplier * tw_entry))
        notional = contracts * spec.multiplier * tw_entry
        qty = notional / (os_entry * fx_entry)
        same("contracts", contracts, 0.0)
        same("entry_notional", notional, 1e-6)
        same("qty", qty, 1e-6)
        os_dir = np.where(trades["side"] == "short", -1, 1)  # short the spread = short overseas

        costs = np.zeros(len(trades))
        for leg, i, tw_price, os_price, fx, selling in (
            ("exit", exit_i, tw_exit, os_exit, fx_exit, os_dir > 0),
            ("entry", entry_i, tw_entry, os_entry, fx_entry, os_dir < 0),
        ):
            crossing, tick = self.crossing_and_tick(i, tw_price, selling, contracts)
            value = contracts * spec.multiplier * tw_price
            tax = np.round(tw_price * spec.multiplier * spec.taifex_tax_rate) * contracts
            for item, expected in (
                ("crossing", crossing),
                ("taifex_fee", spec.taifex_fee_twd * contracts),
                ("taifex_tax", tax),
                ("overseas", self.overseas_fee(value, qty, os_price, fx, selling)),
            ):
                same(f"{leg}_cost_{item}", expected, 1e-6)
                costs += expected
        tick_value = tick * spec.multiplier  # the tick in force at the entry FILL

        gross = -os_dir * (tw_exit - tw_entry) * spec.multiplier * contracts
        gross = gross + os_dir * qty * (os_exit * fx_exit - os_entry * fx_entry)
        if "fx_term_twd" in trades.columns:
            # Account-level FX, read off the run's own columns: those trades
            # value the USD leg's PnL at exit FX and leave the notional's FX out.
            fx_term = os_dir * qty * os_entry * (fx_exit - fx_entry)
            same("os_pnl_usd", os_dir * qty * (os_exit - os_entry), 1e-6)
            same("fx_term_twd", fx_term, 1e-6)
            gross = gross - fx_term
        same("gross_pnl", gross, 1e-6)

        # Funding. Whether it was charged is read off the run's own settlement
        # counts rather than passed in, so the audit cannot be pointed at the
        # wrong mode by a caller; the rates are re-read from the funding file.
        funding_paid = np.zeros(len(trades))
        if "funding_twd" in trades.columns:
            if trades["funding_settlements"].sum() > 0:
                table = load_funding(spec, self.index)
                per_unit = np.cumsum(table["rate"] * col["overseas_close"] * col["fx_close"])
                funding_paid = os_dir * qty * (per_unit[exit_i] - per_unit[entry_i])
                settled = np.cumsum(table["count"])
                same("funding_settlements", settled[exit_i] - settled[entry_i], 0.0)
            same("funding_twd", funding_paid, 1e-6)

        net = gross - costs - funding_paid
        same("net_pnl", net, 1e-6)
        same("tick_value_twd", tick_value, 1e-9)
        same("ticks", net / contracts / tick_value, 1e-9)


def audit_trades(
    frame: pd.DataFrame,
    spec: PairSpec,
    trades: pd.DataFrame,
    *,
    displacement_scale: float = 1.0,
    book_cost: str = "regime",
) -> None:
    """Check one run's trades; see Auditor."""
    if not trades.empty:
        Auditor(frame, spec, displacement_scale=displacement_scale, book_cost=book_cost).check(trades)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pair")
    parser.add_argument(
        "--profile",
        default=None,
        help="A named set of flags for the pair (lib/profiles.py), e.g. 'live': what "
        "the live system trades. Expanded before parsing; flags typed beside it win.",
    )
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
    parser.add_argument(
        "--session-flat",
        action="store_true",
        help="Close any open position at the end of every session (default: carry).",
    )
    parser.add_argument(
        "--ovn-exit-z",
        type=float,
        default=None,
        help="us_rth_ovn only: exit threshold for exit signals on overnight bars "
        "(default: the position's own; may be negative).",
    )
    parser.add_argument("--spread-file", type=Path, default=None)
    parser.add_argument(
        "--entry-sessions",
        choices=["all", "day", "night", "rth", "ovn"],
        default=None,
        help="Restrict which sessions may OPEN a position: day/night on taifex_grid "
        "pairs, rth/ovn on us_rth_ovn.",
    )
    parser.add_argument(
        "--exit-sessions",
        choices=["all", "night", "rth"],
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
        "--book-cost",
        choices=list(BOOK_COSTS),
        default="regime",
        help="'regime' (default): the pair's one width for both sides. 'frame': the "
        "spread file's measured disp_sell / disp_buy columns, bar by bar.",
    )
    parser.add_argument(
        "--sigma-ddof",
        type=int,
        choices=[0, 1],
        default=1,
        help="Degrees of freedom of the level sigma: 1 sample (default), 0 population "
        "(the live indicator's).",
    )
    parser.add_argument(
        "--no-hole-guard",
        dest="hole_guard",
        action="store_false",
        help="Do not invalidate bars whose statistics reach across a data hole "
        "(the live system has no such rule).",
    )
    parser.add_argument(
        "--stats-source",
        choices=list(STATS_SOURCES),
        default="rolling",
        help="'rolling' (default): mean and sigma computed from the spread. 'frame': "
        "read from the spread file's stat_mean / stat_std columns.",
    )
    parser.add_argument(
        "--tw-lots",
        type=int,
        default=None,
        help="Size every position at this many TW contracts instead of by leg notional.",
    )
    parser.add_argument(
        "--overseas-fee-bps",
        type=float,
        default=None,
        help="Override the registry's taker rate for a 'bps' overseas leg.",
    )
    parser.add_argument("--tag", default=None, help="Run directory name under data/runs/")
    return parser.parse_args(argv)


def params_from_args(args: argparse.Namespace) -> Params:
    """The Params a command line asks for. Apart from main(), reproduce.py's
    self-test uses it to prove a recorded run parses back to itself."""
    return Params(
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
        ovn_exit_z=args.ovn_exit_z,
        session_flat=args.session_flat,
        book_cost=args.book_cost,
        sigma_ddof=args.sigma_ddof,
        hole_guard=args.hole_guard,
        stats_source=args.stats_source,
    )


def spec_from_args(args: argparse.Namespace, spec: PairSpec | None = None) -> PairSpec:
    """The registry entry with the command line's overrides applied."""
    spec = get_pair(args.pair) if spec is None else spec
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
    if args.tw_lots is not None:
        if args.tw_lots < 1:
            raise SystemExit("--tw-lots must be at least 1")
        spec = replace(spec, tw_lots=args.tw_lots)
    if args.overseas_fee_bps is not None:
        if spec.overseas_fee_model != "bps":
            raise SystemExit("--overseas-fee-bps applies to a 'bps' overseas leg only")
        if args.overseas_fee_bps < 0:
            raise SystemExit("--overseas-fee-bps must not be negative")
        spec = replace(spec, overseas_fee_bps=args.overseas_fee_bps)
    return spec


def stamp_overrides(summary: dict, args: argparse.Namespace) -> None:
    """What the command line overrode that neither Params nor the summary's
    pair fields hold. Recorded only when given, so reproduce.py can pass it
    back and every run that predates a flag keeps its summary byte for byte."""
    if args.weekend_close:
        summary["weekend_close"] = args.weekend_close
    if args.overseas_fee_bps is not None:
        summary["overseas_fee_bps"] = args.overseas_fee_bps
    if args.spread_file:
        spread_file = Path(args.spread_file).resolve()
        try:
            summary["spread_file"] = spread_file.relative_to(paths.REPO_ROOT).as_posix()
        except ValueError:
            summary["spread_file"] = spread_file.as_posix()


def run_from_args(args: argparse.Namespace, load=load_spread_frame) -> tuple[dict, PairSpec, Params]:
    """The run a command line asks for, audited, its overrides stamped on the
    summary: all that main does short of printing and writing."""
    spec, params = spec_from_args(args), params_from_args(args)
    frame = load(args.spread_file or paths.feature(spec.name, "spread_1m"), spec)
    result = run_backtest(frame, spec, params)
    audit_trades(
        frame,
        spec,
        result["trades"],
        displacement_scale=params.displacement_scale,
        book_cost=params.book_cost,
    )
    audit_fx_ledger(result, spec)
    stamp_overrides(result["summary"], args)
    return result, spec, params


def on_disk(table: pd.DataFrame) -> pd.DataFrame:
    """A copy with its timestamps in the project's on-disk form."""
    out = table.copy()
    for column in out.columns:
        if out[column].dtype.kind == "M":
            out[column] = format_taipei(out[column])
    return out


def record_files(result: dict) -> dict[str, str]:
    """The run's tracked files as text, by name. main writes them;
    reproduce.py --check compares them with the ones already there."""
    return {
        "trades.csv": on_disk(result["trades"]).to_csv(index=False, lineterminator="\n"),
        "summary.json": json.dumps(result["summary"], indent=2, default=str),
    }


def main(argv: list[str]) -> int:
    from lib.profiles import expand_profile

    argv, profile = expand_profile(argv)
    if profile is not None:
        print("profile ->", " ".join(argv))
        for gap in profile.not_emulated:
            print("  not emulated:", gap)
    args = parse_args(argv)
    if args.self_test:
        sys.path.insert(0, str(paths.REPO_ROOT / "tests"))
        import run

        return run.main(["engine", "-v"])
    if not (args.pair and args.window and args.entry_z is not None and args.exit_z is not None):
        raise SystemExit("--pair, --window, --entry-z and --exit-z are required")

    result, spec, params = run_from_args(args)
    print("independent trade audit passed")
    if params.fx_accounts:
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
        + (f"_in{spec.entry_sessions}" if spec.entry_sessions in ("rth", "ovn") else "")
        + ("_outrth" if spec.exit_sessions == "rth" else "")
        + (f"_ox{params.ovn_exit_z:g}" if params.ovn_exit_z is not None else "")
        + ("_flat" if params.session_flat else "")
        + (f"_fee{args.overseas_fee}" if args.overseas_fee else "")
        + (f"_fee{args.overseas_fee_bps:g}bps" if args.overseas_fee_bps is not None else "")
        + (
            f"_disp{params.displacement_scale:g}"
            if params.displacement_scale != 1.0
            else ""
        )
        + params.fx_label()
        # a measured book is named by its fingerprint: two measurements of
        # one pair must not write to the same directory
        + (f"_book{summary['book']['fingerprint']}" if "book" in summary else "")
        + ("_ddof0" if params.sigma_ddof == 0 else "")
        + ("_nohole" if not params.hole_guard else "")
        + (f"_stats{summary['statistics']['fingerprint']}" if "statistics" in summary else "")
        + (f"_lots{spec.tw_lots}" if spec.tw_lots is not None else "")
    )
    out_dir = paths.run_dir(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in record_files(result).items():
        (out_dir / name).write_text(text, encoding="utf-8")
    on_disk(result["equity"]).to_csv(out_dir / "equity.csv", index=False)
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
