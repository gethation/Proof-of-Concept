"""The backtest engine: executable-price mean reversion on a pair spread.

    python scripts/backtest/engine.py --pair qff_tsm --window 1950 --entry-z 2 --exit-z 0.25
    python tests/run.py                              # the checks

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

The gate is compute_signals here, the charge fill_book and leg_costs in
backtest/book.py; both read resolve_displacement, and the audit after every
run charges the width again by formulas of its own.

The settings are declared in backtest/params.py, the command line in
backtest/cli.py, the clocks and masks in lib/sessions.py, the audit in
backtest/audit.py.

Other rules carried from the measured system (see docs and lib.pairs):

* Signal at a bar's close, fill at the next tradable bar's open. If a leg has
  no native open at the fill bar, the fill is taken at the forward-filled
  close and **labelled** ``close`` -- never silently substituted.
* An entry that cannot fill within ``max_entry_delay_minutes`` is cancelled.
* Rolling windows count bars, not time: a window reaching across a session
  that was held and is missing from the data is invalid and takes no entries.
  A market that was shut leaves nothing missing.
* The z-score's sigma is one of two estimators (``Params.sigma_kind``,
  ``sigma_window``); its mean is always the rolling mean over ``window``.
* Session masks are derived from lib.pairs, not read from data files.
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
* A perpetual that goes ex-dividend (``PairSpec.ex_events``) drops by the
  dividend while the TW leg stands still. The dividend is settled as a funding
  and charged as one. With ``Params.ex_settle_minutes`` the statistics move to
  the new base with it: the bars from before the event count with their fair
  times ``1 + rate``, and entries wait that many minutes. None by default. The
  live system does the same (Project Lux, core/ex_dividend.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.audit import audit_fx_ledger, audit_trades  # noqa: E402
from backtest.book import (  # noqa: E402
    ExDividend,
    ex_dividends,
    fill_book,
    fill_prices,
    frame_book_cost,
    frame_book_record,
    leg_costs,
    load_funding,
    overnight_quote,
    resolve_displacement,
)
from backtest.cli import overrides_tag, params_from_args, parse_args, spec_from_args, stamp_overrides  # noqa: E402
from backtest.params import (  # noqa: E402
    BOOK_COSTS,
    FILL_ATS,
    FX_ACCOUNTINGS,
    SIGMA_KINDS,
    STATS_SOURCES,
    Params,
    recorded_params,
)
from lib import paths  # noqa: E402
from lib.pairs import PairSpec  # noqa: E402
from lib.sessions import (  # noqa: E402
    DAY_START_MINUTE,
    asi8_ns,
    build_masks,
    ovn_bars,
    roll_bars,
    sharpe_sample_bars,
    taifex_night_bars,
)
from lib.timeutil import format_taipei, read_taipei  # noqa: E402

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
    "sessions_missed",
    "tw_contract",
]
NON_NULL_COLUMNS = [
    "tw_close_filled",
    "overseas_open",
    "overseas_close",
    "fx_open",
    "fx_close",
    "spread",
    "sessions_missed",
    "tw_contract",
]


FRAME_STATS_COLUMNS = ("stat_mean", "stat_std")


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

    Refuses the amount set without ``fx_accounting="accounts"``: it would do
    nothing, and a run that silently ignores its own flags reports numbers
    for a book nobody asked about.
    """
    if params.fx_accounting not in FX_ACCOUNTINGS:
        raise ValueError(f"Unknown fx_accounting {params.fx_accounting!r}; expected {FX_ACCOUNTINGS}")
    if not params.fx_accounts:
        if params.usd_capital_twd is not None:
            raise ValueError("usd_capital_twd only applies with fx_accounting='accounts'")
        return None
    capital = spec.leg_notional_twd if params.usd_capital_twd is None else float(params.usd_capital_twd)
    if not 0.0 <= capital <= spec.capital_twd:
        raise ValueError(
            f"usd_capital_twd {capital:,.0f} must lie in [0, capital {spec.capital_twd:,.0f}]"
        )
    return capital


# --------------------------------------------------------------------------
# input loading
# --------------------------------------------------------------------------


def load_spread_frame(path: Path, spec: PairSpec) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Spread file does not exist: {path}")
    frame = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise RuntimeError(
            f"{path} is missing columns: {sorted(missing)}. "
            f"Rebuild it with scripts/features/spread.py --pair {spec.name}"
        )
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


def entry_thresholds(params: Params, spec: PairSpec, is_night: np.ndarray) -> np.ndarray:
    """The per-bar entry threshold: entry_z, and the night rule on TAIFEX night bars."""
    if params.session_specific and spec.session_model != "taifex_grid":
        raise RuntimeError(
            "night_entry_z / night_exit_z refer to the TAIFEX clock, which has "
            f"no overlap with the {spec.session_model} trading window"
        )
    thr = np.full(len(is_night), float(params.entry_z))
    if params.night_entry_z is not None:
        thr[is_night] = float(params.night_entry_z)
    return thr


# --------------------------------------------------------------------------
# signals
# --------------------------------------------------------------------------


def signal_stats(spread: np.ndarray, params: Params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, sigma, first_used) per bar for the configured estimators.

    All causal: bar i uses bars <= i. ``first_used[i]`` is the earliest bar
    the two statistics at bar i reach back to, or -1 while they are not yet
    defined; the hole rule in compute_signals invalidates any bar whose reach
    straddles a data hole. A dev_ewm sigma at bar i is built from deviations
    whose own means reach further back, so its reach is the mean's reach at
    bar ``i - sigma_window + 1``.
    """
    n = len(spread)
    w = params.window
    sw = params.sigma_bars
    if params.sigma_kind not in SIGMA_KINDS:
        raise ValueError(f"sigma_kind must be one of {SIGMA_KINDS}, got {params.sigma_kind!r}")
    if sw < 2:
        raise ValueError("sigma_window must be at least 2 bars")
    if sw > n:
        raise ValueError(f"sigma_window {sw} exceeds {n} available bars")
    if params.sigma_ddof not in (0, 1):
        raise ValueError("sigma_ddof must be 0 (population) or 1 (sample)")
    if params.sigma_ddof != 1 and params.sigma_kind != "sma":
        raise ValueError(
            "sigma_ddof applies to the level sigma (sigma_kind='sma'); a deviation "
            "RMS has no degrees of freedom to choose"
        )

    series = pd.Series(spread)
    mean = series.rolling(w, min_periods=w).mean().to_numpy()
    if params.sigma_kind == "sma":
        sigma = series.rolling(sw, min_periods=sw).std(ddof=params.sigma_ddof).to_numpy()
        reach = max(w, sw)
    else:
        deviation2 = pd.Series((spread - mean) ** 2)
        sigma = np.sqrt(deviation2.ewm(span=sw, min_periods=sw, adjust=True).mean().to_numpy())
        reach = w + sw - 1
    return mean, sigma, np.maximum(np.arange(n) - reach + 1, -1)


def ex_dividend_stats(
    frame: pd.DataFrame, params: Params, index: pd.DatetimeIndex, events: list[ExDividend], stats: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``stats`` with every bar after an ex-dividend reading a window that is on
    the base after it.

    The first bar at or after the event is still judged on the old base: the
    dividend is settled during that minute, and the live system rescales once
    the bar is done. Each later bar's window holds the earlier bars with their
    fair times ``1 + rate``; no bar's own spread is changed.
    """
    tw = frame["tw_close_filled"].to_numpy(dtype=float)
    fair = frame["fair"].to_numpy(dtype=float).copy()
    spread = frame["spread"].to_numpy(dtype=float).copy()
    kept = [values.copy() for values in stats]
    for event in events:
        if event.rate is None:
            continue
        cut = int(index.searchsorted(event.at, side="left"))
        fair[:cut] *= 1.0 + event.rate
        spread[:cut] = (fair[:cut] - tw[:cut]) / (fair[:cut] + tw[:cut]) * 200
        for values, rebased in zip(kept, signal_stats(spread, params)):
            values[cut + 1 :] = rebased[cut + 1 :]
    return tuple(kept)


def ex_dividend_block(
    index: pd.DatetimeIndex, first_used: np.ndarray, events: list[ExDividend], settle_minutes: float
) -> np.ndarray:
    """Bars that take no entry signal around an ex-dividend.

    From the event day's 08:45 open -- the venue takes no opening order just
    before the event -- until ``settle_minutes`` after it. An event with no
    dividend settled blocks until the bars from before it have left the
    statistics: a reserved date looks the same as a dividend listed late.
    """
    blocked = np.zeros(len(index), dtype=bool)
    oldest = index[np.maximum(first_used, 0)]
    for event in events:
        day_open = event.at.normalize() + pd.Timedelta(minutes=DAY_START_MINUTE)
        bars = np.asarray((index >= day_open) & (oldest < event.at))
        if event.rate is not None:
            bars &= np.asarray(index < event.at + pd.Timedelta(minutes=settle_minutes))
        blocked |= bars
    return blocked


# Params fields compute_signals does not read. Prepared.signals is keyed on every
# other field, so a new knob is part of the key until it is listed here:
# forgetting to list one costs time, never a stale signal.
NOT_IN_SIGNALS = frozenset(
    {
        "entry_z", "exit_z", "night_entry_z", "night_exit_z", "funding", "fx_accounting", "usd_capital_twd",
        "fill_at",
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
        self._funding: dict[str, dict] = {}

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
        can_close = ~self.frame["tw_was_filled"].to_numpy(dtype=bool) & self.masks[2]
        return self._shared(roll_bars(can_close, self.frame["tw_contract"]))

    @cached_property
    def sharpe_sample(self) -> np.ndarray:
        """The bars ``sharpe_daily`` samples equity on: one a trading day."""
        return np.flatnonzero(sharpe_sample_bars(self.spec, self.index, self.masks[0]))

    @cached_property
    def is_night(self) -> np.ndarray:
        if self.spec.session_model != "taifex_grid":
            return np.zeros(len(self.frame), dtype=bool)
        return taifex_night_bars(self.index, self.spec.night_start_minute)

    @cached_property
    def is_ovn(self) -> np.ndarray:
        if self.spec.session_model != "us_rth_ovn":
            return np.zeros(len(self.frame), dtype=bool)
        return ovn_bars(self.index)

    @cached_property
    def book(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return resolve_displacement(self.spec, self.frame)

    @cached_property
    def ovn_quote(self) -> np.ndarray | None:
        return overnight_quote(self.spec, self.frame)

    @cached_property
    def holes_before(self) -> np.ndarray:
        """Per bar, the sessions the markets held and the frame lacks up to
        it, as features/spread.py counted them. Not a gap's length: a long
        weekend and a holiday are gaps with nothing missing, and one lost
        Wednesday is missing with no gap longer than any weekend."""
        return np.cumsum(self.column("sessions_missed"))

    def funding(self, fill_at: str) -> dict:
        """Which bar books a settlement depends on where in a bar orders fill."""
        if fill_at not in self._funding:
            self._funding[fill_at] = load_funding(self.spec, self.index, fill_at)
        return self._funding[fill_at]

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
    events: list[ExDividend] = []
    if params.ex_settle_minutes is not None:
        if not np.isfinite(params.ex_settle_minutes) or params.ex_settle_minutes < 0:
            raise ValueError("ex_settle_minutes must be finite and >= 0")
        if params.stats_source == "frame":
            raise ValueError(
                "ex_settle_minutes rebuilds this engine's own statistics; stats_source='frame' reads somebody else's"
            )
        if not spec.ex_events:
            raise ValueError(f"ex_settle_minutes: {spec.name} lists no ex-dividend (ex_events)")
        events = ex_dividends(spec, index)
    spans_hole = ex_blocked = np.zeros(n, dtype=bool)
    if params.stats_source == "frame":
        # Statistics somebody else kept. Their reach is not known here, so the
        # hole rule has nothing to test; a bar with no statistic has no finite
        # z and is invalid below.
        mean, std = frame_stats(frame)
    else:
        mean, std, first_used = signal_stats(spread, params)
        if events:
            mean, std, first_used = ex_dividend_stats(frame, params, index, events, (mean, std, first_used))
            ex_blocked = ex_dividend_block(index, first_used, events, params.ex_settle_minutes)
        defined = first_used >= 0
        if not defined.any():
            raise ValueError(f"the estimators' footprint exceeds the {n} available bars")
        if params.hole_guard:
            # A rolling window counts bars, not time. One that straddles a
            # session the data lacks leaves out prices that were there to be
            # seen, so it is invalid for entries (the live system trades on).
            # The statistics at bar i cover rows [first_used[i], i]; the holes
            # inside are the ones counted at i and not yet at first_used.
            holes = prepared.holes_before
            spans_hole = np.zeros(n, dtype=bool)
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
        np.isfinite(z) & np.isfinite(gap_short) & np.isfinite(gap_long) & (std > 0) & ~spans_hole & ~ex_blocked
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
        "ex_dividends": events,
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
    if params.fill_at not in FILL_ATS:
        raise ValueError(f"Unknown fill_at {params.fill_at!r}; expected {FILL_ATS}")
    if params.ex_settle_minutes is not None and not params.funding:
        raise ValueError(
            "ex_settle_minutes needs funding: the dividend is paid as one, and the price drop "
            "without it is a profit or a loss nobody made"
        )
    sig = prepared.signals(params)
    index = prepared.index
    n = len(frame)
    session_id, entry_allowed, close_allowed, force_close, force_is_halt = prepared.masks
    # Contract rolls: flat on the old contract's last print, nothing opened
    # from there to the break (a pending entry is cancelled on a blocked bar
    # and no signal is taken on one, below).
    roll_close, roll_block = prepared.roll
    force_close = force_close | roll_close

    arrays = prepared.arrays
    ts_ns = prepared.ts_ns
    max_delay_ns = int(spec.max_entry_delay_minutes * 60 * 1e9)
    z_short, z_long, valid = sig["z_short"], sig["z_long"], sig["valid"]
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

    # Session-specific thresholds: the entry threshold is per bar;
    # the exit threshold is resolved once, at open, from the SIGNAL bar's
    # session. The night mask is always real on the TAIFEX clock (it labels
    # every trade's entry_session); only the thresholds depend on the params.
    is_night, is_ovn = prepared.is_night, prepared.is_ovn
    entry_thr = entry_thresholds(params, spec, is_night)
    if params.funding and spec.funding_bars is None:
        raise RuntimeError(
            f"--funding was asked for but {spec.name} declares no funding series. "
            "Its overseas leg is not a perpetual, or the registry is incomplete."
        )
    funding = prepared.funding(params.fill_at) if params.funding else None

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
    # principal at its conversion); the last bar brings the balance home. The
    # gap between the two is the FX revaluation no trade owns.
    usd_capital_twd = resolve_usd_capital(spec, params)
    accounts = usd_capital_twd is not None
    fxa: dict = {}
    if accounts:
        fx_start = float(arrays["fx_open"][0])
        principal_usd = usd_capital_twd / fx_start
        fxa = {"usd": principal_usd, "valued_in": usd_capital_twd, "twd_out": 0.0}
        realized = -usd_capital_twd
        usd_low = usd_high = principal_usd

    def open_position(i: int, side: int, signal_i: int, *, at_close: bool = False) -> dict | None:
        tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i, at_close=at_close)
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

    def book_entry(pos: dict | None) -> None:
        """Entry costs hit the ledger at the entry fill; None is an order too small to size."""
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

    def close_position(
        pos: dict,
        i: int,
        *,
        at_close: bool,
        reason: str,
        exit_signal_i: int | None,
    ) -> None:
        nonlocal realized
        tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i, at_close=at_close)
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
        if spec.session_model == "us_rth_ovn":
            # recorded only on this model, so every other run's trades.csv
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
    flat_bars, held_bars = np.flatnonzero(flat_mask), np.flatnonzero(held_mask)
    entry_signal_bars = np.flatnonzero(valid & ((z_short > entry_thr) | (z_long < -entry_thr)))
    entry_fill_bars = np.flatnonzero(entry_allowed | roll_block)
    exit_fill_bars = np.flatnonzero(close_allowed)
    exit_signal_bars: dict[tuple[int, float], np.ndarray] = {}

    def exit_signals(side: int, exit_z: float) -> np.ndarray:
        """The bars whose close would signal this position's exit."""
        if (side, exit_z) not in exit_signal_bars:
            crossed = z_long < -exit_z if side < 0 else z_short > exit_z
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
            if funding["dividend"][i]:
                before = arrays["overseas_close"][funding["dividend_mark"][i]]
                paid += (
                    position["os_dir"] * float(funding["dividend"][i]) * position["qty"] * before
                    * arrays["fx_close"][i]
                )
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
            # counted with the delay cancellations).
            if not delay_ok or roll_block[i]:
                pending_entry = None
                cancelled_delay += 1
            elif entry_allowed[i]:
                position = open_position(i, pending_entry["side"], pending_entry["signal_i"])
                book_entry(position)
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
            if (position["side"] < 0 and np.isfinite(zl) and zl < -exit_thr) or (
                position["side"] > 0 and np.isfinite(zs) and zs > exit_thr
            ):
                pending_exit = {"signal_i": i}

        # 3b. fill_at="signal": the order goes out on the bar that gave it and
        # fills at its close. A bar that may not open a position sends none, and
        # neither does one that closes everything at its end.
        if params.fill_at == "signal":
            if pending_exit is not None:
                close_position(position, i, at_close=True, reason="signal", exit_signal_i=i)
                position = pending_exit = None
            elif pending_entry is not None:
                if entry_allowed[i] and not force_close[i]:
                    position = open_position(i, pending_entry["side"], i, at_close=True)
                    book_entry(position)
                pending_entry = None

        # 4. forced close at this bar's end
        if position is not None and force_close[i]:
            close_position(
                position,
                i,
                at_close=True,
                reason="halt" if force_is_halt[i] else "roll" if roll_close[i] else "end_of_data",
                exit_signal_i=None,
            )
            position = None
            pending_exit = None

        # 4b. accounts mode: the USD account comes home at the last bar's FX
        # close; the forced close above has already left the book flat.
        if accounts:
            usd_low = min(usd_low, fxa["usd"])  # cash held, before it goes home
            usd_high = max(usd_high, fxa["usd"])
            if i == n - 1:
                fxa["twd_out"] = fxa["usd"] * float(arrays["fx_close"][i])
                realized += fxa["twd_out"]
                fxa["usd"] = 0.0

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
        prepared.sharpe_sample,
        spec,
        params,
        cancelled_delay,
        cancelled_size,
        cancelled_exits,
    )
    if spec.tw_lots is not None:
        summary["tw_lots"] = int(spec.tw_lots)
    if funding is not None:
        # a settlement the file does not hold was charged as zero
        early = int((trades_df["entry_ts"] < funding["first"]).sum()) if len(trades_df) else 0
        summary["funding_file"] = {
            "first": str(funding["first"]), "last": str(funding["last"]), "trades_opened_before_first": early,
        }
    if params.stats_source == "frame":
        summary["statistics"] = frame_stats_record(frame)
    if params.ex_settle_minutes is not None:
        summary["ex_dividends"] = [{"at": str(event.at), "rate": event.rate} for event in sig["ex_dividends"]]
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
            # account PnL = trade net + revaluation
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


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------


def sharpe_ratio(returns: np.ndarray) -> float:
    """Annualised Sharpe of one return per trading day."""
    if len(returns) < 2 or not returns.std(ddof=1) > 0:
        return float("nan")
    return float(returns.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def summarise(
    trades: pd.DataFrame,
    equity: np.ndarray,
    index: pd.DatetimeIndex,
    session_id: np.ndarray,
    sample: np.ndarray,
    spec: PairSpec,
    params: Params,
    cancelled_delay: int,
    cancelled_size: int,
    cancelled_exits: int = 0,
) -> dict:
    n_trades = len(trades)
    daily = equity[sample]
    sharpe = sharpe_ratio(np.diff(daily) / daily[:-1])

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
    if n_trades == 0:
        summary.update(
            {
                "net_pnl_twd": 0.0,
                "period_return": 0.0,
                "sharpe_daily": sharpe,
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
            "sharpe_daily": sharpe,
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
# CLI
# --------------------------------------------------------------------------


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
        fill_at=params.fill_at,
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
    """The run's tracked files as text, by name. write_run writes them;
    reproduce.py compares them with the ones already there."""
    return {
        "trades.csv": on_disk(result["trades"]).to_csv(index=False, lineterminator="\n"),
        "summary.json": json.dumps(result["summary"], indent=2, default=str),
    }


def settings_tag(args: argparse.Namespace, params: Params, summary: dict) -> str:
    """Everything asked of a run besides the pair and the cell, as a name
    suffix. A measured book and somebody else's statistics are named by their
    fingerprints, so two measurements of one pair cannot share a directory."""
    out = params.knobs_tag() + overrides_tag(args)
    for prefix, block in (("book", "book"), ("stats", "statistics")):
        if block in summary:
            out += f"_{prefix}{summary[block]['fingerprint']}"
    return out


def write_run(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in record_files(result).items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    on_disk(result["equity"]).to_csv(out_dir / "equity.csv", index=False, lineterminator="\n")


def main(argv: list[str]) -> int:
    from lib.profiles import expand_profile

    argv, profile = expand_profile(argv)
    if profile is not None:
        print("profile ->", " ".join(argv))
        for gap in profile.not_emulated:
            print("  not emulated:", gap)
    args = parse_args(argv, __doc__.splitlines()[0])
    if not (args.pair and args.window and args.entry_z is not None and args.exit_z is not None):
        raise SystemExit("--pair, --window, --entry-z and --exit-z are required")

    result, spec, params = run_from_args(args)
    print("independent trade audit passed")
    if params.fx_accounts:
        print("FX account ledger closes")
    print(json.dumps(result["summary"], indent=2, default=str))
    name = f"{spec.name}_{params.cell_tag()}" + settings_tag(args, params, result["summary"])
    out_dir = paths.run_dir(args.tag or name)
    write_run(result, out_dir)
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
