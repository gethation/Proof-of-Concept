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
* When the overseas perpetual goes ex-dividend (``PairSpec.ex_events``) its
  price drops by the dividend and the TW leg does not move: the spread is on a
  new base, and a rolling mean takes its whole window to walk there. With
  ``Params.ex_settle_minutes`` the bars from before the event are put on the
  new base for the statistics -- their fair times ``1 + rate``, the rate being
  the special funding the venue settled -- and entries wait that many minutes.
  None by default, the engine as it was. The live system does the same
  (Project Lux, core/ex_dividend.py).
* An order fills at the next bar's open. ``Params.fill_at="signal"`` fills it at
  the close of the bar that gave it, on that bar's own book, which is how the
  live system's dry-run fills. It is for comparing with that record: on a
  history of last trades the close is not a quote anybody could still take, so
  a study's own result stays on the next open and on later delays.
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
from lib.pairs import PairSpec, PriceTier, Regime, get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ, format_taipei, parse_taipei  # noqa: E402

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
    # Put the statistics on the base after an ex-dividend, and take entries
    # again this many minutes after it (see the module docstring). None: the
    # window averages across the drop, as this engine always did. Needs
    # ``funding``: the drop in the perp's price is paid back by the special
    # funding, and a run that books one without the other books a profit or a
    # loss of the whole dividend that nobody made.
    ex_settle_minutes: float | None = None
    # When an order fills. "next_open" (the default, the engine bit for bit):
    # at the open of the next bar that can take it. "signal": at the close of
    # the bar that gave the signal, on that bar's own book -- the live system
    # decides on the quotes of a minute's last second and sends the order one to
    # three seconds later, so the next bar's open is a price it does not wait
    # for. Nothing is seen that the decision had not seen: the fill is at the
    # same quotes the signal was judged on, crossed.
    fill_at: str = "next_open"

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
FILL_ATS = ("next_open", "signal")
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
    if params.ex_settle_minutes is not None:
        out["ex_settle_minutes"] = params.ex_settle_minutes
    if params.fill_at != "next_open":
        out["fill_at"] = params.fill_at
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


def taifex_session_keys(
    index: pd.DatetimeIndex, night_start: int = NIGHT_START_MINUTE
) -> np.ndarray:
    """Session key per bar: the session's start date + day/night half."""
    minute = index.hour * 60 + index.minute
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
    minute = np.asarray(index.hour) * 60 + np.asarray(index.minute)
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
    minute = np.asarray(index.hour) * 60 + np.asarray(index.minute)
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
        after_close = ovn & (
            (np.asarray(index.hour) * 60 + np.asarray(index.minute)) >= DAY_END_MINUTE
        )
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
        minute = index.hour * 60 + index.minute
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


def ex_dividend_stats(
    frame: pd.DataFrame, spec: PairSpec, params: Params, events: list[ExDividend], stats: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``stats`` with every bar after an ex-dividend reading a window that is on
    the base after it.

    The first bar at or after the event is still judged on the old base: the
    dividend is settled during that minute, and the live system rescales once
    the bar is done. Each later bar's window holds the earlier bars with their
    fair times ``1 + rate``; no bar's own spread is changed.
    """
    index = pd.DatetimeIndex(frame["timestamp"])
    tw = frame["tw_close_filled"].to_numpy(dtype=float)
    fair = frame["fair"].to_numpy(dtype=float).copy()
    spread = frame["spread"].to_numpy(dtype=float).copy()
    mean, std, first_used = (values.copy() for values in stats)
    for event in events:
        if event.rate is None:
            continue
        cut = int(index.searchsorted(event.at, side="left"))
        fair[:cut] *= 1.0 + event.rate
        spread[:cut] = (fair[:cut] - tw[:cut]) / (fair[:cut] + tw[:cut]) * 200
        later = slice(cut + 1, None)
        for kept, rebased in zip((mean, std, first_used), signal_stats(spread, index, spec, params)):
            kept[later] = rebased[later]
    return mean, std, first_used


def ex_dividend_block(
    index: pd.DatetimeIndex,
    first_used: np.ndarray,
    events: list[ExDividend],
    settle_minutes: float,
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


def compute_signals(frame: pd.DataFrame, spec: PairSpec, params: Params) -> dict:
    index = pd.DatetimeIndex(frame["timestamp"])
    spread = frame["spread"].to_numpy(dtype=float)
    tw_close_filled = frame["tw_close_filled"].to_numpy(dtype=float)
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
    events: list[ExDividend] = []
    if params.ex_settle_minutes is not None:
        settle = float(params.ex_settle_minutes)
        if not np.isfinite(settle) or settle < 0:
            raise ValueError("ex_settle_minutes must be finite and >= 0")
        if frame_statistics:
            raise ValueError(
                "ex_settle_minutes rebuilds this engine's own statistics; "
                "stats_source='frame' reads somebody else's"
            )
        if not spec.ex_events:
            raise ValueError(f"ex_settle_minutes: {spec.name} lists no ex-dividend (ex_events)")
        if not params.funding:
            raise ValueError(
                "ex_settle_minutes needs funding: the dividend is paid as one, and the "
                "price drop without it is a profit or a loss nobody made"
            )
        events = ex_dividends(spec, index)
        mean, std, first_used = ex_dividend_stats(
            frame, spec, params, events, (mean, std, first_used)
        )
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
    if not params.hole_guard:
        spans_hole[:] = False  # the live system's window counts bars, not time

    with np.errstate(invalid="ignore", divide="ignore"):
        z = (spread - mean) / std

    disp_base, disp_ref, tick_size = resolve_displacement(spec, frame)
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
    if events:
        valid &= ~ex_dividend_block(index, first_used, events, settle)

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
        "ovn_quote": overnight_quote(spec, frame),
        "ex_dividends": events,
    }


# --------------------------------------------------------------------------
# fills and costs
# --------------------------------------------------------------------------


def read_funding(spec: PairSpec) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """(settlement times, rates) of the pair's funding file, checked."""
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
    return stamps, rates


@dataclass(frozen=True)
class ExDividend:
    """One of the pair's ``ex_events`` inside the bars, and what was settled."""

    at: pd.Timestamp
    rate: float | None  # what the price lost, a negative fraction; None: no dividend
    settlement: int | None  # its row in the funding file


def ex_dividends(spec: PairSpec, index: pd.DatetimeIndex) -> list[ExDividend]:
    """The pair's ex-dividends that fall inside ``index``, oldest first.

    The dividend is the lowest rate settled in the event's minute, where it is
    past the ordinary cap or is one of two (the venue goes over to hourly
    funding before the event, so the hour's own settles beside it: -0.0679% and
    -9.1649% on 2026-12-15). One ordinary rate alone means none was paid.

    Refused rather than guessed: a funding file that ends before the event, and
    a rate past the ordinary cap at a time the registry does not list.
    """
    if spec.funding_bars is None:
        return []
    stamps, rates = read_funding(spec)
    minutes = stamps.floor("min")
    listed = [parse_taipei(text) for text in spec.ex_events]
    if spec.ordinary_funding_cap is not None:
        stray = (rates < -spec.ordinary_funding_cap) & ~minutes.isin(listed)
        if stray.any():
            at = int(np.flatnonzero(stray)[0])
            raise RuntimeError(
                f"{spec.funding_bars} settles {rates[at]:.4%} at {stamps[at]}, past the "
                f"ordinary cap of {spec.ordinary_funding_cap:.0%}: a dividend that "
                f"{spec.name}'s ex_events does not list"
            )
    out = []
    for at in sorted(listed):
        if not index[0] < at <= index[-1]:
            continue
        if stamps[-1] < at:
            raise RuntimeError(
                f"{spec.funding_bars} ends at {stamps[-1]}, before the ex-dividend listed "
                f"for {at}: run scripts/ingest/funding.py"
            )
        settled = np.flatnonzero(minutes == at)
        rate = settlement = None
        if len(settled):
            lowest = int(settled[np.argmin(rates[settled])])
            cap = spec.ordinary_funding_cap
            if rates[lowest] < 0 and (len(settled) > 1 or (cap is not None and rates[lowest] < -cap)):
                rate, settlement = float(rates[lowest]), lowest
        out.append(ExDividend(at, rate, settlement))
    return out


def load_funding(
    spec: PairSpec, index: pd.DatetimeIndex, fill_at: str = "next_open"
) -> dict:
    """Funding settlements mapped onto the bars that can book them.

    A perpetual exchanges funding at fixed settlement times on whatever
    position is open at that instant, so unlike every other cost here it
    accrues over a holding period rather than at a fill. Four facts shape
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
    * **A dividend is a fraction of the price it came off.** The bar that
      books it already trades below that price, by the dividend itself, so it
      is kept out of ``rate`` and charged on the last close before the event.

    With fills at a bar's close (``fill_at="signal"``) a settlement belongs to
    the bar whose minute it falls in: a position closed at that bar's close was
    still open at it, and one opened there was not yet.

    Returns per-bar arrays: ``rate`` summed over the settlements that bar
    books, ``count`` of them, and ``dividend`` with ``dividend_mark``, the bar
    whose close it is a fraction of.
    """
    n = len(index)
    rate = np.zeros(n)
    count = np.zeros(n, dtype=int)
    dividend = np.zeros(n)
    dividend_mark = np.zeros(n, dtype=int)
    per_bar = {"rate": rate, "count": count, "dividend": dividend, "dividend_mark": dividend_mark}
    if spec.funding_bars is None:
        return {**per_bar, "settlements": 0, "booked": 0}
    stamps, rates = read_funding(spec)

    # searchsorted "left" gives the first bar at or after each settlement.
    booked = stamps.floor("min") if fill_at == "signal" else stamps
    slot = index.searchsorted(booked, side="left")
    inside = slot < n
    ordinary = inside.copy()
    for event in ex_dividends(spec, index):
        if event.settlement is None or not inside[event.settlement]:
            continue
        ordinary[event.settlement] = False
        at = slot[event.settlement]
        dividend[at] = event.rate
        dividend_mark[at] = index.searchsorted(event.at, side="left") - 1
    np.add.at(rate, slot[ordinary], rates[ordinary])
    np.add.at(count, slot[inside], 1)
    return {
        **per_bar,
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


def fill_prices(
    arrays: dict, i: int, *, at_close: bool = False
) -> tuple[float, str, float, float]:
    """(tw_price, tw_basis, overseas_price, fx_rate) at bar i's open, or its close.

    The overseas and FX legs always carry an open. The futures leg only has
    one where a native bar printed; otherwise the fill takes the last known
    close and says so -- never both substitute and mislabel.
    """
    if at_close:
        return (
            float(arrays["tw_close_filled"][i]),
            "close",
            float(arrays["overseas_close"][i]),
            float(arrays["fx_close"][i]),
        )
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


def run_backtest(frame: pd.DataFrame, spec: PairSpec, params: Params) -> dict:
    sig = compute_signals(frame, spec, params)
    index = sig["index"]
    n = len(frame)
    session_id, entry_allowed, close_allowed, force_close, force_is_halt = build_masks(
        spec, index
    )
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
    roll_close, roll_block = roll_bars(spec, index, ~frame["tw_was_filled"].to_numpy(dtype=bool))
    if spec.roll_breaks:
        force_close = force_close | roll_close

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
    is_night = (
        taifex_night_bars(index, spec.night_start_minute)
        if spec.session_model == "taifex_grid"
        else np.zeros(n, dtype=bool)
    )
    is_ovn = (
        ovn_bars(index) if spec.session_model in OVN_MODELS else np.zeros(n, dtype=bool)
    )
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
    if params.fill_at not in FILL_ATS:
        raise ValueError(f"Unknown fill_at {params.fill_at!r}; expected {FILL_ATS}")
    funding = load_funding(spec, index, params.fill_at) if params.funding else None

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
        """Entry costs hit the ledger at the entry fill; None is an order too
        small to size."""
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
            if funding["dividend"][i]:
                before = arrays["overseas_close"][funding["dividend_mark"][i]]
                paid += (
                    position["os_dir"]
                    * float(funding["dividend"][i])
                    * position["qty"]
                    * before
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
            # An order signalled on the old contract dies at the roll (it is
            # counted with the delay cancellations); roll_block is all False
            # on a pair with no roll_breaks.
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
    if params.ex_settle_minutes is not None:
        summary["ex_dividends"] = [
            {"at": str(event.at), "rate": event.rate} for event in sig["ex_dividends"]
        ]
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


def audit_trades(
    frame: pd.DataFrame,
    spec: PairSpec,
    trades: pd.DataFrame,
    *,
    displacement_scale: float = 1.0,
    book_cost: str = "regime",
    fill_at: str = "next_open",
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
    disp_base, disp_ref, tick_size = resolve_displacement(spec, frame)
    disp_base = disp_base * displacement_scale
    audit_quote = overnight_quote(spec, frame)
    frame_book = book_cost == "frame"
    if frame_book:
        audit_sell, audit_buy = frame_book_cost(frame, displacement_scale)

    def audit_width(i: int, overseas_is_sell: bool) -> float | None:
        if not frame_book:
            return None
        return float(audit_sell[i]) if overseas_is_sell else float(audit_buy[i])

    # Whether funding was charged is read off the run's own settlement counts
    # rather than passed in, so the audit cannot be pointed at the wrong mode
    # by a caller. The rates themselves are re-read from the funding file --
    # deriving them from trade["funding_twd"] would reproduce any error the
    # run made, which is exactly the trap this function exists to avoid.
    funding_on = (
        "funding_settlements" in trades.columns
        and int(trades["funding_settlements"].fillna(0).sum()) > 0
    )
    audit_funding = load_funding(spec, index, fill_at) if funding_on else None
    at_close = fill_at == "signal"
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

    for t, trade in trades.iterrows():
        entry_i = index.get_loc(trade["entry_ts"])
        exit_i = index.get_loc(trade["exit_ts"])

        if at_close and (
            trade["entry_ts"] != trade["entry_signal_ts"]
            or (trade["exit_reason"] == "signal" and trade["exit_ts"] != trade["exit_signal_ts"])
        ):
            raise RuntimeError(f"AUDIT: trade {t} did not fill on the bar that signalled it")
        tw_entry, entry_basis, os_entry, fx_entry = fill_prices(arrays, entry_i, at_close=at_close)
        if trade["exit_reason"] == "signal" and not at_close:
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

        # sized here from the registry's own terms, not through contracts_at
        contracts = (
            int(spec.tw_lots)
            if spec.tw_lots is not None
            else int(round(spec.leg_notional_twd / (spec.multiplier * tw_entry)))
        )
        if contracts != trade["contracts"]:
            raise RuntimeError(f"AUDIT: trade {t} contracts mismatch")
        notional = contracts * spec.multiplier * tw_entry
        qty = notional / (os_entry * fx_entry)
        tw_dir, os_dir = (1, -1) if trade["side"] == "short" else (-1, 1)

        # The book each fill met, looked up here and not through fill_book:
        # by date the fill bar's, by price the tier holding the fill's own
        # price (never the bar's close, which a fill at the open has not seen).
        def book_at(i: int, tw_price: float) -> tuple[float, float]:
            if spec.price_tiers:
                tier = spec.tier_at(tw_price)
                if audit_quote is not None and np.isfinite(audit_quote[i]):
                    half_book = 100.0 * tier.tick_size_twd / 2.0 + float(audit_quote[i])
                    return half_book * displacement_scale, 1.0
                return tier.displacement * displacement_scale, tier.displacement_ref_price
            return float(disp_base[i]), float(disp_ref[i])

        entry_base, entry_ref = book_at(entry_i, tw_entry)
        exit_base, exit_ref = book_at(exit_i, tw_exit)
        entry_costs = leg_costs(
            spec,
            tw_price=tw_entry,
            overseas_price=os_entry,
            fx=fx_entry,
            contracts=contracts,
            qty=qty,
            disp_base=entry_base,
            disp_ref=entry_ref,
            overseas_is_sell=os_dir < 0,
            displacement=audit_width(entry_i, os_dir < 0),
        )
        exit_costs = leg_costs(
            spec,
            tw_price=tw_exit,
            overseas_price=os_exit,
            fx=fx_exit,
            contracts=contracts,
            qty=qty,
            disp_base=exit_base,
            disp_ref=exit_ref,
            overseas_is_sell=os_dir > 0,
            displacement=audit_width(exit_i, os_dir > 0),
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
                    mark = arrays["overseas_close"][audit_funding["dividend_mark"][j]]
                    funding_paid += (
                        os_dir
                        * float(audit_funding["dividend"][j])
                        * qty
                        * mark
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
        # The tick in force at the entry FILL -- by date, or by the tier
        # holding the fill's own price where the pair has a price schedule.
        expected_tick_value = spec.tick_size_at(trade["entry_ts"], tw_entry) * spec.multiplier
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

    def test_roll_break_closes_on_the_last_print():
        # A roll between a day session and the night that follows, on a 15:00
        # clock. The old contract prints for the last time at bar 80 of the
        # day session; bars 81..99 are the grid's forward-fill. The position
        # must be closed on bar 80 -- a futures price and an overseas price
        # of the same minute -- not on bar 99 against a price 19 minutes old.
        day = _minutes("2026-01-09 08:45", 100)
        night = _minutes("2026-01-09 15:00", 100)
        stamps = day.append(night)
        s = _base_spread(len(stamps))
        s[50:] = 3.0
        frame = _synthetic_frame(s, stamps)
        filled = np.zeros(len(stamps), dtype=bool)
        filled[81:100] = True
        frame["tw_was_filled"] = filled
        frame.loc[filled, "tw_close"] = np.nan
        frame.loc[filled, "tw_open"] = np.nan
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        base = dict(session_model="taifex_grid", night_start_minute=15 * 60)
        rolled_spec = _synthetic_spec(**base, roll_breaks=("2026-01-09 15:00",))
        rolled = run_backtest(frame, rolled_spec, params)["trades"]
        first = rolled.iloc[0]
        assert first["exit_reason"] == "roll"
        assert first["exit_ts"] == day[80], f"closed at {first['exit_ts']}, not the last print"
        # nothing is opened between the last print and the break, and no
        # order signalled before the break fills after it
        entries = pd.DatetimeIndex(rolled["entry_ts"])
        assert not ((entries >= day[80]) & (entries < night[0])).any()
        signals = pd.DatetimeIndex(rolled["entry_signal_ts"])
        assert not ((signals < night[0]) & (entries >= night[0])).any()
        audit_trades(frame, rolled_spec, rolled)
        plain = run_backtest(frame, _synthetic_spec(**base), params)["trades"]
        assert plain.iloc[0]["exit_ts"] > day[-1], "no roll, no forced close"
        assert not (plain["exit_reason"] == "roll").any()
        # a roll outside the frame, or declared on a pair that has none in
        # range, changes nothing
        far = _synthetic_spec(**base, roll_breaks=("2027-01-09 15:00",))
        pd.testing.assert_frame_equal(run_backtest(frame, far, params)["trades"], plain)

    def test_roll_cancels_an_order_from_the_old_contract():
        # A roll inside a session: the old contract prints last on bar 60,
        # bars 61-62 are forward-fill, the new contract starts on bar 63. A
        # signal on bar 59 would by default fill on bar 60. With the roll
        # that bar is the closing one -- and the order must be cancelled
        # there, not held three minutes and filled on the new contract at a
        # price its signal never saw.
        stamps = _minutes("2026-01-09 17:25", 100)
        s = _base_spread(len(stamps))
        s[59] = 3.0
        frame = _synthetic_frame(s, stamps)
        filled = np.zeros(len(stamps), dtype=bool)
        filled[61:63] = True
        frame["tw_was_filled"] = filled
        frame.loc[filled, "tw_close"] = np.nan
        frame.loc[filled, "tw_open"] = np.nan
        params = Params(window=10, entry_z=2.0, exit_z=2.0)
        plain = run_backtest(frame, _synthetic_spec(session_model="taifex_grid"), params)
        assert len(plain["trades"]) == 1 and plain["trades"]["entry_ts"].iloc[0] == stamps[60]
        rolled_spec = _synthetic_spec(
            session_model="taifex_grid", roll_breaks=(str(stamps[63]),)
        )
        close_bar, block = roll_bars(rolled_spec, stamps, ~filled)
        assert np.flatnonzero(close_bar).tolist() == [60]
        assert np.flatnonzero(block).tolist() == [60, 61, 62]
        rolled = run_backtest(frame, rolled_spec, params)
        assert rolled["trades"].empty, "the order must die at the roll"
        assert (
            rolled["summary"]["cancelled_entries_delay"]
            == plain["summary"]["cancelled_entries_delay"] + 1
        )
        # A "signal" on the last forward-filled bar is the old contract's
        # stale price against a live overseas leg. It must not be taken at
        # all: the next bar is the new contract and would fill it.
        late = _base_spread(len(stamps))
        late[62] = 3.0
        late_frame = _synthetic_frame(late, stamps)
        late_frame["tw_was_filled"] = filled
        late_frame.loc[filled, "tw_close"] = np.nan
        late_frame.loc[filled, "tw_open"] = np.nan
        taken = run_backtest(late_frame, _synthetic_spec(session_model="taifex_grid"), params)["trades"]
        assert len(taken) == 1 and taken["entry_ts"].iloc[0] == stamps[63]
        assert run_backtest(late_frame, rolled_spec, params)["trades"].empty

    def test_night_start_clock():
        # 15:00-17:24 bars are night bars on a 15:00 clock and refused on the
        # default 17:25 one.
        stamps = _minutes("2026-01-09 15:00", 30)
        assert taifex_night_bars(stamps, 15 * 60).all()
        assert not taifex_night_bars(stamps).any()
        keys = taifex_session_keys(stamps, 15 * 60)
        assert (keys == keys[0]).all()
        try:
            taifex_session_keys(stamps)
        except RuntimeError:
            pass
        else:
            raise AssertionError("15:00 bars must be outside the default clock")
        # and the masks follow the pair: a night-only entry policy on a 15:00
        # clock admits the 15:00 bar
        spec = _synthetic_spec(session_model="taifex_grid", night_start_minute=15 * 60, entry_sessions="night")
        both = _minutes("2026-01-09 13:00", 30).append(stamps)
        entry_ok = build_masks(spec, both)[1]
        assert not entry_ok[:30].any() and entry_ok[30:].all()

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

    def test_price_tiers_empty_is_default():
        # A schedule whose only tier repeats the date regime is the date path
        # bit for bit, in the signals, the trades and the audit.
        spec = _synthetic_spec()
        tiered = _synthetic_spec(price_tiers=(PriceTier(0.0, 0.5, 0.0001, 100.0),))
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(60)
        s[30:36] = 3.0
        s[36:] = -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        base = compute_signals(frame, spec, params)
        same = compute_signals(frame, tiered, params)
        for key in ("displacement", "z_short", "z_long", "valid", "tick_size"):
            assert np.array_equal(base[key], same[key], equal_nan=True), key
        one = run_backtest(frame, spec, params)["trades"]
        two = run_backtest(frame, tiered, params)["trades"]
        pd.testing.assert_frame_equal(one, two)
        assert len(two) == 1
        audit_trades(frame, tiered, two)

    def test_price_tiers_follow_the_bar_price():
        # The tier is the bar's own TW close. A tape that steps from 60 to
        # 120 TWD half way changes tick and book at the step, and each fill
        # reads its own bar's tier: the gate, the charge, the tick value the
        # trade is reported in, and the independent audit.
        tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
        spec = _synthetic_spec(price_tiers=tiers)
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        n = 120
        s = _base_spread(n)
        s[30:36] = 3.0
        s[36:60] = -3.0  # first episode, below 100
        s[90:96] = 3.0
        s[96:] = -3.0  # second episode, above 100
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", n))
        tw = np.where(np.arange(n) < 60, 60.0, 120.0)
        fair = tw * (200 + s) / (200 - s)
        for column in ("tw_close", "tw_close_filled", "tw_open"):
            frame[column] = tw
        for column in ("overseas_open", "overseas_close", "fair"):
            frame[column] = fair
        frame["spread"] = (fair - tw) / (fair + tw) * 200
        sig = compute_signals(frame, spec, params)
        assert (sig["tick_size"][:60] == 0.1).all() and (sig["tick_size"][60:] == 0.5).all()
        assert np.allclose(sig["displacement"][:60], 0.10 * 60.0 / 60.0)
        assert np.allclose(sig["displacement"][60:], 0.20 * 120.0 / 120.0)
        trades = run_backtest(frame, spec, params)["trades"]
        assert len(trades) == 2, "one trade in each tier"
        assert trades.iloc[0]["tick_value_twd"] == 0.1 * spec.multiplier
        assert trades.iloc[1]["tick_value_twd"] == 0.5 * spec.multiplier
        for k, disp in ((0, 0.10), (1, 0.20)):
            trade = trades.iloc[k]
            expected = trade["entry_notional"] * disp / 100
            assert abs(trade["entry_cost_crossing"] - expected) < 1e-9, (
                "the crossing charge must be the fill bar's own tier"
            )
        audit_trades(frame, spec, trades)
        # Without the schedule the same tape is scored in the date regime's
        # 0.5 tick throughout -- the tier, not the tape, set the first trade's
        # tick value.
        dated = run_backtest(frame, _synthetic_spec(), params)["trades"]
        assert dated.iloc[0]["tick_value_twd"] == 0.5 * spec.multiplier
        # Two schedules deciding one bar is refused.
        both = _synthetic_spec(
            price_tiers=tiers,
            regimes=(
                Regime("2000-01-01", 0.5, 0.0001, 100.0),
                Regime("2026-01-05 09:30", 1.0, 0.0001, 100.0),
            ),
        )
        try:
            compute_signals(frame, both, params)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a price schedule beside two date regimes must be refused")

    def test_price_tier_is_the_fills_own():
        # A fill bar that opens at 99.9 and closes at 100.0 straddles the
        # tier boundary. The fill is at the open, so it is costed and
        # reported in the 0.1 tier; reading the tier off the bar's close
        # would charge the 0.5-tick book from a price the fill had not seen.
        tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
        spec = _synthetic_spec(price_tiers=tiers)
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        n = 60
        s = _base_spread(n)
        s[30:36] = 3.0
        s[36:] = -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", n))
        sig0 = compute_signals(frame, _synthetic_spec(), params)
        fill_i = expected_first_signal(s, _synthetic_spec(), params) + 1
        assert np.isfinite(sig0["z"][fill_i])
        tw_close = np.full(n, 99.0)
        tw_open = np.full(n, 99.0)
        tw_open[fill_i], tw_close[fill_i] = 99.9, 100.0
        frame["tw_close"] = frame["tw_close_filled"] = tw_close
        frame["tw_open"] = tw_open
        fair_c = tw_close * (200 + s) / (200 - s)
        frame["overseas_close"] = frame["fair"] = fair_c
        frame["overseas_open"] = tw_open * (200 + s) / (200 - s)
        frame["spread"] = (fair_c - tw_close) / (fair_c + tw_close) * 200
        sig = compute_signals(frame, spec, params)
        assert sig["tick_size"][fill_i] == 0.5, "the bar's close sits in the upper tier"
        trades = run_backtest(frame, spec, params)["trades"]
        assert len(trades) >= 1
        first = trades.iloc[0]
        assert first["entry_ts"] == frame["timestamp"].iloc[fill_i]
        assert first["tw_entry"] == 99.9 and first["tw_entry_basis"] == "open"
        assert first["tick_value_twd"] == 0.1 * spec.multiplier, (
            "a fill at 99.9 is reported in the 0.1 tick, whatever the bar closed at"
        )
        expected = first["entry_notional"] * (0.10 * 60.0 / 99.9) / 100
        assert abs(first["entry_cost_crossing"] - expected) < 1e-9, (
            "the crossing charge must be the tier of the fill's own price"
        )
        audit_trades(frame, spec, trades)
        # The audit is independent: a trade recorded in the close's tier fails it.
        wrong = trades.copy()
        wrong.loc[wrong.index[0], "tick_value_twd"] = 0.5 * spec.multiplier
        try:
            audit_trades(frame, spec, wrong)
        except RuntimeError:
            pass
        else:
            raise AssertionError("the audit must refuse a tick value read off the bar's close")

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

    def test_hole_guard_off_trades_through_the_hole():
        # The same tape as above: with the guard off the window counts bars,
        # as the live system's does, and the spike after the hole trades.
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        stamps = _minutes("2026-01-05 22:30", 15).append(_minutes("2026-01-12 22:30", 20))
        s = _base_spread(len(stamps))
        s[20:26] = 3.0
        frame = _synthetic_frame(s, stamps)
        assert run_backtest(frame, spec, params)["trades"].empty
        off = run_backtest(frame, spec, replace(params, hole_guard=False))
        assert len(off["trades"]) >= 1, "with the guard off the window ignores the calendar"
        assert off["summary"]["params"]["hole_guard"] is False
        audit_trades(frame, spec, off["trades"])
        # on a tape with no hole the switch changes nothing at all
        whole = _synthetic_frame(s, _minutes("2026-01-05 22:30", len(s)))
        a = run_backtest(whole, spec, params)
        b = run_backtest(whole, spec, replace(params, hole_guard=False))
        pd.testing.assert_frame_equal(a["trades"], b["trades"])
        assert (a["equity"]["equity"].to_numpy() == b["equity"]["equity"].to_numpy()).all()

    def test_sigma_ddof_population():
        # ddof=0 is the population std the live indicator keeps: the same
        # mean, a sigma smaller by sqrt((w-1)/w), so z larger by its inverse.
        spec = _synthetic_spec()
        rng = np.random.default_rng(7)
        s = rng.normal(0.0, 0.2, 80)
        frame = _synthetic_frame(s, _minutes("2026-01-05 22:30", 80))
        w = 10
        sample = compute_signals(frame, spec, Params(w, 2.0, 0.0))
        population = compute_signals(frame, spec, Params(w, 2.0, 0.0, sigma_ddof=0))
        ok = np.isfinite(sample["std"])
        assert np.array_equal(sample["mean"][ok], population["mean"][ok])
        assert np.allclose(population["std"][ok], sample["std"][ok] * np.sqrt((w - 1) / w))
        by_hand = np.array([np.std(frame["spread"].to_numpy()[i - w + 1 : i + 1]) for i in range(w - 1, 80)])
        assert np.allclose(population["std"][w - 1 :], by_hand)
        assert np.allclose(population["z"][ok], sample["z"][ok] * np.sqrt(w / (w - 1)))
        assert "sigma_ddof" not in recorded_params(Params(w, 2.0, 0.0))
        assert recorded_params(Params(w, 2.0, 0.0, sigma_ddof=0))["sigma_ddof"] == 0
        for bad in (Params(w, 2.0, 0.0, sigma_ddof=2), Params(w, 2.0, 0.0, sigma_ddof=0, sigma_kind="dev_ewm")):
            try:
                compute_signals(frame, spec, bad)
            except ValueError:
                continue
            raise AssertionError("a meaningless sigma_ddof must be refused")

    def test_fixed_lots():
        # tw_lots sizes by contracts: the lot count is fixed and the notional
        # follows the price, where notional sizing does the opposite.
        s = _base_spread(60)
        s[30:36], s[36:] = 3.0, -3.0
        stamps = _minutes("2026-01-05 22:30", 60)
        params = Params(10, 2.0, 0.0)
        for price in (100.0, 250.0):
            frame = _synthetic_frame(s, stamps, tw_price=price)
            fixed = _synthetic_spec(tw_lots=3)
            t = run_backtest(frame, fixed, params)
            assert (t["trades"]["contracts"] == 3).all() and len(t["trades"]) >= 1
            assert np.allclose(t["trades"]["entry_notional"], 3 * 1000 * price)
            assert t["summary"]["tw_lots"] == 3
            audit_trades(frame, fixed, t["trades"])
            by_notional = run_backtest(frame, _synthetic_spec(), params)
            assert (by_notional["trades"]["contracts"] == round(1_000_000 / (1000 * price))).all()
            assert "tw_lots" not in by_notional["summary"]
        # the audit sizes for itself: a trade recorded at the wrong lot count fails it
        wrong = t["trades"].copy()
        wrong["contracts"] = 2
        try:
            audit_trades(frame, fixed, wrong)
        except RuntimeError:
            pass
        else:
            raise AssertionError("the audit must re-derive the lot count")

    def test_stats_from_frame():
        # Fed its own statistics back through the frame, the engine is itself:
        # same z, same trades, same equity. That is what makes a replay on a
        # live system's recorded statistics a statement about the decision
        # rule and nothing else.
        spec = _synthetic_spec()
        s = _base_spread(60)
        s[30:36], s[36:] = 3.0, -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 22:30", 60))
        params = Params(10, 2.0, 0.0)
        own = compute_signals(frame, spec, params)
        fed = frame.assign(stat_mean=own["mean"], stat_std=own["std"])
        back = compute_signals(fed, spec, replace(params, stats_source="frame"))
        for key in ("z_short", "z_long"):
            assert np.array_equal(own[key], back[key], equal_nan=True), key
        assert np.array_equal(own["valid"], back["valid"])
        a = run_backtest(frame, spec, params)
        b = run_backtest(fed, spec, replace(params, stats_source="frame"))
        assert not a["trades"].empty
        pd.testing.assert_frame_equal(a["trades"], b["trades"])
        assert (a["equity"]["equity"].to_numpy() == b["equity"]["equity"].to_numpy()).all()
        assert "statistics" not in a["summary"] and b["summary"]["statistics"]["bars_with_statistics"] == 51
        audit_trades(fed, spec, b["trades"])
        # a bar the frame gives no statistic takes no entry signal
        blank = fed.copy()
        blank.loc[25:40, ["stat_mean", "stat_std"]] = np.nan
        none = run_backtest(blank, spec, replace(params, stats_source="frame"))["trades"]
        blank_bars = set(range(25, 41))
        stamps = pd.DatetimeIndex(fed["timestamp"])

        def signal_bars(trades):
            if trades.empty:
                return set()
            return set(stamps.get_indexer(pd.DatetimeIndex(trades["entry_signal_ts"])).tolist())

        assert signal_bars(b["trades"]) & blank_bars, "the test needs a signal inside the blanked range"
        assert not (signal_bars(none) & blank_bars), "a bar with no statistic must not signal"
        # different statistics are a different run: a sigma twice as wide halves z
        wide = compute_signals(fed.assign(stat_std=own["std"] * 2), spec, replace(params, stats_source="frame"))
        ok = np.isfinite(own["z"])
        assert np.allclose(wide["z"][ok], own["z"][ok] / 2)
        one_negative = own["std"].copy()
        one_negative[20] = -0.1
        for bad in (frame, fed.assign(stat_std=one_negative), fed.assign(stat_std=0.0), fed.assign(stat_mean=np.nan)):
            try:
                compute_signals(bad, spec, replace(params, stats_source="frame"))
            except RuntimeError:
                continue
            raise AssertionError("missing, negative or empty statistics must be refused")

    def test_profiles_are_command_lines():
        from lib.profiles import PROFILES, expand_profile

        # no --profile: the argv comes back as it went in
        plain = ["--pair", "ccf_umc", "--window", "1560", "--entry-z", "1.5", "--exit-z", "0.5"]
        assert expand_profile(plain) == (plain, None)
        # a profile is its flags, on its own registry entry; what the user
        # typed beside it comes after, and so wins
        argv, profile = expand_profile(["--profile", "live", "--pair", "ccf_umc", "--entry-z", "2"])
        assert profile is PROFILES["live"]["ccf_umc"]
        assert argv == [*profile.argv, "--entry-z", "2"]
        args = parse_args(argv)
        assert args.pair == "ccf_umc_ovn" and args.entry_z == 2.0 and args.window == 1560
        assert expand_profile(["--pair=qff_tsm", "--profile=live"])[1] is PROFILES["live"]["qff_tsm"]
        for bad in (["--profile", "live"], ["--profile", "live", "--pair", "nope"], ["--profile", "nope", "--pair", "ccf_umc"]):
            try:
                expand_profile(bad)
            except SystemExit:
                continue
            raise AssertionError(f"{bad} must be refused")
        # every profile parses, names a registered pair and builds a Params
        # the estimators accept
        for by_pair in PROFILES.values():
            for profile in by_pair.values():
                args = parse_args(profile.argv)
                spec = spec_from_args(args)
                params = params_from_args(args)
                assert spec.name == profile.pair
                rng = np.random.default_rng(3)
                frame = _synthetic_frame(rng.normal(0, 0.2, 40), _minutes("2026-01-05 22:30", 40))
                signal_stats(frame["spread"].to_numpy(), pd.DatetimeIndex(frame["timestamp"]), spec, replace(params, window=10, sigma_window=None if params.sigma_kind == "sma" else 10))

    def test_overseas_fee_bps_override():
        base = parse_args(["--pair", "qff_tsm_binance", "--window", "10", "--entry-z", "2", "--exit-z", "0"])
        assert spec_from_args(base) == get_pair("qff_tsm_binance"), "no override: the registry entry itself"
        four = parse_args(["--pair", "qff_tsm_binance", "--overseas-fee-bps", "4"])
        spec = spec_from_args(four)
        assert spec.overseas_fee_bps == 4.0 and get_pair("qff_tsm_binance").overseas_fee_bps != 4.0
        summary: dict = {}
        stamp_overrides(summary, four)
        assert summary == {"overseas_fee_bps": 4.0}
        stamp_overrides(summary := {}, base)
        assert summary == {}, "nothing overridden, nothing recorded"
        try:
            spec_from_args(parse_args(["--pair", "ccf_umc", "--overseas-fee-bps", "4"]))
        except SystemExit:
            pass
        else:
            raise AssertionError("a bps rate on a per-share leg must be refused")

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
    def _book_tape(kind: str = "short") -> pd.DataFrame:
        s = _base_spread(60)
        if kind == "short":
            s[30:36], s[36:] = 3.0, -3.0
        else:
            s[30:36], s[36:] = -3.0, 3.0
        return _synthetic_frame(s, _minutes("2026-01-05 22:30", 60))

    def test_book_frame_regime_values_identical():
        # The measured-book path fed the regime's own per-bar width must be the
        # default path bit for bit: same gate, same charge, same trades.
        spec = _synthetic_spec()
        frame = _book_tape()
        regime = compute_signals(frame, spec, Params(10, 2.0, 0.0))
        fed = frame.copy()
        fed["disp_sell"] = regime["displacement"]
        fed["disp_buy"] = regime["displacement"]
        measured = compute_signals(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))
        for key in ("z_short", "z_long", "valid"):
            assert np.array_equal(regime[key], measured[key], equal_nan=key != "valid"), key
        one = run_backtest(frame, spec, Params(10, 2.0, 0.0))
        two = run_backtest(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))
        assert not one["trades"].empty, "this tape must trade"
        assert one["trades"].equals(two["trades"]), "the regime's width read from the frame is the default path"
        assert (one["equity"]["equity"].to_numpy() == two["equity"]["equity"].to_numpy()).all()
        audit_trades(fed, spec, two["trades"], book_cost="frame")
        # and the default run says nothing about a book it did not measure
        assert "book" not in one["summary"] and "book_cost" not in one["summary"]["params"]
        assert one["summary"]["displacement_provenance"] == spec.displacement_provenance

    def test_book_frame_sides_gate_and_charge():
        # Each side trades against its own width: a short spread opens by
        # SELLING the overseas leg (disp_sell) and closes by buying it back
        # (disp_buy); the long spread is the mirror. The gate and the charge
        # must both follow the side, at the fill's own bar.
        spec = _synthetic_spec()
        frame = _book_tape("short")
        sell, buy = 0.003, 0.011
        fed = frame.assign(disp_sell=sell, disp_buy=buy)
        t = run_backtest(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
        assert len(t) == 1 and t.iloc[0]["side"] == "short", "this tape opens one short"
        row = t.iloc[0]
        assert abs(row["entry_cost_crossing"] - row["entry_notional"] * sell / 100) < 1e-9
        exit_notional = row["contracts"] * spec.multiplier * row["tw_exit"]
        assert abs(row["exit_cost_crossing"] - exit_notional * buy / 100) < 1e-9
        audit_trades(fed, spec, t, book_cost="frame")
        # the audit re-reads the widths from the frame: against a frame whose
        # sell side is wider than the one the run was charged, it must object
        try:
            audit_trades(fed.assign(disp_sell=2 * sell), spec, t, book_cost="frame")
        except RuntimeError:
            pass
        else:
            raise AssertionError("the audit must re-read the side widths from the frame")
        # A wide SELL side blocks the short (the tape's later low may still open
        # a long, which buys); a wide BUY side does not block it.
        blocked = run_backtest(fed.assign(disp_sell=1e3), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
        assert not (blocked["side"] == "short").any(), "a wide sell side must gate every short entry"
        opened = run_backtest(fed.assign(disp_buy=1e3), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
        assert len(opened) == 1 and opened.iloc[0]["side"] == "short", "the buy side must not gate a short entry"
        # And the mirror: the long spread opens on the BUY side.
        long_tape = _book_tape("long")
        no_long = run_backtest(long_tape.assign(disp_sell=sell, disp_buy=1e3), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
        assert not (no_long["side"] == "long").any(), "a wide buy side must gate every long entry"
        lt = run_backtest(long_tape.assign(disp_sell=sell, disp_buy=buy), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
        assert len(lt) == 1 and lt.iloc[0]["side"] == "long"
        assert abs(lt.iloc[0]["entry_cost_crossing"] - lt.iloc[0]["entry_notional"] * buy / 100) < 1e-9

    def test_book_frame_refuses_missing_or_empty():
        spec = _synthetic_spec()
        frame = _book_tape()
        for bad in (frame, frame.assign(disp_sell=0.01), frame.assign(disp_sell=0.01, disp_buy=0.0),
                    frame.assign(disp_sell=np.nan, disp_buy=0.01)):
            try:
                compute_signals(bad, spec, Params(10, 2.0, 0.0, book_cost="frame"))
            except RuntimeError:
                continue
            raise AssertionError("a missing, zero or NaN width must be refused")
        try:
            compute_signals(frame, spec, Params(10, 2.0, 0.0, book_cost="guess"))
        except ValueError:
            return
        raise AssertionError("an unknown book_cost must be refused")

    def test_book_frame_names_the_book_it_used():
        # The registry's provenance describes a width a measured run never
        # read; the summary must describe the frame's instead, and two
        # measurements must be two records.
        spec = _synthetic_spec()
        frame = _book_tape()
        a = run_backtest(frame.assign(disp_sell=0.003, disp_buy=0.011), spec, Params(10, 2.0, 0.0, book_cost="frame"))["summary"]
        b = run_backtest(frame.assign(disp_sell=0.004, disp_buy=0.011), spec, Params(10, 2.0, 0.0, book_cost="frame"))["summary"]
        assert a["params"]["book_cost"] == "frame"
        assert a["displacement_provenance"] != spec.displacement_provenance
        assert a["book"]["median_disp_sell"] == 0.003 and a["book"]["median_disp_buy"] == 0.011
        assert a["book"]["fingerprint"] != b["book"]["fingerprint"]

    def test_book_frame_replaces_the_overnight_book():
        # On an overnight bar of a tiered pair the default width is half the
        # fill's tick plus the quote. A measured frame replaces all of it for
        # the charge; the tick a trade is counted in is still the fill's own.
        tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
        spec = _synthetic_spec(session_model="us_ovn", price_tiers=tiers)
        stamps = _minutes("2026-01-06 09:00", 60)
        s = _base_spread(60)
        s[30:36], s[36:] = 3.0, -3.0
        frame = _synthetic_frame(s, stamps)
        frame["overseas_half_spread"] = 0.02
        fed = frame.assign(disp_sell=0.004, disp_buy=0.006)
        t = run_backtest(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
        assert len(t) >= 1
        row = t.iloc[0]
        assert abs(row["entry_cost_crossing"] - row["entry_notional"] * 0.004 / 100) < 1e-9
        assert abs(row["tick_value_twd"] - 0.5 * 1000) < 1e-9
        audit_trades(fed, spec, t, book_cost="frame")
        default = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
        assert abs(default.iloc[0]["entry_cost_crossing"] - 10 * 1000 * (0.25 + 0.02)) < 1e-6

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

    # us_rth_ovn: an RTH session (US date 01-05), the overnight window on
    # Taipei 01-06, then the next RTH session -- in that order on the clock.
    def ovn_stamps(rth_a: int, ovn: int, rth_b: int) -> pd.DatetimeIndex:
        return (
            _minutes("2026-01-05 22:30", rth_a)
            .append(_minutes("2026-01-06 09:00", ovn))
            .append(_minutes("2026-01-06 22:30", rth_b))
        )

    def ovn_frame(s: np.ndarray, stamps: pd.DatetimeIndex, half: float) -> pd.DataFrame:
        frame = _synthetic_frame(s, stamps)
        frame["overseas_half_spread"] = np.where(ovn_bars(stamps), half, np.nan)
        return frame

    def test_ovn_sessions_in_clock_order():
        spec = _synthetic_spec(session_model="us_rth_ovn")
        stamps = ovn_stamps(40, 40, 40)
        session_id = build_masks(spec, stamps)[0]
        assert (session_id == np.repeat([0, 1, 2], 40)).all(), "RTH, overnight, RTH must be sessions 0, 1, 2"
        assert ovn_bars(stamps).sum() == 40 and ovn_bars(stamps)[40:80].all()
        # the plain us_rth model sees the same bars as two US dates
        flat = build_masks(_synthetic_spec(), stamps)[0]
        assert flat[39] != flat[40] or flat[79] != flat[80]

    def test_ovn_quoted_book_prices_the_fill():
        # Short entry on the last RTH bars, hard reversion on the first
        # overnight bar: the entry pays the registry book, the exit the
        # overnight one -- half a tick plus the quoted half-spread.
        spec = _synthetic_spec(session_model="us_rth_ovn")
        stamps = ovn_stamps(60, 30, 10)
        s = _base_spread(100)
        s[55:60] = 3.0
        s[60:] = -3.0
        s[61::2] = -2.9
        frame = ovn_frame(s, stamps, half=0.02)
        disp, ref, _ = resolve_displacement(spec, frame)
        ovn = ovn_bars(stamps)
        assert np.allclose(disp[ovn], 100 * (0.25 + 0.02)) and (ref[ovn] == 1.0).all()
        assert (disp[~ovn] == 0.0001).all() and (ref[~ovn] == 100.0).all()
        plain = _synthetic_frame(s, stamps)
        for got, want in zip(resolve_displacement(_synthetic_spec(), plain), resolve_regimes(_synthetic_spec(), stamps)):
            assert np.array_equal(got, want), "us_rth must resolve exactly as before"
        result = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))
        trades = result["trades"]
        assert len(trades) == 1, f"expected 1 trade, got {len(trades)}"
        t = trades.iloc[0]
        assert t["entry_session"] == "rth" and t["exit_session"] == "ovn"
        assert t["entry_ts"] == stamps[56] and t["exit_ts"] == stamps[61]
        assert abs(t["entry_cost_crossing"] - 10 * 1000 * 100 * 0.0001 / 100) < 1e-9
        assert abs(t["exit_cost_crossing"] - 10 * 1000 * (0.25 + 0.02)) < 1e-6
        audit_trades(frame, spec, trades)
        for bad in (np.nan, 0.0):
            broken = frame.copy()
            broken.loc[70, "overseas_half_spread"] = bad
            try:
                resolve_displacement(spec, broken)
            except RuntimeError:
                continue
            raise AssertionError(f"an overnight bar with half-spread {bad} must be refused")

    def test_ovn_entry_policies():
        stamps = ovn_stamps(40, 40, 40)
        s = _base_spread(120)
        s[50:56] = 3.0  # spike inside the overnight window
        s[56:] = -3.0
        s[57::2] = -2.9
        frame = ovn_frame(s, stamps, half=0.0001)
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        base = run_backtest(frame, _synthetic_spec(session_model="us_rth_ovn"), params)
        assert len(base["trades"]) == 1 and base["trades"]["entry_session"].iloc[0] == "ovn"
        rth_only = run_backtest(
            frame, _synthetic_spec(session_model="us_rth_ovn", entry_sessions="rth"), params
        )
        assert rth_only["trades"].empty, "an overnight signal must not open under entry_sessions='rth'"
        assert rth_only["summary"]["cancelled_entries_delay"] >= 1
        ovn_only = run_backtest(
            frame, _synthetic_spec(session_model="us_rth_ovn", entry_sessions="ovn"), params
        )
        assert len(ovn_only["trades"]) == 1
        try:
            run_backtest(frame, _synthetic_spec(), replace(params, ovn_exit_z=0.0))
        except RuntimeError:
            pass
        else:
            raise AssertionError("ovn_exit_z on a pair with no overnight window must be refused")
        try:
            run_backtest(
                frame,
                _synthetic_spec(
                    session_model="us_rth_ovn", entry_sessions="rth", exit_sessions="rth"
                ),
                replace(params, ovn_exit_z=0.0),
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("ovn_exit_z where no exit may happen overnight must be refused")
        try:
            build_masks(_synthetic_spec(session_model="us_rth_ovn", exit_sessions="rth"), stamps)
        except RuntimeError:
            pass
        else:
            raise AssertionError("exit_sessions='rth' without entry_sessions='rth' must be refused")

    def test_ovn_exit_threshold_on_overnight_bars_only():
        # Short opened on the last RTH bars; the spread falls back to its
        # mean in the window but never overshoots. A strict exit (2.0) holds
        # to the end of the data; ovn_exit_z=0 exits on the window's bars.
        spec = _synthetic_spec(session_model="us_rth_ovn")
        stamps = ovn_stamps(60, 30, 10)
        s = _base_spread(100)
        s[55:60] = 3.0
        frame = ovn_frame(s, stamps, half=0.0001)
        strict = Params(window=10, entry_z=2.0, exit_z=2.0)
        held = run_backtest(frame, spec, strict)["trades"]
        assert len(held) == 1 and held["exit_reason"].iloc[0] == "end_of_data"
        out = run_backtest(frame, spec, replace(strict, ovn_exit_z=0.0))["trades"]
        assert len(out) == 1 and out["exit_reason"].iloc[0] == "signal"
        assert out["exit_session"].iloc[0] == "ovn"
        assert out["entry_ts"].iloc[0] == held["entry_ts"].iloc[0], "the entry must not move"
        # the same threshold leaves an RTH-only frame's exits alone
        rth = frame[~ovn_bars(stamps)].reset_index(drop=True)
        a = run_backtest(rth, spec, strict)["trades"]
        b = run_backtest(rth, spec, replace(strict, ovn_exit_z=0.0))["trades"]
        assert a.equals(b)
        audit_trades(frame, spec, out)

    def test_ovn_model_without_a_window_is_us_rth():
        # The default-path proof for the model: on a frame with no overnight
        # bar, us_rth_ovn is us_rth -- the same trades (it only adds the
        # exit_session column), the same equity bar for bar, the same Sharpe.
        stamps = (
            _minutes("2026-01-05 22:30", 60)
            .append(_minutes("2026-01-06 22:30", 60))
            .append(_minutes("2026-01-07 22:30", 60))
        )
        s = _base_spread(180)
        s[30:36] = 3.0
        s[36:70] = -3.0
        s[37:70:2] = -2.9
        s[90:96] = 3.0
        s[96:130] = -3.0
        s[97:130:2] = -2.9
        s[150:156] = 3.0
        s[156:] = -3.0
        frame = _synthetic_frame(s, stamps)
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        plain = run_backtest(frame, _synthetic_spec(), params)
        assert np.isfinite(plain["summary"]["sharpe_session"])
        both = run_backtest(
            frame.assign(overseas_half_spread=np.nan),
            _synthetic_spec(session_model="us_rth_ovn"),
            params,
        )
        assert len(plain["trades"]) >= 2
        assert (both["trades"]["exit_session"] == "rth").all()
        pd.testing.assert_frame_equal(both["trades"].drop(columns="exit_session"), plain["trades"])
        assert np.array_equal(both["equity"]["equity"].to_numpy(), plain["equity"]["equity"].to_numpy())
        assert both["summary"]["sharpe_session"] == plain["summary"]["sharpe_session"]

    def test_ovn_sharpe_samples_once_a_day():
        # Three RTH sessions with two windows between them. sharpe_session
        # reads equity at the RTH closes -- one sample per trading day, the
        # scale us_rth reports on -- not at every session end.
        stamps = (
            _minutes("2026-01-05 22:30", 40)
            .append(_minutes("2026-01-06 09:00", 40))
            .append(_minutes("2026-01-06 22:30", 40))
            .append(_minutes("2026-01-07 09:00", 40))
            .append(_minutes("2026-01-07 22:30", 40))
        )
        spec = _synthetic_spec(session_model="us_rth_ovn")
        session_id = build_masks(spec, stamps)[0]
        assert session_id[-1] == 4, "five sessions"
        sample = sharpe_sample_bars(spec, stamps, session_id)
        assert np.flatnonzero(sample).tolist() == [39, 119, 199], "the three RTH closes"
        every = sharpe_sample_bars(_synthetic_spec(), stamps, session_id)
        assert np.flatnonzero(every).tolist() == [39, 79, 119, 159, 199]
        s = _base_spread(200)
        s[50:56] = 3.0
        s[56:130] = -3.0
        s[57:130:2] = -2.9
        s[130:136] = 3.0
        s[136:] = -3.0
        frame = ovn_frame(s, stamps, half=0.0001)
        result = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))
        eq = result["equity"]["equity"].to_numpy()[[39, 119, 199]]
        r = np.diff(eq) / eq[:-1]
        by_hand = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        assert abs(result["summary"]["sharpe_session"] - by_hand) < 1e-12
        # a frame that ends inside a window keeps its last bar, so no PnL is dropped
        short = sharpe_sample_bars(spec, stamps[:150], session_id[:150])
        assert np.flatnonzero(short).tolist() == [39, 119, 149]

    def test_ovn_nothing_fills_after_the_day_close():
        # The window's clock includes 13:45, but TAIFEX stops at 13:45:00. An
        # exit signal on the 13:44 bar must not fill on the 13:45 row at a
        # forward-filled futures price; it fills at the next RTH open.
        stamps = (
            _minutes("2026-01-05 22:30", 60)
            .append(_minutes("2026-01-06 13:16", 30))  # 13:16 .. 13:45
            .append(_minutes("2026-01-06 22:30", 10))
        )
        assert stamps[89].strftime("%H:%M") == "13:45"
        spec = _synthetic_spec(session_model="us_rth_ovn")
        masks = build_masks(spec, stamps)
        assert not masks[1][89] and not masks[2][89], "the 13:45 row takes no fill"
        assert masks[1][88] and masks[2][88]
        s = _base_spread(100)
        s[55:60] = 3.0
        s[60:88] = 2.9  # stays out through the window ...
        s[88:] = -3.0  # ... and reverts on the 13:44 bar
        frame = ovn_frame(s, stamps, half=0.0001)
        trades = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))["trades"]
        assert len(trades) >= 1
        first = trades.iloc[0]
        assert first["exit_signal_ts"] == stamps[88], "the exit signal is the 13:44 bar's"
        assert first["exit_ts"] == stamps[90], "and it fills at the RTH open, not at 13:45"
        assert first["exit_session"] == "rth"
        assert not (trades["entry_ts"] == stamps[89]).any()

    def test_ovn_exit_z_used_is_the_threshold_that_fired():
        spec = _synthetic_spec(session_model="us_rth_ovn")
        stamps = ovn_stamps(60, 30, 10)
        s = _base_spread(100)
        s[55:60] = 3.0
        frame = ovn_frame(s, stamps, half=0.0001)
        strict = Params(window=10, entry_z=2.0, exit_z=2.0)
        out = run_backtest(frame, spec, replace(strict, ovn_exit_z=0.0))["trades"]
        assert out["exit_reason"].iloc[0] == "signal" and out["exit_session"].iloc[0] == "ovn"
        assert out["exit_z_used"].iloc[0] == 0.0, "the overnight threshold fired, so it is the one recorded"
        held = run_backtest(frame, spec, strict)["trades"]
        assert held["exit_z_used"].iloc[0] == 2.0

    def test_ovn_fill_reads_its_own_tier():
        # Price tiers on an overnight bar: the futures half of the book is
        # half the tick of the tier holding the FILL price, plus the quote.
        tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
        spec = _synthetic_spec(session_model="us_rth_ovn", price_tiers=tiers)
        stamps = ovn_stamps(60, 30, 10)
        s = _base_spread(100)
        s[55:60] = 3.0
        s[60:] = -3.0
        s[61::2] = -2.9
        frame = ovn_frame(s, stamps, half=0.02)
        # the exit fill bar (61, overnight) opens at 99.9 and closes at 100.0
        tw_close = np.full(100, 99.0)
        tw_open = np.full(100, 99.0)
        tw_open[61], tw_close[61] = 99.9, 100.0
        frame["tw_close"] = frame["tw_close_filled"] = tw_close
        frame["tw_open"] = tw_open
        fair_c = tw_close * (200 + s) / (200 - s)
        frame["overseas_close"] = frame["fair"] = fair_c
        frame["overseas_open"] = tw_open * (200 + s) / (200 - s)
        frame["spread"] = (fair_c - tw_close) / (fair_c + tw_close) * 200
        disp, ref, tick = resolve_displacement(spec, frame)
        assert tick[61] == 0.5 and abs(disp[61] - 100 * (0.25 + 0.02)) < 1e-12
        trades = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))["trades"]
        t = trades.iloc[0]
        assert t["exit_ts"] == stamps[61] and t["tw_exit"] == 99.9
        expected = t["contracts"] * spec.multiplier * (0.1 / 2 + 0.02)
        assert abs(t["exit_cost_crossing"] - expected) < 1e-6, (
            "an overnight fill at 99.9 pays half a 0.1 tick plus the quote"
        )
        audit_trades(frame, spec, trades)

    # us_ovn: the overnight window alone, two Taipei days, a tiered tick.
    def us_ovn_stamps(a: int, b: int) -> pd.DatetimeIndex:
        return _minutes("2026-01-06 09:00", a).append(_minutes("2026-01-07 09:00", b))

    ovn_tiers = (PriceTier(0.0, 0.1, 0.05, 60.0), PriceTier(100.0, 0.5, 0.25, 100.0))

    def test_us_ovn_sessions_and_book():
        spec = _synthetic_spec(session_model="us_ovn", price_tiers=ovn_tiers)
        stamps = us_ovn_stamps(40, 40)
        assert (build_masks(spec, stamps)[0] == np.repeat([0, 1], 40)).all()
        try:
            build_masks(spec, stamps.append(_minutes("2026-01-07 22:30", 5)))
        except RuntimeError:
            pass
        else:
            raise AssertionError("a bar outside the window must be refused on us_ovn")
        try:
            build_masks(replace(spec, entry_sessions="ovn"), stamps)
        except RuntimeError:
            pass
        else:
            raise AssertionError("us_ovn has no session to choose")
        # Short on day one, reversion on day two; tw at 100 sits in the 0.5 tier.
        s = _base_spread(80)
        s[35:40] = 3.0
        s[40:] = -3.0
        s[41::2] = -2.9
        frame = ovn_frame(s, stamps, half=0.02)
        disp, ref, tick = resolve_displacement(spec, frame)
        assert np.allclose(disp, 100 * (0.25 + 0.02)) and (ref == 1.0).all() and (tick == 0.5).all()
        result = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))
        trades = result["trades"]
        assert len(trades) == 1, f"expected 1 trade, got {len(trades)}"
        t = trades.iloc[0]
        assert t["entry_session"] == "ovn" and t["exit_session"] == "ovn"
        assert t["entry_ts"] == stamps[36] and t["exit_ts"] == stamps[41]
        assert abs(t["exit_cost_crossing"] - 10 * 1000 * (0.25 + 0.02)) < 1e-6
        assert abs(t["tick_value_twd"] - 0.5 * 1000) < 1e-9
        audit_trades(frame, spec, trades)
        # Every bar of this frame is an overnight bar, so us_rth_ovn must
        # trade it identically: the new model adds a guard, not a rule.
        both = run_backtest(
            frame, _synthetic_spec(session_model="us_rth_ovn", price_tiers=ovn_tiers),
            Params(window=10, entry_z=2.0, exit_z=0.0),
        )["trades"]
        pd.testing.assert_frame_equal(trades, both)

    def test_session_flat():
        # A short opened late in the first session that a strict exit holds
        # to the end of the data. Flat closes it at the session's last bar,
        # at its close; the entry does not move.
        spec = _synthetic_spec()
        stamps = _minutes("2026-01-05 22:30", 60).append(_minutes("2026-01-06 22:30", 40))
        s = _base_spread(100)
        s[55:58] = 3.0
        frame = _synthetic_frame(s, stamps)
        strict = Params(window=10, entry_z=2.0, exit_z=2.0)
        held_run = run_backtest(frame, spec, strict)
        held = held_run["trades"]
        assert len(held) == 1 and held["exit_reason"].iloc[0] == "end_of_data"
        assert "session_flat" not in held_run["summary"]["params"]
        flat_run = run_backtest(frame, spec, replace(strict, session_flat=True))
        flat = flat_run["trades"]
        assert len(flat) >= 1
        t = flat.iloc[0]
        assert t["entry_ts"] == held["entry_ts"].iloc[0], "the entry must not move"
        assert t["exit_reason"] == "session_end" and t["exit_ts"] == stamps[59]
        assert t["tw_exit_basis"] == "close"
        assert flat_run["summary"]["params"]["session_flat"] is True
        audit_trades(frame, spec, flat)
        assert (
            pd.DatetimeIndex(flat["exit_ts"]).normalize()
            == pd.DatetimeIndex(flat["entry_ts"]).normalize()
        ).all()

    def test_session_flat_only_touches_what_is_carried():
        # A tape whose only trade opens and closes inside one session, far
        # from its end: nothing is carried and nothing is due on a closing
        # bar, so flat has nothing to do -- trades and equity are the
        # default's to the last bit. (Comparing session_flat=False with the
        # default would compare the default with itself.)
        spec = _synthetic_spec()
        stamps = _minutes("2026-01-05 22:30", 60).append(_minutes("2026-01-06 22:30", 40))
        s = _base_spread(100)
        s[30:33] = 3.0
        s[33:36] = -3.0
        frame = _synthetic_frame(s, stamps)
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        base = run_backtest(frame, spec, params)
        flat = run_backtest(frame, spec, replace(params, session_flat=True))
        assert len(base["trades"]) >= 1
        assert (base["trades"]["exit_reason"] == "signal").all()
        pd.testing.assert_frame_equal(base["trades"], flat["trades"])
        assert (base["equity"]["equity"].to_numpy() == flat["equity"]["equity"].to_numpy()).all()

    def test_session_flat_takes_no_entry_on_the_closing_bar():
        # A signal on the bar before a session's last: the default fills it
        # at the last bar's open and carries it. Under flat that fill would
        # be closed one minute later at the same bar's close, paying two
        # books for nothing -- so the closing bar takes no entry at all.
        spec = _synthetic_spec()
        stamps = _minutes("2026-01-05 22:30", 60).append(_minutes("2026-01-06 22:30", 40))
        s = _base_spread(100)
        s[58] = 3.0
        frame = _synthetic_frame(s, stamps)
        strict = Params(window=10, entry_z=2.0, exit_z=2.0)
        carried = run_backtest(frame, spec, strict)["trades"]
        assert len(carried) == 1 and carried["entry_ts"].iloc[0] == stamps[59]
        flat = run_backtest(frame, spec, replace(strict, session_flat=True))["trades"]
        assert not (flat["entry_ts"] == flat["exit_ts"]).any() if len(flat) else True
        assert not (pd.DatetimeIndex(flat["entry_ts"]) == stamps[59]).any() if len(flat) else True

    def test_flat_and_halt_close_before_the_1345_row():
        # An overnight window ends on its 13:45 row, which takes no fill. A
        # session_end close and a halt close both land on 13:44.
        stamps = _minutes("2026-01-06 13:06", 40).append(_minutes("2026-01-07 13:06", 40))
        assert stamps[39].strftime("%H:%M") == "13:45" and stamps[38].strftime("%H:%M") == "13:44"
        spec = _synthetic_spec(session_model="us_ovn")
        s = _base_spread(80)
        s[30:34] = 3.0
        frame = ovn_frame(s, stamps, half=0.0001)
        strict = Params(window=10, entry_z=2.0, exit_z=2.0, session_flat=True)
        trades = run_backtest(frame, spec, strict)["trades"]
        assert len(trades) >= 1
        t = trades.iloc[0]
        assert t["exit_reason"] == "session_end" and t["exit_ts"] == stamps[38], t["exit_ts"]
        audit_trades(frame, spec, trades)
        # the halt rule: a gap longer than halt_gap_hours after day one
        gap = _minutes("2026-01-06 13:06", 40).append(_minutes("2026-01-12 13:06", 40))
        halted = _synthetic_spec(session_model="us_ovn", weekend_force_close=True)
        _, entry_ok, _, force, is_halt = build_masks(halted, gap)
        assert force[38] and is_halt[38] and not force[39], "the halt close is the 13:44 bar's"
        assert not entry_ok[:40].any()
        # and on a model with no such row the halt bar is the session's last
        plain = _synthetic_spec(weekend_force_close=True)
        rth_gap = _minutes("2026-01-05 22:30", 40).append(_minutes("2026-01-12 22:30", 40))
        _, _, _, force, is_halt = build_masks(plain, rth_gap)
        assert force[39] and is_halt[39] and not force[38]

    # --- ex-dividend ---------------------------------------------------------
    EX_AT = pd.Timestamp("2026-01-06 09:00", tz=TAIPEI_TZ)

    def _ex_case(
        settled: list[tuple[str, float]] | None = None,
        *,
        rate: float = -0.09,
        tail: dict[int, float] | None = None,
        cap: float | None = 0.02,
        events: tuple[str, ...] = ("2026-01-06 09:00",),
    ):
        """Two TAIFEX day sessions around a dividend at 09:00 of the second.

        The spread alternates +/-0.1 around 0, the fair drops by ``rate`` at
        the event and alternates around the base after it. ``settled`` is the
        funding file from the event on (default: the hour's own and the
        dividend, as Binance settles them); ``tail`` adds spread units to bars
        counted from the event. Returns (frame, spec, bar of the event).
        """
        import tempfile

        stamps = _minutes("2026-01-05 08:45", 300).append(_minutes("2026-01-06 08:45", 300))
        ex = int(stamps.searchsorted(EX_AT))
        s = _base_spread(600)
        fair = 100.0 * (200 + s) / (200 - s)
        fair[ex:] *= 1 + rate
        s = (fair - 100.0) / (fair + 100.0) * 200
        for offset, extra in (tail or {}).items():
            s[ex + offset] += extra
        if settled is None:
            settled = [("2026-01-06 09:00:00", -0.0007), ("2026-01-06 09:00:01", rate)]
        rows = [("2026-01-05 08:00:00", 0.0001), *settled]
        path = _synthetic_funding(
            pd.DatetimeIndex([pd.Timestamp(t, tz=TAIPEI_TZ) for t, _ in rows]),
            [value for _, value in rows],
            Path(tempfile.mkdtemp()),
        )
        spec = _synthetic_spec(
            session_model="taifex_grid", funding_bars=path, ex_events=events, ordinary_funding_cap=cap
        )
        return _synthetic_frame(s, stamps), spec, ex

    EX_OFF = Params(100, 2.0, 0.5, funding=True)
    EX_ON = Params(100, 2.0, 0.5, funding=True, ex_settle_minutes=60.0)

    def test_ex_dividend_statistics():
        # Every bar's statistics, against a loop that builds each window by
        # hand; and the bars' own spreads are what they were.
        for params in (EX_ON, Params(100, 2.0, 0.5, funding=True, ex_settle_minutes=60.0,
                                     sigma_kind="dev_rms", sigma_window=50)):
            frame, spec, ex = _ex_case()
            sig = compute_signals(frame, spec, params)
            old = compute_signals(frame, spec, replace(params, ex_settle_minutes=None))
            assert np.array_equal(sig["spread"], frame["spread"].to_numpy())
            for key in ("mean", "std"):
                assert np.array_equal(sig[key][: ex + 1], old[key][: ex + 1], equal_nan=True), (
                    f"{key}: the event's own bar and those before it stay on the old base"
                )
            fair, tw = frame["fair"].to_numpy(), frame["tw_close_filled"].to_numpy()
            for i in (ex + 1, ex + 40, ex + 99, ex + 100, ex + 180):
                def rebased_mean(j):
                    values = []
                    for k in range(j - 99, j + 1):
                        f = fair[k] * (0.91 if k < ex else 1.0)
                        values.append((f - tw[k]) / (f + tw[k]) * 200)
                    return np.mean(values), values
                mean, window = rebased_mean(i)
                assert abs(sig["mean"][i] - mean) < 1e-9, f"mean at event+{i - ex}"
                if params.sigma_kind == "sma":
                    assert abs(sig["std"][i] - np.std(window, ddof=1)) < 1e-9
                else:
                    dev = []
                    for j in range(i - 49, i + 1):
                        m, values = rebased_mean(j)
                        dev.append((values[-1] - m) ** 2)
                    assert abs(sig["std"][i] - np.sqrt(np.mean(dev))) < 1e-9
            # and it matters: the untouched window is still walking there
            assert abs(old["mean"][ex + 1] - frame["spread"][ex + 1]) > 5
            assert abs(sig["mean"][ex + 1] - frame["spread"][ex + 1]) < 0.2

    def test_ex_dividend_blocks_entries():
        # A dislocation inside the first hour takes no entry, the same one after
        # it does; without the rule the drop itself is bought.
        for offset, taken in ((-10, False), (59, False), (60, True)):
            frame, spec, ex = _ex_case(tail={offset: 5.0})
            trades = run_backtest(frame, spec, EX_ON)["trades"]
            assert len(trades) == int(taken), f"event{offset:+d}: {len(trades)} trades"
            if taken:
                assert trades.iloc[0]["entry_signal_ts"] == EX_AT + pd.Timedelta(hours=1)
                assert trades.iloc[0]["side"] == "short"
        frame, spec, ex = _ex_case()
        bought = run_backtest(frame, spec, EX_OFF)["trades"]
        assert bought.iloc[0]["side"] == "long" and bought.iloc[0]["entry_signal_ts"] == EX_AT
        # the evening before is not the event's day
        sig = compute_signals(frame, spec, EX_ON)
        assert sig["valid"][299] and not sig["valid"][300], "blocked from the 08:45 open"

    def test_ex_dividend_none_settled():
        # A reserved date that pays nothing: one ordinary funding, or none. The
        # statistics are left alone, and nothing is entered until the bars from
        # before the event have left them.
        for settled in ([("2026-01-06 09:00:00", -0.0007)], [("2026-01-06 10:00:00", 0.0)]):
            frame, spec, ex = _ex_case(settled, rate=0.0)
            sig, old = compute_signals(frame, spec, EX_ON), compute_signals(frame, spec, EX_OFF)
            assert sig["ex_dividends"][0].rate is None
            assert np.array_equal(sig["mean"], old["mean"], equal_nan=True)
            assert not sig["valid"][300 : ex + 99].any() and sig["valid"][ex + 99 :].all()
            assert np.array_equal(sig["valid"][:300], old["valid"][:300])
        # one alone, past what an ordinary funding can be, is the dividend
        frame, spec, _ = _ex_case([("2026-01-06 09:00:01", -0.09)])
        assert compute_signals(frame, spec, EX_ON)["ex_dividends"][0].rate == -0.09
        # and one of two is, however small
        frame, spec, _ = _ex_case(
            [("2026-01-06 09:00:00", 0.0001), ("2026-01-06 09:00:01", -0.004)], rate=-0.004
        )
        assert compute_signals(frame, spec, EX_ON)["ex_dividends"][0].rate == -0.004

    def test_ex_dividend_funding_pays_back_the_drop():
        # Short the perp across the event: the drop is a gain on the price and
        # the dividend takes it back, to the last cent when it is charged on the
        # price it came off. Marked at the bar that books it, 9% of it is left.
        frame, spec, ex = _ex_case(
            [("2026-01-06 09:00:01", -0.09)], tail={k: 5.0 for k in range(-20, 0)}
        )
        before = float(frame["overseas_close"][ex - 1])
        # a fill at the next open books the settlement, one second into the
        # event's minute, on the bar after it; a fill at a close, on that minute's
        for fill_at, booked in (("next_open", ex + 1), ("signal", ex)):
            # an exit no z reaches: held to the end
            held = Params(100, 2.0, 60.0, funding=True, fill_at=fill_at)
            trade = run_backtest(frame, spec, held)
            audit_trades(frame, spec, trade["trades"], fill_at=fill_at)
            t = trade["trades"].iloc[0]
            assert t["side"] == "short" and t["entry_ts"] < EX_AT < t["exit_ts"]
            assert abs(t["funding_twd"] - 0.09 * before * t["qty"]) < 1e-6
            funding = load_funding(spec, pd.DatetimeIndex(frame["timestamp"]), fill_at)
            assert funding["dividend_mark"][booked] == ex - 1 and funding["rate"][booked] == 0.0
            assert funding["count"][booked] == 1
            equity = trade["equity"]["equity"].to_numpy()
            assert abs(equity[-1] - spec.capital_twd - trade["trades"]["net_pnl"].sum()) < 1e-6

    def test_ex_dividend_refusals():
        frame, spec, _ = _ex_case()
        stats = frame.assign(stat_mean=0.0, stat_std=1.0)
        cases = [
            (frame, spec, replace(EX_ON, funding=False), "needs funding"),
            (frame, spec, replace(EX_ON, ex_settle_minutes=-1.0), "finite and >= 0"),
            (stats, spec, replace(EX_ON, stats_source="frame"), "somebody else's"),
            (frame, replace(spec, ex_events=()), EX_ON, "lists no ex-dividend"),
        ]
        frame2, unlisted, _ = _ex_case(events=("2026-01-07 09:00",))
        cases.append((frame2, unlisted, EX_ON, "ex_events does not list"))
        # charging funding is enough to meet the unlisted dividend
        cases.append((frame2, unlisted, EX_OFF, "ex_events does not list"))
        frame3, uncovered, _ = _ex_case([])
        cases.append((frame3, uncovered, EX_ON, "before the ex-dividend listed"))
        for bars, pair, params, message in cases:
            try:
                run_backtest(bars, pair, params)
            except (ValueError, RuntimeError) as exc:
                assert message in str(exc), f"{message!r} not in {exc}"
            else:
                raise AssertionError(f"must be refused: {message}")

    def test_ex_dividend_outside_the_bars_changes_nothing():
        # The rule switched on over bars that hold no event is the engine as it
        # was, bit for bit; so is a pair whose list lies elsewhere.
        frame, spec, ex = _ex_case(tail={-120: 5.0, -60: -5.0})
        frame = frame.iloc[: ex - 5].reset_index(drop=True)
        off, on = run_backtest(frame, spec, EX_OFF), run_backtest(frame, spec, EX_ON)
        assert len(off["trades"]) >= 1 and on["summary"]["ex_dividends"] == []
        assert off["trades"].equals(on["trades"]) and off["equity"].equals(on["equity"])
        plain = run_backtest(frame, replace(spec, ex_events=(), ordinary_funding_cap=None), EX_OFF)
        assert plain["trades"].equals(off["trades"]) and plain["equity"].equals(off["equity"])

    def test_fill_at_signal_is_the_signal_bars_close():
        # Every price and width by hand from the bar that signalled. The opens
        # are nonsense: a fill that reads one shows.
        spec = _synthetic_spec()
        frame = _book_tape("short")
        n = len(frame)
        frame = frame.assign(
            tw_open=7.0, overseas_open=7.0, fx_open=7.0,
            disp_sell=0.003 + np.arange(n) * 1e-5, disp_buy=0.011 + np.arange(n) * 1e-5,
        )
        params = Params(10, 2.0, 0.0, book_cost="frame", fill_at="signal")
        result = run_backtest(frame, spec, params)
        trades = result["trades"]
        audit_trades(frame, spec, trades, book_cost="frame", fill_at="signal")
        assert len(trades) == 1 and trades.iloc[0]["side"] == "short"
        t = trades.iloc[0]
        assert t["entry_ts"] == t["entry_signal_ts"] and t["exit_ts"] == t["exit_signal_ts"]
        assert t["exit_reason"] == "signal" and t["exit_ts"] > t["entry_ts"]
        later = run_backtest(frame, spec, replace(params, fill_at="next_open"))["trades"].iloc[0]
        assert t["entry_signal_ts"] == later["entry_signal_ts"], "when it fills is not what it decides"
        a, b = (frame.index[frame["timestamp"] == t[k]][0] for k in ("entry_ts", "exit_ts"))
        for i, side, width, notional in (
            (a, "entry", frame["disp_sell"][a], t["entry_notional"]),
            (b, "exit", frame["disp_buy"][b], t["contracts"] * spec.multiplier * frame["tw_close"][b]),
        ):
            assert t[f"tw_{side}"] == frame["tw_close"][i] and t[f"os_{side}"] == frame["overseas_close"][i]
            assert t[f"tw_{side}_basis"] == "close"
            assert abs(t[f"{side}_cost_crossing"] - notional * width / 100) < 1e-9
        equity = result["equity"]["equity"].to_numpy()
        assert abs(equity[-1] - spec.capital_twd - trades["net_pnl"].sum()) < 1e-6
        assert result["summary"]["params"]["fill_at"] == "signal"
        # the audit knows which of the two the run was
        for wrong, right in ((trades, "next_open"), (later.to_frame().T, "signal")):
            try:
                audit_trades(frame, spec, wrong, book_cost="frame", fill_at=right)
            except RuntimeError:
                continue
            raise AssertionError(f"the audit must refuse the other kind of fill as {right}")
        # nor does the right price excuse the wrong bar
        minute = pd.Timedelta(minutes=1)
        for name in ("entry_signal_ts", "exit_signal_ts"):
            try:
                audit_trades(frame, spec, trades.assign(**{name: trades[name] - minute}),
                             book_cost="frame", fill_at="signal")
            except RuntimeError as exc:
                assert "did not fill on the bar" in str(exc)
            else:
                raise AssertionError(f"the audit must read {name}")

    def test_fill_at_signal_is_next_open_when_nothing_moves():
        # Where every open is the close before it, filling a moment earlier is
        # filling at the same price: the same trades for the same money.
        spec = _synthetic_spec()
        rng = np.random.default_rng(7)
        frame = _synthetic_frame(np.cumsum(rng.normal(0, 0.05, 1500)) * 0.3 + rng.normal(0, 0.2, 1500),
                                 _minutes("2026-01-05 00:00", 1500))
        frame["overseas_open"] = frame["overseas_close"].shift(1).fillna(frame["overseas_close"][0])
        params = Params(50, 1.5, 0.3)
        now = run_backtest(frame, spec, replace(params, fill_at="signal"))["trades"]
        later = run_backtest(frame, spec, params)["trades"]
        closed = later["exit_reason"] == "signal"
        assert closed.sum() > 20 and len(now) == len(later)
        for name in ("entry_signal_ts", "exit_signal_ts", "side"):
            assert now[name][closed].equals(later[name][closed]), name
        for name in ("os_entry", "os_exit", "qty", "gross_pnl", "net_pnl"):
            assert np.allclose(now[name][closed].astype(float), later[name][closed].astype(float), atol=1e-6), name
        assert ((later["entry_ts"] - now["entry_ts"])[closed] == pd.Timedelta(minutes=1)).all()

    def test_fill_at_signal_funding_boundaries():
        # A second into the minute it opens on, the position is not there yet; a
        # second into the one it closes on, it still is.
        import tempfile

        frame = _book_tape("short")
        spec = _synthetic_spec()
        params = Params(10, 2.0, 0.0, fill_at="signal")
        t = run_backtest(frame, spec, params)["trades"].iloc[0]
        a, b = (frame.index[frame["timestamp"] == t[k]][0] for k in ("entry_ts", "exit_ts"))
        assert b - a >= 2
        rates = {a: 0.001, a + 1: 0.002, b: 0.004, b + 1: 0.008}
        path = _synthetic_funding(
            pd.DatetimeIndex([frame["timestamp"][i] + pd.Timedelta(seconds=1) for i in rates]),
            list(rates.values()), Path(tempfile.mkdtemp()),
        )
        funded = replace(spec, funding_bars=path)
        trades = run_backtest(frame, funded, replace(params, funding=True))["trades"]
        audit_trades(frame, funded, trades, fill_at="signal")
        paid = -sum(rates[i] * frame["overseas_close"][i] * t["qty"] for i in (a + 1, b))
        assert trades.iloc[0]["funding_settlements"] == 2
        assert abs(trades.iloc[0]["funding_twd"] - paid) < 1e-9, "the short is paid for the two inside"

    def test_fill_at_signal_opens_nothing_it_may_not():
        # The last bar closes what is open and opens nothing; a close-only
        # Friday night takes no order, and none is left over for Monday.
        spec = _synthetic_spec()
        params = Params(10, 2.0, 0.0, fill_at="signal")
        s = _base_spread(60)
        s[59] = 3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 60))
        assert compute_signals(frame, spec, params)["z_short"][59] > 2.0
        assert len(run_backtest(frame, spec, params)["trades"]) == 0
        spec = _synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
        stamps = _minutes("2026-01-09 08:45", 100).append(
            [_minutes("2026-01-09 17:25", 100), _minutes("2026-01-12 08:45", 60)]
        )
        s = _base_spread(260)
        s[150:155] = 3.0
        s[199] = 3.0
        frame = _synthetic_frame(s, stamps)
        assert compute_signals(frame, spec, params)["z_short"][150] > 2.0
        result = run_backtest(frame, spec, params)
        assert len(result["trades"]) == 0
        assert result["summary"]["cancelled_entries_delay"] == 0, "an order not sent is not kept"
        # a position carried into the halt is still closed by it
        s = _base_spread(260)
        s[50:200] = 3.0
        frame = _synthetic_frame(s, stamps)
        t = run_backtest(frame, spec, replace(params, exit_z=60.0))["trades"].iloc[0]
        assert t["exit_reason"] == "halt" and t["exit_ts"] == stamps[199]
        try:
            run_backtest(frame, spec, replace(params, fill_at="close"))
        except ValueError as exc:
            assert "fill_at" in str(exc)
        else:
            raise AssertionError("an unknown fill_at must be refused")

    print("engine self-tests:")
    check("one trade at the expected bar", test_one_trade)
    check("displacement gates entry", test_displacement_gates_entry)
    check("entry delay cancels", test_entry_delay_cancel)
    check("missing open is labelled close-basis", test_fill_basis_labelled)
    check("weekend halt force-close (taifex grid)", test_weekend_force_close)
    check("roll break closes on the old contract's last print, labelled roll", test_roll_break_closes_on_the_last_print)
    check("roll break: an order from the old contract is cancelled", test_roll_cancels_an_order_from_the_old_contract)
    check("night-session start is per pair (15:00 clock)", test_night_start_clock)
    check("weekend rule off: position rides through the halt", test_weekend_rule_off_rides_through)
    check("tick regime resolved at entry", test_tick_regime_at_entry)
    check("price tiers: a one-tier schedule is the date path bit for bit", test_price_tiers_empty_is_default)
    check("price tiers follow the bar's own price", test_price_tiers_follow_the_bar_price)
    check("price tiers: a fill is costed in the tier of its own fill price", test_price_tier_is_the_fills_own)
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
    check("hole guard off: the window counts bars, as live does", test_hole_guard_off_trades_through_the_hole)
    check("sigma_ddof=0 is the population std; refused where it means nothing", test_sigma_ddof_population)
    check("tw_lots sizes by contracts, audited", test_fixed_lots)
    check("statistics read from the frame: fed its own, the engine is itself", test_stats_from_frame)
    check("a profile is a command line: expanded, overridable, refused when unknown", test_profiles_are_command_lines)
    check("--overseas-fee-bps overrides a bps leg, recorded only when given", test_overseas_fee_bps_override)
    check("displacement scale 1.0 is the default path", test_displacement_scale_default_identical)
    check("displacement scale moves gate and charge together", test_displacement_scale_prices_and_gates)
    check("measured book fed the regime's width is the default path", test_book_frame_regime_values_identical)
    check("measured book: each side gates and is charged its own width", test_book_frame_sides_gate_and_charge)
    check("measured book: missing, zero, NaN or unknown is refused", test_book_frame_refuses_missing_or_empty)
    check("measured book: the summary names the book it used", test_book_frame_names_the_book_it_used)
    check("measured book replaces the overnight book, not the fill's tick", test_book_frame_replaces_the_overnight_book)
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
    check("us_rth_ovn: RTH, overnight, RTH are sessions in clock order", test_ovn_sessions_in_clock_order)
    check("us_rth_ovn: an overnight fill pays half a tick + its quoted half-spread", test_ovn_quoted_book_prices_the_fill)
    check("us_rth_ovn: rth / ovn entry policies", test_ovn_entry_policies)
    check("ovn_exit_z judges exits on overnight bars only", test_ovn_exit_threshold_on_overnight_bars_only)
    check("us_rth_ovn with no overnight bar is us_rth, trades equity and Sharpe", test_ovn_model_without_a_window_is_us_rth)
    check("us_rth_ovn: sharpe_session samples once a trading day", test_ovn_sharpe_samples_once_a_day)
    check("us_rth_ovn: nothing fills on the 13:45 row", test_ovn_nothing_fills_after_the_day_close)
    check("ovn_exit_z: exit_z_used is the threshold that fired", test_ovn_exit_z_used_is_the_threshold_that_fired)
    check("us_rth_ovn: an overnight fill reads the tier of its own price", test_ovn_fill_reads_its_own_tier)
    check("us_ovn: one session per window, quoted book at the tiered tick", test_us_ovn_sessions_and_book)
    check("session_flat closes at every session's last bar, at its close", test_session_flat)
    check("session_flat changes nothing where nothing is carried", test_session_flat_only_touches_what_is_carried)
    check("session_flat: the closing bar takes no entry", test_session_flat_takes_no_entry_on_the_closing_bar)
    check("overnight window: flat and halt closes land on 13:44, not the 13:45 row", test_flat_and_halt_close_before_the_1345_row)
    check("ex-dividend: the window is on the new base, against an independent loop", test_ex_dividend_statistics)
    check("ex-dividend: no entry from the day's open until the book has settled", test_ex_dividend_blocks_entries)
    check("ex-dividend: a reserved date with none settled waits the window out", test_ex_dividend_none_settled)
    check("ex-dividend: the funding pays back the drop, at the price it came off", test_ex_dividend_funding_pays_back_the_drop)
    check("ex-dividend: unpaid, unlisted or uncovered is refused", test_ex_dividend_refusals)
    check("ex-dividend: none inside the bars is the engine bit for bit", test_ex_dividend_outside_the_bars_changes_nothing)
    check("fill at the signal: its own bar's closes and widths, by hand", test_fill_at_signal_is_the_signal_bars_close)
    check("fill at the signal is the next open where nothing moves between", test_fill_at_signal_is_next_open_when_nothing_moves)
    check("fill at the signal: funding by the second it settled", test_fill_at_signal_funding_boundaries)
    check("fill at the signal: nothing opens where nothing may", test_fill_at_signal_opens_nothing_it_may_not)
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
        "--fill-at",
        choices=list(FILL_ATS),
        default="next_open",
        help="'next_open' (default): an order fills at the next bar's open. 'signal': at the "
        "close of the bar that gave the signal, as the live system's does.",
    )
    parser.add_argument(
        "--ex-settle-minutes",
        type=float,
        default=None,
        help="Put the statistics on the base after an ex-dividend (the pair's ex_events, "
        "at the rate its funding file settled) and take entries again this many minutes "
        "after it. Needs --funding. Default: the window averages across the drop.",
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
        ex_settle_minutes=args.ex_settle_minutes,
        fill_at=args.fill_at,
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


def main(argv: list[str]) -> int:
    from lib.profiles import expand_profile

    argv, profile = expand_profile(argv)
    if profile is not None:
        print("profile ->", " ".join(argv))
        for gap in profile.not_emulated:
            print("  not emulated:", gap)
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not (args.pair and args.window and args.entry_z is not None and args.exit_z is not None):
        raise SystemExit("--pair, --window, --entry-z and --exit-z are required")

    spec = spec_from_args(args)
    params = params_from_args(args)
    spread_path = args.spread_file or paths.feature(spec.name, "spread_1m")
    frame = load_spread_frame(spread_path, spec)
    result = run_backtest(frame, spec, params)
    audit_trades(
        frame,
        spec,
        result["trades"],
        displacement_scale=params.displacement_scale,
        book_cost=params.book_cost,
        fill_at=params.fill_at,
    )
    print("independent trade audit passed")
    if params.fx_accounts:
        audit_fx_ledger(result, spec)
        print("FX account ledger closes")

    summary = result["summary"]
    stamp_overrides(summary, args)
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
        + (f"_exdiv{params.ex_settle_minutes:g}" if params.ex_settle_minutes is not None else "")
        + ("_fillsig" if params.fill_at == "signal" else "")
        + (f"_stats{summary['statistics']['fingerprint']}" if "statistics" in summary else "")
        + (f"_lots{spec.tw_lots}" if spec.tw_lots is not None else "")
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
