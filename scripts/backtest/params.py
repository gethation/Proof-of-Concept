"""What a run can be told to do, each setting declared once.

A knob is one field of Params: its default, its flag, its help and the suffix
it gives a run's default name are declared together. The command line, the
record in a run's summary and the way back from a record to a command line
(backtest/cli.py) are all read off that declaration, so adding a knob is:
declare it here, use it in the engine, and give tests/test_cli.py and
tests/test_events.py a second value to try -- both fail until they have one.

Every default is the engine without the knob, bit for bit.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

SIGMA_KINDS = ("sma", "dev_ewm")
FX_ACCOUNTINGS = ("notional", "accounts")
BOOK_COSTS = ("regime", "frame")
STATS_SOURCES = ("rolling", "frame")
FILL_ATS = ("next_open", "signal")


def typed(value) -> str:
    """A value as a person would type it, exactly."""
    if isinstance(value, float):
        short = f"{value:g}"
        return short if float(short) == value else repr(value)
    return str(value)


def knob(default, flag: str, help: str, *, tag: str | None = None, **argument):
    """A field of Params. ``tag`` is its suffix in a run's default name, with
    {} for the value; ``argument`` goes to argparse (type, choices)."""
    if isinstance(default, bool):
        argument["action"] = "store_false" if default else "store_true"
    return field(default=default, metadata={"flag": flag, "tag": tag, "argument": {"help": help, **argument}})


@dataclass(frozen=True)
class Params:
    window: int  # bars
    entry_z: float
    exit_z: float

    # Session-specific thresholds (taifex_grid pairs only). None inherits the
    # base value. A signal on a night bar is judged against night_entry_z; a
    # position OPENED on a night signal exits on night_exit_z wherever the
    # exit lands -- the exit threshold follows the entry, not the clock.
    night_entry_z: float | None = knob(
        None, "--night-entry-z", "Entry threshold for signals on TAIFEX night bars (default: --entry-z).",
        tag="ne{}", type=float,
    )
    night_exit_z: float | None = knob(
        None, "--night-exit-z", "Exit threshold for positions OPENED on a night signal (default: --exit-z).",
        tag="nx{}", type=float,
    )

    # The z-score's scale; its mean is always the rolling mean over
    # ``window``. "sma" is the std of the spread LEVEL over sigma_window;
    # "dev_ewm" is the EWMA RMS of (spread - mean), span sigma_window. Either
    # keeps the z-score's units, a deviation over a scale in spread units, so
    # displacement/sigma still converts the book width into z.
    sigma_kind: str = knob(
        "sma", "--sigma-kind",
        "Sigma estimator: sma, the std of the spread over --sigma-window; dev_ewm, the "
        "EWMA RMS of its deviation from the mean, span --sigma-window.",
        tag="s{}", choices=SIGMA_KINDS,
    )
    sigma_window: int | None = knob(
        None, "--sigma-window", "Bars for the sigma estimator (default: --window).", tag="sw{}", type=int
    )

    # Off is knowingly understating cost on a perpetual; see load_funding.
    funding: bool = knob(
        False, "--funding",
        "Charge the overseas leg's perpetual funding at every settlement the position is open "
        "across. Needs the pair to declare a funding series (scripts/ingest/funding.py); OKX "
        "serves only ~3 months, so settlements missing from the start of a sample are charged "
        "as zero.",
        tag="funding",
    )

    # "notional" marks the overseas leg as os_price * fx on its whole entry
    # notional, which is the same as converting the notional at entry and
    # back at exit on every trade, free. "accounts" holds two cash accounts
    # instead -- TWD (futures) and USD (overseas venue). usd_capital_twd of
    # the capital is converted to USD once, at the first bar's FX open. The
    # overseas leg's PnL, fees and funding are USD flows; the USD account is
    # marked at each bar's FX close, and everything comes home at the last.
    fx_accounting: str = knob(
        "notional", "--fx-accounting",
        "notional: the overseas leg is marked as price x FX on its whole notional, i.e. "
        "converted in and out on every trade for free. accounts: a TWD and a USD cash "
        "account; the USD leg's PnL stays USD until the last bar.",
        tag="fx{}", choices=FX_ACCOUNTINGS,
    )
    usd_capital_twd: float | None = knob(
        None, "--usd-capital-twd",
        "TWD of the capital converted to USD at the first bar (accounts mode; default: one leg's notional).",
        tag="usd{}", type=float,
    )

    # Where the book width comes from. "regime": the pair's regimes, tiers
    # and overnight quote -- one width for both sides. "frame": the spread
    # file carries the width bar by bar and side by side, in spread units, as
    # measured on the two books:
    #   disp_sell  sell the overseas leg, buy the TW leg (a short spread's
    #              entry, a long spread's exit)
    #   disp_buy   buy the overseas leg, sell the TW leg
    # Gate and charge read the same numbers: z_short = z - disp_sell / std,
    # z_long = z + disp_buy / std, and every fill is charged the side it
    # trades, at its own bar. It replaces the whole width, the overnight
    # quote and the tier's included: what the frame says is what the fill met.
    # The run's name carries the measured book's fingerprint instead of a tag.
    book_cost: str = knob(
        "regime", "--book-cost",
        "regime: the pair's one width for both sides. frame: the spread file's measured "
        "disp_sell / disp_buy columns, bar by bar.",
        choices=BOOK_COSTS,
    )
    # Displacement is a percentage of a price -- a fixed TWD tick over the
    # price level -- so scaling it by 1/k is exactly "the same instrument
    # quoted at k times the price", which sweeps a price level without
    # touching the spread series.
    displacement_scale: float = knob(
        1.0, "--displacement-scale", "Counterfactual multiplier on the measured book width.",
        tag="disp{}", type=float,
    )

    # --- what the live system does differently; lib/profiles.py turns them on ---
    sigma_ddof: int = knob(
        1, "--sigma-ddof",
        "Degrees of freedom of the level sigma: 1 sample, 0 population (the live indicator's running sums).",
        tag="ddof{}", type=int, choices=(0, 1),
    )
    hole_guard: bool = knob(
        True, "--no-hole-guard",
        "Do not invalidate bars whose statistics reach across a data hole (the live window "
        "counts bars whatever the calendar did between them).",
        tag="nohole",
    )
    # "frame" reads statistics somebody else kept, bar by bar: a live
    # system's own record (re-seeded at every restart and contract switch,
    # and so not recomputable from the bars), or a builder's per-contract
    # windows. A bar with no finite statistic is invalid; the hole rule does
    # not apply to statistics this engine did not build. The run's name
    # carries their fingerprint.
    stats_source: str = knob(
        "rolling", "--stats-source",
        "rolling: mean and sigma computed from the spread. frame: read from the spread file's "
        "stat_mean / stat_std columns.",
        choices=STATS_SOURCES,
    )

    # When the overseas perpetual goes ex-dividend (PairSpec.ex_events) its
    # price drops by the dividend and the TW leg does not move: the spread is on
    # a new base, and a rolling mean takes its whole window to walk there. A
    # number here puts the bars from before the event on the new base for the
    # statistics and takes entries again that many minutes after it. Needs
    # ``funding``: the drop is paid back by the special funding.
    ex_settle_minutes: float | None = knob(
        None, "--ex-settle-minutes",
        "At an ex-dividend of the overseas leg, put the statistics on the new base and hold entries "
        "back this many minutes (default: the window averages across the drop). Needs --funding.",
        tag="ex{}", type=float,
    )
    # An order fills at the next bar's open. "signal" fills it at the close of
    # the bar that gave it, on that bar's own book, which is how the live
    # system's dry-run fills. It is for comparing with that record: on a history
    # of last trades the close is not a quote anybody could still take.
    fill_at: str = knob(
        "next_open", "--fill-at",
        "next_open: the bar after the signal, at its open. signal: the signal bar's own close, as the "
        "live system's dry-run fills -- for comparing with that record only.",
        tag="at{}", choices=FILL_ATS,
    )

    @property
    def fx_accounts(self) -> bool:
        return self.fx_accounting == "accounts"

    @property
    def session_specific(self) -> bool:
        return self.night_entry_z is not None or self.night_exit_z is not None

    @property
    def sigma_bars(self) -> int:
        return self.window if self.sigma_window is None else int(self.sigma_window)

    def cell_tag(self) -> str:
        return f"w{self.window}_e{typed(self.entry_z)}_x{typed(self.exit_z)}"

    def knobs_tag(self) -> str:
        """Every knob away from its default as a name suffix; '' when none is."""
        out = ""
        for f in KNOBS:
            value = getattr(self, f.name)
            if value != f.default and f.metadata["tag"]:
                out += "_" + f.metadata["tag"].format(typed(value))
        return out


KNOBS = tuple(f for f in fields(Params) if f.metadata)

# Recorded in every summary; the rest only away from their defaults.
ALWAYS_RECORDED = ("night_entry_z", "night_exit_z", "sigma_kind", "sigma_window", "funding")


def recorded_params(params: Params) -> dict:
    """The ``params`` block of a run's summary: everything about the Params
    that the run's results depend on. cli.argv_from_record rebuilds the
    command line from this block alone."""
    out = {"window": params.window, "entry_z": params.entry_z, "exit_z": params.exit_z}
    for f in KNOBS:
        value = getattr(params, f.name)
        if f.name == "sigma_window":
            out[f.name] = params.sigma_bars  # the bars it used, not the None that meant "the same"
        elif f.name == "fx_accounting" and params.fx_accounts:
            out["fx"] = {"accounting": value, "usd_capital_twd": params.usd_capital_twd}
        elif f.name in ALWAYS_RECORDED or (value != f.default and f.name != "usd_capital_twd"):
            out[f.name] = value
    return out
