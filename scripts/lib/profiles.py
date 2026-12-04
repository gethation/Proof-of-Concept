"""Settings profiles: a name for a command line.

A profile is the flags somebody would otherwise type, per pair, and nothing
more. ``engine.py --profile live --pair ccf_umc`` is expanded to those flags
before the arguments are parsed, the user's own flags follow them and win, and
the run records every knob the usual way -- so reproduce.py re-runs a profile
run from its record without knowing profiles exist, and a profile that changes
tomorrow cannot change what yesterday's run directory says it was.

Nothing here is a default. The registry's entries, the three tracked runs and
every command that does not say ``--profile`` are untouched.

``live`` -- what Project Lux trades, as far as the history can carry it
======================================================================
Read off Lux's execute configs and code on 2026-12-05 (the live system has
changed its ccf_umc cell once already, B0 -> B0p on 2026-10-28; when it
changes again this file changes, and old run directories still say what they
ran). Each flag stands for one thing live does that this repo's defaults do
not:

* the cell: window, thresholds, the estimator;
* ``--sigma-ddof 0``: the live indicator keeps running sums, a population std;
* ``--no-hole-guard``: live's window counts bars whatever the calendar did;
* ``--tw-lots 1``: live trades fixed lots, not a notional;
* ``--fx-accounting accounts``: live's real PnL is the overseas leg's USD PnL
  at the exit rate plus the TW leg, with the principal sitting in USD on the
  overseas venue -- not a notional converted in and out on every trade;
* ccf_umc: the overnight window feeds the statistics and trades only in RTH
  (B0p), so the pair is ccf_umc_ovn with entries and exits kept to ``rth``;
* qff_tsm: the leg is Binance's perpetual at its 4 bps fee, funding charged.

``NOT_EMULATED`` lists what live does that no flag reproduces on history; the
engine prints it with the expansion so the gap is never silent.
scripts/report/live_parity.py measures those gaps against Lux's own record.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    pair: str  # the registry entry the profile runs on
    flags: tuple[str, ...]  # engine.py flags, as typed
    not_emulated: tuple[str, ...] = ()

    @property
    def argv(self) -> list[str]:
        return ["--pair", self.pair, *self.flags]


# Ordered by what scripts/report/live_parity.py measured on ccf_umc's live
# record (2026-09-08..12-05): the first is most of the gap, and it is in the
# data, not in any rule.
_LIVE_COMMON_GAPS = (
    "the futures price: live reads the quote's middle and decides on both "
    "legs' bid and ask; the history holds last trades, half a tick from the "
    "middle whenever the book is one tick wide and carried forward through "
    "the minutes with no print (about half of them on CCF)",
    "restarts: live re-seeds its window from fetched history at every restart "
    "(its sigma then differs from one continuous window's by 6-10% at the "
    "median), and misses the sessions it was down for",
    "contract switch: live moves to the next contract 5 business days before "
    "expiry, only when flat, and re-seeds its statistics from the new "
    "contract's own history; the history here is one continuous front-month "
    "series that rolls at expiry",
    "live fills one to three seconds after the minute it decides on, about "
    "35 TWD a fill pair worse than the quote it decided on; here at the next "
    "bar's open, at the modelled width",
)

PROFILES: dict[str, dict[str, Profile]] = {
    "live": {
        "ccf_umc": Profile(
            pair="ccf_umc_ovn",
            flags=(
                "--window", "1560", "--entry-z", "1.25", "--exit-z", "0.5",
                "--entry-sessions", "rth", "--exit-sessions", "rth",
                "--sigma-ddof", "0", "--no-hole-guard", "--tw-lots", "1",
                # ~0.76 of one lot's leg: what the IBKR account held per lot
                "--fx-accounting", "accounts", "--usd-capital-twd", "85000",
            ),
            not_emulated=_LIVE_COMMON_GAPS,
        ),
        "qff_tsm": Profile(
            pair="qff_tsm_binance",
            flags=(
                "--window", "2340", "--entry-z", "1.5", "--exit-z", "0.25",
                "--night-entry-z", "2.5", "--night-exit-z", "0.25",
                "--sigma-kind", "dev_ewm", "--sigma-window", "995",
                "--no-hole-guard", "--tw-lots", "1",
                "--funding", "--overseas-fee-bps", "4",
                # ~0.28 of one lot's leg: the Binance margin at 4x
                "--fx-accounting", "accounts", "--usd-capital-twd", "65000",
            ),
            not_emulated=_LIVE_COMMON_GAPS,
        ),
    },
}


def get_profile(name: str, pair: str) -> Profile:
    try:
        by_pair = PROFILES[name]
    except KeyError:
        raise SystemExit(f"Unknown profile {name!r}. Available: {', '.join(sorted(PROFILES))}") from None
    try:
        return by_pair[pair]
    except KeyError:
        raise SystemExit(
            f"Profile {name!r} has no settings for pair {pair!r}. It covers: {', '.join(sorted(by_pair))}"
        ) from None


def expand_profile(argv: list[str]) -> tuple[list[str], Profile | None]:
    """``--profile NAME --pair P ...`` -> the profile's flags, then the rest.

    Returns the argv to parse and the profile it came from (None when the
    command line names none, in which case argv comes back untouched). The
    user's own flags are kept after the profile's, so they win; ``--pair`` and
    ``--profile`` themselves are consumed here.
    """
    name = pair = None
    rest: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        key, eq, inline = token.partition("=")
        if key in ("--profile", "--pair"):
            if eq:
                value = inline
            else:
                if i + 1 >= len(argv):
                    raise SystemExit(f"{key} needs a value")
                i += 1
                value = argv[i]
            if key == "--profile":
                name = value
            else:
                pair = value
        else:
            rest.append(token)
        i += 1
    if name is None:
        return list(argv), None
    if pair is None:
        raise SystemExit("--profile needs --pair")
    profile = get_profile(name, pair)
    return [*profile.argv, *rest], profile
