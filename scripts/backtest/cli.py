"""A run's command line, and the way back to it from the run's own record.

    argv  --parse_args-->  args  --spec_from_args, params_from_args-->  a run
    summary.json  --argv_from_record-->  argv

A run is a pair, a Params and the few things a command line may override of
the pair's registry entry. Both halves are tables -- Params' own declarations
and OVERRIDES below -- so a setting cannot be accepted here and dropped from
the record, or recorded and not passed back.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import fields, replace
from pathlib import Path

from backtest.params import KNOBS, Params, typed
from lib import paths
from lib.pairs import PairSpec, get_pair

# The flag takes a shorter choice than the registry's name for the model.
FEE_MODELS = {"bps": "bps", "ibkr": "ibkr_adr"}

# What a command line may override of a run besides Params: flag, the suffix
# it gives the run's default name, argparse's arguments.
OVERRIDES = (
    ("--entry-sessions", "in{}", {
        "choices": ("all", "rth"), "help": "us_rth_ovn only: which sessions may OPEN a position.",
    }),
    ("--exit-sessions", "out{}", {
        "choices": ("all", "rth"),
        "help": "us_rth_ovn only: which sessions may CLOSE a position. rth needs --entry-sessions rth.",
    }),
    ("--weekend-close", "weekend{}", {
        "choices": ("on", "off"),
        "help": "Override the halt/weekend rule. off lets positions ride through a TAIFEX halt with the "
        "perp leg live and unmanageable -- a research switch, not a trading option; the frame has no "
        "bars inside the gap, so nothing that happens there is visible to the backtest.",
    }),
    ("--overseas-fee", "fee{}", {
        "choices": tuple(FEE_MODELS),
        "help": "Override the overseas leg's fee model: bps (taker bps of notional) or ibkr (IBKR's per-share schedule).",
    }),
    ("--overseas-fee-bps", "fee{}bps", {
        "type": float, "help": "Override the registry's taker rate for a bps overseas leg.",
    }),
    ("--tw-lots", "lots{}", {
        "type": int, "help": "Size every position at this many TW contracts instead of by leg notional.",
    }),
    ("--spread-file", "file{}", {
        "type": Path, "help": "Run on this spread file instead of the pair's own.",
    }),
)

# Params an old run may have on record though the engine no longer has them,
# with the value at which each did nothing. Any other value is refused by
# name: the engine that read it is at archive/main-2026-12-22.
REMOVED = {"mean_kind": "sma", "sweep": "end", "cost_bps": 0.0}


def dest(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_")


def add_settings(parser: argparse.ArgumentParser) -> None:
    """Every knob and every override, as flags."""
    for f in KNOBS:
        parser.add_argument(f.metadata["flag"], dest=f.name, default=f.default, **f.metadata["argument"])
    for flag, _, argument in OVERRIDES:
        parser.add_argument(flag, default=None, **argument)


def parse_args(argv: list[str], description: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--pair")
    parser.add_argument(
        "--profile", default=None,
        help="A named set of flags for the pair (lib/profiles.py), e.g. 'live': what "
        "the live system trades. Expanded before parsing; flags typed beside it win.",
    )
    parser.add_argument("--window", type=int, help="bars")
    parser.add_argument("--entry-z", type=float)
    parser.add_argument("--exit-z", type=float)
    add_settings(parser)
    parser.add_argument("--tag", default=None, help="Run directory name under data/runs/")
    return parser.parse_args(argv)


def params_from_args(args: argparse.Namespace) -> Params:
    return Params(**{f.name: getattr(args, f.name) for f in fields(Params)})


def spec_from_args(args: argparse.Namespace) -> PairSpec:
    """The registry entry with the command line's overrides applied."""
    spec = get_pair(args.pair)
    if args.entry_sessions:
        spec = replace(spec, entry_sessions=args.entry_sessions)
    if args.exit_sessions:
        spec = replace(spec, exit_sessions=args.exit_sessions)
    if args.weekend_close:
        spec = replace(spec, weekend_force_close=args.weekend_close == "on")
    if args.overseas_fee:
        spec = replace(spec, overseas_fee_model=FEE_MODELS[args.overseas_fee])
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


def recorded_path(path: Path) -> str:
    """A file as a record names it: relative to the repo where it is inside it."""
    path = Path(path).resolve()
    try:
        return path.relative_to(paths.REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def stamp_overrides(summary: dict, args: argparse.Namespace) -> None:
    """Record the overrides given, but for the sessions and the fee model,
    which every summary has."""
    if args.tw_lots is not None:
        summary["tw_lots"] = args.tw_lots
    if args.weekend_close:
        summary["weekend_close"] = args.weekend_close
    if args.overseas_fee_bps is not None:
        summary["overseas_fee_bps"] = args.overseas_fee_bps
    if args.spread_file:
        summary["spread_file"] = recorded_path(args.spread_file)


def overrides_tag(args: argparse.Namespace) -> str:
    """The overrides given, as suffixes: two runs that differ in one of them
    must not write to the same directory. '' when there are none."""
    out = ""
    for flag, tag, _ in OVERRIDES:
        value = getattr(args, dest(flag))
        if value is None or (flag.endswith("-sessions") and value == "all"):
            continue
        if flag == "--spread-file":
            value = f"-{value.stem}-{hashlib.sha1(recorded_path(value).encode()).hexdigest()[:6]}"
        out += "_" + tag.format(typed(value))
    return out


# ---- back from a record ----


class Unforwardable(Exception):
    """A record holds something no command line can ask for."""


def argv_from_record(summary: dict) -> list[str]:
    """The command line behind a run's summary.

    Every recorded parameter is passed back or refused by name. A key skipped
    in silence would re-run the run as something else: a drift would then
    look like a code regression, and no drift at all -- where the knob
    happened not to bind -- would look like proof.
    """
    if "kind" in summary:
        raise Unforwardable(f"a {summary['kind']}, not one run")
    left = dict(summary["params"])
    fx = dict(left.pop("fx", None) or {})
    if fx:
        left["fx_accounting"], left["usd_capital_twd"] = fx.pop("accounting"), fx.pop("usd_capital_twd", None)
        left.update(fx)
    argv = ["--pair", summary["pair"]]
    for name in ("window", "entry_z", "exit_z"):
        argv += [f"--{name.replace('_', '-')}", typed(left.pop(name))]
    if left.get("sigma_window") is not None and int(left["sigma_window"]) == int(argv[3]):
        del left["sigma_window"]  # recorded as the bars used; the default is the window's
    for f in KNOBS:
        value = left.pop(f.name, f.default)
        if value != f.default:
            if value not in f.metadata["argument"].get("choices", (value,)):
                raise Unforwardable(f"the summary records {f.name} {value!r}, which this engine does not have")
            argv += [f.metadata["flag"]] if isinstance(f.default, bool) else [f.metadata["flag"], typed(value)]
    unknown = sorted(k for k, v in left.items() if k not in REMOVED or v != REMOVED[k])
    if unknown:
        raise Unforwardable(f"the summary records {unknown}, which this engine does not have")

    for flag, _, _ in OVERRIDES:
        value = summary.get(dest(flag))
        if flag == "--overseas-fee":
            value = {model: choice for choice, model in FEE_MODELS.items()}.get(summary.get("overseas_fee_model"))
        if value is None or (flag.endswith("-sessions") and value == "all"):
            continue
        argv += [flag, typed(value)]
    return argv
