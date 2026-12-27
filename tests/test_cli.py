"""A run's command line, its record and its name are three views of one thing."""
from __future__ import annotations

from dataclasses import fields, replace

from backtest.cli import (
    OVERRIDES,
    Unforwardable,
    argv_from_record,
    overrides_tag,
    params_from_args,
    parse_args,
    spec_from_args,
    stamp_overrides,
)
from backtest.params import KNOBS, Params, recorded_params
from lib.profiles import PROFILES

BASE = Params(window=1560, entry_z=1.5, exit_z=0.5)
# One value away from the default for every knob, and what each needs beside it.
OTHER = {
    "night_entry_z": 2.5, "night_exit_z": 0.25, "sigma_kind": "dev_ewm", "sigma_window": 995, "funding": True,
    "fx_accounting": "accounts", "usd_capital_twd": 764123.456789, "book_cost": "frame",
    "displacement_scale": 0.123456789, "sigma_ddof": 0, "hole_guard": False, "stats_source": "frame",
    "ex_settle_minutes": 60.0, "fill_at": "signal",
}
WITH = {"usd_capital_twd": {"fx_accounting": "accounts"}}
FLAGS = {
    "--entry-sessions": "rth", "--exit-sessions": "rth", "--weekend-close": "off", "--overseas-fee": "bps",
    "--overseas-fee-bps": "4", "--tw-lots": "3", "--spread-file": "data/features/x/spread_1m.csv",
}


def record_of(argv: list[str]) -> dict:
    """The part of a summary that says what was run, as the engine writes it."""
    args = parse_args(argv)
    spec = spec_from_args(args)
    summary = {
        "pair": spec.name, "entry_sessions": spec.entry_sessions, "exit_sessions": spec.exit_sessions,
        "overseas_fee_model": spec.overseas_fee_model, "params": recorded_params(params_from_args(args)),
    }
    stamp_overrides(summary, args)
    return summary


def same_run(argv: list[str]) -> None:
    """argv -> record -> argv asks for the same Params, registry entry and file."""
    a, b = parse_args(argv), parse_args(argv_from_record(record_of(argv)))
    # a run records the sigma window it used, not the None that meant "the window's"
    pa, pb = (replace(p, sigma_window=p.sigma_bars) for p in (params_from_args(a), params_from_args(b)))
    assert pa == pb, f"{argv}: {pa} came back as {pb}"
    assert spec_from_args(a) == spec_from_args(b), argv
    assert record_of(argv).get("spread_file") == record_of(argv_from_record(record_of(argv))).get("spread_file")


def argv_of(params: Params) -> list[str]:
    return argv_from_record({"pair": "qff_tsm", "params": recorded_params(params)})


def test_every_knob_survives_the_round_trip():
    """a recorded run parses back to the Params that made it, each knob alone and all together"""
    assert set(OTHER) == {f.name for f in KNOBS}, "every knob needs another value here"
    assert {"window", "entry_z", "exit_z"} | set(OTHER) == {f.name for f in fields(Params)}
    same_run(argv_of(BASE))
    assert len(argv_of(BASE)) == 8, "a default is not passed back"
    same_run(argv_of(replace(BASE, **OTHER)))
    for name, value in OTHER.items():
        one = replace(BASE, **{name: value}, **WITH.get(name, {}))
        back = params_from_args(parse_args(argv_of(one)))
        assert getattr(back, name) == value, f"{name} does not survive the round trip"
        same_run(argv_of(one))


def test_every_override_survives_the_round_trip():
    """an override of the registry entry is recorded and passed back"""
    assert set(FLAGS) == {flag for flag, _, _ in OVERRIDES}, "every override needs a value here"
    cell = ["--window", "10", "--entry-z", "2", "--exit-z", "0"]
    for flag, value in FLAGS.items():
        pair = "ccf_umc_ovn" if flag.endswith("-sessions") else "qff_tsm"
        extra = ["--entry-sessions", "rth"] if flag == "--exit-sessions" else []
        argv = ["--pair", pair, *cell, *extra, flag, value]
        same_run(argv)
        assert flag in argv_from_record(record_of(argv)), f"{flag} is not passed back"
    for profile in (p for by_pair in PROFILES.values() for p in by_pair.values()):
        same_run(profile.argv)


def test_two_different_runs_have_two_names():
    """no two settings share a default run directory"""
    cell = ["--pair", "qff_tsm", "--window", "10", "--entry-z", "2", "--exit-z", "0"]
    names = {}
    variants = [("default", cell)]
    variants += [(name, [*cell, *argv_of(replace(BASE, **{name: value}))[8:]]) for name, value in OTHER.items() if name not in WITH]
    variants += [(flag, [*cell, flag, value]) for flag, value in FLAGS.items()]
    variants += [("another file", [*cell, "--spread-file", "data/features/y/spread_1m.csv"])]
    variants += [(f"{usd} USD", [*cell, "--fx-accounting", "accounts", "--usd-capital-twd", usd]) for usd in ("1000000", "1000001")]
    for what, argv in variants:
        args = parse_args(argv)
        name = params_from_args(args).knobs_tag() + overrides_tag(args)
        # these two are named by the fingerprint of what they read, which needs a run
        if what in ("book_cost", "stats_source"):
            continue
        assert name not in names, f"{what} and {names[name]} would write to the same directory"
        names[name] = what


def test_records_are_read_whole_or_refused():
    """a record from before a removal reads the same; a setting the engine lacks is refused by name"""
    now = {"pair": "qff_tsm", "params": recorded_params(replace(BASE, fx_accounting="accounts"))}
    old = {"pair": "qff_tsm", "params": {
        **now["params"], "mean_kind": "sma",
        "fx": {"accounting": "accounts", "usd_capital_twd": None, "sweep": "end", "cost_bps": 0.0},
    }}
    assert argv_from_record(old) == argv_from_record(now)
    fx = old["params"]["fx"]
    for extra, name in (
        ({"a_knob_from_the_future": 1}, "a_knob_from_the_future"),
        ({"mean_kind": "ewm"}, "mean_kind"),
        ({"ovn_exit_z": -1.0}, "ovn_exit_z"),
        ({"sigma_kind": "dev_rms"}, "dev_rms"),  # a value it had, of a knob it still has
        ({"fx": {**fx, "sweep": "monthly"}}, "sweep"),
    ):
        try:
            argv_from_record({"pair": "qff_tsm", "params": {**old["params"], **extra}})
        except Unforwardable as exc:
            assert name in str(exc)
        else:
            raise AssertionError(f"{name} must be refused")
    for kind in ("grid", "walk_forward"):  # many runs under one record
        try:
            argv_from_record({**now, "kind": kind})
        except Unforwardable as exc:
            assert kind in str(exc)
        else:
            raise AssertionError(f"a {kind} is not one run")
