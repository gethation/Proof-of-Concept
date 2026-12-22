"""Does every tracked run under data/runs still reproduce, byte for byte?

    python scripts/report/reproduce.py --list          # show what it would run
    python scripts/report/reproduce.py --check         # compare in memory, write nothing
    python scripts/report/reproduce.py                 # run everything, then diff
    python scripts/report/reproduce.py --only qff_     # one family at a time

Every output here is deterministic (no timestamps in summary.json; every
resample is seeded) and everything but equity.csv and the EV study's bars.csv
is tracked -- so **git itself is the diff tool**. This script keeps no golden
copy and hashes nothing: it re-runs, then asks whether
`git status --porcelain data/runs/<tag>` is empty. When it is not, `git diff`
names the run and the line.

**The invocation is reconstructed from each run's own recorded output**, never
from a hand-written table, which would rot the first time a study's parameters
changed and fail silently by reproducing the wrong thing. A run records its
pair and Params; a grid's swept axes are the distinct values in its own
table. Only GRID_FLAGS is guessed -- a grid's session and fee flags are
recorded nowhere but its tag name.

main tracks the three runs that are configuration and nothing else, so what
this script reconstructs today is three engine invocations. The study
reconstructions went with the scripts they called, to the tag
archive/main-2026-09-08.

Two failure modes are worth naming. A dirty diff on anything in
RECONSTRUCTION_GUESSED is more likely a wrong command than a code regression:
fix the reconstruction until the baseline is clean, and only then treat drift
as evidence. And a reconstruction that writes to the wrong directory leaves
the real one untouched and therefore clean -- reported as WROTE NOTHING here,
because a check that passes without running is worse than no check.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "data" / "runs"

# The five grids differ by flags that live nowhere but their tag. Everything
# else about them -- pair, windows, entry_z, exit_z -- is read back out of
# grid.csv, so only the part that is genuinely unrecorded is written down here.
GRID_FLAGS = {
    "grid_qff_tsm": [],
    "grid_ccf_umc": [],
    "grid_qff_tsm_day": ["--entry-sessions", "day"],
    # The night grids close in the night session too: entry-only reproduces
    # neither (Sharpe off by up to 1.77), both flags reproduce both exactly.
    "grid_qff_tsm_night_feebps": ["--entry-sessions", "night", "--exit-sessions", "night",
                                  "--overseas-fee", "bps"],
    "grid_qff_tsm_night_feeibkr": ["--entry-sessions", "night", "--exit-sessions", "night",
                                   "--overseas-fee", "ibkr"],
}

# summary.json names the fee model; the CLI takes a shorter choice.
FEE_MODEL_TO_FLAG = {"bps": "bps", "ibkr_adr": "ibkr"}

# Directories whose command this script guesses rather than reads back.
RECONSTRUCTION_GUESSED = set(GRID_FLAGS)


def sh(*parts: str) -> str:
    return " ".join(parts)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(x: float) -> str:
    """Render a float the way it was typed on the command line, not as 1.0e0."""
    s = f"{float(x):g}"
    return s


class Unforwardable(Exception):
    """A run records something this script does not know how to pass back."""


def threshold_args(params: dict) -> list[str]:
    """The engine flags for a summary's ``params`` block -- all of it.

    Every key is consumed here or the run is refused by name. Before this, a
    key the function had never heard of was skipped, and the run was re-run
    as something else: a funding run without funding, a session-flat run
    carrying overnight. A drift then looked like a code regression, and no
    drift at all -- where the knob happened not to bind -- looked like proof.
    """
    left = dict(params)
    out = ["--window", str(int(left.pop("window"))),
           "--entry-z", fmt(left.pop("entry_z")),
           "--exit-z", fmt(left.pop("exit_z"))]
    for key, flag in (("night_entry_z", "--night-entry-z"), ("night_exit_z", "--night-exit-z")):
        value = left.pop(key, None)
        if value is not None:
            out += [flag, fmt(value)]
    # Knobs are emitted only when they are not the default -- passing a
    # default changes nothing but makes every command in --list longer than
    # the one a person would have typed. sigma_window follows sigma_kind: it
    # is meaningless while the sigma is the level std.
    mean_kind = left.pop("mean_kind", "sma")
    if mean_kind != "sma":
        out += ["--mean-kind", mean_kind]
    sigma_kind = left.pop("sigma_kind", "sma")
    sigma_window = left.pop("sigma_window", None)
    if sigma_kind != "sma":
        out += ["--sigma-kind", sigma_kind]
        if sigma_window is not None:
            out += ["--sigma-window", str(int(sigma_window))]
    mean_sessions = left.pop("mean_sessions", None)
    if mean_sessions is not None:
        out += ["--mean-sessions", str(int(mean_sessions))]
    if left.pop("funding", False):
        out += ["--funding"]
    scale = left.pop("displacement_scale", 1.0)
    if scale != 1.0:
        out += ["--displacement-scale", fmt(scale)]
    phase = left.pop("phase", None)
    if phase:
        for key, flag in (("open_minutes", "--open-minutes"), ("open_entry_z", "--open-entry-z"),
                          ("close_minutes", "--close-minutes"), ("close_entry_z", "--close-entry-z")):
            if phase.get(key) is not None:
                out += [flag, fmt(phase[key])]
    ovn_exit_z = left.pop("ovn_exit_z", None)
    if ovn_exit_z is not None:
        out += ["--ovn-exit-z", fmt(ovn_exit_z)]
    if left.pop("session_flat", False):
        out += ["--session-flat"]
    book_cost = left.pop("book_cost", "regime")
    if book_cost != "regime":
        out += ["--book-cost", book_cost]
    sigma_ddof = left.pop("sigma_ddof", 1)
    if sigma_ddof != 1:
        out += ["--sigma-ddof", str(int(sigma_ddof))]
    if not left.pop("hole_guard", True):
        out += ["--no-hole-guard"]
    stats_source = left.pop("stats_source", "rolling")
    if stats_source != "rolling":
        out += ["--stats-source", stats_source]
    # Account-level FX is recorded only when in use (engine.recorded_extras).
    fx = left.pop("fx", None)
    if fx:
        out += ["--fx-accounting", fx["accounting"]]
        if fx.get("usd_capital_twd") is not None:
            out += ["--usd-capital-twd", fmt(fx["usd_capital_twd"])]
        if fx.get("sweep", "end") != "end":
            out += ["--fx-sweep", fx["sweep"]]
        if fx.get("cost_bps"):
            out += ["--fx-cost-bps", fmt(fx["cost_bps"])]
    if left:
        raise Unforwardable(
            f"summary records params {sorted(left)}, which reproduce.py cannot pass back"
        )
    return out


def session_args(summary: dict) -> list[str]:
    out = []
    for key, flag in (("entry_sessions", "--entry-sessions"), ("exit_sessions", "--exit-sessions")):
        val = summary.get(key)
        # "all" is the default; passing it changes nothing but adds noise.
        if val and val != "all":
            out += [flag, val]
    # The summary records the model's internal name; the flag takes the choice.
    fee = FEE_MODEL_TO_FLAG.get(summary.get("overseas_fee_model", ""))
    if fee:
        out += ["--overseas-fee", fee]
    # Command-line overrides the engine records only when they were given.
    if summary.get("weekend_close"):
        out += ["--weekend-close", summary["weekend_close"]]
    if summary.get("spread_file"):
        out += ["--spread-file", summary["spread_file"]]
    if summary.get("tw_lots") is not None:
        out += ["--tw-lots", str(int(summary["tw_lots"]))]
    if summary.get("overseas_fee_bps") is not None:
        out += ["--overseas-fee-bps", fmt(summary["overseas_fee_bps"])]
    return out


def parse_grid_axes(path: Path) -> dict[str, list[str]]:
    """The swept axes are the distinct values in the grid's own output."""
    import csv

    axes: dict[str, list[str]] = {"window": [], "entry_z": [], "exit_z": []}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for key in axes:
                if row[key] not in axes[key]:
                    axes[key].append(row[key])
    for key in axes:
        axes[key].sort(key=float)
    return axes


def classify(tag: str, d: Path) -> tuple[str, list[str] | None, str]:
    """Return (kind, argv, note). argv None means it cannot be reproduced."""
    summary_path = d / "summary.json"
    if tag in GRID_FLAGS and (d / "grid.csv").exists() and not summary_path.exists():
        pair = "ccf_umc" if "ccf_umc" in tag else "qff_tsm"
        axes = parse_grid_axes(d / "grid.csv")
        argv = ["scripts/report/grid.py", "--pair", pair,
                "--windows", ",".join(axes["window"]),
                "--entry-z", ",".join(axes["entry_z"]),
                "--exit-z", ",".join(axes["exit_z"]),
                *GRID_FLAGS[tag], "--tag", tag]
        return "grid", argv, "axes read from grid.csv; flags from tag name"

    if tag.startswith("study_walk_forward_"):
        scheme = tag.rsplit("_", 1)[-1]
        return "walk_forward", ["scripts/research/walk_forward.py", "--scheme", scheme], ""

    if summary_path.exists():
        s = read_json(summary_path)
        if "params" in s and (d / "trades.csv").exists():
            try:
                argv = ["scripts/backtest/engine.py", "--pair", s["pair"],
                        *threshold_args(s["params"]), *session_args(s), "--tag", tag]
            except Unforwardable as exc:
                return "unknown", None, str(exc)
            return "engine", argv, ""
        return "unknown", None, "summary.json records results but no invocation"

    return "unknown", None, "no summary.json and no recognised shape"


def self_test() -> None:
    """A recorded run must parse back to the Params that made it.

    Built on the engine's own two functions -- what a run records
    (recorded_params) and what a command line means (params_from_args) -- so
    neither side is copied here. Every field of Params must have a sample
    below: a new knob with none fails this test before it can reach a
    tracked run it would silently drop out of.
    """
    from dataclasses import fields, replace

    from backtest.engine import Params, parse_args, params_from_args, recorded_params

    samples = {
        "night_entry_z": 2.5, "night_exit_z": 0.25,
        "mean_kind": "session_mean", "sigma_kind": "dev_ewm", "sigma_window": 995,
        "mean_sessions": 3, "displacement_scale": 1.5, "funding": True,
        "open_minutes": 30.0, "open_entry_z": 3.0, "close_minutes": 20.0, "close_entry_z": 2.2,
        "fx_accounting": "accounts", "usd_capital_twd": 764000.0, "fx_sweep": "monthly",
        "fx_cost_bps": 1.5, "ovn_exit_z": -1.0, "session_flat": True, "book_cost": "frame",
        "sigma_ddof": 0, "hole_guard": False, "stats_source": "frame",
    }
    base = Params(window=1560, entry_z=1.5, exit_z=0.5)
    required = {"window", "entry_z", "exit_z"}
    names = {f.name for f in fields(Params)} - required
    missing = sorted(names - set(samples))
    assert not missing, f"Params fields with no reproduce sample: {missing}"

    def resolved(params: Params) -> Params:
        # A run records the sigma window it used, not the None that meant
        # "the same as window"; the two are one configuration.
        return replace(params, sigma_window=params.sigma_bars)

    def round_trip(params: Params) -> Params:
        argv = ["--pair", "x", *threshold_args(recorded_params(params))]
        return resolved(params_from_args(parse_args(argv)))

    assert round_trip(base) == resolved(base), "the default Params must come back as itself"
    full = replace(base, **samples)
    assert round_trip(full) == resolved(full), "every knob together must come back as itself"
    for name, value in samples.items():
        # A knob that means nothing alone rides with the one that reads it:
        # sigma_window with a deviation sigma, the fx knobs with accounts
        # mode, a phase's length with its threshold (the engine refuses a
        # length without one).
        extra = {}
        if name == "sigma_window":
            extra = {"sigma_kind": "dev_ewm"}
        elif name in ("usd_capital_twd", "fx_sweep", "fx_cost_bps"):
            extra = {"fx_accounting": "accounts"}
        elif name in ("open_minutes", "open_entry_z"):
            extra = {"open_minutes": 30.0, "open_entry_z": 3.0}
        elif name in ("close_minutes", "close_entry_z"):
            extra = {"close_minutes": 20.0, "close_entry_z": 2.2}
        extra.pop(name, None)
        one = replace(base, **{name: value}, **extra)
        assert round_trip(one) == resolved(one), f"{name} does not survive the round trip"

    # a key nobody taught this script is refused by name, not skipped
    try:
        threshold_args({**recorded_params(base), "a_knob_from_the_future": 1})
    except Unforwardable as exc:
        assert "a_knob_from_the_future" in str(exc)
    else:
        raise AssertionError("an unknown recorded param must be refused")
    # the overrides main() records are passed back
    args = session_args({"entry_sessions": "rth", "exit_sessions": "rth",
                         "overseas_fee_model": "ibkr_adr", "weekend_close": "off",
                         "spread_file": "data/features/x/spread_1m.csv", "tw_lots": 1})
    assert args == ["--entry-sessions", "rth", "--exit-sessions", "rth", "--overseas-fee", "ibkr",
                    "--weekend-close", "off", "--spread-file", "data/features/x/spread_1m.csv",
                    "--tw-lots", "1"]
    parse_args(["--pair", "x", *args])  # and the engine accepts every one of them

    # A profile is a command line, so a profile run must come back from its
    # own record with no help from the profile: the same Params and the same
    # registry entry with the same overrides.
    from backtest.engine import spec_from_args, stamp_overrides
    from lib.profiles import PROFILES

    for name, by_pair in PROFILES.items():
        for key, profile in by_pair.items():
            typed = parse_args(profile.argv)
            spec, params = spec_from_args(typed), params_from_args(typed)
            record = {"params": recorded_params(params), "entry_sessions": spec.entry_sessions,
                      "exit_sessions": spec.exit_sessions, "overseas_fee_model": spec.overseas_fee_model}
            if spec.tw_lots is not None:
                record["tw_lots"] = spec.tw_lots
            stamp_overrides(record, typed)
            again = parse_args(["--pair", spec.name, *threshold_args(record["params"]), *session_args(record)])
            assert resolved(params_from_args(again)) == resolved(params), f"profile {name}/{key}: Params drift"
            assert spec_from_args(again) == spec, f"profile {name}/{key}: registry overrides drift"
    print("reproduce self-tests: all passed")


def check_in_memory(plan: list[tuple[str, str, list[str] | None, str]]) -> int:
    """Re-run each engine run in this process and compare its trades.csv and
    summary.json with the tracked ones. Nothing is written, so it is safe on a
    dirty tree and quick enough for tests/run.py --full. The charts and
    equity.csv are outside it, as is any run another script made."""
    from functools import lru_cache

    from backtest import engine

    load = lru_cache(maxsize=None)(engine.load_spread_frame)
    wrong = 0
    for tag, kind, cmd, note in plan:
        if kind != "engine":
            print(f"  NOT CHECKED    {tag}  {note or kind}")
            wrong += 1
            continue
        result, _, _ = engine.run_from_args(engine.parse_args(cmd[1:]), load)
        drift = []
        for name, now in engine.record_files(result).items():
            then = (RUNS / tag / name).read_text(encoding="utf-8")
            if now != then:
                pairs = zip(now.splitlines(), then.splitlines())
                line = next((k for k, (a, b) in enumerate(pairs, 1) if a != b), "end")
                drift.append(f"{name} from line {line}")
        wrong += bool(drift)
        print(f"  {'DRIFT' if drift else 'OK':14s} {tag}  {', '.join(drift)}")
    print(f"{len(plan) - wrong}/{len(plan)} tracked runs come back byte for byte")
    return 1 if wrong or not plan else 0


def git_dirty(rel: str) -> list[str]:
    out = subprocess.run(["git", "status", "--porcelain", "--", rel],
                         cwd=REPO, capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines() if ln.strip()]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="substring filter on the run tag")
    ap.add_argument("--list", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--check", action="store_true",
                    help="re-run in memory and compare with the tracked files; writes nothing")
    ap.add_argument("--keep-going", action="store_true", help="do not stop at the first drift")
    ap.add_argument("--self-test", action="store_true",
                    help="check that a recorded run parses back to the Params that made it")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0

    tracked = subprocess.run(["git", "ls-files", "data/runs"], cwd=REPO,
                             capture_output=True, text=True).stdout.split()
    tags = sorted({Path(p).relative_to("data/runs").parts[0] for p in tracked})
    if args.only:
        tags = [t for t in tags if args.only in t]

    plan = [(t, *classify(t, RUNS / t)) for t in tags]

    if args.list:
        for tag, kind, cmd, note in plan:
            if cmd is None:
                print(f"  UNREPRODUCIBLE  {tag:52s} {note}")
            else:
                star = " *" if tag in RECONSTRUCTION_GUESSED else "  "
                print(f"{star}{kind:14s}  {tag}")
                print(f"                  python {sh(*cmd)}")
                if note:
                    print(f"                  ({note})")
        print(f"\n{len(plan)} tracked run directories; "
              f"{sum(1 for p in plan if p[2] is None)} unreproducible.")
        print("* = invocation partly guessed, not read back from the run's own output")
        return 0

    if args.check:
        return check_in_memory(plan)

    results, failed, uncovered = [], False, {}
    for tag, kind, cmd, _note in plan:
        rel = f"data/runs/{tag}"
        if cmd is None:
            results.append((tag, "UNREPRODUCIBLE", _note))
            continue
        before = git_dirty(rel)
        if before:
            results.append((tag, "DIRTY BEFORE", f"{len(before)} file(s) already modified"))
            failed = True
            if not args.keep_going:
                break
            continue
        t0 = time.time()
        proc = subprocess.run([sys.executable, *cmd], cwd=REPO,
                              capture_output=True, text=True)
        secs = time.time() - t0
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
            results.append((tag, "SCRIPT FAILED", tail[0][:90]))
            failed = True
            if not args.keep_going:
                break
            continue
        # A reconstruction that writes to the WRONG directory leaves the real
        # one untouched, and an untouched directory is trivially clean -- which
        # would report OK for a run that never actually re-ran. Insist the run
        # rewrote its own files before believing the diff.
        if not any(p.stat().st_mtime >= t0 - 1 for p in (RUNS / tag).rglob("*") if p.is_file()):
            results.append((tag, "WROTE NOTHING", "target directory untouched; check --tag"))
            failed = True
            if not args.keep_going:
                break
            continue
        # Charts are written by equity_chart.py / equity_compare.py, not by the
        # run, and equity_compare's arguments are recorded nowhere -- so a
        # tracked .html this pass did not rewrite is outside the check, and an
        # unchanged file is indistinguishable from a correct one. Say so rather
        # than let the OK cover it.
        stale = [p for p in (RUNS / tag).rglob("*.html")
                 if p.is_file() and p.stat().st_mtime < t0 - 1]
        if stale:
            uncovered[tag] = len(stale)
        dirty = git_dirty(rel)
        if dirty:
            results.append((tag, "DRIFT", f"{len(dirty)} file(s): " + dirty[0].strip()[:70]))
            failed = True
            if not args.keep_going:
                break
        else:
            results.append((tag, "OK", f"{secs:.0f}s"))
        print(f"  {results[-1][1]:14s} {tag}  ({secs:.0f}s)", flush=True)

    print("\n== reproduce ==")
    width = max((len(t) for t, _, _ in results), default=10)
    for tag, status, note in results:
        print(f"  {status:14s} {tag:{width}s}  {note}")
    if uncovered:
        n = sum(uncovered.values())
        print(f"\n  {n} tracked chart(s) in {len(uncovered)} run(s) were not rewritten by "
              "this pass\n  and are therefore UNCHECKED -- unchanged here does not mean "
              "correct:")
        for tag in sorted(uncovered):
            print(f"    {tag}")
        print("  Charts come from equity_chart.py / equity_compare.py; regenerate them by\n"
              "  hand after any change that moves the run they draw.")
    ok = sum(1 for _, s, _ in results if s == "OK")
    print(f"\n{ok}/{len(results)} reproduced byte for byte.")
    if failed:
        print("A DRIFT row means the run no longer reproduces: `git diff data/runs/<tag>`")
        print("names the file and the line. For rows marked * by --list, suspect the")
        print("reconstruction before suspecting the code.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
