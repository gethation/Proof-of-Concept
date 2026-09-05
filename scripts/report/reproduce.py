"""Does every tracked run under data/runs still reproduce, byte for byte?

    python scripts/report/reproduce.py --list          # show what it would run
    python scripts/report/reproduce.py                 # run everything, then diff
    python scripts/report/reproduce.py --only grid_    # one family at a time

Every output here is deterministic (no timestamps in summary.json; every
resample is seeded) and everything but equity.csv and the EV study's bars.csv
is tracked -- so **git itself is the diff tool**. This script keeps no golden
copy and hashes nothing: it re-runs, then asks whether
`git status --porcelain data/runs/<tag>` is empty. When it is not, `git diff`
names the run and the line.

**The invocation is reconstructed from each run's own recorded output**, never
from a hand-written table, which would rot the first time a study's parameters
changed and fail silently by reproducing the wrong thing. A run records its
pair and Params; a scaled sweep records each ladder, and its --config order
survives as grid.csv's row order; a grid's swept axes are the distinct values
in its own table. Only GRID_FLAGS is guessed -- the five grids' session and fee
flags are recorded nowhere but their tag names.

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

# Reference rows the sweep adds by itself; they are not --config arguments.
SCALED_REFERENCE_DIRS = {"B0_plain_w2340_e1.5-x0.25", "B1_plain__same_thresholds"}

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


def threshold_args(params: dict) -> list[str]:
    out = ["--window", str(int(params["window"])),
           "--entry-z", fmt(params["entry_z"]),
           "--exit-z", fmt(params["exit_z"])]
    for key, flag in (("night_entry_z", "--night-entry-z"), ("night_exit_z", "--night-exit-z")):
        if params.get(key) is not None:
            out += [flag, fmt(params[key])]
    # Estimator and book-width knobs, emitted only when they are not the
    # default -- passing a default changes nothing but makes every command in
    # --list longer than the one a person would have typed. sigma_window
    # follows sigma_kind: it is meaningless while the sigma is the level std.
    if params.get("mean_kind", "sma") != "sma":
        out += ["--mean-kind", params["mean_kind"]]
    if params.get("sigma_kind", "sma") != "sma":
        out += ["--sigma-kind", params["sigma_kind"]]
        if params.get("sigma_window") is not None:
            out += ["--sigma-window", str(int(params["sigma_window"]))]
    if params.get("displacement_scale", 1.0) != 1.0:
        out += ["--displacement-scale", fmt(params["displacement_scale"])]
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


def scaled_label_order(grid_csv: Path) -> list[str]:
    """The --config order the sweep was given, read back from its own table."""
    import csv

    if not grid_csv.exists():
        return []
    with grid_csv.open(newline="", encoding="utf-8") as fh:
        labels = [row["label"] for row in csv.DictReader(fh)]
    return [ln for ln in labels if not ln.startswith(("B0 ", "B1 "))]


def ladder_config(label: str, summary: dict) -> str:
    """Rebuild one --config string from the ladder the run recorded."""
    lad = summary["ladder"]
    weights = ",".join(fmt(w) for w in lad.get("weights") or [])
    day = ",".join(fmt(r) for r in lad.get("day_rungs") or [])
    night = ",".join(fmt(r) for r in lad.get("night_rungs") or [])
    spec = f"{lad.get('mode', 'split')}:{weights}:{day}:{night}"
    # scaled.py does not serialise Ladder.time_fallback_minutes into the ladder
    # dict -- the only surviving trace is the "_t<minutes>" suffix its derived
    # label carries. Read it back from there rather than guessing from the tag,
    # and note that a run whose label loses that suffix stops being reproducible.
    fallback = lad.get("time_fallback_minutes")
    if fallback is None:
        head, sep, tail = str(lad.get("label", "")).rpartition("_t")
        if sep and tail.replace(".", "", 1).isdigit():
            fallback = float(tail)
    if fallback is not None:
        spec += f":{fmt(fallback)}"
    return f"{label}={spec}"


def classify(tag: str, d: Path) -> tuple[str, list[str] | None, str]:
    """Return (kind, argv, note). argv None means it cannot be reproduced."""
    summary_path = d / "summary.json"
    sub_summaries = sorted(p for p in d.glob("*/summary.json"))

    if tag in GRID_FLAGS and (d / "grid.csv").exists() and not summary_path.exists():
        pair = "ccf_umc" if "ccf_umc" in tag else "qff_tsm"
        axes = parse_grid_axes(d / "grid.csv")
        argv = ["scripts/report/grid.py", "--pair", pair,
                "--windows", ",".join(axes["window"]),
                "--entry-z", ",".join(axes["entry_z"]),
                "--exit-z", ",".join(axes["exit_z"]),
                *GRID_FLAGS[tag], "--tag", tag]
        return "grid", argv, "axes read from grid.csv; flags from tag name"

    if tag == "study_weekend_rule":
        return "weekend_rule", ["scripts/research/weekend_rule.py", "--pair", "qff_tsm"], ""

    if tag.startswith("study_walk_forward_"):
        scheme = tag.rsplit("_", 1)[-1]
        return "walk_forward", ["scripts/research/walk_forward.py", "--scheme", scheme], ""

    # A scaled sweep: per-config subdirectories, each recording its ladder.
    if sub_summaries and not summary_path.exists():
        by_dir, base = {}, None
        for p in sub_summaries:
            s = read_json(p)
            if "ladder" not in s:
                return "unknown", None, f"{p.parent.name}/summary.json has no ladder"
            if p.parent.name in SCALED_REFERENCE_DIRS:
                if p.parent.name == "B1_plain__same_thresholds":
                    base = s
                continue
            by_dir[p.parent.name] = s
        if base is None:
            return "unknown", None, "no B1 reference to read thresholds from"
        argv = ["scripts/research/scaled_sweep.py", "--pair", base["pair"],
                *threshold_args(base["params"])]
        # --config order sets the row order of grid.csv and monthly.csv, and is
        # recorded nowhere else -- so read it back out of grid.csv's own label
        # column. Sorting the subdirectories instead reproduces every number and
        # still fails the diff, on row order alone.
        for label in scaled_label_order(d / "grid.csv"):
            if label in by_dir:
                argv += ["--config", ladder_config(label, by_dir.pop(label))]
        for label, s in by_dir.items():  # any config absent from grid.csv
            argv += ["--config", ladder_config(label, s)]
        # capital = 2 x leg notional, so a --leg-notional-twd override shows up
        # in the plain reference's recorded capital.
        leg = base.get("capital_twd_for_returns", 2_000_000.0) / 2
        if abs(leg - 1_000_000.0) > 1e-6:
            argv += ["--leg-notional-twd", fmt(leg)]
        # scaled_sweep writes to study_scaled_<tag>, so the flag takes the tail.
        argv += ["--tag", tag[len("study_scaled_"):]]
        return "scaled_sweep", argv, "thresholds and notional from B1; ladders and order from the run"

    if summary_path.exists():
        s = read_json(summary_path)
        if "windows" in s and "cells" in s:
            argv = ["scripts/research/session_params.py", "--pair", s["pair"],
                    "--windows", ",".join(str(int(w)) for w in s["windows"]),
                    "--entry-z", ",".join(fmt(z) for z in s["entry_z"]),
                    "--exit-z", ",".join(fmt(z) for z in s["exit_z"]),
                    "--tag", tag]
            return "session_params", argv, ""
        if "params" in s and ("delta_edges" in s or "d_cap" in s):
            argv = ["scripts/research/ev_table.py", "--pair", s["pair"],
                    *threshold_args(s["params"]), *session_args(s), "--tag", tag]
            return "ev_table", argv, ""
        if "params" in s and (d / "trades.csv").exists():
            argv = ["scripts/backtest/engine.py", "--pair", s["pair"],
                    *threshold_args(s["params"]), *session_args(s), "--tag", tag]
            return "engine", argv, ""
        return "unknown", None, "summary.json records results but no invocation"

    return "unknown", None, "no summary.json and no recognised shape"


def git_dirty(rel: str) -> list[str]:
    out = subprocess.run(["git", "status", "--porcelain", "--", rel],
                         cwd=REPO, capture_output=True, text=True).stdout
    return [ln for ln in out.splitlines() if ln.strip()]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="substring filter on the run tag")
    ap.add_argument("--list", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--keep-going", action="store_true", help="do not stop at the first drift")
    args = ap.parse_args(argv)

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
