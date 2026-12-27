"""Every check in the repo behind one command.

    python tests/run.py              # the quick tier: run it after every edit
    python tests/run.py ovn          # only the tests whose name or title contains "ovn"
    python tests/run.py engine -v    # one module, a line per test
    python tests/run.py --full       # before a commit: the above and the real data

The full tier adds, side by side in their own processes: more random tapes;
parity.py, this engine against a pinned commit's; the tracked runs, compared
in memory; and validate.py's first-principles checks of the spread files. It
needs data/features, and it writes nothing outside tests/.cache.

No pytest needed (the files are plain test_* functions, so pytest would run
them too). A test's title is its docstring.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import subprocess
import sys
import time
import traceback
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent / "scripts"
for folder in (TESTS, SCRIPTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

MODULES = ["test_engine", "test_loop", "test_events", "test_dividend", "test_cli", "test_features", "test_walk_forward", "test_chart",
           "test_ingest", "test_timeutil"]
# Checks that live beside the code they check, because they share its private
# helpers or its record format.
IN_FILE = ["report.live_parity", "ingest.ibkr_overnight"]

# What the full tier runs beside the quick one.
FULL = [
    ["tests/parity.py"],
    ["scripts/report/reproduce.py"],
    ["scripts/report/validate.py", "--pair", "qff_tsm"],
    ["scripts/report/validate.py", "--pair", "ccf_umc"],
    ["scripts/report/validate.py", "--pair", "ccf_umc_ovn"],
]
FULL_TAPES = 300


def collect(pattern: str) -> list[tuple[str, str, object]]:
    """(module, title, function) for every quick test the pattern selects."""
    found = []
    for name in MODULES:
        module = importlib.import_module(name)
        for attr, fn in vars(module).items():
            if attr.startswith("test_") and callable(fn):
                found.append((name.removeprefix("test_"), (fn.__doc__ or attr).strip().splitlines()[0], fn))
    for name in IN_FILE:
        module = importlib.import_module(name)
        found.append((name.rpartition(".")[2], "self-test", module.self_test))
    if pattern in {t[0] for t in found}:
        return [t for t in found if t[0] == pattern]
    want = pattern.lower()
    return [t for t in found if want in f"{t[0]} {t[1]} {t[2].__name__}".lower()]


def run_quick(pattern: str, verbose: bool) -> bool:
    start = time.perf_counter()
    tests = collect(pattern)
    if not tests:
        print(f"no test matches {pattern!r}")
        return False
    failed = 0
    for module, title, fn in tests:
        t0 = time.perf_counter()
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said):
                fn()
        except (Exception, SystemExit):  # noqa: BLE001 - report and carry on
            failed += 1
            print(f"FAIL {module}: {title}\n{said.getvalue()}{traceback.format_exc()}")
        else:
            if verbose:
                print(f"  ok {(time.perf_counter() - t0) * 1e3:5.0f} ms  {module}: {title}")
    print(f"{len(tests) - failed}/{len(tests)} tests passed in {time.perf_counter() - start:.1f}s")
    return not failed


def run_full(verbose: bool) -> bool:
    start = time.perf_counter()
    running = [
        (" ".join(command), subprocess.Popen(
            [sys.executable, *command], cwd=TESTS.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        ))
        for command in FULL
    ]
    importlib.import_module("test_events").TAPES = FULL_TAPES
    passed = run_quick("", verbose)
    for name, process in running:
        said = process.communicate()[0].strip()
        good = process.returncode == 0
        passed = passed and good
        last = said.splitlines()[-1] if said else ""
        print(f"  ok  {name}: {last}" if good and not verbose else f"{'  ok ' if good else 'FAIL'} {name}\n{said}")
    print(f"full check {'passed' if passed else 'FAILED'} in {time.perf_counter() - start:.1f}s")
    return passed


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pattern", nargs="?", default="", help="run only the tests whose name or title contains this")
    parser.add_argument("-v", "--verbose", action="store_true", help="one line per test, with its time")
    parser.add_argument("--full", action="store_true", help="also everything that needs the real data")
    args = parser.parse_args(argv)
    if args.full and args.pattern:
        parser.error("--full runs everything; drop the name")
    return 0 if (run_full(args.verbose) if args.full else run_quick(args.pattern, args.verbose)) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
