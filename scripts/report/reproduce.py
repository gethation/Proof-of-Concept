"""Does every tracked run under data/runs still reproduce, byte for byte?

    python scripts/report/reproduce.py                 # re-run in memory and compare; writes nothing
    python scripts/report/reproduce.py --list          # the command behind each run
    python scripts/report/reproduce.py --write         # re-run and overwrite the tracked files

The command is read back out of the run's own summary (backtest/cli.py),
never from a hand-written table, which would rot the first time a setting
changed and fail silently by reproducing the wrong thing. A setting the
engine no longer has is refused by name.

Everything here is deterministic, so a run that comes back different means
the code or the bars moved. After a change that is meant to move results,
--write records it and `git diff data/runs` shows what moved. The charts
drawn from a run are not part of it: redraw them with scripts/report/chart.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest import engine  # noqa: E402
from backtest.cli import Unforwardable, argv_from_record, parse_args  # noqa: E402
from lib import paths  # noqa: E402


def tracked_runs(only: str) -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "data/runs"], cwd=paths.REPO_ROOT, capture_output=True, text=True, encoding="utf-8"
    ).stdout
    tags = sorted({name.split("/")[2] for name in listed.split("\0") if name})
    return [paths.run_dir(tag) for tag in tags if only in tag]


def drift(result: dict, run: Path) -> list[str]:
    """Where the run's files differ from the tracked ones."""
    out = []
    for name, now in engine.record_files(result).items():
        then = (run / name).read_text(encoding="utf-8") if (run / name).exists() else ""
        if now != then:
            pairs = zip(now.splitlines(), then.splitlines())
            line = next((k for k, (a, b) in enumerate(pairs, 1) if a != b), "end")
            out.append(f"{name} from line {line}")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default="", help="substring filter on the run tag")
    ap.add_argument("--list", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--write", action="store_true", help="overwrite the tracked files with what the runs return now")
    args = ap.parse_args(argv)
    os.chdir(paths.REPO_ROOT)  # a record names its files from there

    load = lru_cache(maxsize=None)(engine.load_spread_frame)
    runs = tracked_runs(args.only)
    good = 0
    for run in runs:
        try:
            command = argv_from_record(json.loads((run / "summary.json").read_text(encoding="utf-8")))
        except (OSError, KeyError, Unforwardable) as exc:
            print(f"  NOT A RUN      {run.name}  {type(exc).__name__}: {exc}")
            continue
        if args.list:
            print(f"  {run.name}\n      python scripts/backtest/engine.py {' '.join(command)} --tag {run.name}")
            good += 1
            continue
        result, _, _ = engine.run_from_args(parse_args(command), load)
        moved = drift(result, run)
        if args.write:
            engine.write_run(result, run)
        print(f"  {'DRIFT' if moved else 'OK':14s} {run.name}  {', '.join(moved)}")
        good += not moved
    if args.list:
        print(f"\n{good}/{len(runs)} tracked runs hold their own command")
    else:
        print(f"{good}/{len(runs)} tracked runs come back byte for byte" + (" (rewritten)" if args.write else ""))
    return 0 if runs and (good == len(runs) or args.write) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
