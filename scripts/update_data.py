"""Run every data updater in dependency order, then rebuild the spread files.

    python scripts/update_data.py                 # everything
    python scripts/update_data.py --only taifex okx
    python scripts/update_data.py --skip ibkr     # (ibkr is skipped by default)

Order matters: the TAIFEX legs define both pairs' fetch windows and session
grids, so they run first; the spread rebuild runs last so it sees every fresh
bar. Each step is a subprocess of the same interpreter, and a failing step
stops the run -- a spread file rebuilt over a half-updated bar archive would
look healthy and be wrong.

The IBKR backfill (scripts/ingest/ibkr_umc.py) is NOT part of the default set:
it needs a running IB Gateway, shares the account's historical-request budget
with any live session, and exists for deep backfill rather than daily upkeep.
Run it deliberately with ``--only ibkr``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

STEPS: list[tuple[str, list[str]]] = [
    ("taifex", [str(SCRIPTS / "ingest" / "taifex_1m.py"), "--product", "CCF"]),
    ("taifex", [str(SCRIPTS / "ingest" / "taifex_1m.py"), "--product", "QFF"]),
    ("okx", [str(SCRIPTS / "ingest" / "ccxt_ohlcv.py"), "--feed", "okx_tsmusdtp"]),
    ("bitopro", [str(SCRIPTS / "ingest" / "ccxt_ohlcv.py"), "--feed", "bitopro_usdttwd"]),
    # Funding runs on every scheduled pass, and not because it changes often:
    # OKX serves only about three months of settlements, so a pass skipped is
    # history lost for good. Binance reaches back to listing and is cheap.
    ("funding", [str(SCRIPTS / "ingest" / "funding.py"), "--feed", "okx_tsmusdtp"]),
    ("funding", [str(SCRIPTS / "ingest" / "funding.py"), "--feed", "binance_tsmusdtp"]),
    ("tv", [str(SCRIPTS / "ingest" / "tv_bars.py")]),
    ("ibkr", [str(SCRIPTS / "ingest" / "ibkr_umc.py")]),
    ("spread", [str(SCRIPTS / "features" / "spread.py"), "--pair", "qff_tsm"]),
    ("spread", [str(SCRIPTS / "features" / "spread.py"), "--pair", "ccf_umc"]),
]
DEFAULT_SKIP = {"ibkr"}
GROUPS = sorted({name for name, _ in STEPS})


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", choices=GROUPS, default=None)
    parser.add_argument("--skip", nargs="*", choices=GROUPS, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.only is not None:
        selected = set(args.only)
    else:
        selected = set(GROUPS) - DEFAULT_SKIP
    if args.skip:
        selected -= set(args.skip)

    for name, command in STEPS:
        if name not in selected:
            continue
        pretty = " ".join(Path(command[0]).name.split() + command[1:])
        print(f"\n=== {name}: {pretty} ===")
        result = subprocess.run([sys.executable, *command], cwd=SCRIPTS.parent)
        if result.returncode != 0:
            print(
                f"ERROR: step '{name}' failed with exit code {result.returncode}; "
                "stopping so later steps do not build on a half-updated archive.",
                file=sys.stderr,
            )
            return result.returncode
    print("\nAll selected steps completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
