"""Parameter grid over (window, entry_z, exit_z) with the tick-based screen.

    python scripts/report/grid.py --pair ccf_umc
    python scripts/report/grid.py --pair qff_tsm --windows 390,1950,3900
    python scripts/report/grid.py --pair qff_tsm --sigma-kind dev_ewm --sigma-window 995 --night-entry-z 2.5
    python scripts/report/grid.py --pair ccf_umc --profile live

Every flag of engine.py works here and holds for the whole grid; only the
three axes move. ``--profile`` starts from a settings profile
(lib/profiles.py), whose own cell is dropped for the axes.

The screen encodes one idea: a configuration that earns sub-tick amounts has
not been shown to work, however good its Sharpe looks. A bid-ask spread can
never be narrower than one tick, so a trade earning less than one tick per
contract cannot be distinguished from the randomness of which side of the book
the fill printed on. All four gates must hold:

    1. at least 15 trades              (don't conclude from 3)
    2. median edge >= 2 ticks
    3. at most 15% of trades under 1 tick
    4. neighbouring cells' mean Sharpe >= the grid median (rejects lucky islands)

**If nothing passes, that is the finding.** The previous system's report fell
back to the unscreened best and labelled it "screened"; this one refuses to.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dataclasses import replace  # noqa: E402

from backtest.audit import Auditor  # noqa: E402
from backtest.cli import add_settings, params_from_args, spec_from_args, stamp_overrides  # noqa: E402
from backtest.engine import Prepared, load_spread_frame, run_backtest, settings_tag  # noqa: E402
from backtest.params import recorded_params  # noqa: E402
from lib import paths  # noqa: E402
from lib.profiles import expand_profile  # noqa: E402

DEFAULT_WINDOWS = "390,780,1170,1560,1950,2340,3120,3900"
DEFAULT_ENTRY_Z = "1.5,2.0,2.5,3.0"
DEFAULT_EXIT_Z = "0.0,0.25,0.5"

SCREEN = {"min_trades": 15, "min_median_ticks": 2.0, "max_sub_tick_share": 0.15}
MEASURED = {  # column: the summary's name for it, where it differs
    "n_trades": None, "net_pnl_twd": None, "period_return": None, "median_ticks": None,
    "pct_under_1_tick": "pct_trades_under_1_tick", "sharpe_daily": None, "max_drawdown": None,
    "crossing_cost_share": None, "win_rate": None,
}


def numbers(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--profile", default=None, help="Sweep over a settings profile (lib/profiles.py), e.g. 'live'.")
    parser.add_argument("--windows", type=numbers, default=DEFAULT_WINDOWS, help="bars, comma-separated")
    parser.add_argument("--entry-z", type=numbers, default=DEFAULT_ENTRY_Z, help="comma-separated")
    parser.add_argument("--exit-z", type=numbers, default=DEFAULT_EXIT_Z, help="comma-separated")
    add_settings(parser)
    parser.add_argument("--tag", default=None, help="Run directory name under data/runs/")
    return parser.parse_args(argv)


def axes_of(args: argparse.Namespace) -> dict[str, list[float]]:
    return {"window": [int(w) for w in args.windows], "entry_z": args.entry_z, "exit_z": args.exit_z}


def without_cell(argv: list[str]) -> list[str]:
    """A profile's argv less its own cell: here those three are the axes."""
    argv = list(argv)
    for flag in ("--window", "--entry-z", "--exit-z"):
        at = argv.index(flag)
        del argv[at : at + 2]
    return argv


def neighbour_ok(
    row: pd.Series, table: pd.DataFrame, axes: dict[str, list[float]], grid_median: float
) -> bool:
    """Mean Sharpe of the cells one step away (one dimension at a time) must
    reach the grid median. A cell whose neighbours all failed to trade is an
    island by construction and fails."""
    lookup = table.set_index(["window", "entry_z", "exit_z"])["sharpe_daily"]
    sharpes = []
    for dim in ("window", "entry_z", "exit_z"):
        values = axes[dim]
        pos = values.index(row[dim])
        for step in (-1, 1):
            if 0 <= pos + step < len(values):
                key = {
                    "window": row["window"],
                    "entry_z": row["entry_z"],
                    "exit_z": row["exit_z"],
                }
                key[dim] = values[pos + step]
                s = lookup.get((key["window"], key["entry_z"], key["exit_z"]))
                if s is not None and np.isfinite(s):
                    sharpes.append(float(s))
    if not sharpes:
        return False
    return float(np.mean(sharpes)) >= grid_median


def main(argv: list[str]) -> int:
    argv, profile = expand_profile(argv)
    if profile is not None:
        argv = without_cell(argv)
        print("profile ->", " ".join(argv))
        for gap in profile.not_emulated:
            print("  not emulated:", gap)
    args = parse_args(argv)
    axes = axes_of(args)
    args.window, args.entry_z, args.exit_z = (values[0] for values in axes.values())
    spec, base = spec_from_args(args), params_from_args(args)

    frame = load_spread_frame(args.spread_file or paths.feature(spec.name, "spread_1m"), spec)
    cells = list(itertools.product(*axes.values()))
    print(f"{spec.name}: {len(frame):,} bars, grid {'x'.join(str(len(v)) for v in axes.values())} = {len(cells)} cells")
    if (spec.entry_sessions, spec.exit_sessions) != ("all", "all"):
        print(f"session policy: entries={spec.entry_sessions}, exits={spec.exit_sessions}")
    print(f"overseas fee model: {spec.overseas_fee_model}")

    rows, summary = [], {}
    prepared = Prepared(frame, spec)
    auditor = Auditor(frame, spec, displacement_scale=base.displacement_scale, book_cost=base.book_cost, fill_at=base.fill_at)
    for window, entry_z, exit_z in cells:
        result = run_backtest(frame, spec, replace(base, window=window, entry_z=entry_z, exit_z=exit_z), prepared)
        auditor.check(result["trades"])
        summary = result["summary"]
        rows.append(
            {"window": window, "entry_z": entry_z, "exit_z": exit_z}
            | {column: summary.get(key or column, float("nan")) for column, key in MEASURED.items()}
        )

    table = pd.DataFrame(rows)
    grid_median = float(table["sharpe_daily"].median(skipna=True))
    ordered = {name: sorted(values) for name, values in axes.items()}
    table["pass_trades"] = table["n_trades"] >= SCREEN["min_trades"]
    table["pass_median_ticks"] = table["median_ticks"] >= SCREEN["min_median_ticks"]
    table["pass_sub_tick"] = table["pct_under_1_tick"] <= SCREEN["max_sub_tick_share"]
    table["pass_neighbours"] = table.apply(lambda row: neighbour_ok(row, table, ordered, grid_median), axis=1)
    table["passes_screen"] = table.filter(like="pass_").all(axis=1)
    survivors = table[table["passes_screen"]].sort_values("sharpe_daily", ascending=False)

    # What was swept over what: the directory's name says it only in part,
    # and grid.csv alone cannot say which pair, settings or weeks it is about.
    settings = recorded_params(base)
    for name in axes:
        del settings[name]
    if args.sigma_window is None:
        settings["sigma_window"] = None  # each cell's own window
    record = {
        "kind": "grid", "pair": spec.name, "entry_sessions": spec.entry_sessions,
        "exit_sessions": spec.exit_sessions, "overseas_fee_model": spec.overseas_fee_model,
        "params": settings, "axes": axes,
        **{key: summary[key] for key in ("bars", "sessions", "period_start", "period_end", "displacement_provenance")},
        "screen": {**SCREEN, "min_neighbour_mean_sharpe": grid_median},
        "cells": len(table), "passed": len(survivors),
    }
    if "funding_file" in summary:  # settlements outside it were charged as zero
        record["funding_file"] = {key: summary["funding_file"][key] for key in ("first", "last")}
    stamp_overrides(record, args)

    # other axes are another grid: a small one must not replace the full one
    own_axes = "" if axes == axes_of(parse_args(["--pair", spec.name])) else "_axes" + hashlib.sha1(repr(axes).encode()).hexdigest()[:6]
    out_dir = paths.run_dir(args.tag or f"grid_{spec.name}{settings_tag(args, base, summary)}{own_axes}")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "grid.csv", index=False)
    survivors.to_csv(out_dir / "survivors.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    shown = [
        "window", "entry_z", "exit_z", "n_trades", "net_pnl_twd",
        "median_ticks", "pct_under_1_tick", "sharpe_daily", "passes_screen",
    ]
    print("\nfull grid:")
    print(table[shown].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(
        f"\nscreen: >= {SCREEN['min_trades']} trades, median >= {SCREEN['min_median_ticks']} ticks, "
        f"<= {SCREEN['max_sub_tick_share']:.0%} under 1 tick, neighbour mean Sharpe >= "
        f"grid median ({grid_median:.2f})"
    )
    if survivors.empty:
        print(
            f"\n0 of {len(table)} cells passed the screen. That is the finding -- "
            "no configuration on this grid has been shown to clear its own "
            "trading costs with a verifiable edge. There is no fallback."
        )
    else:
        print(f"\n{len(survivors)} of {len(table)} cells passed the screen:")
        print(survivors[shown].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nNOTE on displacement: {spec.displacement_provenance}")
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
