"""Parameter grid over (window, entry_z, exit_z) with the tick-based screen.

    python scripts/report/grid.py --pair ccf_umc
    python scripts/report/grid.py --pair qff_tsm --windows 390,1950,3900
    python scripts/report/grid.py --pair ccf_umc --profile live

``--profile`` sweeps the three axes over a settings profile (lib/profiles.py)
instead of over the registry entry: every cell keeps the profile's other
knobs -- its pair, estimator, sizing, FX book -- and only window, entry_z and
exit_z move.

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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dataclasses import replace  # noqa: E402

from backtest import engine  # noqa: E402
from backtest.engine import Auditor, Params, Prepared, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.profiles import get_profile  # noqa: E402

DEFAULT_WINDOWS = "390,780,1170,1560,1950,2340,3120,3900"
DEFAULT_ENTRY_Z = "1.5,2.0,2.5,3.0"
DEFAULT_EXIT_Z = "0.0,0.25,0.5"

MIN_TRADES = 15
MIN_MEDIAN_TICKS = 2.0
MAX_SUB_TICK_SHARE = 0.15


def parse_floats(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair", required=True)
    parser.add_argument(
        "--profile",
        default=None,
        help="Sweep over a settings profile (lib/profiles.py), e.g. 'live', "
        "instead of over the registry entry.",
    )
    parser.add_argument("--windows", default=DEFAULT_WINDOWS, help="bars, comma-separated")
    parser.add_argument("--entry-z", default=DEFAULT_ENTRY_Z)
    parser.add_argument("--exit-z", default=DEFAULT_EXIT_Z)
    parser.add_argument("--spread-file", type=Path, default=None)
    parser.add_argument(
        "--entry-sessions",
        choices=["all", "day", "night", "rth", "ovn"],
        default=None,
        help="Restrict which sessions may OPEN a position: day/night on taifex_grid "
        "pairs, rth/ovn on us_rth_ovn.",
    )
    parser.add_argument(
        "--exit-sessions",
        choices=["all", "night", "rth"],
        default=None,
        help="Restrict which sessions may CLOSE a position.",
    )
    parser.add_argument(
        "--overseas-fee",
        choices=["bps", "ibkr"],
        default=None,
        help="Override the overseas-leg fee model.",
    )
    parser.add_argument("--tag", default=None)
    return parser.parse_args(argv)


def neighbour_ok(
    row: pd.Series, table: pd.DataFrame, axes: dict[str, list[float]], grid_median: float
) -> bool:
    """Mean Sharpe of the cells one step away (one dimension at a time) must
    reach the grid median. A cell whose neighbours all failed to trade is an
    island by construction and fails."""
    lookup = table.set_index(["window", "entry_z", "exit_z"])["sharpe_session"]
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
    args = parse_args(argv)
    base = None  # the profile's Params; None is the engine's defaults, as before
    if args.profile:
        profile = get_profile(args.profile, args.pair)
        typed = engine.parse_args(profile.argv)
        spec = engine.spec_from_args(typed)
        base = engine.params_from_args(typed)
        print(f"profile {args.profile}: {' '.join(profile.argv)}")
        for gap in profile.not_emulated:
            print("  not emulated:", gap)
    else:
        spec = get_pair(args.pair)
    if args.entry_sessions:
        spec = replace(spec, entry_sessions=args.entry_sessions)
    if args.exit_sessions:
        spec = replace(spec, exit_sessions=args.exit_sessions)
    if args.overseas_fee:
        spec = replace(
            spec,
            overseas_fee_model={"bps": "bps", "ibkr": "ibkr_adr"}[args.overseas_fee],
        )
    windows = [int(w) for w in parse_floats(args.windows)]
    entry_zs = parse_floats(args.entry_z)
    exit_zs = parse_floats(args.exit_z)

    spread_path = args.spread_file or paths.feature(spec.name, "spread_1m")
    frame = load_spread_frame(spread_path, spec)
    print(
        f"{spec.name}: {len(frame):,} bars, grid "
        f"{len(windows)}x{len(entry_zs)}x{len(exit_zs)} = "
        f"{len(windows) * len(entry_zs) * len(exit_zs)} cells"
    )
    if spec.entry_sessions != "all" or spec.exit_sessions != "all":
        print(
            f"session policy: entries={spec.entry_sessions}, "
            f"exits={spec.exit_sessions}"
        )
    print(f"overseas fee model: {spec.overseas_fee_model}")
    print(f"displacement: {spec.displacement_provenance}\n")

    rows = []
    prepared = Prepared(frame, spec)
    book = base or Params(window=windows[0], entry_z=entry_zs[0], exit_z=exit_zs[0])
    auditor = Auditor(frame, spec, displacement_scale=book.displacement_scale, book_cost=book.book_cost)
    for window in windows:
        for entry_z in entry_zs:
            for exit_z in exit_zs:
                if base is None:
                    params = Params(window=window, entry_z=entry_z, exit_z=exit_z)
                else:
                    params = replace(base, window=window, entry_z=entry_z, exit_z=exit_z)
                result = run_backtest(frame, spec, params, prepared)
                auditor.check(result["trades"])
                summary = result["summary"]
                rows.append(
                    {
                        "window": window,
                        "entry_z": entry_z,
                        "exit_z": exit_z,
                        "n_trades": summary["n_trades"],
                        "net_pnl_twd": summary.get("net_pnl_twd", 0.0),
                        "period_return": summary.get("period_return", 0.0),
                        "median_ticks": summary.get("median_ticks", float("nan")),
                        "pct_under_1_tick": summary.get(
                            "pct_trades_under_1_tick", float("nan")
                        ),
                        "sharpe_session": summary.get("sharpe_session", float("nan")),
                        "max_drawdown": summary.get("max_drawdown", float("nan")),
                        "crossing_cost_share": summary.get(
                            "crossing_cost_share", float("nan")
                        ),
                        "win_rate": summary.get("win_rate", float("nan")),
                    }
                )
        print(f"  window {window} done")

    table = pd.DataFrame(rows)
    grid_median = float(table["sharpe_session"].median(skipna=True))
    axes = {
        "window": sorted(windows),
        "entry_z": sorted(entry_zs),
        "exit_z": sorted(exit_zs),
    }

    table["pass_trades"] = table["n_trades"] >= MIN_TRADES
    table["pass_median_ticks"] = table["median_ticks"] >= MIN_MEDIAN_TICKS
    table["pass_sub_tick"] = table["pct_under_1_tick"] <= MAX_SUB_TICK_SHARE
    table["pass_neighbours"] = table.apply(
        lambda row: neighbour_ok(row, table, axes, grid_median), axis=1
    )
    table["passes_screen"] = (
        table["pass_trades"]
        & table["pass_median_ticks"]
        & table["pass_sub_tick"]
        & table["pass_neighbours"]
    )

    tag = args.tag or (
        f"grid_{spec.name}"
        + ("_day" if spec.entry_sessions == "day" else "")
        + ("_night" if spec.exit_sessions == "night" else "")
        + (f"_in{spec.entry_sessions}" if spec.entry_sessions in ("rth", "ovn") else "")
        + ("_outrth" if spec.exit_sessions == "rth" else "")
        + (f"_fee{args.overseas_fee}" if args.overseas_fee else "")
        + (f"_{args.profile}" if args.profile else "")
    )
    out_dir = paths.run_dir(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "grid.csv", index=False)
    survivors = table[table["passes_screen"]].sort_values(
        "sharpe_session", ascending=False
    )
    survivors.to_csv(out_dir / "survivors.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_rows", 500):
        display_cols = [
            "window", "entry_z", "exit_z", "n_trades", "net_pnl_twd",
            "median_ticks", "pct_under_1_tick", "sharpe_session", "passes_screen",
        ]
        print("\nfull grid:")
        print(table[display_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(
        f"\nscreen: >= {MIN_TRADES} trades, median >= {MIN_MEDIAN_TICKS} ticks, "
        f"<= {MAX_SUB_TICK_SHARE:.0%} under 1 tick, neighbour mean Sharpe >= "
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
        print(
            survivors[display_cols].to_string(
                index=False, float_format=lambda v: f"{v:.3f}"
            )
        )
    print(f"\nNOTE on displacement: {spec.displacement_provenance}")
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
