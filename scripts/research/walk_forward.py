"""Walk-forward: does choosing the thresholds on the past pay on the month after?

    python scripts/research/walk_forward.py --pair ccf_umc
    python scripts/research/walk_forward.py --pair qff_tsm --sigma-kind dev_ewm --sigma-window 995 \\
        --window 2340 --entry-z 1.5 --exit-z 0.25 --night-entry-z 2.5 --night-exit-z 0.25

A grid's best cell is the best of a few hundred on the sample it was found on.
This replays the finding itself: at the start of each block of time, pick the
thresholds with the best Sharpe on everything before it, then score that pick
on the block alone. The blocks laid end to end are an out-of-sample record of
the selection as a whole, next to four others over the same days:

    single_only   the same pick from one-threshold cells alone (TAIFEX clock)
    fixed         the configuration given by --window, --entry-z and --exit-z
                  (and --night-*), never re-chosen; the pair's own run by default
    full_best     the best cell of the whole sample: the optimistic number
    hindsight     the best cell of each block, chosen on it: the ceiling

Then each threshold on its own: did the picked value beat its alternatives on
the block, as it did on the past it was picked on? One that loses as often as
it wins was fitted, not found. Last, how the values of each axis rank in every
block, over all cells that share them.

Every other flag of engine.py (sigma, funding, sizing, --profile) holds for
the whole universe. Each cell is run once on the full frame and the blocks are
read off its daily equity: no run looks ahead (validate.py), so that equals
running on prefixes, and a position across a boundary is marked on both sides.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.cli import add_settings, params_from_args, spec_from_args, stamp_overrides  # noqa: E402
from backtest.engine import Prepared, load_spread_frame, run_backtest, settings_tag, sharpe_ratio  # noqa: E402
from backtest.params import Params, recorded_params  # noqa: E402
from lib import paths  # noqa: E402
from lib.profiles import expand_profile  # noqa: E402

WINDOWS = [390, 780, 1170, 1560, 1950, 2340, 3120, 3900]
NIGHT_WINDOWS = [2340, 3120]  # where day and night get thresholds of their own
ENTRY_Z = [1.5, 2.0, 2.5, 3.0]
EXIT_Z = [0.0, 0.25, 0.5]
MIN_TRAIN_TRADES = 10
MIN_TRAIN_BLOCKS = 2
MIN_BLOCK_DAYS = 10
# The cell each pair is run at when the command names none.
CELLS = {"qff_tsm": (2340, 1.5, 0.25), "ccf_umc": (1560, 1.5, 0.5)}
AXES = {"window": WINDOWS, "entry_z": ENTRY_Z, "exit_z": EXIT_Z, "night_entry_z": ENTRY_Z, "night_exit_z": EXIT_Z}


@dataclass
class Run:
    params: Params
    returns: np.ndarray  # per trading day
    exits: np.ndarray  # trades closed per trading day

    def sharpe(self, days: np.ndarray) -> float:
        return sharpe_ratio(self.returns[days])

    def trades(self, days: np.ndarray) -> int:
        return int(self.exits[days].sum())


def label(p: Params) -> str:
    # a night threshold left unset is the day's
    night = [day if own is None else own for own, day in ((p.night_entry_z, p.entry_z), (p.night_exit_z, p.exit_z))]
    return f"w{p.window} {p.entry_z:g}/{p.exit_z:g}" + (f" n{night[0]:g}/{night[1]:g}" if p.session_specific else "")


def blocks_of(days: pd.DatetimeIndex, months: int) -> list[tuple[str, np.ndarray]]:
    """(name, day numbers) per block of ``months`` calendar months, in order.

    Read off the data, so a day belongs to exactly one block whatever the
    sample's dates are. A block of fewer than MIN_BLOCK_DAYS days, a month the
    data starts or ends in, joins its neighbour.
    """
    month = days.year.to_numpy() * 12 + days.month.to_numpy()
    number = (month - month[0]) // months
    parts = [np.flatnonzero(number == k) for k in np.unique(number)]
    while len(parts) > 1 and min(map(len, parts)) < MIN_BLOCK_DAYS:
        k = min(range(len(parts)), key=lambda i: len(parts[i]))
        at = max(k - 1, 0)
        parts[at : at + 2] = [np.concatenate(parts[at : at + 2])]
    return [(f"{days[p[0]]:%Y-%m-%d}..{days[p[-1]]:%m-%d}", p) for p in parts]


def pick(runs: list[Run], days: np.ndarray, single: bool = False) -> Run | None:
    """The run with the best Sharpe on ``days``, among those that traded enough there."""
    able = [r for r in runs if r.trades(days) >= MIN_TRAIN_TRADES and not (single and r.params.session_specific)]
    scored = [(s, r) for r in able if np.isfinite(s := r.sharpe(days))]
    return max(scored, key=lambda pair: pair[0])[1] if scored else None


def universe(base: Params, nights: bool) -> list[Params]:
    cells = [
        replace(base, window=w, entry_z=e, exit_z=x, night_entry_z=None, night_exit_z=None)
        for w, e, x in itertools.product(WINDOWS, ENTRY_Z, EXIT_Z)
    ]
    if nights:
        cells += [
            replace(base, window=w, entry_z=e, exit_z=x, night_entry_z=ne, night_exit_z=nx)
            for w, e, x, ne, nx in itertools.product(NIGHT_WINDOWS, ENTRY_Z, EXIT_Z, ENTRY_Z, EXIT_Z)
            if (e, x) != (ne, nx)
        ]
    return cells


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--pair", default="qff_tsm")
    ap.add_argument("--profile", default=None, help="Start from a settings profile (lib/profiles.py), e.g. 'live'.")
    ap.add_argument("--block-months", type=int, default=1)
    ap.add_argument("--window", type=int, default=None, help="with --entry-z and --exit-z: the fixed arm")
    ap.add_argument("--entry-z", type=float, default=None)
    ap.add_argument("--exit-z", type=float, default=None)
    add_settings(ap)
    ap.add_argument("--tag", default=None, help="Run directory name under data/runs/")
    args = ap.parse_args(argv)
    given = [args.window, args.entry_z, args.exit_z]
    if given == [None] * 3 and args.pair in CELLS:
        args.window, args.entry_z, args.exit_z = CELLS[args.pair]
    elif None in given:
        ap.error("the fixed arm needs --window, --entry-z and --exit-z")
    return args


def main(argv: list[str]) -> int:
    argv, profile = expand_profile(argv)
    if profile is not None:
        print("profile ->", " ".join(argv))
    args = parse_args(argv)
    spec, fixed_cell = spec_from_args(args), params_from_args(args)
    frame = load_spread_frame(args.spread_file or paths.feature(spec.name, "spread_1m"), spec)
    prepared = Prepared(frame, spec)
    index = prepared.index
    sample = prepared.sharpe_sample
    # a day is named by its last bar less the hours a night runs past midnight
    days = (index[sample] - pd.Timedelta(hours=6)).normalize()
    summary: dict = {}

    def run(params: Params) -> Run:
        result = run_backtest(frame, spec, params, prepared)
        summary.update(result["summary"])
        equity = np.append(spec.capital_twd, result["equity"]["equity"].to_numpy()[sample])
        at = np.searchsorted(sample, index.get_indexer(pd.DatetimeIndex(result["trades"]["exit_ts"]))) if len(result["trades"]) else []
        return Run(params, np.diff(equity) / equity[:-1], np.bincount(np.asarray(at, dtype=int), minlength=len(sample)))

    runs = [run(p) for p in universe(fixed_cell, spec.session_model == "taifex_grid")]
    known = {r.params: r for r in runs}
    fixed = known.get(fixed_cell) or run(fixed_cell)
    known[fixed_cell] = fixed
    blocks = blocks_of(days, args.block_months)
    everything = np.arange(len(days))
    full_best = pick(runs, everything)
    print(f"{spec.name}: {len(days)} trading days in {len(blocks)} blocks, {len(runs)} cells, fixed {label(fixed_cell)}\n")

    arms: dict[str, list[np.ndarray]] = {name: [] for name in ("pipeline", "single_only", "fixed", "full_best", "hindsight")}
    folds, knocks = [], []
    for k in range(MIN_TRAIN_BLOCKS, len(blocks)):
        name, test = blocks[k]
        train = np.arange(test[0])
        chosen = pick(runs, train)
        if chosen is None:
            print(f"{name}: no cell closed {MIN_TRAIN_TRADES} trades before it, not scored")
            continue
        ceiling = max(runs, key=lambda r: np.nan_to_num(r.sharpe(test), nan=-np.inf))
        scored = {
            "pipeline": chosen, "single_only": pick(runs, train, single=True) or chosen,
            "fixed": fixed, "full_best": full_best, "hindsight": ceiling,
        }
        for arm, r in scored.items():
            arms[arm].append(r.returns[test])
        score = chosen.sharpe(test)
        folds.append({
            "block": name, "days": len(test), "picked": label(chosen.params), "past_sharpe": chosen.sharpe(train),
            "sharpe": score, "return": float(np.prod(1 + chosen.returns[test]) - 1), "trades": chosen.trades(test),
            "beats_share_of_cells": float(np.mean([np.nan_to_num(r.sharpe(test)) < np.nan_to_num(score) for r in runs])),
            "fixed_sharpe": fixed.sharpe(test), "full_best_sharpe": full_best.sharpe(test),
            "hindsight": label(ceiling.params), "hindsight_sharpe": ceiling.sharpe(test),
        })
        # each threshold of the pick against the other values of its own axis
        for axis, values in AXES.items():
            own = getattr(chosen.params, axis)
            if own is None:
                continue
            if axis == "window" and chosen.params.session_specific:
                values = NIGHT_WINDOWS
            others = []
            for value in values:
                if value != own:
                    p = replace(chosen.params, **{axis: value})
                    others.append(known[p] if p in known else known.setdefault(p, run(p)))
            knocks.append({
                "block": name, "axis": axis, "picked": own,
                "past_gap": chosen.sharpe(train) - float(np.nanmean([r.sharpe(train) for r in others])),
                "gap": score - float(np.nanmean([r.sharpe(test) for r in others])),
            })
    if not folds:
        raise SystemExit("no block could be scored")

    record = pd.DataFrame(
        [
            {"arm": arm, "days": len(r), "sharpe": sharpe_ratio(r), "return": float(np.prod(1 + r) - 1)}
            for arm, r in ((arm, np.concatenate(parts)) for arm, parts in arms.items())
        ]
    )
    knock = pd.DataFrame(knocks)
    axes = knock.assign(won=knock["gap"] > 0).groupby("axis", sort=False).agg(
        blocks=("won", "size"), won=("won", "sum"), past_gap=("past_gap", "mean"), gap=("gap", "mean")
    )
    order = []
    for name, test in blocks:
        row = {"block": name}
        for axis, values in AXES.items():
            mean = {v: np.nanmean([r.sharpe(test) for r in runs if getattr(r.params, axis) == v] or [np.nan]) for v in values
                    if any(getattr(r.params, axis) == v for r in runs)}
            if mean:
                row[axis] = " > ".join(f"{v:g}" for v in sorted(mean, key=mean.get, reverse=True))
        order.append(row)

    pd.set_option("display.width", 260)
    fold_table = pd.DataFrame(folds)
    print("== Each block, on the cell picked from the days before it ==")
    print(fold_table.round(2).to_string(index=False))
    print("\n== The blocks end to end (full_best and hindsight saw the days they are scored on) ==")
    print(record.round(3).to_string(index=False))
    print("\n== Each threshold of the pick against its alternatives: Sharpe gap on the past, and on the block ==")
    print(axes.round(2).to_string())
    print("\n== Values of each axis, best first, by mean Sharpe over the cells that share them ==")
    print(pd.DataFrame(order).to_string(index=False))

    settings = recorded_params(fixed_cell)
    if args.sigma_window is None:
        settings["sigma_window"] = None  # each cell's own window
    out = {
        "kind": "walk_forward", "pair": spec.name, "entry_sessions": spec.entry_sessions,
        "exit_sessions": spec.exit_sessions, "overseas_fee_model": spec.overseas_fee_model, "params": settings,
        **{key: summary[key] for key in ("period_start", "period_end", "displacement_provenance")},
        "blocks": {name: len(part) for name, part in blocks}, "block_months": args.block_months,
        "cells": len(runs), "min_train_trades": MIN_TRAIN_TRADES, "min_train_blocks": MIN_TRAIN_BLOCKS,
        "full_best": label(full_best.params), "sharpe": dict(zip(record["arm"], record["sharpe"])),
    }
    if "funding_file" in summary:  # settlements outside it were charged as zero
        out["funding_file"] = {key: summary["funding_file"][key] for key in ("first", "last")}
    stamp_overrides(out, args)
    out_dir = paths.run_dir(
        args.tag or f"walk_forward_{spec.name}_{fixed_cell.cell_tag()}{settings_tag(args, fixed_cell, summary)}"
        f"_{args.block_months}mo_{days[-1]:%Y%m%d}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for file, table in (("folds", fold_table), ("arms", record), ("knockouts", knock), ("order", pd.DataFrame(order))):
        table.to_csv(out_dir / f"{file}.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
