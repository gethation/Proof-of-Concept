"""Do day and night sessions want different entry / exit thresholds?

    python scripts/research/session_params.py --pair qff_tsm
    python scripts/research/session_params.py --pair qff_tsm --windows 2340,3120

For each window, every (day entry, day exit) x (night entry, night exit) cell
is run through the engine with session-specific thresholds: a night-bar
signal is judged on the night entry threshold, and a position opened on a
night signal exits on the night exit threshold wherever the exit lands. The
diagonal (night == day) IS the single-threshold grid, and the first cell is
gated: run with explicit-equal night params and with None, the trades must
be identical, or nothing below can be trusted.

Two things the readout keeps apart, because a 4-axis grid has 12x more cells
than the 1-axis one and its maximum is higher by chance alone:

1. **Conditional slices.** Hold the day thresholds at the diagonal best and
   vary only the night pair (does night want different thresholds GIVEN the
   day ones?), and the mirror. Then hold both entries equal and vary only
   the two exits -- the user's narrower question.
2. **Neighbour-screened best.** The same tick screen as report/grid.py, with
   the neighbour rule extended to one step along any of the four threshold
   axes, plus the month-by-month record of the off-diagonal best against the
   diagonal best.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params, audit_trades, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from report.grid import (  # noqa: E402
    MAX_SUB_TICK_SHARE,
    MIN_MEDIAN_TICKS,
    MIN_TRADES,
    parse_floats,
)

AXES = ("day_entry_z", "day_exit_z", "night_entry_z", "night_exit_z")


def monthly_net(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    month = pd.DatetimeIndex(trades["exit_ts"]).strftime("%Y-%m")
    return trades.groupby(month)["net_pnl"].sum()


def run_cell(frame, spec, window, de, dx, ne, nx) -> tuple[dict, pd.DataFrame]:
    params = Params(window=window, entry_z=de, exit_z=dx, night_entry_z=ne, night_exit_z=nx)
    result = run_backtest(frame, spec, params)
    audit_trades(frame, spec, result["trades"])
    trades = result["trades"]
    summary = result["summary"]
    by_session = (
        trades.groupby("entry_session")["net_pnl"].agg(["count", "sum"])
        if not trades.empty
        else pd.DataFrame(columns=["count", "sum"])
    )

    def sess(col: str, name: str, default=0.0):
        return float(by_session[col].get(name, default)) if name in by_session.index else default

    row = {
        "window": window,
        "day_entry_z": de,
        "day_exit_z": dx,
        "night_entry_z": ne,
        "night_exit_z": nx,
        "diagonal": (de == ne) and (dx == nx),
        "n_trades": summary["n_trades"],
        "n_day": int(sess("count", "day", 0)),
        "n_night": int(sess("count", "night", 0)),
        "net_pnl_twd": summary.get("net_pnl_twd", 0.0),
        "net_day": sess("sum", "day"),
        "net_night": sess("sum", "night"),
        "sharpe_session": summary.get("sharpe_session", float("nan")),
        "max_drawdown": summary.get("max_drawdown", float("nan")),
        "median_ticks": summary.get("median_ticks", float("nan")),
        "pct_under_1_tick": summary.get("pct_trades_under_1_tick", float("nan")),
        "win_rate": summary.get("win_rate", float("nan")),
    }
    return row, trades


def neighbour_mean(row: pd.Series, lookup: dict, axes_values: dict[str, list[float]]) -> float:
    sharpes = []
    for axis in AXES:
        values = axes_values[axis]
        pos = values.index(row[axis])
        for step in (-1, 1):
            if 0 <= pos + step < len(values):
                key = [row["window"]] + [row[a] for a in AXES]
                key[1 + AXES.index(axis)] = values[pos + step]
                s = lookup.get(tuple(key))
                if s is not None and np.isfinite(s):
                    sharpes.append(float(s))
    return float(np.mean(sharpes)) if sharpes else float("nan")


def fmt(table: pd.DataFrame, cols: list[str] | None = None) -> str:
    cols = cols or [
        "window", *AXES, "n_trades", "n_day", "n_night", "net_pnl_twd", "net_day",
        "net_night", "sharpe_session", "max_drawdown", "median_ticks",
        "pct_under_1_tick", "passes_screen",
    ]
    cols = [c for c in cols if c in table.columns]
    return table[cols].round(3).to_string(index=False)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair", default="qff_tsm")
    parser.add_argument("--windows", default="2340", help="bars, comma-separated")
    parser.add_argument("--entry-z", default="1.5,2.0,2.5,3.0")
    parser.add_argument("--exit-z", default="0.0,0.25,0.5")
    parser.add_argument("--overseas-fee", choices=["bps", "ibkr"], default=None)
    parser.add_argument("--spread-file", type=Path, default=None)
    parser.add_argument("--tag", default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    spec = get_pair(args.pair)
    if spec.session_model != "taifex_grid":
        raise SystemExit("session-specific thresholds need a taifex_grid pair")
    if args.overseas_fee:
        spec = replace(
            spec, overseas_fee_model={"bps": "bps", "ibkr": "ibkr_adr"}[args.overseas_fee]
        )
    windows = [int(w) for w in parse_floats(args.windows)]
    entry_zs = parse_floats(args.entry_z)
    exit_zs = parse_floats(args.exit_z)
    pairs = list(itertools.product(entry_zs, exit_zs))

    frame = load_spread_frame(args.spread_file or paths.feature(spec.name, "spread_1m"), spec)
    print(
        f"{spec.name}: {len(frame):,} bars; {len(windows)} window(s) x "
        f"{len(pairs)}x{len(pairs)} threshold cells = {len(windows) * len(pairs) ** 2} runs; "
        f"fee model {spec.overseas_fee_model}"
    )

    # Equivalence gate on real data: explicit-equal night params == None.
    w0, (e0, x0) = windows[0], pairs[0]
    base = run_backtest(frame, spec, Params(w0, e0, x0))["trades"]
    explicit = run_backtest(frame, spec, Params(w0, e0, x0, e0, x0))["trades"]
    if not base.equals(explicit):
        raise SystemExit("EQUIVALENCE GATE FAILED: equal night params changed the trades")
    print(f"equivalence gate: PASS (w{w0}/e{e0:g}/x{x0:g}, {len(base)} trades identical)\n")

    rows, trade_store = [], {}
    for window in windows:
        for (de, dx), (ne, nx) in itertools.product(pairs, pairs):
            row, trades = run_cell(frame, spec, window, de, dx, ne, nx)
            rows.append(row)
            trade_store[(window, de, dx, ne, nx)] = trades
        print(f"  window {window} done")
    table = pd.DataFrame(rows)

    # Screen: grid.py's gates, neighbour rule over the four threshold axes.
    grid_median = float(table["sharpe_session"].median(skipna=True))
    lookup = {
        (r["window"], *[r[a] for a in AXES]): r["sharpe_session"] for _, r in table.iterrows()
    }
    axes_values = {
        "day_entry_z": sorted(entry_zs),
        "day_exit_z": sorted(exit_zs),
        "night_entry_z": sorted(entry_zs),
        "night_exit_z": sorted(exit_zs),
    }
    table["neighbour_sharpe"] = table.apply(
        lambda r: neighbour_mean(r, lookup, axes_values), axis=1
    )
    table["passes_screen"] = (
        (table["n_trades"] >= MIN_TRADES)
        & (table["median_ticks"] >= MIN_MEDIAN_TICKS)
        & (table["pct_under_1_tick"] <= MAX_SUB_TICK_SHARE)
        & (table["neighbour_sharpe"] >= grid_median)
    )

    diag = table[table["diagonal"]].sort_values("sharpe_session", ascending=False)
    off = table[~table["diagonal"]].sort_values("sharpe_session", ascending=False)
    best_diag = diag.iloc[0]

    print("== Diagonal = single threshold pair (the ordinary grid) ==")
    print(fmt(diag.head(6)))
    print()

    print(
        f"== Off-diagonal: {len(off)} cells; sharpe median {off.sharpe_session.median():.2f}, "
        f"90th pct {off.sharpe_session.quantile(0.9):.2f}, max {off.sharpe_session.max():.2f}; "
        f"diagonal best {best_diag.sharpe_session:.2f}; "
        f"{int((off.sharpe_session > best_diag.sharpe_session).sum())} off-diagonal cells beat it =="
    )
    print(fmt(off.head(10)))
    print()

    print(
        f"== Hold DAY at diagonal best (e{best_diag.day_entry_z:g}/x{best_diag.day_exit_z:g}), "
        "vary NIGHT =="
    )
    cond_night = table[
        (table["window"] == best_diag.window)
        & (table["day_entry_z"] == best_diag.day_entry_z)
        & (table["day_exit_z"] == best_diag.day_exit_z)
    ].sort_values(["night_entry_z", "night_exit_z"])
    print(fmt(cond_night))
    print()

    print(
        f"== Hold NIGHT at diagonal best (e{best_diag.night_entry_z:g}/x{best_diag.night_exit_z:g}), "
        "vary DAY =="
    )
    cond_day = table[
        (table["window"] == best_diag.window)
        & (table["night_entry_z"] == best_diag.night_entry_z)
        & (table["night_exit_z"] == best_diag.night_exit_z)
    ].sort_values(["day_entry_z", "day_exit_z"])
    print(fmt(cond_day))
    print()

    print("== Same entry both sessions, exits differ (the exit-only question) ==")
    exits_only = table[
        (table["window"] == best_diag.window)
        & (table["day_entry_z"] == table["night_entry_z"])
    ].sort_values(["day_entry_z", "day_exit_z", "night_exit_z"])
    print(fmt(exits_only))
    print()

    print("== Screened cells (grid.py gates + 4-axis neighbour rule), by sharpe ==")
    screened = table[table["passes_screen"]].sort_values("sharpe_session", ascending=False)
    if screened.empty:
        print("  none pass -- that is the finding")
    else:
        print(fmt(screened.head(10)))
    print()

    # Month by month: off-diagonal best (>= MIN_TRADES) vs diagonal best.
    off_ok = off[off["n_trades"] >= MIN_TRADES]
    if not off_ok.empty:
        best_off = off_ok.iloc[0]
        key_d = (best_diag.window, *[best_diag[a] for a in AXES])
        key_o = (best_off.window, *[best_off[a] for a in AXES])
        months = pd.concat(
            {
                f"diag e{best_diag.day_entry_z:g}/x{best_diag.day_exit_z:g}": monthly_net(trade_store[key_d]),
                (
                    f"off d{best_off.day_entry_z:g}/{best_off.day_exit_z:g} "
                    f"n{best_off.night_entry_z:g}/{best_off.night_exit_z:g}"
                ): monthly_net(trade_store[key_o]),
            },
            axis=1,
        ).fillna(0.0)
        months["off_minus_diag"] = months.iloc[:, 1] - months.iloc[:, 0]
        print("== Monthly net: diagonal best vs off-diagonal best (>= 15 trades) ==")
        print(months.round(0).to_string())
        print(
            f"  off-diagonal ahead in {int((months['off_minus_diag'] > 0).sum())} of "
            f"{len(months)} months"
        )
        print()

    tag = args.tag or (
        f"study_session_params_{spec.name}_w{'-'.join(str(w) for w in windows)}"
        + (f"_fee{args.overseas_fee}" if args.overseas_fee else "")
    )
    out_dir = paths.run_dir(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "grid.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "pair": spec.name,
                "windows": windows,
                "entry_z": entry_zs,
                "exit_z": exit_zs,
                "cells": int(len(table)),
                "grid_median_sharpe": grid_median,
                "diagonal_best": {k: (v.item() if hasattr(v, "item") else v) for k, v in best_diag.items()},
                "off_diagonal_best": (
                    {k: (v.item() if hasattr(v, "item") else v) for k, v in off_ok.iloc[0].items()}
                    if not off_ok.empty
                    else None
                ),
                "screened_cells": int(table["passes_screen"].sum()),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
