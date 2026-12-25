"""QFF/TSM with the weekend/halt force-close rule ON vs OFF, single runs + grids.

usage:  python weekend_off_study.py <repo_root> <out_dir> [--workers N]

OFF means: positions ride through every real TAIFEX halt (weekends, holidays,
single-leg holidays). The 2026-06-30 -> 07-07 QFF capture hole is NOT a halt;
a gap whose interior holds >= 3 business days is treated as a data hole and
still force-closes (and blocks entries in that session), exactly like rule-on,
so no position rides a gap the backtest cannot see into for a reason that is
not the market's. The engine module is patched in memory only; nothing in the
repo changes.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
sys.path.insert(0, str(ROOT / "scripts"))

import backtest.engine as E  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from report.grid import (MAX_SUB_TICK_SHARE, MIN_MEDIAN_TICKS, MIN_TRADES,  # noqa: E402
                         neighbour_ok)

_orig_build_masks = E.build_masks


def build_masks_hole_guard(spec, index):
    sid, ea, ca, fc, ih = _orig_build_masks(spec, index)
    if spec.weekend_force_close:
        return sid, ea, ca, fc, ih
    ts = E.asi8_ns(index)
    last = np.flatnonzero(sid[1:] != sid[:-1])
    for pos in last:
        if ts[pos + 1] - ts[pos] > 24 * 3600 * 1e9:
            d0 = (index[pos] + pd.Timedelta(days=1)).date()
            d1 = index[pos + 1].date()
            if np.busday_count(d0, d1) >= 3:          # data hole, not a halt
                ea[sid == sid[pos]] = False
                fc[pos] = True
                ih[pos] = True
    return sid, ea, ca, fc, ih


E.build_masks = build_masks_hole_guard

SPEC_ON = get_pair("qff_tsm")
assert SPEC_ON.weekend_force_close
SPEC_OFF = replace(SPEC_ON, weekend_force_close=False)
_FRAME = None


def frame():
    global _FRAME
    if _FRAME is None:
        _FRAME = E.load_spread_frame(paths.feature("qff_tsm", "spread_1m"), SPEC_ON)
    return _FRAME


SHAPES = {
    "plain": {},  # = qff_tsm_best shape
    "rec": {"night_entry_z": 2.5, "night_exit_z": 0.25, "sigma_kind": "dev_ewm", "sigma_window": 995},
}


def run_cell(job):
    shape, rule, window, entry_z, exit_z = job
    spec = SPEC_ON if rule == "on" else SPEC_OFF
    params = E.Params(window=window, entry_z=entry_z, exit_z=exit_z, **SHAPES[shape])
    res = E.run_backtest(frame(), spec, params)
    E.audit_trades(frame(), spec, res["trades"])
    s = res["summary"]
    tr = res["trades"]
    halt_ridden = 0
    if len(tr):
        # positions whose holding interval contains a gap > 24h (a ridden halt)
        idx = pd.DatetimeIndex(frame()["timestamp"])
        gaps = pd.Series(idx[1:] - idx[:-1], index=idx[:-1])
        big = gaps[gaps > pd.Timedelta(hours=24)].index
        et = pd.to_datetime(tr["entry_ts"]); xt = pd.to_datetime(tr["exit_ts"])
        if et.dt.tz is None and big.tz is not None:
            et = et.dt.tz_localize(big.tz); xt = xt.dt.tz_localize(big.tz)
        for a, b in zip(et, xt):
            halt_ridden += int(((big >= a) & (big < b)).any())
    return {
        "shape": shape, "rule": rule, "window": window, "entry_z": entry_z, "exit_z": exit_z,
        "n_trades": s["n_trades"], "net_pnl_twd": s.get("net_pnl_twd", 0.0),
        "period_return": s.get("period_return", 0.0),
        "median_ticks": s.get("median_ticks", np.nan),
        "pct_under_1_tick": s.get("pct_trades_under_1_tick", np.nan),
        "sharpe_session": s.get("sharpe_session", np.nan),
        "max_drawdown": s.get("max_drawdown", np.nan),
        "win_rate": s.get("win_rate", np.nan),
        "halt_exits": s.get("exit_reasons", {}).get("halt", 0),
        "halts_ridden": halt_ridden,
    }


def screen(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    med = float(table["sharpe_session"].median(skipna=True))
    axes = {k: sorted(table[k].unique().tolist()) for k in ("window", "entry_z", "exit_z")}
    table["pass_trades"] = table["n_trades"] >= MIN_TRADES
    table["pass_median_ticks"] = table["median_ticks"] >= MIN_MEDIAN_TICKS
    table["pass_sub_tick"] = table["pct_under_1_tick"] <= MAX_SUB_TICK_SHARE
    table["pass_neighbours"] = table.apply(lambda r: neighbour_ok(r, table, axes, med), axis=1)
    table["passes_screen"] = table[["pass_trades", "pass_median_ticks", "pass_sub_tick", "pass_neighbours"]].all(axis=1)
    table["grid_median_sharpe"] = med
    return table


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    windows = [390, 780, 1170, 1560, 1950, 2340, 3120, 3900]
    entries = [1.5, 2.0, 2.5, 3.0]
    exits = [0.0, 0.25, 0.5]
    jobs = [(sh, ru, w, e, x) for sh in SHAPES for ru in ("on", "off")
            for w in windows for e in entries for x in exits]
    with Pool(WORKERS) as pool:
        rows = pool.map(run_cell, jobs, chunksize=2)
    full = pd.DataFrame(rows)
    parts = [screen(g) for _, g in full.groupby(["shape", "rule"])]
    full = pd.concat(parts, ignore_index=True)
    full.to_csv(OUT / "grid_weekend_on_off.csv", index=False)
    print(f"{len(jobs)} cells in {time.time() - t0:.0f}s -> {OUT / 'grid_weekend_on_off.csv'}")
