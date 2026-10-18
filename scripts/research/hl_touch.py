"""Intrabar touch: does a signal on the spread bar's high/low beat one on its close?

    python scripts/research/hl_touch.py

The spread bar is built leg by leg -- O-O, H-H, L-L, C-C, each the spread
formula applied to the same field of both legs (engine.spread_bar_legs) --
and a threshold touched by its high or low fires. Five variants on each of
the three tracked configurations, everything else held fixed:

    A  close -> next_open   the engine as it is (baseline)
    B  close -> close       the close signal filled at its own close: zero
                            latency, the control that separates D's latency
                            from its trigger
    C  hl    -> next_open   the touch, filled where the engine fills anything
    D  hl    -> close       the touch, filled at the touch bar's close
    E  hl    -> extreme     the touch, filled at the touch bar's own high/low:
                            a ceiling -- the extreme is known only once the
                            bar has closed, so nobody could have traded it

D - B is the trigger at a same-bar fill, C - A the trigger at the engine's
fill, B - A the latency alone, E - D what knowing the extreme is worth.

Also: each variant at 1.5x and 2x the measured book; month by month against
A; a 3 x 3 threshold neighbourhood around each configuration, at 1x, 1.5x
and 2x the book (no cell is selected -- the question is whether the sign
holds across them); the bar
diagnostics (how far the high/low reach past the close, in units of the
book, and which combination makes them); and validate.py's walk-forward
invariance and trade invariants on every touch variant.

Writes data/runs/study_hl_touch/: comparison.csv, monthly.csv, grid.csv,
legs.csv (gross by leg), diagnostics.json, and each variant's trades.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import (  # noqa: E402
    BAR_COMBOS,
    TRADING_DAYS_PER_YEAR,
    Params,
    audit_trades,
    build_masks,
    compute_signals,
    load_spread_frame,
    run_backtest,
    spread_bar_legs,
)
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from report.validate import Checker, validate_trade_invariants, validate_walk_forward  # noqa: E402

CONFIGS = ("qff_tsm_recommended", "qff_tsm_best", "ccf_umc_best")
VARIANTS = {
    "A": ("close", "next_open"),
    "B": ("close", "close"),
    "C": ("hl", "next_open"),
    "D": ("hl", "close"),
    "E": ("hl", "extreme"),
}
SCALES = (1.0, 1.5, 2.0)
OUT = paths.run_dir("study_hl_touch")


def config_params(tag: str) -> tuple[str, Params]:
    """The tracked run's own Params, read back from its summary.json."""
    s = json.loads((paths.run_dir(tag) / "summary.json").read_text(encoding="utf-8"))
    p = s["params"]
    params = Params(
        window=p["window"],
        entry_z=p["entry_z"],
        exit_z=p["exit_z"],
        night_entry_z=p["night_entry_z"],
        night_exit_z=p["night_exit_z"],
        mean_kind=p["mean_kind"],
        sigma_kind=p["sigma_kind"],
        sigma_window=None if p["sigma_window"] == p["window"] else p["sigma_window"],
        funding=p["funding"],
    )
    return s["pair"], params


def session_returns(equity: np.ndarray, session_id: np.ndarray, index: pd.DatetimeIndex) -> pd.Series:
    last = np.zeros(len(index), dtype=bool)
    last[:-1] = session_id[1:] != session_id[:-1]
    last[-1] = True
    eq = equity[last]
    return pd.Series(np.diff(eq) / eq[:-1], index=index[last][1:])


def sharpe(r: pd.Series) -> float:
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def row(config: str, variant: str, scale: float, result: dict) -> dict:
    s, t = result["summary"], result["trades"]
    out = {
        "config": config,
        "variant": variant,
        "trigger": VARIANTS[variant][0],
        "fill": VARIANTS[variant][1],
        "disp_scale": scale,
        "n_trades": s["n_trades"],
        "net_twd": round(s["net_pnl_twd"]),
        "sharpe": round(s["sharpe_session"], 3),
        "max_dd": round(s["max_drawdown"], 4),
        "win_rate": round(s.get("win_rate", float("nan")), 3),
        "median_ticks": round(s.get("median_ticks", float("nan")), 2),
        "pct_under_1_tick": round(s.get("pct_trades_under_1_tick", float("nan")), 3),
        "cancelled_delay": s["cancelled_entries_delay"],
        "ambiguous_bars": s.get("touch", {}).get("ambiguous_bars", 0),
    }
    if len(t):
        hold = (pd.DatetimeIndex(t["exit_ts"]) - pd.DatetimeIndex(t["entry_ts"])).total_seconds() / 60
        out["median_hold_min"] = round(float(np.median(hold)), 1)
    if "entry_close_fired" in t.columns and len(t):
        out["entries_touch_only"] = round(float((~t["entry_close_fired"].astype(bool)).mean()), 3)
        sig = t["exit_close_fired"].isin(["yes", "no"])
        out["exits_touch_only"] = round(float((t.loc[sig, "exit_close_fired"] == "no").mean()), 3)
    return out


def bar_diagnostics(pair: str, frame: pd.DataFrame) -> dict:
    """How far a bar's high/low reach past its close, in units of the book."""
    spec = get_pair(pair)
    bar = spread_bar_legs(frame, spec)
    sig = compute_signals(frame, spec, Params(window=2, entry_z=1.0, exit_z=0.0))
    disp = sig["displacement"]
    sp = bar["spread"]
    close = sp[:, 0]
    up, down = sp.max(axis=1) - close, close - sp.min(axis=1)
    hh, ll = BAR_COMBOS.index("HH"), BAR_COMBOS.index("LL")
    hi_src, lo_src = sp.argmax(axis=1), sp.argmin(axis=1)
    native = bar["tw_native"]
    return {
        "bars": int(len(frame)),
        "tw_native_share": round(float(native.mean()), 3),
        "excursion_up_over_book": {
            "median": round(float(np.median(up / disp)), 3),
            "p90": round(float(np.percentile(up / disp, 90)), 3),
            "share_zero": round(float((up == 0).mean()), 3),
        },
        "excursion_down_over_book": {
            "median": round(float(np.median(down / disp)), 3),
            "p90": round(float(np.percentile(down / disp, 90)), 3),
            "share_zero": round(float((down == 0).mean()), 3),
        },
        "high_made_by": {c: round(float((hi_src == k).mean()), 3) for k, c in enumerate(BAR_COMBOS)},
        "low_made_by": {c: round(float((lo_src == k).mean()), 3) for k, c in enumerate(BAR_COMBOS)},
        "hh_below_ll_share": round(float((sp[:, hh] < sp[:, ll]).mean()), 3),
        "hh_below_ll_share_native": round(float((sp[native, hh] < sp[native, ll]).mean()), 3),
        "median_book_spread_units": round(float(np.median(disp)), 4),
    }


def monthly(config: str, variant: str, result: dict, session_id: np.ndarray, index) -> pd.DataFrame:
    r = session_returns(result["equity"]["equity"].to_numpy(), session_id, index)
    t = result["trades"]
    month_of = lambda ts: pd.DatetimeIndex(ts).tz_localize(None).to_period("M").astype(str)  # noqa: E731
    net = t.groupby(month_of(t["exit_ts"]))["net_pnl"].sum() if len(t) else pd.Series(dtype=float)
    out = []
    for month, rr in r.groupby(month_of(r.index)):
        out.append({
            "config": config,
            "variant": variant,
            "month": month,
            "sharpe": round(sharpe(rr), 3),
            "net_twd": round(float(net.get(month, 0.0))),
            "trades": int((month_of(t["exit_ts"]) == month).sum()) if len(t) else 0,
        })
    return pd.DataFrame(out)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {pair: load_spread_frame(paths.feature(pair, "spread_1m"), get_pair(pair)) for pair in ("qff_tsm", "ccf_umc")}

    rows, months, grid, checks, legs = [], [], [], {}, []
    for config in CONFIGS:
        pair, base = config_params(config)
        spec, frame = get_pair(pair), frames[pair]
        index = pd.DatetimeIndex(frame["timestamp"])
        session_id = build_masks(spec, index)[0]
        tracked = json.loads((paths.run_dir(config) / "summary.json").read_text(encoding="utf-8"))
        for variant, (trigger, fill) in VARIANTS.items():
            for scale in SCALES:
                params = replace(base, trigger=trigger, fill=fill, displacement_scale=scale)
                result = run_backtest(frame, spec, params)
                audit_trades(frame, spec, result["trades"], displacement_scale=scale, fill=fill)
                if variant == "A" and scale == 1.0:
                    assert abs(result["summary"]["net_pnl_twd"] - tracked["net_pnl_twd"]) < 1e-6, (
                        f"{config}: baseline does not reproduce the tracked run"
                    )
                rows.append(row(config, variant, scale, result))
                if scale == 1.0:
                    months.append(monthly(config, variant, result, session_id, index))
                    t = result["trades"]
                    t.to_csv(OUT / f"trades_{config}_{variant}.csv", index=False)
                    # gross by leg: which leg a variant's gain comes from
                    tw_dir = np.where(t["side"] == "short", 1, -1)
                    tw_leg = ((t["tw_exit"] - t["tw_entry"]) * spec.multiplier * t["contracts"] * tw_dir).sum()
                    legs.append({
                        "config": config, "variant": variant, "tw_leg_twd": round(float(tw_leg)),
                        "overseas_leg_twd": round(float(t["gross_pnl"].sum() - tw_leg)),
                        "costs_twd": round(float((t["gross_pnl"] - t["net_pnl"]).sum())),
                        "net_twd": round(float(t["net_pnl"].sum())),
                    })
                print(f"{config:21s} {variant} x{scale:g}  trades {rows[-1]['n_trades']:4d}  "
                      f"net {rows[-1]['net_twd']:>9,}  sharpe {rows[-1]['sharpe']:6.2f}", flush=True)

            if variant in ("C", "D", "E"):
                c = Checker()
                params = replace(base, trigger=trigger, fill=fill)
                validate_walk_forward(spec, frame, params, c)
                validate_trade_invariants(spec, frame, params, c)
                checks[f"{config}/{variant}"] = "pass" if not c.failures else c.failures

        # the neighbourhood: thresholds around the configuration, no cell chosen
        for scale in SCALES:
            for entry in (base.entry_z, base.entry_z + 0.5, base.entry_z + 1.0):
                for exit_ in (0.0, 0.25, 0.5):
                    cell = replace(
                        base,
                        entry_z=entry,
                        exit_z=exit_,
                        night_exit_z=exit_ if base.night_exit_z is not None else None,
                        displacement_scale=scale,
                    )
                    for variant in ("A", "B", "C", "D"):
                        trigger, fill = VARIANTS[variant]
                        s = run_backtest(frame, spec, replace(cell, trigger=trigger, fill=fill))["summary"]
                        grid.append({
                            "config": config, "disp_scale": scale, "entry_z": entry, "exit_z": exit_,
                            "variant": variant, "n_trades": s["n_trades"], "net_twd": round(s["net_pnl_twd"]),
                            "sharpe": round(s["sharpe_session"], 3),
                            "median_ticks": round(s.get("median_ticks", float("nan")), 2),
                        })
                    print(f"{config:21s} grid x{scale:g} e{entry:g} x{exit_:g} done", flush=True)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT / "comparison.csv", index=False)
    month_df = pd.concat(months, ignore_index=True)
    month_df.to_csv(OUT / "monthly.csv", index=False)
    grid_df = pd.DataFrame(grid)
    grid_df.to_csv(OUT / "grid.csv", index=False)
    pd.DataFrame(legs).to_csv(OUT / "legs.csv", index=False)

    diagnostics = {
        "bars": {pair: bar_diagnostics(pair, frame) for pair, frame in frames.items()},
        "validation": checks,
        "months_beating_A": {},
        "grid_cells_beating_A": {},
    }
    for config in CONFIGS:
        m = month_df[month_df["config"] == config].pivot(index="month", columns="variant", values="sharpe")
        diagnostics["months_beating_A"][config] = {
            v: f"{int((m[v] > m['A']).sum())}/{int(m[v].notna().sum())}" for v in "BCDE"
        }
        diagnostics["months_beating_A"][config]["D_vs_B"] = f"{int((m['D'] > m['B']).sum())}/{int(m['D'].notna().sum())}"
        diagnostics["grid_cells_beating_A"][config] = {}
        for scale in SCALES:
            g = grid_df[(grid_df["config"] == config) & (grid_df["disp_scale"] == scale)].pivot_table(
                index=["entry_z", "exit_z"], columns="variant", values="sharpe"
            )
            pairs = {"B_vs_A": ("B", "A"), "C_vs_A": ("C", "A"), "D_vs_A": ("D", "A"), "D_vs_B": ("D", "B")}
            diagnostics["grid_cells_beating_A"][config][f"x{scale:g}"] = {
                name: {
                    "cells": f"{int((g[a] > g[b]).sum())}/{len(g)}",
                    "median_sharpe_diff": round(float((g[a] - g[b]).median()), 3),
                }
                for name, (a, b) in pairs.items()
            }
    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(comparison[comparison["disp_scale"] == 1.0].to_string(index=False))
    print(json.dumps(diagnostics, indent=2))
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
