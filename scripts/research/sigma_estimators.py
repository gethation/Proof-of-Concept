"""Which mean and sigma should the z-score use? Estimator variants on one protocol.

    python scripts/research/sigma_estimators.py
    python scripts/research/sigma_estimators.py --variants sma,dev_rms780 --entry-z 1.5,2 --exit-z 0.25
    python scripts/research/sigma_estimators.py --reuse      # re-run the analysis on cached backtests

The engine's z-score is (spread - mean) / sigma with both statistics from
one rolling window. This study swaps the estimators (engine.Params
mean_kind / sigma_kind / sigma_window) and asks, on the repo's usual
protocol, whether any of them is worth having:

  1. a threshold grid per variant at the frozen window, in two session
     modes: one threshold for both sessions ("single"), or the frozen night
     rule on top ("night": night entry 2.5, night exit = day exit);
  2. block walk-forward (three two-month blocks and five monthly): select
     the (variant, cell) on the training blocks, score the held-out block,
     stitch; then knock the estimator out -- the selected variant against
     the baseline estimator at the SAME cell on the held-out block, and its
     rank among all variants at that cell;
  3. the drop-in view: every variant at the frozen thresholds, block by
     block, against the baseline -- what changing only the estimator does;
  4. the H3 question: does a session-scaled sigma with ONE threshold do the
     work of the night-entry rule?

Every configuration runs once on the full frame; block statistics are
read off the equity curve at session ends (walk_forward.py's device, which
its validated walk-forward invariance makes equivalent to prefix runs).
Backtests are cached in the run directory so the analysis can be re-run
without them (--reuse).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import TRADING_DAYS_PER_YEAR, Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import (  # noqa: E402
    MIN_TRAIN_TRADES,
    Run,
    blocks_for,
    label_of,
    net_on,
    session_frame,
    sharpe_on,
    to_run,
    trades_on,
)

WINDOW = 2340
NIGHT_ENTRY = 2.5
FROZEN_CELL = (1.5, 0.25)  # the frozen configuration's day thresholds
DEFAULT_ENTRY = [1.5, 2.0, 2.5, 3.0]
DEFAULT_EXIT = [0.0, 0.25, 0.5]
SCHEMES = ("three", "monthly")
MIN_FULL_TRADES = 15  # the grid screen's trade floor
SUMMARY_COLS = (
    "n_trades", "net_pnl_twd", "period_return", "sharpe_session", "max_drawdown",
    "win_rate", "median_ticks", "pct_trades_under_1_tick",
)


def variant_table(window: int) -> dict[str, dict]:
    """name -> Params overrides. 'sma' is the baseline (empty overrides)."""
    v: dict[str, dict] = {"sma": {}}
    for sw in (780, 1170, 3900):
        v[f"sma{sw}"] = dict(sigma_kind="sma", sigma_window=sw)
    for sw in (390, 780, 1170, 2340):
        v[f"dev_rms{sw}"] = dict(sigma_kind="dev_rms", sigma_window=sw)
    for sw in (390, 780, 1170, 2340):
        v[f"dev_ewm{sw}"] = dict(sigma_kind="dev_ewm", sigma_window=sw)
    v["dev_expanding"] = dict(sigma_kind="dev_expanding", sigma_window=window)
    for sw in (780, 1170, 2340):
        v[f"session_rms{sw}"] = dict(sigma_kind="session_rms", sigma_window=sw)
    v["ewm_mean"] = dict(mean_kind="ewm")
    return v


def family_of(overrides: dict) -> str:
    if not overrides:
        return "baseline"
    if "mean_kind" in overrides:
        return "ewm_mean"
    kind = overrides["sigma_kind"]
    return "sma_level" if kind == "sma" else kind


def make_params(window: int, e: float, x: float, mode: str, overrides: dict) -> Params:
    if mode == "single":
        return Params(window, e, x, None, None, **overrides)
    return Params(window, e, x, NIGHT_ENTRY, x, **overrides)


def run_key(name: str, mode: str, e: float, x: float) -> str:
    return f"{name}|{mode}|{e:g}|{x:g}"


def night_key(name: str, e: float, x: float) -> str:
    """The night-mode run at (e, x); at e == NIGHT_ENTRY it is the single-mode run."""
    return run_key(name, "single" if e == NIGHT_ENTRY else "night", e, x)


def stitched_sharpe(parts: list[np.ndarray]) -> tuple[float, float]:
    r = np.concatenate(parts)
    s = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) > 1 and r.std(ddof=1) > 0 else float("nan")
    return s, float(np.prod(1 + r) - 1)


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pair", default="qff_tsm")
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--variants", default=None, help="comma-separated subset of variant names (default: all)")
    p.add_argument("--entry-z", default=",".join(f"{v:g}" for v in DEFAULT_ENTRY))
    p.add_argument("--exit-z", default=",".join(f"{v:g}" for v in DEFAULT_EXIT))
    p.add_argument("--reuse", action="store_true", help="reuse cached backtests from the run directory")
    p.add_argument("--tag", default="study_sigma_estimators")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    spec = get_pair(args.pair)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    index = pd.DatetimeIndex(frame["timestamp"])
    session_id, end_pos, starts = session_frame(spec, frame)
    n_sessions = len(end_pos)
    all_sessions = np.arange(n_sessions)
    capital = spec.capital_twd

    variants = variant_table(args.window)
    if args.variants:
        wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
        unknown = sorted(set(wanted) - set(variants))
        if unknown:
            raise SystemExit(f"unknown variants {unknown}; known: {list(variants)}")
        variants = {k: variants[k] for k in wanted}
    if "sma" not in variants:
        raise SystemExit("the baseline variant 'sma' must be in the set")
    entries = [float(v) for v in args.entry_z.split(",")]
    exits = [float(v) for v in args.exit_z.split(",")]
    if FROZEN_CELL[0] not in entries or FROZEN_CELL[1] not in exits:
        raise SystemExit(f"the frozen cell {FROZEN_CELL} must be in the grid")

    out_dir = paths.run_dir(args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "runs_cache.pkl"
    cache: dict = pd.read_pickle(cache_path) if (args.reuse and cache_path.exists()) else {}

    todo = []
    for name, ov in variants.items():
        for mode in ("single", "night"):
            for e, x in itertools.product(entries, exits):
                if mode == "night" and e == NIGHT_ENTRY:
                    continue  # identical to the single-mode run
                todo.append((name, mode, e, x, make_params(args.window, e, x, mode, ov)))
    n_cached = sum(run_key(n, m, e, x) in cache for n, m, e, x, _ in todo)
    print(
        f"{spec.name}: {len(frame):,} bars, {n_sessions} sessions; {len(variants)} variants x "
        f"{len(entries) * len(exits)} cells x 2 modes = {len(todo)} runs ({n_cached} cached)",
        flush=True,
    )

    # ---- universe: every configuration once ----
    runs: dict[str, Run] = {}
    meta: dict[str, dict] = {}
    t0, fresh = time.time(), 0
    for k, (name, mode, e, x, params) in enumerate(todo, 1):
        key = run_key(name, mode, e, x)
        if key not in cache:
            out = run_backtest(frame, spec, params)
            trades = out["trades"]
            r = to_run(
                params, name, out["equity"]["equity"].to_numpy(),
                trades["exit_ts"] if len(trades) else [], index, session_id, end_pos, capital,
            )
            s = out["summary"]
            cache[key] = {
                "session_equity": r.session_equity,
                "exit_session": r.exit_session,
                "summary": {c: s.get(c, float("nan")) for c in SUMMARY_COLS},
            }
            fresh += 1
            if fresh % 25 == 0:
                el = time.time() - t0
                print(f"  {k}/{len(todo)} runs, {el / 60:.1f} min elapsed, ~{el / fresh * (len(todo) - k) / 60:.1f} min left", flush=True)
                pd.to_pickle(cache, cache_path)
        c = cache[key]
        runs[key] = Run(params, name, c["session_equity"], c["exit_session"])
        meta[key] = {
            "key": key, "variant": name, "family": family_of(variants[name]),
            "sigma_window": params.sigma_bars, "mode": mode, "entry": e, "exit": x,
            "label": label_of(params), **c["summary"],
        }
    pd.to_pickle(cache, cache_path)
    if fresh:
        print(f"  {fresh} backtests in {(time.time() - t0) / 60:.1f} min\n", flush=True)

    schemes = {scheme: blocks_for(scheme, starts) for scheme in SCHEMES}
    blocks = [(scheme, b, nm, np.flatnonzero(bid == b)) for scheme, (bid, names) in schemes.items() for b, nm in enumerate(names)]

    def best_key(keys, sessions, min_trades: int) -> str | None:
        best, best_s = None, -np.inf
        for key in keys:
            if trades_on(runs[key], sessions) < min_trades:
                continue
            s = sharpe_on(runs[key], sessions)
            if np.isfinite(s) and s > best_s:
                best, best_s = key, s
        return best

    # ---- grid with per-block columns ----
    grid = pd.DataFrame(list(meta.values()))
    for scheme, b, nm, sess in blocks:
        grid[f"sh[{nm}]"] = [sharpe_on(runs[k], sess) for k in grid["key"]]
        grid[f"net[{nm}]"] = [net_on(runs[k], sess) for k in grid["key"]]
        grid[f"n[{nm}]"] = [trades_on(runs[k], sess) for k in grid["key"]]
    grid.to_csv(out_dir / "grid.csv", index=False)

    pd.set_option("display.width", 260)
    base_frozen = night_key("sma", *FROZEN_CELL)
    base_single = run_key("sma", "single", *FROZEN_CELL)

    # ---- per-variant full-sample view: best cell, and the two fixed cells ----
    vrows = []
    for name, ov in variants.items():
        keys = [k for k in runs if meta[k]["variant"] == name]
        bk = best_key(keys, all_sessions, MIN_FULL_TRADES)
        fk, sk = night_key(name, *FROZEN_CELL), run_key(name, "single", *FROZEN_CELL)
        vrows.append({
            "variant": name,
            "family": family_of(ov),
            "best_cell": meta[bk]["label"] if bk else None,
            "best_sharpe": meta[bk]["sharpe_session"] if bk else np.nan,
            "best_trades": meta[bk]["n_trades"] if bk else 0,
            "best_net": meta[bk]["net_pnl_twd"] if bk else np.nan,
            "best_under1": meta[bk]["pct_trades_under_1_tick"] if bk else np.nan,
            "frozen_sharpe": meta[fk]["sharpe_session"],
            "frozen_trades": meta[fk]["n_trades"],
            "frozen_net": meta[fk]["net_pnl_twd"],
            "frozen_under1": meta[fk]["pct_trades_under_1_tick"],
            "frozen_minus_base": meta[fk]["sharpe_session"] - meta[base_frozen]["sharpe_session"],
            "single_sharpe": meta[sk]["sharpe_session"],
            "single_trades": meta[sk]["n_trades"],
            "single_minus_b0": meta[sk]["sharpe_session"] - meta[base_single]["sharpe_session"],
        })
    vtab = pd.DataFrame(vrows)
    print("== full sample per variant: best cell (>=15 trades), the frozen cell (1.5/0.25 + night 2.5), the B0 cell (1.5/0.25 single) ==")
    print(vtab.round(3).to_string(index=False))
    vtab.to_csv(out_dir / "variants.csv", index=False)

    # ---- drop-in: the frozen cell, block by block, against the baseline ----
    drows = []
    for name in variants:
        fk, sk = night_key(name, *FROZEN_CELL), run_key(name, "single", *FROZEN_CELL)
        row = {"variant": name, "frozen_full": meta[fk]["sharpe_session"] - meta[base_frozen]["sharpe_session"]}
        ahead = 0
        for scheme, b, nm, sess in blocks:
            d = sharpe_on(runs[fk], sess) - sharpe_on(runs[base_frozen], sess)
            row[f"d[{nm}]"] = d
            ahead += int(d > 0)
        row["blocks_ahead"] = f"{ahead}/{len(blocks)}"
        row["single_full"] = meta[sk]["sharpe_session"] - meta[base_single]["sharpe_session"]
        row["single_blocks_ahead"] = f"{sum(int(sharpe_on(runs[sk], s) > sharpe_on(runs[base_single], s)) for _, _, _, s in blocks)}/{len(blocks)}"
        drows.append(row)
    dtab = pd.DataFrame(drows)
    print("\n== drop-in at the frozen thresholds: variant Sharpe minus baseline Sharpe, full sample and per block (three + monthly) ==")
    print(dtab.round(2).to_string(index=False))
    dtab.to_csv(out_dir / "dropin.csv", index=False)

    # ---- walk-forward per scheme ----
    summary_out: dict = {
        "pair": spec.name, "window": args.window, "variants": list(variants), "entries": entries, "exits": exits,
        "runs": len(runs), "min_train_trades": MIN_TRAIN_TRADES,
        "baseline_frozen": meta[base_frozen]["sharpe_session"], "baseline_single": meta[base_single]["sharpe_session"],
    }
    for scheme, (block_id, names) in schemes.items():
        fold_rows, knock_rows, fam_rows = [], [], []
        stitched: dict[str, list[np.ndarray]] = {k: [] for k in ("pipeline_all", "pipeline_baseline", "frozen", "B0", "hindsight_all")}
        sma_keys = [k for k in runs if meta[k]["variant"] == "sma"]
        for b, nm in enumerate(names):
            test = np.flatnonzero(block_id == b)
            train = np.flatnonzero(block_id != b)
            sel = best_key(runs, train, MIN_TRAIN_TRADES)
            sel_base = best_key(sma_keys, train, MIN_TRAIN_TRADES)
            hind = best_key(runs, test, 1)
            m = meta[sel]
            cell_keys = [k for k in runs if meta[k]["mode"] == m["mode"] and meta[k]["entry"] == m["entry"] and meta[k]["exit"] == m["exit"]]
            base_same_cell = run_key("sma", m["mode"], m["entry"], m["exit"])
            cell_test = {k: sharpe_on(runs[k], test) for k in cell_keys}
            rank = 1 + sum(v > cell_test[sel] for v in cell_test.values() if np.isfinite(v))
            fold_rows.append({
                "test_block": nm, "test_sessions": len(test),
                "selected": m["label"], "sel_variant": m["variant"],
                "sel_train_sharpe": sharpe_on(runs[sel], train), "sel_test_sharpe": sharpe_on(runs[sel], test),
                "sel_test_net": net_on(runs[sel], test), "sel_test_trades": trades_on(runs[sel], test),
                "baseline_pipeline": meta[sel_base]["label"], "baseline_pipeline_test_sharpe": sharpe_on(runs[sel_base], test),
                "frozen_test_sharpe": sharpe_on(runs[base_frozen], test), "B0_test_sharpe": sharpe_on(runs[base_single], test),
                "hindsight": meta[hind]["label"], "hindsight_test_sharpe": sharpe_on(runs[hind], test),
                "sel_rank_pct_on_test": float(np.mean([sharpe_on(runs[k], test) < sharpe_on(runs[sel], test) for k in runs])),
            })
            others = [v for k, v in cell_test.items() if k != sel and np.isfinite(v)]
            knock_rows.append({
                "test_block": nm, "selected_variant": m["variant"], "cell": f"{m['mode']} {m['entry']:g}/{m['exit']:g}",
                "train_gap_vs_baseline": sharpe_on(runs[sel], train) - sharpe_on(runs[base_same_cell], train),
                "test_gap_vs_baseline": cell_test[sel] - cell_test[base_same_cell],
                "test_gap_vs_others_mean": cell_test[sel] - (float(np.mean(others)) if others else np.nan),
                "test_rank_in_cell": rank, "variants_in_cell": len(cell_keys),
                "wins_on_test": bool(cell_test[sel] > cell_test[base_same_cell]),
            })
            for arm, key in (("pipeline_all", sel), ("pipeline_baseline", sel_base), ("frozen", base_frozen), ("B0", base_single), ("hindsight_all", hind)):
                se = runs[key].session_equity
                stitched[arm].append((np.diff(se) / se[:-1])[test])
            # family direction: mean test Sharpe over every run of the family
            fam = {}
            for k in runs:
                s = sharpe_on(runs[k], test)
                if np.isfinite(s):
                    fam.setdefault(meta[k]["family"], []).append(s)
            base_mean = float(np.mean(fam.get("baseline", [np.nan])))
            for f, vals in sorted(fam.items()):
                fam_rows.append({"test_block": nm, "family": f, "runs": len(vals), "mean_sharpe": float(np.mean(vals)),
                                 "vs_baseline": float(np.mean(vals)) - base_mean, "share_above_baseline_mean": float(np.mean(np.array(vals) > base_mean))})

        folds = pd.DataFrame(fold_rows)
        knocks = pd.DataFrame(knock_rows)
        fams = pd.DataFrame(fam_rows)
        st = pd.DataFrame([{"arm": arm, "sessions": sum(len(p) for p in parts), "oos_sharpe": stitched_sharpe(parts)[0], "oos_return": stitched_sharpe(parts)[1]} for arm, parts in stitched.items()])
        print(f"\n== walk-forward [{scheme}]: select (variant, cell) on the other blocks, score the held-out block ==")
        print(folds[["test_block", "test_sessions", "selected", "sel_train_sharpe", "sel_test_sharpe", "sel_test_trades", "baseline_pipeline", "baseline_pipeline_test_sharpe", "frozen_test_sharpe", "B0_test_sharpe", "hindsight", "hindsight_test_sharpe", "sel_rank_pct_on_test"]].round(3).to_string(index=False))
        print(f"\n== stitched out-of-sample record [{scheme}] (frozen and B0 are fixed, hence in-sample by construction) ==")
        print(st.round(3).to_string(index=False))
        print(f"\n== knock the estimator out [{scheme}]: selected variant vs the baseline estimator at the same cell, on the held-out block ==")
        print(knocks.round(3).to_string(index=False))
        print(f"\n== family direction per block [{scheme}]: mean held-out Sharpe over every run of a family, against the baseline family ==")
        print(fams.pivot(index="family", columns="test_block", values="vs_baseline").round(2).to_string())
        folds.to_csv(out_dir / f"folds_{scheme}.csv", index=False)
        knocks.to_csv(out_dir / f"knockouts_{scheme}.csv", index=False)
        st.to_csv(out_dir / f"stitched_{scheme}.csv", index=False)
        fams.to_csv(out_dir / f"families_{scheme}.csv", index=False)
        summary_out[f"stitched_{scheme}"] = {r["arm"]: r["oos_sharpe"] for r in st.to_dict("records")}
        summary_out[f"knockout_wins_{scheme}"] = f"{int(knocks['wins_on_test'].sum())}/{len(knocks)}"

    # ---- H3: session-scaled sigma with one threshold vs the night rule on the mixed sigma ----
    session_names = [n for n in variants if n.startswith("session_rms")]
    if session_names:
        hrows = []
        for name in session_names:
            for e, x in itertools.product(entries, exits):
                sk, nk = run_key(name, "single", e, x), night_key("sma", e, x)
                row = {"variant": name, "entry": e, "exit": x,
                       "single_sharpe": meta[sk]["sharpe_session"], "single_trades": meta[sk]["n_trades"],
                       "night_rule_sharpe": meta[nk]["sharpe_session"], "night_rule_trades": meta[nk]["n_trades"],
                       "diff_full": meta[sk]["sharpe_session"] - meta[nk]["sharpe_session"]}
                ahead = 0
                for scheme, b, nm, sess in blocks:
                    d = sharpe_on(runs[sk], sess) - sharpe_on(runs[nk], sess)
                    row[f"d[{nm}]"] = d
                    ahead += int(d > 0)
                row["blocks_ahead"] = f"{ahead}/{len(blocks)}"
                hrows.append(row)
        h3 = pd.DataFrame(hrows)
        print("\n== H3: session_rms sigma with ONE threshold (single) minus the mixed sigma WITH the night rule, same day cell ==")
        print(h3.round(2).to_string(index=False))
        # matched-budget hindsight per block: best single-mode session_rms{sw} vs best night-mode sma, 12 cells each
        hb = []
        for name in session_names:
            row = {"variant": name}
            for scheme, b, nm, sess in blocks:
                bs = best_key([run_key(name, "single", e, x) for e, x in itertools.product(entries, exits)], sess, 1)
                bn = best_key([night_key("sma", e, x) for e, x in itertools.product(entries, exits)], sess, 1)
                row[f"d[{nm}]"] = (sharpe_on(runs[bs], sess) if bs else np.nan) - (sharpe_on(runs[bn], sess) if bn else np.nan)
            hb.append(row)
        hbt = pd.DataFrame(hb)
        print("\n== H3 hindsight per block, matched budgets: best single-mode session_rms cell minus best night-rule sma cell ==")
        print(hbt.round(2).to_string(index=False))
        h3.to_csv(out_dir / "h3_cells.csv", index=False)
        hbt.to_csv(out_dir / "h3_hindsight.csv", index=False)
        cell = h3[(h3["entry"] == FROZEN_CELL[0]) & (h3["exit"] == FROZEN_CELL[1])]
        summary_out["h3_frozen_cell"] = {r["variant"]: {"diff_full": r["diff_full"], "blocks_ahead": r["blocks_ahead"]} for r in cell.to_dict("records")}

    (out_dir / "summary.json").write_text(json.dumps(summary_out, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
