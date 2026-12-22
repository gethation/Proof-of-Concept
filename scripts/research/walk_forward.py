"""Block walk-forward: which parts of the qff_tsm design survive a held-out block?

    python scripts/research/walk_forward.py
    python scripts/research/walk_forward.py --scheme monthly

The study so far selected everything on one sample: a threshold grid (8
windows x 12 cells single-threshold, plus 2 windows x 144 day/night cells),
then a ladder on top. This script replays THAT pipeline with one block of
time held out: select the thresholds on the training blocks by Sharpe, then
select the ladder given those thresholds, then score the result on the
held-out block only. Stitching the held-out blocks gives an out-of-sample
record for the pipeline as a whole, next to a fixed naive baseline, the
full-sample in-sample best (the optimistic number), and the hindsight best
per block (the ceiling).

Mechanisms are then tested one at a time on the held-out block. For each
fold, the selected configuration is knocked along one axis (day entry, day
exit, night entry, night exit, window) and scored on the test block against
the alternatives; the ladder is scored against the plain run on the same
thresholds. A mechanism whose selected side loses on held-out blocks as
often as it wins was fitted, not found. Finally each structural claim
(day exit 0 beats 0.25/0.5; night entry 1.5 is worst; night exit 0.25 beats
0/0.5; night-only ladder beats plain; time fallback and deep night rungs
lose) is checked block by block, independently -- direction, not size.

Every configuration is run ONCE on the full frame; blocks are read off the
equity curve at session ends. The validated walk-forward invariance makes
this equivalent to running on prefixes, and a position straddling a block
boundary is simply marked to market on both sides. The first window's
warm-up sits inside block 0.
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

from backtest.engine import TRADING_DAYS_PER_YEAR, Params, Prepared, build_masks, load_spread_frame, run_backtest  # noqa: E402
from backtest.scaled import Ladder, run_scaled  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402

PLAIN_WINDOWS = [390, 780, 1170, 1560, 1950, 2340, 3120, 3900]
SESSION_WINDOWS = [2340, 3120]
ENTRY_Z = [1.5, 2.0, 2.5, 3.0]
EXIT_Z = [0.0, 0.25, 0.5]
MIN_TRAIN_TRADES = 10
B0 = Params(2340, 1.5, 0.25)

LADDERS: dict[str, Ladder] = {
    "plain": Ladder(),
    "night50_r25": Ladder((0.5, 0.5), (), (0.25,)),
    "night34_66_r25": Ladder((0.34, 0.66), (), (0.25,)),
    "night50_r50": Ladder((0.5, 0.5), (), (0.5,)),
    "night34_66_r50": Ladder((0.34, 0.66), (), (0.5,)),
    "night3t_r25_75": Ladder((0.34, 0.33, 0.33), (), (0.25, 0.75)),
    "night50_r25_deep15": Ladder((0.34, 0.33, 0.33), (), (0.25, 1.5)),
    "split50_r25": Ladder((0.5, 0.5), (0.25,), (0.25,)),
    "split50_r50": Ladder((0.5, 0.5), (0.5,), (0.5,)),
    "split75_r50": Ladder((0.75, 0.25), (0.5,), (0.5,)),
    "day50_r50": Ladder((0.5, 0.5), (0.5,), ()),
    "split50_r50_t60": Ladder((0.5, 0.5), (0.5,), (0.5,), time_fallback_minutes=60),
}


@dataclass
class Run:
    params: Params
    kind: str  # "single" | "session"
    session_equity: np.ndarray  # equity at each session end, prefixed by capital
    exit_session: np.ndarray  # session index of each trade's exit


def session_frame(spec, frame) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    index = pd.DatetimeIndex(frame["timestamp"])
    session_id = build_masks(spec, index)[0]
    last = np.zeros(len(index), dtype=bool)
    last[:-1] = session_id[1:] != session_id[:-1]
    last[-1] = True
    end_pos = np.flatnonzero(last)
    first_pos = np.concatenate([[0], end_pos[:-1] + 1])
    return session_id, end_pos, index[first_pos]


def to_run(params: Params, kind: str, equity: np.ndarray, exit_ts, index: pd.DatetimeIndex, session_id, end_pos, capital) -> Run:
    se = np.concatenate([[capital], equity[end_pos]])
    pos = index.get_indexer(pd.DatetimeIndex(exit_ts)) if len(exit_ts) else np.array([], dtype=int)
    return Run(params, kind, se, session_id[pos] if len(pos) else np.array([], dtype=int))


def sharpe_on(run_or_eq, sessions: np.ndarray) -> float:
    se = run_or_eq.session_equity if isinstance(run_or_eq, Run) else run_or_eq
    r = np.diff(se) / se[:-1]
    r = r[sessions]
    if len(r) > 1 and r.std(ddof=1) > 0:
        return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    return float("nan")


def net_on(run: Run, sessions: np.ndarray) -> float:
    se = run.session_equity
    return float(np.sum(se[1:][sessions] - se[:-1][sessions]))


def trades_on(run: Run, sessions: np.ndarray) -> int:
    return int(np.isin(run.exit_session, sessions).sum())


def label_of(p: Params) -> str:
    s = f"w{p.window} d{p.entry_z:g}/{p.exit_z:g}"
    if p.session_specific:
        s += f" n{p.night_entry_z:g}/{p.night_exit_z:g}"
    return s + p.estimator_label()


def blocks_for(scheme: str, starts: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    if scheme == "three":
        # compare Timestamps, not raw integers: pandas 3 keeps this index at
        # microsecond resolution and Timestamp.value is nanoseconds
        edges = [pd.Timestamp("2026-05-12", tz=starts.tz), pd.Timestamp("2026-07-12", tz=starts.tz)]
        ids = np.asarray(starts >= edges[0], dtype=int) + np.asarray(starts >= edges[1], dtype=int)
        names = ["Mar12-May11", "May12-Jul11", "Jul12-Aug31"]
    elif scheme == "monthly":
        month = starts.month.to_numpy()
        ids = np.where(month <= 4, 0, month - 4)  # Mar+Apr, May, Jun, Jul, Aug
        names = ["Mar-Apr", "May", "Jun", "Jul", "Aug"]
    else:
        raise SystemExit(f"unknown scheme {scheme}")
    return ids, names


def select(runs: list[Run], train: np.ndarray, kinds: tuple[str, ...] | None = None) -> Run:
    best, best_s = None, -np.inf
    for r in runs:
        if kinds and r.kind not in kinds:
            continue
        if trades_on(r, train) < MIN_TRAIN_TRADES:
            continue
        s = sharpe_on(r, train)
        if np.isfinite(s) and s > best_s:
            best, best_s = r, s
    return best


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", default="qff_tsm")
    ap.add_argument("--scheme", choices=["three", "monthly"], default="three")
    ap.add_argument(
        "--funding",
        action="store_true",
        help="Charge the perpetual's funding in every arm, the fixed baselines included, "
        "so the comparison is not half-costed.",
    )
    args = ap.parse_args(argv)

    spec = get_pair(args.pair)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    index = pd.DatetimeIndex(frame["timestamp"])
    session_id, end_pos, starts = session_frame(spec, frame)
    n_sessions = len(end_pos)
    block_id, block_names = blocks_for(args.scheme, starts)
    all_sessions = np.arange(n_sessions)
    capital = spec.capital_twd
    print(f"{spec.name}: {len(frame):,} bars, {n_sessions} sessions; blocks: "
          + ", ".join(f"{nm} ({int((block_id == b).sum())} sessions)" for b, nm in enumerate(block_names)))

    # ---- universe: every configuration once, on the full frame ----
    runs: list[Run] = []
    by_label: dict[str, Run] = {}
    prepared = Prepared(frame, spec)

    def add(params: Params, kind: str) -> None:
        # Applied here rather than at every construction site, so no arm can
        # be left uncosted by an oversight. The label is unchanged, since
        # funding is a cost setting and not part of the configuration being
        # selected.
        params = replace(params, funding=args.funding)
        out = run_backtest(frame, spec, params, prepared)
        r = to_run(params, kind, out["equity"]["equity"].to_numpy(), out["trades"]["exit_ts"] if len(out["trades"]) else [], index, session_id, end_pos, capital)
        runs.append(r)
        by_label[label_of(params)] = r

    for w in PLAIN_WINDOWS:
        for e, x in itertools.product(ENTRY_Z, EXIT_Z):
            add(Params(w, e, x), "single")
    for w in SESSION_WINDOWS:
        for (de, dx), (ne, nx) in itertools.product(itertools.product(ENTRY_Z, EXIT_Z), repeat=2):
            if (de, dx) != (ne, nx):
                add(Params(w, de, dx, ne, nx), "session")
    print(f"universe: {len(runs)} threshold configurations run\n")

    full_best = select(runs, all_sessions)
    b0 = by_label[label_of(B0)]

    def ladder_runs(params: Params) -> dict[str, Run]:
        out = {}
        for name, ladder in LADDERS.items():
            res = run_scaled(frame, spec, replace(params, funding=args.funding), ladder)
            eq = res["equity"]["equity"].to_numpy() - (res["equity"]["equity"].iloc[0] - capital)
            out[name] = to_run(params, name, eq, res["positions"]["exit_ts"] if len(res["positions"]) else [], index, session_id, end_pos, capital)
        return out

    # ---- folds ----
    fold_rows, knock_rows = [], []
    stitched: dict[str, list[float]] = {k: [] for k in ("pipeline_plain", "pipeline_ladder", "single_only", "B0", "full_best", "hindsight")}
    stitched_sessions: list[np.ndarray] = []
    ladder_cache: dict[str, dict[str, Run]] = {}

    for b, name in enumerate(block_names):
        test = np.flatnonzero(block_id == b)
        train = np.flatnonzero(block_id != b)
        sel = select(runs, train)
        sel_single = select(runs, train, kinds=("single",))
        hind = select(runs, test)
        lab = label_of(sel.params)
        if lab not in ladder_cache:
            ladder_cache[lab] = ladder_runs(sel.params)
        lads = ladder_cache[lab]
        sel_ladder_name = max(
            (k for k in lads if trades_on(lads[k], train) >= MIN_TRAIN_TRADES),
            key=lambda k: sharpe_on(lads[k], train),
        )
        sel_ladder = lads[sel_ladder_name]

        row = {
            "test_block": name,
            "test_sessions": len(test),
            "selected": lab,
            "sel_train_sharpe": sharpe_on(sel, train),
            "sel_test_sharpe": sharpe_on(sel, test),
            "sel_test_net": net_on(sel, test),
            "sel_test_trades": trades_on(sel, test),
            "sel_ladder": sel_ladder_name,
            "ladder_train_sharpe": sharpe_on(sel_ladder, train),
            "ladder_test_sharpe": sharpe_on(sel_ladder, test),
            "ladder_test_net": net_on(sel_ladder, test),
            "single_selected": label_of(sel_single.params),
            "single_test_sharpe": sharpe_on(sel_single, test),
            "single_test_net": net_on(sel_single, test),
            "B0_test_sharpe": sharpe_on(b0, test),
            "B0_test_net": net_on(b0, test),
            "fullbest_test_sharpe": sharpe_on(full_best, test),
            "fullbest_test_net": net_on(full_best, test),
            "hindsight": label_of(hind.params),
            "hindsight_test_sharpe": sharpe_on(hind, test),
            "sel_rank_pct_on_test": float((np.array([sharpe_on(r, test) for r in runs]) < sharpe_on(sel, test)).mean()),
        }
        fold_rows.append(row)
        stitched_sessions.append(test)
        for key, r in (("pipeline_plain", sel), ("pipeline_ladder", sel_ladder), ("single_only", sel_single), ("B0", b0), ("full_best", full_best), ("hindsight", hind)):
            se = r.session_equity
            stitched[key].append((np.diff(se) / se[:-1])[test])

        # ---- knock-one-out on the held-out block ----
        p = sel.params
        axes = {
            "day_entry": [Params(p.window, e, p.exit_z, p.night_entry_z, p.night_exit_z) for e in ENTRY_Z if e != p.entry_z],
            "day_exit": [Params(p.window, p.entry_z, x, p.night_entry_z, p.night_exit_z) for x in EXIT_Z if x != p.exit_z],
        }
        if p.session_specific:
            axes["night_entry"] = [Params(p.window, p.entry_z, p.exit_z, e, p.night_exit_z) for e in ENTRY_Z if e != p.night_entry_z]
            axes["night_exit"] = [Params(p.window, p.entry_z, p.exit_z, p.night_entry_z, x) for x in EXIT_Z if x != p.night_exit_z]
            axes["session_vs_single"] = [Params(p.window, p.entry_z, p.exit_z)]  # same day thresholds, both sessions
            other_w = [w for w in SESSION_WINDOWS if w != p.window]
        else:
            other_w = [w for w in PLAIN_WINDOWS if w != p.window]
        axes["window"] = [Params(w, p.entry_z, p.exit_z, p.night_entry_z, p.night_exit_z) for w in other_w]
        for axis, alts in axes.items():
            alt_runs = []
            for a in alts:
                la = label_of(a)
                if la not in by_label:
                    add(a, "session" if a.session_specific else "single")
                alt_runs.append(by_label[la])
            alt_s = np.array([sharpe_on(r, test) for r in alt_runs])
            alt_train = np.array([sharpe_on(r, train) for r in alt_runs])
            knock_rows.append({
                "test_block": name,
                "mechanism": axis,
                "selected_value": {
                    "day_entry": p.entry_z, "day_exit": p.exit_z, "night_entry": p.night_entry_z,
                    "night_exit": p.night_exit_z, "window": p.window, "session_vs_single": "session",
                }[axis],
                "train_gap_vs_alts": float(sharpe_on(sel, train) - np.nanmean(alt_train)),
                "test_gap_vs_alts": float(sharpe_on(sel, test) - np.nanmean(alt_s)),
                "test_gap_vs_best_alt": float(sharpe_on(sel, test) - np.nanmax(alt_s)),
                "wins_on_test": bool(sharpe_on(sel, test) > np.nanmean(alt_s)),
            })
        knock_rows.append({
            "test_block": name,
            "mechanism": "ladder_vs_plain",
            "selected_value": sel_ladder_name,
            "train_gap_vs_alts": float(sharpe_on(sel_ladder, train) - sharpe_on(lads["plain"], train)),
            "test_gap_vs_alts": float(sharpe_on(sel_ladder, test) - sharpe_on(lads["plain"], test)),
            "test_gap_vs_best_alt": float(sharpe_on(sel_ladder, test) - sharpe_on(lads["plain"], test)),
            "wins_on_test": bool(sharpe_on(sel_ladder, test) > sharpe_on(lads["plain"], test)),
        })

    pd.set_option("display.width", 260)
    folds = pd.DataFrame(fold_rows)
    print("== Folds: select on the other blocks, score on the held-out block ==")
    print(folds[["test_block", "test_sessions", "selected", "sel_train_sharpe", "sel_test_sharpe", "sel_test_net", "sel_test_trades", "sel_rank_pct_on_test"]].round(3).to_string(index=False))
    print()
    print(folds[["test_block", "sel_ladder", "ladder_train_sharpe", "ladder_test_sharpe", "ladder_test_net", "single_selected", "single_test_sharpe", "B0_test_sharpe", "B0_test_net", "fullbest_test_sharpe", "hindsight", "hindsight_test_sharpe"]].round(3).to_string(index=False))

    print("\n== Stitched out-of-sample record (held-out blocks only) ==")
    stitched_table = []
    for key, parts in stitched.items():
        r = np.concatenate(parts)
        s = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if r.std(ddof=1) > 0 else float("nan")
        stitched_table.append({"arm": key, "sessions": len(r), "oos_sharpe": s, "oos_return": float(np.prod(1 + r) - 1)})
    st = pd.DataFrame(stitched_table)
    print(st.round(3).to_string(index=False))
    print("  full_best/hindsight are in-sample by construction (they saw the test block); pipeline_* and single_only did not.")

    knocks = pd.DataFrame(knock_rows)
    print("\n== Knock-one-out on the held-out block: selected setting vs the alternatives on the same axis ==")
    print(knocks.round(3).to_string(index=False))
    summary = knocks.groupby("mechanism").agg(
        folds=("wins_on_test", "size"),
        wins=("wins_on_test", "sum"),
        mean_train_gap=("train_gap_vs_alts", "mean"),
        mean_test_gap=("test_gap_vs_alts", "mean"),
        mean_test_gap_vs_best_alt=("test_gap_vs_best_alt", "mean"),
    )
    summary["shrinkage"] = summary["mean_test_gap"] / summary["mean_train_gap"]
    print("\n== Mechanism summary: how much of the training advantage survives out of sample ==")
    print(summary.round(3).to_string())

    # ---- structural claims, block by block, independently ----
    print("\n== Structural claims per block (direction only; each block scored on its own sessions) ==")
    sess = [r for r in runs if r.kind == "session"]
    rows = []
    for b, name in enumerate(block_names):
        test = np.flatnonzero(block_id == b)

        def mean_sharpe(pred) -> float:
            vals = [sharpe_on(r, test) for r in sess if pred(r.params)]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")

        dx = {x: mean_sharpe(lambda p, x=x: p.exit_z == x) for x in EXIT_Z}
        ne = {e: mean_sharpe(lambda p, e=e: p.night_entry_z == e) for e in ENTRY_Z}
        nx = {x: mean_sharpe(lambda p, x=x: p.night_exit_z == x) for x in EXIT_Z}
        de = {e: mean_sharpe(lambda p, e=e: p.entry_z == e) for e in ENTRY_Z}
        diag_best = max((sharpe_on(r, test) for r in runs if r.kind == "single" and r.params.window in SESSION_WINDOWS), default=np.nan)
        off_best = max((sharpe_on(r, test) for r in sess), default=np.nan)
        rows.append({
            "block": name,
            "day_exit_0_best": max(dx, key=dx.get) == 0.0,
            "day_exit_order": " > ".join(f"{k:g}" for k in sorted(dx, key=dx.get, reverse=True)),
            "day_entry_order": " > ".join(f"{k:g}" for k in sorted(de, key=de.get, reverse=True)),
            "night_entry_1.5_worst": min(ne, key=ne.get) == 1.5,
            "night_entry_order": " > ".join(f"{k:g}" for k in sorted(ne, key=ne.get, reverse=True)),
            "night_exit_order": " > ".join(f"{k:g}" for k in sorted(nx, key=nx.get, reverse=True)),
            "off_diag_best_minus_diag_best": float(off_best - diag_best),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n== Ladder claims per block on fixed thresholds (biased by threshold selection; tests the ladder mechanism only) ==")
    for lab in sorted({label_of(full_best.params), label_of(Params(2340, 1.5, 0.0, 3.0, 0.0))}):
        params = by_label[lab].params if lab in by_label else Params(2340, 1.5, 0.0, 3.0, 0.0)
        if lab not in ladder_cache:
            ladder_cache[lab] = ladder_runs(params)
        lads = ladder_cache[lab]
        tab = []
        for b, name in enumerate(block_names):
            test = np.flatnonzero(block_id == b)
            plain = sharpe_on(lads["plain"], test)
            tab.append({
                "block": name,
                "plain": plain,
                "night34_66_r25 - plain": sharpe_on(lads["night34_66_r25"], test) - plain,
                "night50_r25 - plain": sharpe_on(lads["night50_r25"], test) - plain,
                "split50_r50 - plain": sharpe_on(lads["split50_r50"], test) - plain,
                "day50_r50 - plain": sharpe_on(lads["day50_r50"], test) - plain,
                "t60 - split50_r50": sharpe_on(lads["split50_r50_t60"], test) - sharpe_on(lads["split50_r50"], test),
                "deep1.5 - night3t": sharpe_on(lads["night50_r25_deep15"], test) - sharpe_on(lads["night3t_r25_75"], test),
            })
        print(f"-- thresholds {lab} --")
        print(pd.DataFrame(tab).round(3).to_string(index=False))

    out_dir = paths.run_dir(
        f"study_walk_forward_{args.scheme}" + ("_funding" if args.funding else "")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out_dir / "folds.csv", index=False)
    knocks.to_csv(out_dir / "knockouts.csv", index=False)
    summary.to_csv(out_dir / "mechanisms.csv")
    st.to_csv(out_dir / "stitched.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "structural.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "scheme": args.scheme, "blocks": block_names, "universe": len(runs), "min_train_trades": MIN_TRAIN_TRADES,
        "full_sample_best": label_of(full_best.params), "full_sample_best_sharpe": sharpe_on(full_best, all_sessions),
    }, indent=2), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
