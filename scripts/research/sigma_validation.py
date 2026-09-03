"""Second round on the dev_ewm sigma: transfer, costs, a bootstrap, the ladder, forward-only selection.

    python scripts/research/sigma_validation.py

sigma_estimators.py found that an EWMA RMS of the deviation (dev_ewm, span
about one trading day) beats the frozen qff_tsm configuration in every
held-out block. Before that means anything, five things it did not test:

  1. TRANSFER -- the other pair. ccf_umc (NYSE RTH, 390 bars a day, no
     night rule) at its own grid-best cell and its neighbours, sma vs
     dev_ewm with the span in trading-day units; bi-monthly and monthly
     blocks. A mechanism that is real should at least point the same way.
  2. COSTS -- the qff_tsm displacement is inherited, not observed, and
     probably understated. Both configurations at 1x / 1.5x / 2x
     displacement: does the gap survive higher crossing costs?
  3. BOOTSTRAP -- paired block bootstrap of session returns (calendar-week
     blocks, resampled with replacement): the distribution of the Sharpe
     difference, next to the same statistic for the night rule that was
     adopted earlier, as a calibration.
  4. LADDER -- the night-only two-tranche split that is the other open
     candidate, on top of dev_ewm: do the two combine, or fight?
  5. FORWARD-ONLY SELECTION -- at each month end, pick the sigma (sma or
     a dev_ewm span) on everything seen so far and trade the next month.
     Leave-one-block-out lets the future vote; this does not.
  6. THE PARAMETER MAP -- dev_ewm995 against sma at every threshold cell,
     both session modes, three mean windows: where on the map does the
     gain live, and where does it not? A change that wins only at the one
     cell it was found on is a fit; one that wins across a region is a
     mechanism.

Outputs land in data/runs/study_sigma_validation/.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import TRADING_DAYS_PER_YEAR, Params, load_spread_frame, run_backtest  # noqa: E402
from backtest.scaled import Ladder, run_scaled  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import blocks_for, session_frame, sharpe_on, to_run, trades_on  # noqa: E402

FROZEN = Params(2340, 1.5, 0.25, 2.5, 0.25)
B0 = Params(2340, 1.5, 0.25)
CANDIDATE = Params(2340, 1.5, 0.25, 2.5, 0.25, sigma_kind="dev_ewm", sigma_window=995)
SPANS_QFF = (650, 780, 900, 995, 1170)
CCF_CELLS = [(1.5, 0.5), (1.5, 0.25), (2.0, 0.5), (2.0, 0.25)]
CCF_DAY = 390  # NYSE RTH bars per day


class Pair:
    """One pair's frame, session grid and block schemes, with a run cache."""

    def __init__(self, name: str, schemes: dict[str, tuple[np.ndarray, list[str]]] | None = None):
        self.spec = get_pair(name)
        self.frame = load_spread_frame(paths.feature(name, "spread_1m"), self.spec)
        self.index = pd.DatetimeIndex(self.frame["timestamp"])
        self.session_id, self.end_pos, self.starts = session_frame(self.spec, self.frame)
        self.capital = self.spec.capital_twd
        self.schemes = schemes or {s: blocks_for(s, self.starts) for s in ("three", "monthly")}
        self.blocks = [(nm, np.flatnonzero(bid == b)) for bid, names in self.schemes.values() for b, nm in enumerate(names)]
        self.cache: dict = {}

    def run(self, params: Params, spec=None, key: str | None = None):
        spec = spec or self.spec
        key = key or repr((params, spec.regimes, spec.entry_sessions))
        if key not in self.cache:
            out = run_backtest(self.frame, spec, params)
            t = out["trades"]
            r = to_run(params, "x", out["equity"]["equity"].to_numpy(), t["exit_ts"] if len(t) else [], self.index, self.session_id, self.end_pos, self.capital)
            self.cache[key] = (r, out["summary"])
        return self.cache[key]

    def gaps(self, r, base) -> list[float]:
        return [sharpe_on(r, sess) - sharpe_on(base, sess) for _, sess in self.blocks]

    def returns(self, r) -> np.ndarray:
        se = r.session_equity
        return np.diff(se) / se[:-1]


def months_blocks(starts: pd.DatetimeIndex, per_block: int) -> tuple[np.ndarray, list[str]]:
    key = starts.year * 12 + (starts.month - 1)
    first = key.min()
    ids = ((key - first) // per_block).to_numpy()
    names = []
    for b in range(ids.max() + 1):
        sel = starts[ids == b]
        names.append(f"{sel[0].strftime('%b')}-{sel[-1].strftime('%b')}" if per_block > 1 else sel[0].strftime("%b"))
    return ids, names


def ahead(gaps: list[float]) -> str:
    g = np.asarray(gaps, dtype=float)
    return f"{int(np.nansum(g > 0))}/{int(np.isfinite(g).sum())}"


def sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) > 1 and r.std(ddof=1) > 0 else float("nan")


def paired_bootstrap(ra: np.ndarray, rb: np.ndarray, week: np.ndarray, n: int = 5000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(week == w) for w in np.unique(week)]
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p] for p in pick])
        out[b] = sharpe(ra[idx]) - sharpe(rb[idx])
    return out


def main() -> int:
    pd.set_option("display.width", 260)
    out_dir = paths.run_dir("study_sigma_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # ---------------------------------------------------------------- 1. transfer
    ccf = Pair("ccf_umc", schemes=None)
    ccf.schemes = {"bimonthly": months_blocks(ccf.starts, 2), "monthly": months_blocks(ccf.starts, 1)}
    ccf.blocks = [(nm, np.flatnonzero(bid == b)) for bid, names in ccf.schemes.values() for b, nm in enumerate(names)]
    print(f"ccf_umc: {len(ccf.frame):,} bars, {len(ccf.end_pos)} sessions, blocks: " + ", ".join(nm for nm, _ in ccf.blocks))
    rows = []
    for e, x in CCF_CELLS:
        base_r, base_s = ccf.run(Params(1560, e, x))
        rows.append({"cell": f"{e:g}/{x:g}", "sigma": "sma", "trades": base_s["n_trades"], "net": base_s.get("net_pnl_twd", 0), "sharpe": base_s["sharpe_session"], "maxdd": base_s["max_drawdown"], "gap_full": 0.0, "blocks_ahead": "-", "min_gap": 0.0, "mean_gap": 0.0})
        for days in (0.5, 0.67, 0.83, 1.0, 1.17, 1.33, 2.0):
            sw = int(round(days * CCF_DAY))
            r, s = ccf.run(Params(1560, e, x, sigma_kind="dev_ewm", sigma_window=sw))
            g = ccf.gaps(r, base_r)
            rows.append({"cell": f"{e:g}/{x:g}", "sigma": f"dev_ewm{sw} ({days:g}d)", "trades": s["n_trades"], "net": s.get("net_pnl_twd", 0), "sharpe": s["sharpe_session"], "maxdd": s["max_drawdown"], "gap_full": s["sharpe_session"] - base_s["sharpe_session"], "blocks_ahead": ahead(g), "min_gap": np.nanmin(g), "mean_gap": np.nanmean(g)})
    transfer = pd.DataFrame(rows)
    print("\n== 1. transfer to ccf_umc (w1560, its grid-best 1.5/0.5 and neighbours; span in NYSE trading days; 4 bi-monthly + 8 monthly blocks) ==")
    print(transfer.round(3).to_string(index=False))
    transfer.to_csv(out_dir / "transfer_ccf_umc.csv", index=False)
    summary["ccf_umc"] = transfer[transfer["sigma"].str.startswith("dev_ewm390")][["cell", "gap_full", "blocks_ahead"]].to_dict("records")

    # ---------------------------------------------------------------- 2. costs
    qff = Pair("qff_tsm")
    rows = []
    for k in (1.0, 1.5, 2.0):
        spec_k = replace(qff.spec, regimes=tuple(replace(r, displacement=r.displacement * k) for r in qff.spec.regimes))
        base_r, base_s = qff.run(FROZEN, spec_k, key=f"frozen@{k}")
        for label, p in (("frozen sma", FROZEN), ("dev_ewm995", CANDIDATE), ("dev_ewm780", replace(CANDIDATE, sigma_window=780))):
            r, s = qff.run(p, spec_k, key=f"{label}@{k}")
            g = qff.gaps(r, base_r)
            rows.append({"displacement_x": k, "config": label, "trades": s["n_trades"], "net": s.get("net_pnl_twd", 0), "sharpe": s["sharpe_session"], "maxdd": s["max_drawdown"], "under1": s.get("pct_trades_under_1_tick", np.nan), "crossing_share": s.get("crossing_cost_share", np.nan), "gap_full": s["sharpe_session"] - base_s["sharpe_session"], "blocks_ahead": ahead(g), "min_gap": np.nanmin(g)})
    costs = pd.DataFrame(rows)
    print("\n== 2. cost sensitivity (qff_tsm): displacement x1 / x1.5 / x2, gaps vs the frozen sma run at the same cost ==")
    print(costs.round(3).to_string(index=False))
    costs.to_csv(out_dir / "costs.csv", index=False)
    summary["costs"] = costs[costs["config"] == "dev_ewm995"][["displacement_x", "sharpe", "gap_full", "blocks_ahead"]].to_dict("records")

    # ---------------------------------------------------------------- 3. bootstrap
    week = (qff.starts.year * 100 + qff.starts.isocalendar().week.to_numpy()).to_numpy() if hasattr(qff.starts.isocalendar(), "week") else qff.starts.to_period("W").astype(str).to_numpy()
    frozen_r, _ = qff.run(FROZEN)
    b0_r, _ = qff.run(B0)
    cand_r, _ = qff.run(CANDIDATE)
    cand780_r, _ = qff.run(replace(CANDIDATE, sigma_window=780))
    rows = []
    for label, a, b in (
        ("dev_ewm995 - frozen", cand_r, frozen_r),
        ("dev_ewm780 - frozen", cand780_r, frozen_r),
        ("frozen - B0  (the adopted night rule, for calibration)", frozen_r, b0_r),
        ("dev_ewm995 - B0", cand_r, b0_r),
    ):
        d = paired_bootstrap(qff.returns(a), qff.returns(b), week)
        rows.append({"difference": label, "point": sharpe(qff.returns(a)) - sharpe(qff.returns(b)), "P(delta>0)": float(np.mean(d > 0)), "p05": float(np.percentile(d, 5)), "median": float(np.median(d)), "p95": float(np.percentile(d, 95))})
    boot = pd.DataFrame(rows)
    print(f"\n== 3. paired block bootstrap of session returns ({len(np.unique(week))} calendar-week blocks, 5000 resamples): Sharpe difference ==")
    print(boot.round(3).to_string(index=False))
    boot.to_csv(out_dir / "bootstrap.csv", index=False)
    summary["bootstrap"] = boot.to_dict("records")

    # ---------------------------------------------------------------- 4. ladder
    rows = []
    for label, p in (("frozen sma", FROZEN), ("dev_ewm995", CANDIDATE)):
        plain_r, plain_s = qff.run(p)
        rows.append({"config": label, "ladder": "plain", "positions": plain_s["n_trades"], "net": plain_s.get("net_pnl_twd", 0), "sharpe": plain_s["sharpe_session"], "maxdd": plain_s["max_drawdown"], "gap_vs_plain": 0.0, "blocks_ahead": "-", "min_gap": 0.0})
        for lname, ladder in (("night34_66_r25", Ladder((0.34, 0.66), (), (0.25,))), ("night50_r25", Ladder((0.5, 0.5), (), (0.25,)))):
            res = run_scaled(qff.frame, qff.spec, p, ladder)
            eq = res["equity"]["equity"].to_numpy()
            eq = eq - (eq[0] - qff.capital)
            r = to_run(p, lname, eq, res["positions"]["exit_ts"] if len(res["positions"]) else [], qff.index, qff.session_id, qff.end_pos, qff.capital)
            g = qff.gaps(r, plain_r)
            s = res["summary"]
            rows.append({"config": label, "ladder": lname, "positions": s["n_positions"], "net": s.get("net_pnl_twd", 0), "sharpe": s["sharpe_session"], "maxdd": s["max_drawdown"], "gap_vs_plain": s["sharpe_session"] - plain_s["sharpe_session"], "blocks_ahead": ahead(g), "min_gap": np.nanmin(g)})
    ladder_tab = pd.DataFrame(rows)
    print("\n== 4. the night-only two-tranche split on top: gap vs the plain run of the SAME configuration, per block ==")
    print(ladder_tab.round(3).to_string(index=False))
    ladder_tab.to_csv(out_dir / "ladder.csv", index=False)
    summary["ladder"] = ladder_tab[ladder_tab["config"] == "dev_ewm995"][["ladder", "gap_vs_plain", "blocks_ahead"]].to_dict("records")

    # ---------------------------------------------------------------- 5. forward-only selection
    month = (qff.starts.year * 12 + qff.starts.month - 1).to_numpy()
    months = np.unique(month)
    cands = {"sma": FROZEN, **{f"dev_ewm{sw}": replace(CANDIDATE, sigma_window=sw) for sw in SPANS_QFF}}
    cand_runs = {k: qff.run(p)[0] for k, p in cands.items()}
    rows = []
    for m_i in range(2, len(months)):  # need at least two months of history to choose on
        train = np.flatnonzero(month < months[m_i])
        test = np.flatnonzero(month == months[m_i])
        scores = {k: sharpe_on(r, train) for k, r in cand_runs.items() if trades_on(r, train) >= 10}
        pick = max(scores, key=scores.get)
        best_span_only = max((k for k in scores if k != "sma"), key=scores.get)
        rows.append({
            "test_month": pd.Timestamp(year=months[m_i] // 12, month=months[m_i] % 12 + 1, day=1).strftime("%Y-%m"),
            "train_sessions": len(train), "pick": pick, "pick_train_sharpe": scores[pick],
            "pick_test_sharpe": sharpe_on(cand_runs[pick], test), "sma_test_sharpe": sharpe_on(cand_runs["sma"], test),
            "gap_pick_vs_sma": sharpe_on(cand_runs[pick], test) - sharpe_on(cand_runs["sma"], test),
            "best_span_on_train": best_span_only, "gap_span_vs_sma": sharpe_on(cand_runs[best_span_only], test) - sharpe_on(cand_runs["sma"], test),
            "gap_995_vs_sma": sharpe_on(cand_runs["dev_ewm995"], test) - sharpe_on(cand_runs["sma"], test),
        })
    fwd = pd.DataFrame(rows)
    print("\n== 5. forward-only selection: at each month end choose among {sma, dev_ewm 650/780/900/995/1170} on all data so far, trade the next month ==")
    print(fwd.round(3).to_string(index=False))
    fwd.to_csv(out_dir / "forward_only.csv", index=False)
    summary["forward_only"] = {"months": len(fwd), "pick_ahead": int((fwd["gap_pick_vs_sma"] > 0).sum()), "span_ahead": int((fwd["gap_span_vs_sma"] > 0).sum()), "fixed995_ahead": int((fwd["gap_995_vs_sma"] > 0).sum())}

    # ---------------------------------------------------------------- 6. the parameter map
    rows = []
    for w in (1950, 2340, 3120):
        for mode in ("single", "night"):
            for e in (1.5, 2.0, 2.5, 3.0):
                for x in (0.0, 0.25, 0.5):
                    if mode == "night" and e == 2.5:
                        continue  # identical to the single-mode cell
                    ne, nx = (2.5, x) if mode == "night" else (None, None)
                    base_r, base_s = qff.run(Params(w, e, x, ne, nx))
                    r, s = qff.run(Params(w, e, x, ne, nx, sigma_kind="dev_ewm", sigma_window=995))
                    g = qff.gaps(r, base_r)
                    rows.append({"window": w, "mode": mode, "entry": e, "exit": x, "base_sharpe": base_s["sharpe_session"], "sharpe": s["sharpe_session"],
                                 "base_trades": base_s["n_trades"], "trades": s["n_trades"], "gap_full": s["sharpe_session"] - base_s["sharpe_session"],
                                 "blocks_ahead": int(np.nansum(np.asarray(g) > 0)), "blocks": int(np.isfinite(g).sum()), "min_gap": np.nanmin(g), "mean_gap": np.nanmean(g)})
    pmap = pd.DataFrame(rows)
    print("\n== 6. the parameter map: dev_ewm995 minus sma at every cell (gap_full = full-sample Sharpe difference; blocks_ahead of 8) ==")
    for w in (1950, 2340, 3120):
        sub = pmap[pmap["window"] == w]
        print(f"-- window {w} --")
        print(sub.pivot_table(index=["mode", "entry"], columns="exit", values=["gap_full", "blocks_ahead"], aggfunc="first").round(2).to_string())
    by_entry = pmap.groupby("entry").agg(cells=("gap_full", "size"), cells_ahead=("gap_full", lambda s: int((s > 0).sum())), mean_gap=("gap_full", "mean"),
                                         cells_6of8=("blocks_ahead", lambda s: int((s >= 6).sum())), mean_trade_ratio=("trades", "sum")).assign(
        mean_trade_ratio=lambda d: d["mean_trade_ratio"] / pmap.groupby("entry")["base_trades"].sum())
    print("\nby entry level (all windows, both modes):")
    print(by_entry.round(2).to_string())
    by_window = pmap.groupby(["window", "mode"]).agg(cells=("gap_full", "size"), cells_ahead=("gap_full", lambda s: int((s > 0).sum())), mean_gap=("gap_full", "mean"), cells_6of8=("blocks_ahead", lambda s: int((s >= 6).sum())))
    print("\nby window and mode:")
    print(by_window.round(2).to_string())
    pmap.to_csv(out_dir / "parameter_map.csv", index=False)
    summary["parameter_map"] = {"cells": len(pmap), "cells_ahead": int((pmap["gap_full"] > 0).sum()), "cells_6of8": int((pmap["blocks_ahead"] >= 6).sum()),
                                "entry_1.5_cells_ahead": int(((pmap["entry"] == 1.5) & (pmap["gap_full"] > 0)).sum()), "entry_1.5_cells": int((pmap["entry"] == 1.5).sum())}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
