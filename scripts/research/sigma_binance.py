"""G1 of Project-Lux's signal-variant handoff: does the deviation sigma survive on Binance's bars?

    python scripts/research/sigma_binance.py

sigma_estimators.py found, and sigma_validation.py failed to break, an EWMA
deviation sigma (span 995) on the qff_tsm frame -- whose TSM leg is OKX's
perpetual. Project-Lux trades Binance's. The two venues correlate 0.9996
minute to minute, but this sigma is sensitive to a single day's deviations
(handoff §2.1), so the question is asked directly, with the same protocol:

  * the Binance frame (features/qff_tsm_binance): drop-in at the frozen
    cell, block walk-forward gaps, paired weekly bootstrap, forward-only
    monthly selection -- the pieces of the two studies that carry the
    conclusion;
  * the OKX frame CUT TO THE SAME DATES, side by side. Binance's TSM
    perpetual only begins 2026-04-06 22:00, so the Binance frame is Apr 7 ->
    Aug 31 (96k bars) where the study's was Mar 12 -> Aug 31 (112k). A gap
    between "Binance, Apr-Aug" and "OKX, Mar-Aug" would be a gap between
    windows as much as between venues; the trimmed OKX run separates the two.

The pass criteria are the handoff's, adapted to the shorter window and
written into summary.json: the full-sample Sharpe gap at the frozen cell is
positive; the direction holds in all but at most one held-out block; the
fixed span 995 is ahead of the rolling std in at least two thirds of the
forward-only test months. Anything else is "stop and report".
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.sigma_validation import (  # noqa: E402
    B0,
    CANDIDATE,
    FROZEN,
    SPANS_QFF,
    ahead,
    paired_bootstrap,
    sharpe,
)
from research.walk_forward import (  # noqa: E402
    blocks_for,
    net_on,
    session_frame,
    sharpe_on,
    to_run,
    trades_on,
)

OUT = paths.run_dir("study_sigma_binance")


class Study:
    """One frame's session grid, block schemes and run cache."""

    def __init__(self, label: str, spec, frame: pd.DataFrame) -> None:
        self.label = label
        self.spec = spec
        self.frame = frame
        self.index = pd.DatetimeIndex(frame["timestamp"])
        self.session_id, self.end_pos, self.starts = session_frame(spec, frame)
        self.capital = spec.capital_twd
        self.schemes = {s: blocks_for(s, self.starts) for s in ("three", "monthly")}
        self.blocks = [
            (nm, np.flatnonzero(bid == b))
            for bid, names in self.schemes.values()
            for b, nm in enumerate(names)
        ]
        self.cache: dict = {}

    def run(self, params: Params):
        key = repr(params)
        if key not in self.cache:
            out = run_backtest(self.frame, self.spec, params)
            trades = out["trades"]
            run = to_run(
                params, "x", out["equity"]["equity"].to_numpy(),
                trades["exit_ts"] if len(trades) else [],
                self.index, self.session_id, self.end_pos, self.capital,
            )
            self.cache[key] = (run, out["summary"], trades)
        return self.cache[key]

    def gaps(self, run, base) -> list[float]:
        return [sharpe_on(run, sess) - sharpe_on(base, sess) for _, sess in self.blocks]

    def returns(self, run) -> np.ndarray:
        se = run.session_equity
        return np.diff(se) / se[:-1]


class Tee:
    def __init__(self, path: Path) -> None:
        self.handle = path.open("w", encoding="utf-8")

    def __call__(self, *parts) -> None:
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.handle.write(text + "\n")
        self.handle.flush()


def dropin_rows(study: Study) -> list[dict]:
    base_run, base_summary, _ = study.run(FROZEN)
    rows = [{
        "venue": study.label, "sigma": "sma (frozen)", "trades": base_summary["n_trades"],
        "net": base_summary.get("net_pnl_twd", 0.0), "sharpe": base_summary["sharpe_session"],
        "maxdd": base_summary["max_drawdown"], "win_rate": base_summary.get("win_rate", np.nan),
        "gap_full": 0.0, "blocks_ahead": "-", "min_gap": 0.0, "mean_gap": 0.0,
    }]
    for span in SPANS_QFF:
        params = replace(CANDIDATE, sigma_window=span)
        run, summary, _ = study.run(params)
        gaps = study.gaps(run, base_run)
        rows.append({
            "venue": study.label, "sigma": f"dev_ewm{span}", "trades": summary["n_trades"],
            "net": summary.get("net_pnl_twd", 0.0), "sharpe": summary["sharpe_session"],
            "maxdd": summary["max_drawdown"], "win_rate": summary.get("win_rate", np.nan),
            "gap_full": summary["sharpe_session"] - base_summary["sharpe_session"],
            "blocks_ahead": ahead(gaps), "min_gap": float(np.nanmin(gaps)), "mean_gap": float(np.nanmean(gaps)),
        })
    return rows


def forward_only(study: Study) -> pd.DataFrame:
    month = (study.starts.year * 12 + study.starts.month - 1).to_numpy()
    months = np.unique(month)
    candidates = {"sma": FROZEN, **{f"dev_ewm{sw}": replace(CANDIDATE, sigma_window=sw) for sw in SPANS_QFF}}
    runs = {name: study.run(p)[0] for name, p in candidates.items()}
    rows = []
    for m_i in range(2, len(months)):
        train = np.flatnonzero(month < months[m_i])
        test = np.flatnonzero(month == months[m_i])
        scores = {k: sharpe_on(r, train) for k, r in runs.items() if trades_on(r, train) >= 10}
        if not scores or "sma" not in scores:
            continue
        pick = max(scores, key=scores.get)
        spans_only = [k for k in scores if k != "sma"]
        best_span = max(spans_only, key=scores.get) if spans_only else None
        rows.append({
            "test_month": pd.Timestamp(year=months[m_i] // 12, month=months[m_i] % 12 + 1, day=1).strftime("%Y-%m"),
            "train_sessions": int(len(train)), "pick": pick,
            "pick_test_sharpe": sharpe_on(runs[pick], test), "sma_test_sharpe": sharpe_on(runs["sma"], test),
            "gap_pick_vs_sma": sharpe_on(runs[pick], test) - sharpe_on(runs["sma"], test),
            "best_span_on_train": best_span,
            "gap_span_vs_sma": (sharpe_on(runs[best_span], test) - sharpe_on(runs["sma"], test)) if best_span else np.nan,
            "gap_995_vs_sma": sharpe_on(runs["dev_ewm995"], test) - sharpe_on(runs["sma"], test),
        })
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    say = Tee(OUT / "report.txt")
    pd.set_option("display.width", 260)
    t0 = time.time()

    binance_spec = get_pair("qff_tsm_binance")
    okx_spec = get_pair("qff_tsm")
    binance_frame = load_spread_frame(paths.feature(binance_spec.name, "spread_1m"), binance_spec)
    okx_full = load_spread_frame(paths.feature(okx_spec.name, "spread_1m"), okx_spec)
    first = binance_frame["timestamp"].iloc[0]
    okx_frame = okx_full[okx_full["timestamp"] >= first].reset_index(drop=True)

    say(f"binance frame: {len(binance_frame):,} bars {binance_frame['timestamp'].iloc[0]} -> {binance_frame['timestamp'].iloc[-1]}")
    say(f"okx frame, full: {len(okx_full):,} bars from {okx_full['timestamp'].iloc[0]}; cut to the Binance window: {len(okx_frame):,} bars")
    same_grid = len(okx_frame) == len(binance_frame) and bool((okx_frame["timestamp"].to_numpy() == binance_frame["timestamp"].to_numpy()).all())
    say(f"same session grid on both venues: {same_grid}")

    # The two legs, minute by minute, on the common grid.
    if same_grid:
        b_close = binance_frame["overseas_close"].to_numpy(dtype=float)
        o_close = okx_frame["overseas_close"].to_numpy(dtype=float)
        basis = b_close - o_close
        say(
            f"binance - okx close on {len(basis):,} session minutes: corr={np.corrcoef(b_close, o_close)[0, 1]:.6f} "
            f"mean={basis.mean():+.4f} std={basis.std():.4f} USDT; spread difference std={np.std(binance_frame['spread'].to_numpy() - okx_frame['spread'].to_numpy()):.4f} spread units"
        )

    binance = Study("binance", binance_spec, binance_frame)
    okx = Study("okx_same_window", okx_spec, okx_frame)
    say(f"sessions: {len(binance.end_pos)}; blocks: " + ", ".join(nm for nm, _ in binance.blocks))

    # ---- 1. drop-in at the frozen cell, both venues ----
    dropin = pd.DataFrame(dropin_rows(binance) + dropin_rows(okx))
    say("\n== 1. drop-in at the frozen cell (1.5 / 0.25, night 2.5): each sigma against the rolling std, full sample and per held-out block ==")
    say(dropin.round(3).to_string(index=False))
    dropin.to_csv(OUT / "dropin.csv", index=False)
    say(f"  ({(time.time() - t0) / 60:.1f} min)")

    # ---- 2. per-block gaps for dev_ewm995 - sma, both venues ----
    rows = []
    for study in (binance, okx):
        base_run, _, _ = study.run(FROZEN)
        cand_run, _, _ = study.run(CANDIDATE)
        for (name, sess), gap in zip(study.blocks, study.gaps(cand_run, base_run)):
            rows.append({
                "venue": study.label, "block": name, "sessions": int(len(sess)),
                "sma_sharpe": sharpe_on(base_run, sess), "dev_ewm995_sharpe": sharpe_on(cand_run, sess),
                "gap": gap, "sma_net": net_on(base_run, sess), "dev_ewm995_net": net_on(cand_run, sess),
                "sma_trades": trades_on(base_run, sess), "dev_ewm995_trades": trades_on(cand_run, sess),
            })
    blocks = pd.DataFrame(rows)
    say("\n== 2. dev_ewm995 minus sma, block by block ==")
    say(blocks.round(3).to_string(index=False))
    blocks.to_csv(OUT / "blocks.csv", index=False)

    # ---- 3. paired weekly bootstrap on Binance ----
    week = binance.starts.to_period("W").astype(str).to_numpy()
    frozen_r = binance.run(FROZEN)[0]
    b0_r = binance.run(B0)[0]
    cand_r = binance.run(CANDIDATE)[0]
    cand780_r = binance.run(replace(CANDIDATE, sigma_window=780))[0]
    rows = []
    for label, a, b in (
        ("dev_ewm995 - frozen", cand_r, frozen_r),
        ("dev_ewm780 - frozen", cand780_r, frozen_r),
        ("frozen - B0 (the night rule, for calibration)", frozen_r, b0_r),
    ):
        d = paired_bootstrap(binance.returns(a), binance.returns(b), week)
        rows.append({
            "difference": label, "point": sharpe(binance.returns(a)) - sharpe(binance.returns(b)),
            "P(delta>0)": float(np.mean(d > 0)), "p05": float(np.percentile(d, 5)),
            "median": float(np.median(d)), "p95": float(np.percentile(d, 95)),
        })
    boot = pd.DataFrame(rows)
    say(f"\n== 3. paired block bootstrap on Binance ({len(np.unique(week))} calendar-week blocks, 5000 resamples): Sharpe difference ==")
    say(boot.round(3).to_string(index=False))
    boot.to_csv(OUT / "bootstrap.csv", index=False)

    # ---- 4. forward-only monthly selection on Binance ----
    fwd = forward_only(binance)
    say("\n== 4. forward-only selection on Binance: at each month end choose among {sma, dev_ewm 650/780/900/995/1170} on the data so far, trade the next month ==")
    say(fwd.round(3).to_string(index=False) if len(fwd) else "  (not enough months)")
    fwd.to_csv(OUT / "forward_only.csv", index=False)

    # ---- 5. the candidate on the two venues, same window ----
    b_run, b_sum, b_trades = binance.run(CANDIDATE)
    o_run, o_sum, o_trades = okx.run(CANDIDATE)
    venue = pd.DataFrame([
        {"venue": "binance", **{k: b_sum.get(k) for k in ("n_trades", "net_pnl_twd", "sharpe_session", "max_drawdown", "win_rate", "median_ticks")}},
        {"venue": "okx_same_window", **{k: o_sum.get(k) for k in ("n_trades", "net_pnl_twd", "sharpe_session", "max_drawdown", "win_rate", "median_ticks")}},
    ])
    say("\n== 5. the adopted configuration (dev_ewm995) on each venue over the same Apr-Aug window ==")
    say(venue.round(3).to_string(index=False))
    venue.to_csv(OUT / "venue.csv", index=False)
    if len(b_trades) and len(o_trades):
        b_sig = set(pd.DatetimeIndex(b_trades["entry_signal_ts"]).astype(str))
        o_sig = set(pd.DatetimeIndex(o_trades["entry_signal_ts"]).astype(str))
        say(f"  entry signals shared by both venues: {len(b_sig & o_sig)} of {len(b_sig)} (binance) / {len(o_sig)} (okx)")

    # ---- 6. verdict ----
    frozen_b = dropin[(dropin["venue"] == "binance") & (dropin["sigma"] == "dev_ewm995")].iloc[0]
    n_blocks = len(binance.blocks)
    blocks_ahead = int(frozen_b["blocks_ahead"].split("/")[0])
    months = int(len(fwd))
    fixed_ahead = int((fwd["gap_995_vs_sma"] > 0).sum()) if months else 0
    needed_months = math.ceil(2 * months / 3) if months else 0
    criteria = {
        "gap_full_positive": {"value": float(frozen_b["gap_full"]), "pass": bool(frozen_b["gap_full"] > 0)},
        "blocks_direction": {"value": f"{blocks_ahead}/{n_blocks}", "pass": bool(blocks_ahead >= n_blocks - 1)},
        "forward_only_fixed_995": {"value": f"{fixed_ahead}/{months}", "needed": needed_months, "pass": bool(months and fixed_ahead >= needed_months)},
    }
    verdict = all(c["pass"] for c in criteria.values())
    say("\n== 6. verdict (handoff G1 / plan D8, adapted to the Binance window) ==")
    for name, c in criteria.items():
        say(f"  {'PASS' if c['pass'] else 'FAIL'} {name}: {c['value']}" + (f" (needed {c['needed']})" if "needed" in c else ""))
    say(f"  G1 {'PASSES' if verdict else 'FAILS -- stop and report'}")

    summary = {
        "binance_bars": int(len(binance_frame)), "okx_same_window_bars": int(len(okx_frame)),
        "window": [str(binance_frame["timestamp"].iloc[0]), str(binance_frame["timestamp"].iloc[-1])],
        "sessions": int(len(binance.end_pos)), "blocks": [nm for nm, _ in binance.blocks],
        "dropin": dropin.to_dict("records"), "bootstrap": boot.to_dict("records"),
        "forward_only": fwd.to_dict("records"), "venue": venue.to_dict("records"),
        "criteria": criteria, "g1_pass": verdict,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    say(f"\nWrote {OUT} in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
