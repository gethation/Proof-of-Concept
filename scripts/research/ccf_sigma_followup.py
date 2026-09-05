"""Post-result risk attribution and additional checks; see the follow-up note."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest.engine as eng
from lib import paths
from lib.pairs import get_pair
from research.ccf_sigma_diagnostics import BASE, OUT, json_clean, skip_open_signals


def main():
    sr = pd.read_csv(OUT / "session_returns.csv")
    trades = pd.read_csv(OUT / "trades.csv")
    primary = ["ccf_umc_primary_" + code for code in ["SS", "DS", "SD", "DD"]]
    risk = sr[sr.run.isin(primary)].groupby("run")["return"].agg(mean="mean", std="std", minimum="min").reset_index()
    a = sr[sr.run == primary[0]].reset_index(drop=True)
    b = sr[sr.run == primary[-1]].reset_index(drop=True)
    assert a.session_start.equals(b.session_start)
    variance = pd.DataFrame({"month": a.month,
                            "old_centered_squares": (a["return"] - a["return"].mean()) ** 2,
                            "new_centered_squares": (b["return"] - b["return"].mean()) ** 2})
    variance = variance.groupby("month").sum().reset_index()
    variance["difference"] = variance.new_centered_squares - variance.old_centered_squares
    variance["share_of_variance_increase"] = variance.difference / variance.difference.sum()
    assert abs(variance.difference.sum() / (len(a) - 1) - (b["return"].var() - a["return"].var())) < 1e-15

    spec, params = get_pair("ccf_umc"), BASE["ccf_umc"]
    frame = eng.load_spread_frame(paths.feature("ccf_umc", "spread_1m"), spec)
    ix = pd.DatetimeIndex(frame.timestamp)
    old = eng.compute_signals(frame, spec, params)
    treatment = replace(params, sigma_kind="dev_ewm", sigma_window=390)
    new = eng.compute_signals(frame, spec, treatment)
    skipped = skip_open_signals(frame, spec, treatment, new)
    sid = eng.build_masks(spec, ix)[0]
    within = pd.Series(np.arange(len(sid))).groupby(sid).cumcount().to_numpy()
    values = (new["spread"] - new["mean"]) ** 2
    values[within < 15] = np.nan
    expected = np.full(len(values), np.nan)
    weighted, weight, count = 0., 0., 0
    decay = 1 - 2 / 391
    for i, value in enumerate(values):
        if np.isfinite(value):
            weighted = decay * weighted + value
            weight = decay * weight + 1
            count += 1
        if count >= 390:
            expected[i] = np.sqrt(weighted / weight)
    np.testing.assert_allclose(skipped["std"], expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    cut = int(.7 * len(frame))
    prefix = frame.iloc[:cut].copy()
    pnew = eng.compute_signals(prefix, spec, treatment)
    pskip = skip_open_signals(prefix, spec, treatment, pnew)
    for key in ["std", "z_short", "z_long", "valid"]:
        np.testing.assert_array_equal(skipped[key][:cut], pskip[key])

    # A post-hoc example identified by the largest adverse session, not a rule.
    january = trades[(trades.run == primary[-1]) & trades.entry_ts.str.startswith("2026-01-17")].iloc[0]
    entry, exit_ = pd.Timestamp(january.entry_ts), pd.Timestamp(january.exit_ts)
    pos = ix.get_loc(pd.Timestamp(january.entry_signal_ts))
    held = frame[(frame.timestamp >= entry) & (frame.timestamp < exit_)].copy()
    # This is a long spread: long ADR and short Taiwan futures.
    assert january.side == "long"
    held["tw_mtm"] = -(held.tw_close_filled - january.tw_entry) * spec.multiplier * january.contracts
    held["adr_fx_mtm"] = january.qty * (held.overseas_close * held.fx_close - january.os_entry * january.fx_entry)
    entry_cost = sum(january[c] for c in trades.columns if c.startswith("entry_cost_"))
    held["position_mtm_after_entry_cost"] = held.tw_mtm + held.adr_fx_mtm - entry_cost
    lowest = held.loc[held.position_mtm_after_entry_cost.idxmin()]
    # Independent terminal gross/net calculation, separate from minute marks.
    gross = -(january.tw_exit - january.tw_entry) * spec.multiplier * january.contracts + january.qty * (january.os_exit * january.fx_exit - january.os_entry * january.fx_entry)
    costs = sum(january[c] for c in trades.columns if c.startswith(("entry_cost_", "exit_cost_")))
    assert abs(gross - costs - january.net_pnl) < 1e-7
    # Source bars near the low are carried into the artifact, including basis flags.
    case = {"entry": str(entry), "exit": str(exit_), "side": "long ADR / short CCF",
            "entry_signal_sigma_old": old["std"][pos], "entry_signal_sigma_new": new["std"][pos],
            "old_executable_z_long": old["z_long"][pos], "new_executable_z_long": new["z_long"][pos],
            "final_net_twd": january.net_pnl, "lowest_mark_twd": lowest.position_mtm_after_entry_cost,
            "lowest_mark_timestamp": str(lowest.timestamp), "lowest_tw_pnl": lowest.tw_mtm,
            "lowest_adr_fx_pnl": lowest.adr_fx_mtm,
            "mark_loss_pct_capital": lowest.position_mtm_after_entry_cost / spec.capital_twd,
            "entry_cost_twd": entry_cost}
    candidate = trades[trades.run == primary[-1]].copy()
    positions = ix.get_indexer(pd.to_datetime(candidate.entry_signal_ts))
    candidate["old_executable_accepts"] = np.where(candidate.side == "short", old["z_short"][positions] > 1.5, old["z_long"][positions] < -1.5)
    candidate["old_mid_accepts"] = np.abs(old["z"][positions]) > 1.5
    candidate["sigma_ratio"] = new["std"][positions] / old["std"][positions]
    candidate_groups = candidate.groupby("old_executable_accepts").agg(trades=("net_pnl", "size"), net_twd=("net_pnl", "sum"), win_rate=("net_pnl", lambda x: (x > 0).mean())).reset_index()
    candidate_groups.to_csv(OUT / "candidate_gate_groups.csv", index=False)
    candidate.to_csv(OUT / "candidate_gate_states.csv", index=False)
    masks = []
    months = pd.Series(ix.strftime("%Y-%m"))
    for month in sorted(months.unique()):
        selected = months.to_numpy() == month
        masks.append({"month": month, "bars": int(selected.sum()),
                      "old_valid": int((old["valid"] & selected).sum()),
                      "new_valid": int((new["valid"] & selected).sum()),
                      "old_valid_blocked_by_new": int((old["valid"] & ~new["valid"] & selected).sum())})
    span_masks = []
    for span in [195, 390, 780, 995, 1560, 3120]:
        span_signal = eng.compute_signals(frame, spec, replace(params, sigma_kind="dev_ewm", sigma_window=span))
        span_masks.append({"span": span, "eligible_bars": int(span_signal["valid"].sum()),
                           "extra_blocked_vs_old": int((old["valid"] & ~span_signal["valid"]).sum())})
    risk.to_csv(OUT / "risk_metrics.csv", index=False)
    variance.to_csv(OUT / "variance_by_month.csv", index=False)
    pd.DataFrame(masks).to_csv(OUT / "eligibility_by_month.csv", index=False)
    pd.DataFrame(span_masks).to_csv(OUT / "eligibility_by_span.csv", index=False)
    columns = ["timestamp", "tw_close_filled", "overseas_close", "fx_close", "tw_mtm", "adr_fx_mtm", "position_mtm_after_entry_cost"]
    held[columns].to_csv(OUT / "january_position_path.csv", index=False)
    result = {"post_result_followup": True, "january_case": case,
              "candidate_mid_gate_disagreement": int((candidate.old_mid_accepts != candidate.old_executable_accepts).sum()),
              "january_variance_increase_share": float(variance.loc[variance.month == "2026-01", "share_of_variance_increase"].iloc[0]),
              "checks": ["session-variance attribution reconciles exactly", "skip-open EWMA matches independent loop",
                         "skip-open prefix invariance", "January terminal trade PnL independently rederived"]}
    (OUT / "followup.json").write_text(json.dumps(json_clean(result), indent=2), encoding="utf-8")
    print(json.dumps(json_clean(result), indent=2))


if __name__ == "__main__":
    main()
