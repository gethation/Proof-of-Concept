"""Mechanism interventions for the preregistered CCF sigma diagnosis.

Run from this worktree: python scripts/research/ccf_sigma_diagnostics.py
Rebuild features first with scripts/features/spread.py for each pair.
The production engine is unchanged. A checked, two-site source adaptation
routes entry and exit signals separately; equivalence gates validate it.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest.engine as eng
from lib import paths
from lib.pairs import get_pair
from research.walk_forward import session_frame

OUT = paths.RUNS / "study_ccf_sigma_diagnostics"
BASE = {"ccf_umc": eng.Params(1560, 1.5, 0.5),
        "qff_tsm": eng.Params(2340, 1.5, 0.25, 2.5, 0.25)}
SPAN = {"ccf_umc": 390, "qff_tsm": 995}
TEST_START = pd.Timestamp("2026-05-01", tz="Asia/Taipei")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mixed_runner():
    source = inspect.getsource(eng.run_backtest)
    changes = {
        "def run_backtest(frame: pd.DataFrame, spec: PairSpec, params: Params) -> dict:":
        "def run_mixed(frame: pd.DataFrame, spec: PairSpec, params: Params, entry_signals: dict, exit_signals: dict) -> dict:",
        "sig = compute_signals(frame, spec, params)": "sig = entry_signals",
        "zs, zl = z_short[i], z_long[i]":
        'zs, zl = exit_signals["z_short"][i], exit_signals["z_long"][i]',
    }
    for old, new in changes.items():
        assert source.count(old) == 1, f"engine routing site changed: {old}"
        source = source.replace(old, new)
    namespace = dict(vars(eng))
    exec(compile(source, "<sigma-diagnostic-runner>", "exec"), namespace)
    (OUT / "mixed_runner_source.txt").write_text(source, encoding="utf-8")
    return namespace["run_mixed"]


def rescale_signals(signal, std):
    result = dict(signal)
    result["std"] = std
    with np.errstate(invalid="ignore", divide="ignore"):
        result["z"] = (signal["spread"] - signal["mean"]) / std
        result["z_short"] = result["z"] - signal["displacement"] / std
        result["z_long"] = result["z"] + signal["displacement"] / std
    result["valid"] = signal["valid"] & np.isfinite(std) & (std > 0)
    return result


def skip_open_signals(frame, spec, params, raw, k=15):
    sid = eng.build_masks(spec, raw["index"])[0]
    within = pd.Series(np.arange(len(sid))).groupby(sid).cumcount().to_numpy()
    deviation2 = pd.Series((raw["spread"] - raw["mean"]) ** 2)
    deviation2[within < k] = np.nan
    std = np.sqrt(deviation2.ewm(span=params.sigma_bars,
                  min_periods=params.sigma_bars, adjust=True, ignore_na=True).mean()).to_numpy()
    return rescale_signals(raw, std)


def sharpe(returns):
    values = np.asarray(returns, dtype=float)
    return float(values.mean() / values.std(ddof=1) * np.sqrt(252)) if len(values) > 1 and values.std(ddof=1) > 0 else np.nan


def json_clean(value):
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run_mixed = mixed_runner()
    records, sessions, all_trades, gates = [], [], [], []
    native, primary, frames, signals, quality = {}, {}, {}, {}, {}

    def run_case(pair, label, entry, exit_, mask=None, spec=None, evaluation_start=None):
        spec = spec or get_pair(pair)
        frame = frames[pair]
        s = dict(entry)
        s["valid"] = entry["valid"].copy()
        if mask is not None:
            s["valid"] &= mask
        output = run_mixed(frame, spec, BASE[pair], s, exit_)
        eng.audit_trades(frame, spec, output["trades"])
        net = output["trades"]["net_pnl"].sum() if len(output["trades"]) else 0.0
        assert abs(output["equity"].equity.iloc[-1] - spec.capital_twd - net) < 1e-6
        _, ends, starts = session_frame(spec, frame)
        seq = np.r_[spec.capital_twd, output["equity"].equity.to_numpy()[ends]]
        sr = pd.DataFrame({"run": label, "pair": pair, "session_start": starts,
                           "session_end": frame.timestamp.iloc[ends].to_numpy(),
                           "return": np.diff(seq) / seq[:-1], "pnl": np.diff(seq),
                           "equity": seq[1:]})
        if evaluation_start is not None:
            sr = sr[sr.session_end >= evaluation_start].copy()
            assert abs(sr.pnl.sum() - net) < 1e-6, "test run must start flat"
        row = {"run": label, "pair": pair, "n_trades": len(output["trades"]),
               "net_twd": net, "gross_twd": output["summary"].get("gross_pnl_twd", 0),
               "costs_twd": output["summary"].get("total_costs_twd", 0),
               "sharpe": sharpe(sr["return"]),
               "engine_sharpe": output["summary"]["sharpe_session"],
               "max_drawdown": output["summary"]["max_drawdown"],
               "win_rate": output["summary"].get("win_rate", np.nan),
               "valid_bars": int(s["valid"].sum()), "sessions": len(sr),
               "evaluation_start": str(sr.session_start.iloc[0]),
               "evaluation_end": str(sr.session_start.iloc[-1])}
        records.append(row)
        sessions.append(sr)
        all_trades.append(output["trades"].assign(run=label, pair=pair))
        print(f'{label}: trades={row["n_trades"]} net={net:,.0f} Sharpe={row["sharpe"]:.3f}', flush=True)
        output["session_returns"] = sr
        return output

    for pair, params in BASE.items():
        spec = get_pair(pair)
        feature = paths.feature(pair, "spread_1m")
        frame = eng.load_spread_frame(feature, spec)
        frames[pair] = frame
        ix = pd.DatetimeIndex(frame.timestamp)
        assert ix.is_unique and ix.is_monotonic_increasing
        finite_columns = ["spread", "tw_close_filled", "overseas_close", "fx_close"]
        assert np.isfinite(frame[finite_columns].to_numpy()).all()
        gaps = np.diff(eng.asi8_ns(ix)) / 3.6e12
        quality[pair] = {"rows": len(frame), "start": str(ix[0]), "end": str(ix[-1]),
                         "native_tw_open_share": float(frame.tw_open.notna().mean()),
                         "gaps_above_3_3_days": int((gaps > 3.3 * 24).sum()),
                         "largest_gap_hours": float(gaps.max()), "sha256": digest(feature)}
        treatment = replace(params, sigma_kind="dev_ewm", sigma_window=SPAN[pair])
        old = eng.compute_signals(frame, spec, params)
        new = eng.compute_signals(frame, spec, treatment)
        signals[pair] = (old, new)
        for name, p, sig in [("SS", params, old), ("DD", treatment, new)]:
            plain = eng.run_backtest(frame, spec, p)
            routed = run_case(pair, f"{pair}_native_{name}", sig, sig)
            pd.testing.assert_frame_equal(plain["trades"], routed["trades"])
            np.testing.assert_array_equal(plain["equity"].equity, routed["equity"].equity)
            gates.append(f"{pair} {name}: mixed runner equals engine trades and minute equity")
            native[pair, name] = routed
        expected_tag = "ccf_umc_best" if pair == "ccf_umc" else "qff_tsm_recommended_2026-09-02"
        expected = json.loads((paths.RUNS / expected_tag / "summary.json").read_text())
        actual = native[pair, "SS"]["summary"]
        for key in ["n_trades", "net_pnl_twd", "sharpe_session"]:
            assert abs(actual[key] - expected[key]) < 1e-7, (pair, key, actual[key], expected[key])
        gates.append(f"{pair}: reproduced recorded control")
        mask = old["valid"] & new["valid"]
        for name, entry, exit_ in [("SS", old, old), ("DS", new, old),
                                   ("SD", old, new), ("DD", new, new)]:
            primary[pair, name] = run_case(pair, f"{pair}_primary_{name}", entry, exit_, mask)

        # Independently recomputed prefix signals plus completed-trade invariance.
        cut = int(len(frame) * .70)
        prefix = frame.iloc[:cut].copy()
        ps_old = eng.compute_signals(prefix, spec, params)
        ps_new = eng.compute_signals(prefix, spec, treatment)
        for full, part in [(old, ps_old), (new, ps_new)]:
            for field in ["std", "mean", "z_short", "z_long", "valid"]:
                np.testing.assert_array_equal(full[field][:cut], part[field])
        ps_old["valid"] &= ps_new["valid"]
        prefix_out = run_mixed(prefix, spec, params, ps_old, ps_new)
        safe_end = ix[cut - 1] - pd.Timedelta(days=4)
        a = prefix_out["trades"]
        b = primary[pair, "SD"]["trades"]
        pd.testing.assert_frame_equal(a[a.exit_ts < safe_end].reset_index(drop=True),
                                      b[b.exit_ts < safe_end].reset_index(drop=True))
        gates.append(f"{pair}: recomputed signal prefix and completed mixed trades invariant")

    # H1: exact 2x2 net attribution, averaging both intervention orders.
    attribution = []
    cohorts, shared_rows, entry_states, state_summary = [], [], [], []
    for pair in BASE:
        net = {name: primary[pair, name]["summary"]["net_pnl_twd"] for name in ["SS", "DS", "SD", "DD"]}
        entry_effect = .5 * ((net["DS"] - net["SS"]) + (net["DD"] - net["SD"]))
        exit_effect = .5 * ((net["SD"] - net["SS"]) + (net["DD"] - net["DS"]))
        assert abs(entry_effect + exit_effect - (net["DD"] - net["SS"])) < 1e-7
        attribution.append({"pair": pair, "total_change": net["DD"] - net["SS"],
                            "entry_effect": entry_effect, "exit_effect": exit_effect,
                            "interaction": net["DD"] - net["DS"] - net["SD"] + net["SS"]})
        old, new = signals[pair]
        t0, t1 = primary[pair, "SS"]["trades"], primary[pair, "DD"]["trades"]
        join = t0.merge(t1, on=["side", "entry_signal_ts"], how="outer", suffixes=("_old", "_new"), indicator=True, validate="one_to_one")
        for name, subset in join.groupby("_merge", observed=True):
            old_net, new_net = subset.net_pnl_old.sum(), subset.net_pnl_new.sum()
            cohorts.append({"pair": pair, "cohort": str(name), "trades": len(subset),
                            "old_net": old_net, "new_net": new_net, "delta": new_net - old_net})
        shared_rows.append(join.assign(pair=pair))
        states = t0.copy()
        pos = old["index"].get_indexer(pd.DatetimeIndex(states.entry_signal_ts))
        states["sigma_ratio"] = new["std"][pos] / old["std"][pos]
        states["r_group"] = pd.cut(states.sigma_ratio, [-np.inf, 1, 1.5, np.inf], labels=["r<=1", "1<r<=1.5", "r>1.5"])
        night = eng.taifex_night_bars(old["index"])[pos] if pair == "qff_tsm" else np.zeros(len(pos), bool)
        threshold = np.where(night, BASE[pair].night_entry_z, BASE[pair].entry_z) if pair == "qff_tsm" else np.full(len(pos), 1.5)
        states["new_sigma_accepts_same_signal"] = np.where(states.side == "short", new["z_short"][pos] > threshold, new["z_long"][pos] < -threshold)
        states["month"] = states.entry_signal_ts.dt.strftime("%Y-%m")
        states["pair"] = pair
        entry_states.append(states)
        for group, sample in states.groupby("r_group", observed=True):
            state_summary.append({"pair": pair, "group": str(group), "trades": len(sample),
                                  "mean_net": sample.net_pnl.mean(), "median_net": sample.net_pnl.median(),
                                  "sum_net": sample.net_pnl.sum(), "win_rate": (sample.net_pnl > 0).mean()})

    # H2: normalization learned on Jan-Apr only; May-Aug runs start flat.
    pair = "ccf_umc"
    frame, spec, params = frames[pair], get_pair(pair), BASE[pair]
    old, new = signals[pair]
    ratio = new["std"] / old["std"]
    common = old["valid"] & new["valid"]
    train = common & (old["index"] < TEST_START)
    ratio_median = float(np.median(ratio[train]))
    normalized = rescale_signals(new, new["std"] / ratio_median)
    old_scaled = rescale_signals(old, old["std"] * ratio_median)
    test_mask = common & (old["index"] >= TEST_START)
    for label, sig in [("old", old), ("raw_new", new), ("normalized_new", normalized), ("scaled_old", old_scaled)]:
        run_case(pair, f"ccf_test_{label}", sig, sig, test_mask, evaluation_start=TEST_START)

    # H3: equal eligibility for every predeclared horizon, including the control.
    span_signals = {sw: eng.compute_signals(frame, spec, replace(params, sigma_kind="dev_ewm", sigma_window=sw))
                    for sw in [195, 390, 780, 995, 1560, 3120]}
    span_mask = old["valid"].copy()
    for sig in span_signals.values():
        span_mask &= sig["valid"]
    run_case(pair, "ccf_span_old", old, old, span_mask)
    for sw, sig in span_signals.items():
        run_case(pair, f"ccf_span_{sw}", sig, sig, span_mask)
    literal_mask = old["valid"] & span_signals[995]["valid"]
    run_case(pair, "ccf_literal995_old", old, old, literal_mask)
    run_case(pair, "ccf_literal995_new", span_signals[995], span_signals[995], literal_mask)

    # H4: only EWMA observations change, the spread/trading clock stays intact.
    skip = skip_open_signals(frame, spec, replace(params, sigma_kind="dev_ewm", sigma_window=390), new)
    open_mask = common & skip["valid"]
    run_case(pair, "ccf_skipopen_old", old, old, open_mask)
    run_case(pair, "ccf_skipopen_raw_new", new, new, open_mask)
    run_case(pair, "ccf_skipopen_new", skip, skip, open_mask)
    opening = []
    for name in BASE:
        sig, signew = signals[name]
        sid = eng.build_masks(get_pair(name), sig["index"])[0]
        within = pd.Series(np.arange(len(sid))).groupby(sid).cumcount().to_numpy()
        finite = sig["valid"] & signew["valid"]
        inc2 = np.r_[np.nan, np.diff(sig["spread"]) ** 2]
        dev2 = (sig["spread"] - sig["mean"]) ** 2
        first = (within < 15) & finite
        correlation = pd.Series(signew["std"][finite]).corr(pd.Series(np.abs(sig["spread"] - sig["mean"])[finite]))
        opening.append({"pair": name, "open15_bar_share": first.sum() / finite.sum(),
                        "open15_increment_energy_share": np.nansum(inc2[first]) / np.nansum(inc2[finite]),
                        "open15_deviation_energy_share": np.sum(dev2[first]) / np.sum(dev2[finite]),
                        "sigma_absdev_pearson": correlation,
                        "sigma_ratio_median": float(np.median(signew["std"][finite] / sig["std"][finite]))})

    # H6: PairSpec changes both executable gates and independent fill-cost audit.
    for multiplier in [.5, 1, 1.5]:
        book = replace(spec, regimes=tuple(replace(r, displacement=r.displacement * multiplier) for r in spec.regimes))
        osig = eng.compute_signals(frame, book, params)
        nsig = eng.compute_signals(frame, book, replace(params, sigma_kind="dev_ewm", sigma_window=390))
        for name, sig in [("old", osig), ("new", nsig)]:
            run_case(pair, f"ccf_cost{multiplier:g}_{name}", sig, sig, common, spec=book)

    # H5 sensitivity: both pairs on their common available time window, flat start.
    overlap_start = max(fr.timestamp.iloc[0] for fr in frames.values())
    overlap_end = min(fr.timestamp.iloc[-1] for fr in frames.values())
    for name in BASE:
        fr = frames[name]
        keep = fr.timestamp <= overlap_end
        # Retain historical observations for warmup; only entries after the shared start.
        truncated = fr[keep].copy()
        original = frames[name]
        frames[name] = truncated
        ss = eng.compute_signals(truncated, get_pair(name), BASE[name])
        dd = eng.compute_signals(truncated, get_pair(name), replace(BASE[name], sigma_kind="dev_ewm", sigma_window=SPAN[name]))
        mask = ss["valid"] & dd["valid"] & (ss["index"] >= overlap_start)
        run_case(name, f"{name}_overlap_old", ss, ss, mask, evaluation_start=overlap_start)
        run_case(name, f"{name}_overlap_new", dd, dd, mask, evaluation_start=overlap_start)
        frames[name] = original

    session_table = pd.concat(sessions, ignore_index=True)
    session_table["month"] = session_table.session_start.dt.strftime("%Y-%m")
    monthly = session_table.groupby(["pair", "run", "month"]).agg(net_twd=("pnl", "sum"), sessions=("pnl", "size"), sharpe=("return", sharpe)).reset_index()
    uncertainty, omit_month = [], []
    rng = np.random.default_rng(905)
    for name in BASE:
        a = primary[name, "SS"]["session_returns"].reset_index(drop=True)
        b = primary[name, "DD"]["session_returns"].reset_index(drop=True)
        assert a.session_start.equals(b.session_start)
        week = a.session_start.dt.tz_localize(None).dt.to_period("W-SUN")
        groups = [np.flatnonzero(week.to_numpy() == w) for w in week.unique()]
        ra, rb = a["return"].to_numpy(), b["return"].to_numpy()
        draws = []
        for _ in range(5000):
            ids = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
            draws.append(sharpe(rb[ids]) - sharpe(ra[ids]))
        draws = np.array(draws)
        uncertainty.append({"pair": name, "weeks": len(groups), "draws": len(draws),
                            "delta_sharpe": sharpe(rb) - sharpe(ra), "P_delta_positive": (draws > 0).mean(),
                            "p05": np.percentile(draws, 5), "p95": np.percentile(draws, 95)})
        months = a.session_start.dt.strftime("%Y-%m")
        for month in sorted(months.unique()):
            mask = months != month
            omit_month.append({"pair": name, "omitted_month": month,
                               "delta_sharpe": sharpe(rb[mask]) - sharpe(ra[mask]),
                               "delta_net": float(b.pnl[mask].sum() - a.pnl[mask].sum())})

    tables = {"runs": pd.DataFrame(records), "session_returns": session_table,
              "trades": pd.concat(all_trades, ignore_index=True), "monthly": monthly,
              "attribution": pd.DataFrame(attribution), "entry_cohorts": pd.DataFrame(cohorts),
              "matched_trades": pd.concat(shared_rows, ignore_index=True),
              "baseline_entry_states": pd.concat(entry_states, ignore_index=True),
              "state_groups": pd.DataFrame(state_summary), "opening_diagnostics": pd.DataFrame(opening),
              "uncertainty": pd.DataFrame(uncertainty), "leave_month_out": pd.DataFrame(omit_month)}
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    assert abs(sum(r["delta"] for r in cohorts if r["pair"] == "ccf_umc") - attribution[0]["total_change"]) < 1e-6
    source_files = [paths.REPO_ROOT / "scripts/backtest/engine.py", Path(__file__),
                    paths.REPO_ROOT / "scripts/lib/pairs.py", paths.REPO_ROOT / "scripts/features/spread.py"]
    source_files += list(paths.BARS.rglob("*.csv"))
    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(), "base_commit": "1ff9087",
                "plan_commit": "e1027ce", "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                "command": "python scripts/research/ccf_sigma_diagnostics.py", "quality": quality,
                "base_params": {k: asdict(v) for k, v in BASE.items()}, "treatment_spans": SPAN,
                "normalization": {"train": "Jan-Apr 2026", "test": "May-Aug 2026, flat start", "median_new_old_ratio": ratio_median, "training_bars": int(train.sum())},
                "gates": gates, "audited_runs": len(records),
                "source_hashes": {str(p.relative_to(paths.REPO_ROOT)): digest(p) for p in source_files}}
    (OUT / "manifest.json").write_text(json.dumps(json_clean(manifest), indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {name: table.to_dict("records") for name, table in tables.items()
               if name not in ["trades", "session_returns", "matched_trades", "baseline_entry_states"]}
    (OUT / "summary.json").write_text(json.dumps(json_clean(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nAttribution:", tables["attribution"].to_string(index=False))
    print("\nAll gates and ledger identities passed. Wrote", OUT)


if __name__ == "__main__":
    main()
