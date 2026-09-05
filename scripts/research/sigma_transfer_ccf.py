"""Why the deviation sigma (dev_ewm) fails on ccf_umc when it wins on qff_tsm.

study_sigma_validation §1 showed dev_ewm losing 0.7-1.5 Sharpe at ccf_umc's
grid-best cell (w1560, 1.5/0.5) at every span from half a day to two. This
module asks why. The hypotheses were written before the runs:

  H1 SELF-REFERENCE. In ccf_umc's frame (NYSE RTH only, 390 bars a day, the
     reversion happening across the 17.5-hour hole) the deviation's
     autocorrelation time is comparable to the span, so an EWMA RMS of the
     deviation tracks |dev| itself: sigma rises with the very dislocation the
     z-score is supposed to measure, and z is compressed. On qff_tsm the
     half-life (~250 bars) is well inside span 995, so the EWMA averages
     several excursion cycles and is a genuine scale.
     Predicts: corr(sigma_fast, |dev|) high on ccf, lower on qff; z_fast
     compressed; no span up to the mean window recovers.

  H2 EXIT DISTORTION. A hold that spans sessions lets sigma_fast drift while
     the position is open; the exit target in spread units drifts with it, so
     trades both configurations enter are closed at different points.
     Predicts: the loss concentrates in shared-entry trades' exits, not in
     entries missed or added.

  H3 SIGN OF THE REGIME SIGNAL. The mechanism credited on qff_tsm is that a
     recently calm spread (sigma_fast < sigma_slow) is a good place to enter a
     fresh departure and a recently dislocated one (sigma_fast > sigma_slow) a
     bad place to chase. Condition the SAME sma trades on r = sigma_fast /
     sigma_slow at entry, per pair. If ccf_umc's winners sit at high r -- the
     persistent dislocations that revert overnight -- the fast scale suppresses
     exactly the trades that pay, and the mechanism does not transfer.

  H4 OVERNIGHT STEP. Each ccf session opens with the overnight repricing as one
     step in the deviation; dev**2 is concentrated at opens, so sigma_fast is
     set by last night's gap rather than the intra-session process.
     Predicts: dev**2 share at opens >> bar share; skipping the first k bars of
     each session in the EWMA recovers performance.

  H0 SPAN (control). The original transfer swept 0.5-2 days. Extend to the mean
     window and beyond: if no span beats sma, the scale is not the issue.

Sections 1-5 test those. Their result (H2 and H4 rejected, H1's premise wrong,
H0 confirmed, the two configurations taking almost disjoint trade sets)
produced a fifth hypothesis, tested in sections 6-9:

  H5 A SEASONAL SIGMA. ccf's frame is 390 quiet bars followed by one step ten
     times their size. A one-session EWMA of the deviation therefore swings
     within every session: inflated after the open, decayed by the close. The
     decayed phase admits entries that are small in spread units, and on a pair
     whose whole edge is ~2.5 ticks those sit at the cost floor. The slow level
     std includes the steps, which ARE this pair's reversion process (half the
     deviation resolves across the hole), so it is the right scale here.
     Predicts: r = sigma_fast / sigma_slow falls through the session on ccf far
     more than on qff; dev_ewm's extra ccf entries are below the sma threshold
     in slow units and earn little; flooring sigma_fast at sigma_slow removes
     the loss, capping it does not.

FOUND (2026-09-05, sample 2026-01-06 -> 08-26 for ccf, 03-12 -> 08-31 for qff):

  H5 failed too -- r is flat through the session (q5/q1 0.96) and the twelve
  extra ccf entries below the slow threshold were 100% winners (+120k). The
  answer came from the floor/cap split (§9) and the episode follow-up (§12):

  * dev_ewm's gain on qff is a PATIENCE PREMIUM. Flooring sigma at the slow
    std -- so the fast scale can only RAISE the bar -- keeps +0.77 of the
    +1.06 Sharpe (8/8 blocks); letting it only lower the bar keeps +0.10
    (4/8). Of 28 sma entries made while the fast scale was inflated
    (r >= 1.15), dev_ewm re-enters 17 later in the same episode (median 160
    bars) at twice the edge (5.3k -> 10.9k per trade); the 11 it abandons
    were mediocre (64% win). Waiting pays because qff's deviation persists:
    26% reverted by the session close, 0.86 carried across the gap.
  * On ccf the same instruction meets a deviation that has already left.
    The step at the open is 10x the intra-session move and then decays with
    a 68-bar half-life -- 60% reverted by the close, 80% of the aggregate
    reversion across the hole (corr across it 0.47). Only 4 of 15 flagged
    episodes are re-entered; the 11 abandoned were good (82% win, +101k)
    and nothing comes back for them. Floor -0.39, cap -0.49, every span
    from 0.25 to 12 days negative or under-traded, skipping the open bars
    +0.04. At the principled span (one session) the per-block gap averages
    -0.01 (5/12): the estimator carries no information here, and the
    full-sample -0.73 is the path of an uninformative reshuffle (a deeper
    Jan-Feb drawdown and one June trade held 95 hours longer, -19k vs -8k).

  Rejected: H2 (shared-entry exits net +5k), H4 (dev**2 share at opens 8.9%
  vs 7.7% of bars), H1's premise (ccf's deviation is LESS persistent in frame
  bars, which is the point). H3 half-right: r flags the weaker trades on both
  pairs (ccf Spearman -0.25), but the response only converts them into better
  ones where the deviation persists.

  How to apply: sigma_kind is a per-pair choice; ccf_umc stays on sma. The
  portable diagnostic for a new pair is the share of the deviation reverted by
  the session close and the fraction of flagged episodes re-entered.

Outputs land in data/runs/study_sigma_transfer_ccf/ (report.txt is the
console record). Nothing in the engine changes; the variant estimators
(skip-open, floor, cap) are research-only shims injected into
engine.signal_stats from here.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import backtest.engine as eng  # noqa: E402
from backtest.engine import Params, compute_signals  # noqa: E402
from lib import paths  # noqa: E402
from research.sigma_validation import Pair, ahead, months_blocks  # noqa: E402
from research.walk_forward import net_on, sharpe_on, trades_on  # noqa: E402

CCF_BASE = Params(1560, 1.5, 0.5)
CCF_CAND = Params(1560, 1.5, 0.5, sigma_kind="dev_ewm", sigma_window=390)
QFF_BASE = Params(2340, 1.5, 0.25, 2.5, 0.25)
QFF_CAND = Params(2340, 1.5, 0.25, 2.5, 0.25, sigma_kind="dev_ewm", sigma_window=995)
CCF_DAY = 390
SKIP_OPEN_BARS = 15

Z_ENTRY_PROBE = 1.5


# --------------------------------------------------------------------------
# research-only estimator shims
# --------------------------------------------------------------------------

_ORIG_SIGNAL_STATS = eng.signal_stats


def _signal_stats_shim(spread, index, spec, params):
    """Three variants the study needs, none of them engine capabilities:

    dev_ewm_skipopen<k>  dev**2 at the first k bars of each session does not
                         enter the EWMA (pandas ignore_na carries forward)
    dev_ewm_floor        sigma = max(fast deviation EWMA, slow level std)
    dev_ewm_cap          sigma = min(fast deviation EWMA, slow level std)
    """
    kind = str(params.sigma_kind)
    if kind in ("dev_ewm_floor", "dev_ewm_cap"):
        fast_params = replace(params, sigma_kind="dev_ewm")
        mean, fast, footprint = _ORIG_SIGNAL_STATS(spread, index, spec, fast_params)
        slow = pd.Series(spread).rolling(params.window, min_periods=params.window).std(ddof=1).to_numpy()
        combined = np.fmax(fast, slow) if kind == "dev_ewm_floor" else np.fmin(fast, slow)
        combined = np.where(np.isfinite(fast) & np.isfinite(slow), combined, np.nan)
        return mean, combined, footprint
    if not kind.startswith("dev_ewm_skipopen"):
        return _ORIG_SIGNAL_STATS(spread, index, spec, params)
    k = int(kind[len("dev_ewm_skipopen"):] or SKIP_OPEN_BARS)
    w, sw = params.window, params.sigma_bars
    series = pd.Series(spread)
    mean = series.rolling(w, min_periods=w).mean().to_numpy()
    dev2 = (spread - mean) ** 2
    session_id = eng.build_masks(spec, index)[0]
    pos = bar_position(session_id)
    dev2_masked = np.where(pos < k, np.nan, dev2)
    var = pd.Series(dev2_masked).ewm(span=sw, min_periods=sw, adjust=True, ignore_na=True).mean().to_numpy()
    return mean, np.sqrt(var), w + sw - 1


eng.signal_stats = _signal_stats_shim


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def bar_position(session_id: np.ndarray) -> np.ndarray:
    """0-based bar number within its session."""
    first = np.concatenate([[True], session_id[1:] != session_id[:-1]])
    starts = np.flatnonzero(first)
    lengths = np.diff(np.append(starts, len(session_id)))
    return np.arange(len(session_id)) - np.repeat(starts, lengths)


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return float("nan")
    return float(pd.Series(x[ok]).rank().corr(pd.Series(y[ok]).rank()))


def acf(x: np.ndarray, lags: list[int]) -> dict[int, float]:
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    out = {}
    for lag in lags:
        a, b = x[:-lag], x[lag:]
        m = ok[:-lag] & ok[lag:]
        out[lag] = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else float("nan")
    return out


def half_life_bars(dev: np.ndarray, session_id: np.ndarray) -> float:
    """AR(1) half-life of the deviation on within-session consecutive bars."""
    same = session_id[1:] == session_id[:-1]
    a, b = dev[:-1][same], dev[1:][same]
    ok = np.isfinite(a) & np.isfinite(b)
    rho = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(-np.log(2) / np.log(rho)) if 0 < rho < 1 else float("inf")


def hours(a, b) -> np.ndarray:
    return (pd.DatetimeIndex(b) - pd.DatetimeIndex(a)).total_seconds().to_numpy() / 3600.0


def describe_trades(t: pd.DataFrame) -> dict:
    if len(t) == 0:
        return {"n": 0, "net": 0.0, "mean_net": float("nan"), "win": float("nan"), "med_hold_h": float("nan")}
    return {
        "n": int(len(t)),
        "net": round(float(t["net_pnl"].sum())),
        "mean_net": round(float(t["net_pnl"].mean())),
        "win": round(float((t["net_pnl"] > 0).mean()), 2),
        "med_hold_h": round(float(np.median(hours(t["entry_ts"], t["exit_ts"]))), 1),
    }


class Study:
    """One pair with both configurations' signals and trades in hand."""

    def __init__(self, name: str, base: Params, cand: Params, blocks: str):
        self.name = name
        self.pair = Pair(name, schemes=None)
        p = self.pair
        if blocks == "months":
            p.schemes = {"bimonthly": months_blocks(p.starts, 2), "monthly": months_blocks(p.starts, 1)}
            p.blocks = [(nm, np.flatnonzero(bid == b)) for bid, names in p.schemes.values() for b, nm in enumerate(names)]
        self.base, self.cand = base, cand
        self.sig_base = compute_signals(p.frame, p.spec, base)
        self.sig_cand = compute_signals(p.frame, p.spec, cand)
        self.spread = self.sig_base["spread"]
        self.mean = self.sig_base["mean"]
        self.dev = self.spread - self.mean
        self.sig_slow = self.sig_base["std"]
        self.sig_fast = self.sig_cand["std"]
        self.session_id = p.session_id
        self.index = p.index
        self.pos_in_session = bar_position(self.session_id)
        self.run_base, self.sum_base = p.run(base)
        self.run_cand, self.sum_cand = p.run(cand)
        self.tr_base = eng.run_backtest(p.frame, p.spec, base)["trades"]
        self.tr_cand = eng.run_backtest(p.frame, p.spec, cand)["trades"]
        for t in (self.tr_base, self.tr_cand):
            t["sig_i"] = self.index.get_indexer(pd.DatetimeIndex(t["entry_signal_ts"]))
            t["exit_i"] = self.index.get_indexer(pd.DatetimeIndex(t["exit_ts"]))
            xs = pd.DatetimeIndex(t["exit_signal_ts"])
            t["exit_sig_i"] = np.where(xs.isna(), t["exit_i"], self.index.get_indexer(xs.fillna(self.index[0])))
            t["hold_h"] = hours(t["entry_ts"], t["exit_ts"])
            t["same_session"] = self.session_id[t["sig_i"].to_numpy()] == self.session_id[t["exit_i"].to_numpy()]
            t["r_entry"] = self.sig_fast[t["sig_i"].to_numpy()] / self.sig_slow[t["sig_i"].to_numpy()]
            t["dev_entry"] = self.dev[t["sig_i"].to_numpy()]
            t["dev_exit"] = self.dev[t["exit_sig_i"].to_numpy()]
            t["dev_exit_over_slow"] = np.abs(t["dev_exit"]) / self.sig_slow[t["exit_sig_i"].to_numpy()]

    # ---- frame structure ------------------------------------------------
    def structure(self) -> dict:
        sid = self.session_id
        bars_per = np.bincount(sid)
        last = np.flatnonzero(np.concatenate([sid[1:] != sid[:-1], [True]]))
        first = np.concatenate([[0], last[:-1] + 1])
        gaps_h = (self.index[first[1:]] - self.index[last[:-1]]).total_seconds().to_numpy() / 3600.0
        dev = self.dev
        ok = np.isfinite(dev)
        lags = [30, 60, 195, 390, 780, 1560]
        rho = acf(dev, lags)
        hl = half_life_bars(dev, sid)
        a, b = dev[last[:-1]], dev[first[1:]]
        m = np.isfinite(a) & np.isfinite(b)
        across = float(np.corrcoef(a[m], b[m])[0, 1])
        absdev = np.abs(dev)
        m2 = ok & np.isfinite(self.sig_fast) & np.isfinite(self.sig_slow)
        self_ref_fast = float(np.corrcoef(absdev[m2], self.sig_fast[m2])[0, 1])
        self_ref_slow = float(np.corrcoef(absdev[m2], self.sig_slow[m2])[0, 1])
        span = self.cand.sigma_bars
        rho_span = acf(dev, [span])[span]
        r = self.sig_fast[m2] / self.sig_slow[m2]
        zs, zf = self.sig_base["z"][m2], self.sig_cand["z"][m2]
        return {
            "bars": int(len(dev)),
            "sessions": int(sid[-1] + 1),
            "bars_per_session_med": float(np.median(bars_per)),
            "gap_hours_med": round(float(np.median(gaps_h)), 2),
            "gap_hours_p90": round(float(np.quantile(gaps_h, 0.9)), 2),
            "dev_acf": {str(k): round(v, 3) for k, v in rho.items()},
            "dev_acf_at_span": round(rho_span, 3),
            "dev_half_life_bars_in_session": round(hl, 1),
            "dev_corr_across_hole": round(across, 3),
            "corr_absdev_sigma_fast": round(self_ref_fast, 3),
            "corr_absdev_sigma_slow": round(self_ref_slow, 3),
            "r_fast_over_slow_p10_p50_p90": [round(float(np.quantile(r, q)), 3) for q in (0.1, 0.5, 0.9)],
            "z_std_slow_vs_fast": [round(float(np.nanstd(zs)), 3), round(float(np.nanstd(zf)), 3)],
            "pct_bars_abs_z_gt_1.5_slow_vs_fast": [round(float((np.abs(zs) > Z_ENTRY_PROBE).mean()), 4), round(float((np.abs(zf) > Z_ENTRY_PROBE).mean()), 4)],
        }

    # ---- overnight step ---------------------------------------------------
    def open_step(self, k: int = 30) -> dict:
        sid = self.session_id
        first = np.concatenate([[True], sid[1:] != sid[:-1]])
        pos = self.pos_in_session
        dev = self.dev
        ok = np.isfinite(dev)
        dev2 = np.where(ok, dev**2, 0.0)
        open_bars = (pos < k) & ok
        d = np.diff(dev)
        dok = np.isfinite(d)
        at_open = first[1:] & dok
        intra = ~first[1:] & dok
        return {
            "k_bars": k,
            "share_of_bars_in_first_k": round(float(open_bars.sum() / ok.sum()), 4),
            "share_of_dev2_in_first_k": round(float(dev2[open_bars].sum() / dev2[ok].sum()), 4),
            "mean_abs_step_at_open": round(float(np.abs(d[at_open]).mean()), 4),
            "mean_abs_step_intra": round(float(np.abs(d[intra]).mean()), 4),
            "step_ratio_open_over_intra": round(float(np.abs(d[at_open]).mean() / np.abs(d[intra]).mean()), 2),
            "mean_dev2_first_k_over_rest": round(float(dev2[open_bars].mean() / dev2[ok & ~open_bars].mean()), 3),
        }

    # ---- trade attribution --------------------------------------------------
    def attribution(self) -> tuple[dict, pd.DataFrame]:
        b, c = self.tr_base, self.tr_cand
        shared_keys = set(b["sig_i"]) & set(c["sig_i"])
        sb = b[b["sig_i"].isin(shared_keys)].set_index("sig_i").sort_index()
        sc = c[c["sig_i"].isin(shared_keys)].set_index("sig_i").sort_index()
        base_only = b[~b["sig_i"].isin(shared_keys)]
        cand_only = c[~c["sig_i"].isin(shared_keys)]
        shared = pd.DataFrame({
            "entry": sb["entry_ts"],
            "side": sb["side"],
            "base_exit": sb["exit_ts"],
            "cand_exit": sc["exit_ts"],
            "same_exit": sb["exit_i"] == sc["exit_i"],
            "base_hold_h": sb["hold_h"],
            "cand_hold_h": sc["hold_h"],
            "base_net": sb["net_pnl"],
            "cand_net": sc["net_pnl"],
            "d_net": sc["net_pnl"] - sb["net_pnl"],
            "r_entry": sb["r_entry"],
            "base_dev_exit_over_slow": sb["dev_exit_over_slow"],
            "cand_dev_exit_over_slow": sc["dev_exit_over_slow"],
            "sigma_fast_exit_over_entry": self.sig_fast[sc["exit_sig_i"].to_numpy()] / self.sig_fast[sc.index.to_numpy()],
        })
        d_total = float(c["net_pnl"].sum() - b["net_pnl"].sum())
        out = {
            "base": describe_trades(b),
            "cand": describe_trades(c),
            "shared_entries": int(len(shared)),
            "shared_same_exit": int(shared["same_exit"].sum()),
            "shared_d_net": round(float(shared["d_net"].sum())),
            "shared_d_net_where_exit_differs": round(float(shared.loc[~shared["same_exit"], "d_net"].sum())),
            "base_only": describe_trades(base_only),
            "cand_only": describe_trades(cand_only),
            "d_net_total": round(d_total),
            "decomposition_check": round(float(shared["d_net"].sum() + cand_only["net_pnl"].sum() - base_only["net_pnl"].sum()) - d_total, 3),
            "crossing_cost_base": round(float((b["entry_cost_crossing"] + b["exit_cost_crossing"]).sum())),
            "crossing_cost_cand": round(float((c["entry_cost_crossing"] + c["exit_cost_crossing"]).sum())),
            "same_session_pct_base": round(float(b["same_session"].mean()), 2),
            "same_session_pct_cand": round(float(c["same_session"].mean()), 2),
            "med_dev_exit_over_slow_base": round(float(b["dev_exit_over_slow"].median()), 2),
            "med_dev_exit_over_slow_cand": round(float(c["dev_exit_over_slow"].median()), 2),
        }
        return out, shared

    # ---- regime signal at entry ----------------------------------------------
    def regime_table(self, t: pd.DataFrame, label: str) -> pd.DataFrame:
        r = t["r_entry"].to_numpy()
        edges = [0, 0.85, 1.0, 1.15, np.inf]
        names = ["r<0.85 calm", "0.85-1.00", "1.00-1.15", "r>1.15 dislocated"]
        rows = []
        for lo, hi, nm in zip(edges[:-1], edges[1:], names):
            s = t[(r >= lo) & (r < hi)]
            if len(s) == 0:
                rows.append({"pair": self.name, "trades": label, "bucket": nm, "n": 0})
                continue
            rows.append({
                "pair": self.name, "trades": label, "bucket": nm, "n": int(len(s)),
                "mean_net": round(float(s["net_pnl"].mean())), "sum_net": round(float(s["net_pnl"].sum())),
                "win": round(float((s["net_pnl"] > 0).mean()), 2),
                "med_ticks": round(float(s["ticks"].median()), 2),
                "med_hold_h": round(float(s["hold_h"].median()), 1),
            })
        return pd.DataFrame(rows)

    def dislocation_age(self, t: pd.DataFrame) -> np.ndarray:
        """Bars since |z_slow| was last below 0.5, at each trade's signal bar."""
        zabs = np.abs(self.sig_base["z"])
        calm = ~(zabs >= 0.5)  # NaN counts as calm (resets)
        idx = np.arange(len(zabs))
        last_calm = np.maximum.accumulate(np.where(calm, idx, -1))
        si = t["sig_i"].to_numpy()
        return si - last_calm[si]

    # ---- H5: the fast sigma's day ----------------------------------------------
    def session_frac(self) -> np.ndarray:
        length = np.bincount(self.session_id).astype(float)[self.session_id]
        return self.pos_in_session / np.maximum(length - 1, 1)

    def r_seasonality(self, bins: int = 5) -> pd.Series:
        """median sigma_fast / sigma_slow by position-in-session quintile."""
        frac = self.session_frac()
        r = self.sig_fast / self.sig_slow
        ok = np.isfinite(r)
        q = np.minimum((frac * bins).astype(int), bins - 1)
        out = {f"q{b + 1}": round(float(np.median(r[ok & (q == b)])), 3) for b in range(bins)}
        out["q5/q1"] = round(out["q5"] / out["q1"], 3)
        return pd.Series(out, name=self.name)

    def entry_positions(self) -> dict:
        frac = self.session_frac()
        out = {}
        shared = set(self.tr_base["sig_i"]) & set(self.tr_cand["sig_i"])
        groups = (
            ("sma", self.tr_base),
            (f"dev_ewm{self.cand.sigma_bars}", self.tr_cand),
            ("base_only", self.tr_base[~self.tr_base["sig_i"].isin(shared)]),
            ("cand_only", self.tr_cand[~self.tr_cand["sig_i"].isin(shared)]),
        )
        for label, t in groups:
            si = t["sig_i"].to_numpy()
            f = frac[si]
            zslow = np.abs(t["dev_entry"].to_numpy()) / self.sig_slow[si]
            sub = zslow < self.base.entry_z
            out[label] = {
                "n": int(len(t)),
                "entries_first_third": round(float((f < 1 / 3).mean()), 2),
                "entries_last_third": round(float((f >= 2 / 3).mean()), 2),
                "med_r_entry": round(float(t["r_entry"].median()), 3),
                "med_abs_dev_entry_over_sigma_slow": round(float(np.median(zslow)), 2),
                "n_below_slow_threshold": int(sub.sum()),
                "net_below": round(float(t["net_pnl"][sub].sum())),
                "med_ticks_below": round(float(t["ticks"][sub].median()), 2) if sub.any() else float("nan"),
                "win_below": round(float((t["net_pnl"][sub] > 0).mean()), 2) if sub.any() else float("nan"),
                "net_above": round(float(t["net_pnl"][~sub].sum())),
                "med_ticks_above": round(float(t["ticks"][~sub].median()), 2) if (~sub).any() else float("nan"),
            }
        return out

    def hole_share(self, t: pd.DataFrame) -> dict:
        """Of each trade's deviation move from entry signal to exit signal, the
        share that happened across session holes (last bar -> first bar)."""
        sid = self.session_id
        dev = self.dev
        last = np.flatnonzero(np.concatenate([sid[1:] != sid[:-1], [False]]))
        rows = []
        for a, b in zip(t["sig_i"].to_numpy(), t["exit_sig_i"].to_numpy()):
            if b <= a:
                continue
            total = dev[b] - dev[a]
            holes = last[(last >= a) & (last < b)]
            across = float(np.sum(dev[holes + 1] - dev[holes])) if len(holes) else 0.0
            rows.append((len(holes), total, across))
        df = pd.DataFrame(rows, columns=["holes", "total", "across"])
        spanning = df[(df["holes"] > 0) & (df["total"].abs() > 1e-9)]
        share = spanning["across"] / spanning["total"]
        return {
            "trades": int(len(df)),
            "pct_spanning_a_hole": round(float((df["holes"] > 0).mean()), 2),
            "med_holes_spanned": float(df["holes"].median()),
            "med_share_of_move_across_holes": round(float(share.median()), 2) if len(share) else float("nan"),
            "sum_across_over_sum_total": round(float(spanning["across"].sum() / spanning["total"].sum()), 2) if len(spanning) else float("nan"),
        }

    def in_session_dynamics(self, t: pd.DataFrame) -> dict:
        """From each signal bar: does |dev| extend further before the session
        ends (what a raised bar waits for), and how much reverts before the
        close versus across the hole that follows?"""
        sid = self.session_id
        dev = self.dev
        n = len(dev)
        last_of = np.flatnonzero(np.concatenate([sid[1:] != sid[:-1], [True]]))
        session_end = np.repeat(last_of, np.diff(np.append(-1, last_of)))
        ext, rev_in, rev_hole, bars_left = [], [], [], []
        for a in t["sig_i"].to_numpy():
            e = session_end[a]
            d0 = dev[a]
            if not np.isfinite(d0) or abs(d0) < 1e-12 or e <= a:
                continue
            rest = dev[a + 1 : e + 1] * np.sign(d0)  # same sign as the entry deviation
            rest = rest[np.isfinite(rest)]
            if len(rest) == 0:
                continue
            ext.append(rest.max() / abs(d0))
            rev_in.append(1 - dev[e] * np.sign(d0) / abs(d0))  # share reverted by the close
            if e + 1 < n and np.isfinite(dev[e + 1]):
                rev_hole.append((dev[e] - dev[e + 1]) * np.sign(d0) / abs(d0))  # share reverted across the hole
            bars_left.append(e - a)
        ext, rev_in, rev_hole = np.array(ext), np.array(rev_in), np.array(rev_hole)
        return {
            "signals": int(len(ext)),
            "med_bars_left_in_session": float(np.median(bars_left)),
            "p_extends_10pct_in_session": round(float((ext >= 1.10).mean()), 2),
            "p_extends_20pct_in_session": round(float((ext >= 1.20).mean()), 2),
            "med_max_extension": round(float(np.median(ext)), 3),
            "med_share_reverted_by_close": round(float(np.median(rev_in)), 2),
            "med_share_reverted_across_next_hole": round(float(np.median(rev_hole)), 2) if len(rev_hole) else float("nan"),
            "p_hole_reverts_more_than_session": round(float((rev_hole > rev_in[: len(rev_hole)]).mean()), 2) if len(rev_hole) else float("nan"),
        }

    def losers(self, t: pd.DataFrame, label: str, floor: float = -5000.0) -> pd.DataFrame:
        s = t[t["net_pnl"] < floor].copy()
        si = s["sig_i"].to_numpy()
        return pd.DataFrame({
            "config": label,
            "entry": pd.DatetimeIndex(s["entry_ts"]).strftime("%m-%d %H:%M"),
            "side": s["side"].to_numpy(),
            "tw_px": s["tw_entry"].round(1).to_numpy(),
            "hold_h": s["hold_h"].round(1).to_numpy(),
            "z_slow_entry": (np.abs(s["dev_entry"].to_numpy()) / self.sig_slow[si]).round(2),
            "r_entry": s["r_entry"].round(2).to_numpy(),
            "exit": s["exit_reason"].to_numpy(),
            "ticks": s["ticks"].round(2).to_numpy(),
            "net": s["net_pnl"].round().astype(int).to_numpy(),
        })

    def episode_followup(self, r_min: float = 1.15) -> dict:
        """For each sma trade entered with r >= r_min -- the regime in which the
        fast sigma raises the bar -- did the dev_ewm run enter the same episode
        (same side, signal inside the sma trade's life), how much later and
        deeper, and what did each earn? When r >= 1 the floor variant and
        dev_ewm coincide at the signal bar, so dev_ewm's trades answer for it."""
        b, c = self.tr_base, self.tr_cand
        sel = b[b["r_entry"] >= r_min]
        matched, unmatched = [], []
        for _, tb in sel.iterrows():
            same = c[(c["side"] == tb["side"]) & (c["sig_i"] >= tb["sig_i"]) & (c["sig_i"] <= tb["exit_i"])]
            if len(same):
                tc = same.iloc[0]
                matched.append({
                    "later_bars": int(tc["sig_i"] - tb["sig_i"]),
                    "same_bar": bool(tc["sig_i"] == tb["sig_i"]),
                    "base_depth": abs(tb["dev_entry"]) / self.sig_slow[tb["sig_i"]],
                    "cand_depth": abs(tc["dev_entry"]) / self.sig_slow[tc["sig_i"]],
                    "base_net": tb["net_pnl"], "cand_net": tc["net_pnl"],
                })
            else:
                unmatched.append(tb["net_pnl"])
        m = pd.DataFrame(matched)
        out = {"sma_trades_r_ge": int(len(sel)), "followed_by_dev_ewm_entry": int(len(m)), "not_followed": int(len(unmatched)),
               "not_followed_net_given_up": round(float(np.sum(unmatched))) if unmatched else 0,
               "not_followed_win": round(float((np.array(unmatched) > 0).mean()), 2) if unmatched else float("nan")}
        if len(m):
            later = m[~m["same_bar"]]
            out.update({
                "followed_same_bar": int(m["same_bar"].sum()),
                "followed_later_med_bars": float(later["later_bars"].median()) if len(later) else float("nan"),
                "followed_depth_base_to_cand": [round(float(m["base_depth"].median()), 2), round(float(m["cand_depth"].median()), 2)],
                "followed_net_base_vs_cand": [round(float(m["base_net"].sum())), round(float(m["cand_net"].sum()))],
                "followed_mean_net_base_vs_cand": [round(float(m["base_net"].mean())), round(float(m["cand_net"].mean()))],
            })
        return out

    def block_table(self, variants: list[tuple[str, Params]]) -> pd.DataFrame:
        p = self.pair
        rows = []
        for nm, sess in p.blocks:
            row = {"block": nm, "sessions": int(len(sess))}
            for label, prm in variants:
                r, _ = p.run(prm, key=f"blk:{label}")
                row[f"{label} sharpe"] = round(sharpe_on(r, sess), 2)
                row[f"{label} net"] = round(net_on(r, sess))
                row[f"{label} n"] = trades_on(r, sess)
            rows.append(row)
        return pd.DataFrame(rows)

    # ---- span sweep and variants ---------------------------------------------
    def sweep(self, spans: list[int], extra: list[tuple[str, Params]]) -> pd.DataFrame:
        p = self.pair
        base_r, base_s = p.run(self.base)
        rows = [{"sigma": "sma (baseline)", "trades": base_s["n_trades"], "net": round(base_s["net_pnl_twd"]), "sharpe": round(base_s["sharpe_session"], 3), "maxdd": round(base_s["max_drawdown"], 4), "gap_full": 0.0, "blocks_ahead": "-", "min_gap": 0.0, "mean_gap": 0.0}]
        variants = [(f"dev_ewm{sw} ({sw / CCF_DAY:g}d)", replace(self.base, sigma_kind="dev_ewm", sigma_window=sw)) for sw in spans] + extra
        for label, prm in variants:
            r, s = p.run(prm, key=label)
            g = p.gaps(r, base_r)
            rows.append({"sigma": label, "trades": s["n_trades"], "net": round(s.get("net_pnl_twd", 0)), "sharpe": round(s["sharpe_session"], 3), "maxdd": round(s["max_drawdown"], 4), "gap_full": round(s["sharpe_session"] - base_s["sharpe_session"], 3), "blocks_ahead": ahead(g), "min_gap": round(float(np.nanmin(g)), 3), "mean_gap": round(float(np.nanmean(g)), 3)})
        return pd.DataFrame(rows)

    def variant_rows(self, variants: list[tuple[str, Params]]) -> list[dict]:
        p = self.pair
        base_r, base_s = p.run(self.base)
        rows = [{"pair": self.name, "sigma": "sma (baseline)", "trades": base_s["n_trades"], "net": round(base_s["net_pnl_twd"]), "sharpe": round(base_s["sharpe_session"], 3), "maxdd": round(base_s["max_drawdown"], 4), "gap_vs_sma": 0.0, "blocks_ahead": "-", "min_gap": 0.0}]
        for label, prm in variants:
            r, sm = p.run(prm, key=f"var:{label}")
            g = p.gaps(r, base_r)
            rows.append({"pair": self.name, "sigma": label, "trades": sm["n_trades"], "net": round(sm.get("net_pnl_twd", 0)), "sharpe": round(sm["sharpe_session"], 3), "maxdd": round(sm["max_drawdown"], 4), "gap_vs_sma": round(sm["sharpe_session"] - base_s["sharpe_session"], 3), "blocks_ahead": ahead(g), "min_gap": round(float(np.nanmin(g)), 3)})
        return rows


def main() -> int:
    pd.set_option("display.width", 260)
    out_dir = paths.run_dir("study_sigma_transfer_ccf")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    ccf = Study("ccf_umc", CCF_BASE, CCF_CAND, blocks="months")
    qff = Study("qff_tsm", QFF_BASE, QFF_CAND, blocks="qff")

    # ------------------------------------------------------------- 1. structure
    print("== 1. the two frames, the deviation's persistence, and whether sigma_fast tracks |dev| (H1) ==")
    struct = {s.name: s.structure() for s in (ccf, qff)}
    print(pd.DataFrame(struct).to_string())
    summary["structure"] = struct

    # ------------------------------------------------------------- 2. overnight
    print("\n== 2. the session open as a step in the deviation (H4) ==")
    steps = {s.name: s.open_step() for s in (ccf, qff)}
    print(pd.DataFrame(steps).to_string())
    summary["open_step"] = steps

    # ------------------------------------------------------------- 3. attribution
    print("\n== 3. where the Sharpe goes: trades both take, trades only sma takes, trades only dev_ewm takes (H2) ==")
    attr = {}
    for s in (ccf, qff):
        a, shared = s.attribution()
        attr[s.name] = a
        shared.to_csv(out_dir / f"shared_trades_{s.name}.csv")
        print(f"\n-- {s.name}: {s.base!r}  vs  dev_ewm{s.cand.sigma_bars}")
        print(f"   base  {a['base']}")
        print(f"   cand  {a['cand']}")
        print(f"   shared entries {a['shared_entries']} (same exit bar: {a['shared_same_exit']}); d_net on shared {a['shared_d_net']:+,} "
              f"(of which where the exit differs {a['shared_d_net_where_exit_differs']:+,})")
        print(f"   base-only  {a['base_only']}")
        print(f"   cand-only  {a['cand_only']}")
        print(f"   d_net total {a['d_net_total']:+,} = shared {a['shared_d_net']:+,} + cand-only {a['cand_only']['net']:+,} - base-only {a['base_only']['net']:+,}   (check {a['decomposition_check']:+.3f})")
        print(f"   crossing cost base {a['crossing_cost_base']:,} -> cand {a['crossing_cost_cand']:,}; same-session exits {a['same_session_pct_base']:.0%} -> {a['same_session_pct_cand']:.0%}; "
              f"median |dev| at exit / sigma_slow {a['med_dev_exit_over_slow_base']:.2f} -> {a['med_dev_exit_over_slow_cand']:.2f}")
        if len(shared):
            print(f"   shared trades: median sigma_fast(exit)/sigma_fast(entry) {shared['sigma_fast_exit_over_entry'].median():.3f}; "
                  f"median hold base {shared['base_hold_h'].median():.1f}h -> cand {shared['cand_hold_h'].median():.1f}h")
    summary["attribution"] = attr

    # ------------------------------------------------------------- 4. regime sign
    print("\n== 4. the regime signal at entry, on the sma trades: r = sigma_fast / sigma_slow at the signal bar (H3) ==")
    tables = []
    for s in (ccf, qff):
        tables.append(s.regime_table(s.tr_base, "sma"))
        rho = spearman(s.tr_base["r_entry"], s.tr_base["net_pnl"])
        rho_t = spearman(s.tr_base["r_entry"], s.tr_base["ticks"])
        age = s.dislocation_age(s.tr_base)
        rho_age = spearman(age, s.tr_base["net_pnl"])
        summary.setdefault("regime", {})[s.name] = {"spearman_r_net": round(rho, 3), "spearman_r_ticks": round(rho_t, 3), "spearman_age_net": round(rho_age, 3), "median_age_bars": float(np.median(age)), "n": int(len(age))}
        print(f"   {s.name}: Spearman(r_entry, net) = {rho:+.3f}, (r_entry, ticks) = {rho_t:+.3f}; dislocation age at entry median {np.median(age):.0f} bars, Spearman(age, net) = {rho_age:+.3f}  (n={len(age)})")
    regime = pd.concat(tables, ignore_index=True)
    print(regime.to_string(index=False))
    regime.to_csv(out_dir / "regime_by_r_entry.csv", index=False)
    print("\n   ... and the dev_ewm runs' own trades, same buckets:")
    regime_c = pd.concat([s.regime_table(s.tr_cand, f"dev_ewm{s.cand.sigma_bars}") for s in (ccf, qff)], ignore_index=True)
    print(regime_c.to_string(index=False))
    regime_c.to_csv(out_dir / "regime_by_r_entry_cand.csv", index=False)

    # ------------------------------------------------------------- 5. span sweep + skip-open
    print("\n== 5. ccf_umc span sweep to the mean window and beyond (H0), dev_rms for reference, and the open-skipping EWMA (H4) ==")
    spans = [98, 195, 324, 390, 585, 780, 1170, 1560, 2340, 3120, 4680]
    extra = [
        ("dev_rms390", replace(CCF_BASE, sigma_kind="dev_rms", sigma_window=390)),
        ("dev_rms1560", replace(CCF_BASE, sigma_kind="dev_rms", sigma_window=1560)),
        (f"dev_ewm390 skip first {SKIP_OPEN_BARS}", replace(CCF_BASE, sigma_kind=f"dev_ewm_skipopen{SKIP_OPEN_BARS}", sigma_window=390)),
        ("dev_ewm390 skip first 60", replace(CCF_BASE, sigma_kind="dev_ewm_skipopen60", sigma_window=390)),
        ("dev_ewm780 skip first 60", replace(CCF_BASE, sigma_kind="dev_ewm_skipopen60", sigma_window=780)),
    ]
    sweep = ccf.sweep(spans, extra)
    print(sweep.to_string(index=False))
    sweep.to_csv(out_dir / "span_sweep_ccf.csv", index=False)
    summary["sweep_best_gap"] = float(sweep["gap_full"].max())

    # ------------------------------------------------------------- 6. per block
    print("\n== 6. per block: is the ccf loss structural or a few sessions? (sma vs dev_ewm390 vs dev_ewm1560) ==")
    blk = ccf.block_table([("sma", CCF_BASE), ("ewm390", CCF_CAND), ("ewm1560", replace(CCF_BASE, sigma_kind="dev_ewm", sigma_window=1560))])
    print(blk.to_string(index=False))
    blk.to_csv(out_dir / "blocks_ccf.csv", index=False)

    # ------------------------------------------------------------- 7. H5: seasonality + entry depth
    print("\n== 7. H5: is sigma_fast / sigma_slow seasonal within the session? (median r by position-in-session quintile) ==")
    seas = pd.DataFrame([ccf.r_seasonality(), qff.r_seasonality()])
    print(seas.to_string())
    summary["r_seasonality"] = seas.to_dict("index")
    print("\n   where the entries fall in the session, and how deep they are in the SLOW sigma's units:")
    pos = {s.name: s.entry_positions() for s in (ccf, qff)}
    for name, d in pos.items():
        print(f"   -- {name}")
        print(pd.DataFrame(d).to_string())
    summary["entry_positions"] = pos

    # ------------------------------------------------------------- 8. reversion across holes
    print("\n== 8. how much of a trade's reversion happens across the session hole (sma trades) ==")
    holes = {s.name: s.hole_share(s.tr_base) for s in (ccf, qff)}
    print(pd.DataFrame(holes).to_string())
    summary["hole_share"] = holes

    # ------------------------------------------------------------- 9. floor / cap
    print("\n== 9. which phase of the fast sigma's swing carries the effect: sigma = max(fast, slow) [floor] vs min(fast, slow) [cap], both pairs ==")
    rows = []
    for s in (ccf, qff):
        sw = s.cand.sigma_bars
        rows += s.variant_rows([
            (f"dev_ewm{sw}", s.cand),
            (f"floor: max(dev_ewm{sw}, slow)", replace(s.cand, sigma_kind="dev_ewm_floor")),
            (f"cap: min(dev_ewm{sw}, slow)", replace(s.cand, sigma_kind="dev_ewm_cap")),
        ])
    fc = pd.DataFrame(rows)
    print(fc.to_string(index=False))
    fc.to_csv(out_dir / "floor_cap.csv", index=False)
    summary["floor_cap"] = rows

    # ------------------------------------------------------------- 10. does waiting pay?
    print("\n== 10. from each sma signal bar: does the deviation extend before the session ends (what a raised bar waits for), and where does it revert? ==")
    dyn = {s.name: s.in_session_dynamics(s.tr_base) for s in (ccf, qff)}
    print(pd.DataFrame(dyn).to_string())
    summary["in_session_dynamics"] = dyn

    # ------------------------------------------------------------- 11. the losers
    print("\n== 11. trades below -5,000 TWD, both configurations (where the drawdown lives) ==")
    for s in (ccf, qff):
        lo = pd.concat([s.losers(s.tr_base, "sma"), s.losers(s.tr_cand, f"dev_ewm{s.cand.sigma_bars}")], ignore_index=True)
        print(f"   -- {s.name}: sma {int((s.tr_base['net_pnl'] < -5000).sum())} losers below -5k (sum {s.tr_base.loc[s.tr_base['net_pnl'] < -5000, 'net_pnl'].sum():,.0f}); "
              f"dev_ewm {int((s.tr_cand['net_pnl'] < -5000).sum())} (sum {s.tr_cand.loc[s.tr_cand['net_pnl'] < -5000, 'net_pnl'].sum():,.0f})")
        print(lo.to_string(index=False))
        lo.to_csv(out_dir / f"losers_{s.name}.csv", index=False)

    # ------------------------------------------------------------- 12. what the raised bar buys
    print("\n== 12. sma trades entered at r >= 1.15 (where the fast sigma raises the bar): does dev_ewm re-enter the same episode later and deeper, and what does each earn? ==")
    fu = {s.name: s.episode_followup() for s in (ccf, qff)}
    print(pd.DataFrame(fu).to_string())
    summary["episode_followup"] = fu

    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
