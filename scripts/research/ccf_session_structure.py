"""ccf_umc session structure: phase thresholds and session-anchored means, one protocol.

    python scripts/research/ccf_session_structure.py
    python scripts/research/ccf_session_structure.py --reuse   # analysis only, cached backtests

The hypotheses were written down first, in docs/ccf_session_structure_plan.md:

  H1  mid-session entries are the weak cohort -- raise the threshold for
      signals between the first and the last hour, keep it at the open and
      the close.
  H2  the last hour deserves a lower bar -- a deviation still open before
      the close reverts 75% across the gap for the same crossing cost.
  H3  the open window is a null -- neither a higher nor a lower open
      threshold moves Sharpe consistently; if one does, that is the finding.
  H4  a session-anchored mean (the average of the previous K completed
      sessions, held still within a session) gives a cleaner deviation than
      a rolling mean that chases the open step.
  H5  the winners combine.

Every variant is judged against its own base cell -- B1 = w1560 e1.5/x0.5,
the grid best; B2 = w2500 e1.0/x0.5, the other usable region -- on the same
12 held-out blocks (4 bi-monthly, 8 monthly), leave-one-month-out (8), and
forward-only monthly selection within its family. Each variant also carries
its cohort split against the base: the entries it shares, adds and removes,
with their count, net, median ticks and win rate, because an entry rule can
only work by changing which deviations get bought. The full-sample best is
reported but is never the verdict.

Outputs land in data/runs/study_ccf_session_structure/ (report.txt is the
console record; runs_cache.pkl is rebuilt, not tracked).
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

from backtest.engine import TRADING_DAYS_PER_YEAR, Params, asi8_ns, load_spread_frame, run_backtest, session_bounds  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import Run, session_frame, sharpe_on, to_run, trades_on  # noqa: E402

BASE_CELLS = {"B1": (1560, 1.5, 0.5), "B2": (2500, 1.0, 0.5)}
MEAN_GRID = {"windows": (1560, 2500), "entries": (1.0, 1.25, 1.5, 2.0), "exits": (0.25, 0.5), "sessions": (2, 4, 6, 10)}
MIN_TRAIN_TRADES = 10
SUMMARY_COLS = ("n_trades", "net_pnl_twd", "sharpe_session", "max_drawdown", "win_rate", "median_ticks", "pct_trades_under_1_tick")


def months_blocks(starts: pd.DatetimeIndex, per_block: int) -> tuple[np.ndarray, list[str]]:
    key = starts.year * 12 + (starts.month - 1)
    ids = ((key - key.min()) // per_block).to_numpy()
    names = []
    for b in range(ids.max() + 1):
        sel = starts[ids == b]
        names.append(f"{sel[0].strftime('%b')}-{sel[-1].strftime('%b')}" if per_block > 1 else sel[0].strftime("%b"))
    return ids, names


def sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) > 1 and r.std(ddof=1) > 0 else float("nan")


def count_ahead(gaps) -> str:
    g = np.asarray(gaps, dtype=float)
    return f"{int(np.nansum(g > 0))}/{int(np.isfinite(g).sum())}"


class Study:
    def __init__(self, pair: str, cache: dict):
        self.spec = get_pair(pair)
        self.frame = load_spread_frame(paths.feature(pair, "spread_1m"), self.spec)
        self.index = pd.DatetimeIndex(self.frame["timestamp"])
        self.session_id, self.end_pos, self.starts = session_frame(self.spec, self.frame)
        self.capital = self.spec.capital_twd
        self.month = (self.starts.year * 12 + self.starts.month - 1).to_numpy()
        self.months = np.unique(self.month)
        bi = months_blocks(self.starts, 2)
        mo = months_blocks(self.starts, 1)
        self.blocks = [(nm, np.flatnonzero(ids == b)) for ids, names in (bi, mo) for b, nm in enumerate(names)]
        self.month_names = mo[1]
        self.cache = cache

    def run(self, params: Params):
        key = repr(params)
        if key not in self.cache:
            out = run_backtest(self.frame, self.spec, params)
            t = out["trades"]
            r = to_run(params, "x", out["equity"]["equity"].to_numpy(), t["exit_ts"] if len(t) else [], self.index, self.session_id, self.end_pos, self.capital)
            keep = t[["entry_signal_ts", "entry_ts", "exit_ts", "side", "net_pnl", "ticks", "tw_entry_basis", "exit_reason"]].copy() if len(t) else t
            self.cache[key] = (r.session_equity, r.exit_session, {c: out["summary"].get(c, np.nan) for c in SUMMARY_COLS}, keep)
        se, ex, s, t = self.cache[key]
        return Run(params, "x", se, ex), s, t

    def returns(self, r: Run) -> np.ndarray:
        se = r.session_equity
        return np.diff(se) / se[:-1]

    def gaps(self, r: Run, base: Run) -> list[float]:
        return [sharpe_on(r, sess) - sharpe_on(base, sess) for _, sess in self.blocks]

    def lomo(self, r: Run, base: Run) -> list[float]:
        out = []
        for m in self.months:
            keep = np.flatnonzero(self.month != m)
            out.append(sharpe_on(r, keep) - sharpe_on(base, keep))
        return out

    def forward_only(self, cands: dict[str, Run], base_key: str) -> pd.DataFrame:
        rows = []
        for i in range(2, len(self.months)):
            train = np.flatnonzero(self.month < self.months[i])
            test = np.flatnonzero(self.month == self.months[i])
            scores = {k: sharpe_on(r, train) for k, r in cands.items() if trades_on(r, train) >= MIN_TRAIN_TRADES}
            if not scores:
                continue
            pick = max(scores, key=scores.get)
            rows.append({"test_month": self.month_names[i], "pick": pick, "pick_train": scores[pick],
                         "pick_test": sharpe_on(cands[pick], test), "base_test": sharpe_on(cands[base_key], test),
                         "gap": sharpe_on(cands[pick], test) - sharpe_on(cands[base_key], test), "test_trades": trades_on(cands[pick], test)})
        return pd.DataFrame(rows)


def cohorts(t_var: pd.DataFrame, t_base: pd.DataFrame) -> dict:
    a = set(pd.to_datetime(t_var["entry_signal_ts"])) if len(t_var) else set()
    b = set(pd.to_datetime(t_base["entry_signal_ts"])) if len(t_base) else set()

    def stats(t, keys):
        sub = t[pd.to_datetime(t["entry_signal_ts"]).isin(keys)] if len(t) else t
        n = len(sub)
        return {"n": n, "net": float(sub["net_pnl"].sum()) if n else 0.0, "ticks": float(sub["ticks"].median()) if n else np.nan, "win": float((sub["net_pnl"] > 0).mean()) if n else np.nan}

    return {"shared": stats(t_var, a & b), "added": stats(t_var, a - b), "removed": stats(t_base, b - a)}


def variant_row(st: Study, label: str, params: Params, base: tuple) -> dict:
    base_r, base_s, base_t = base
    r, s, t = st.run(params)
    g, lo = st.gaps(r, base_r), st.lomo(r, base_r)
    co = cohorts(t, base_t)
    return {
        "variant": label, "trades": s["n_trades"], "net": s["net_pnl_twd"], "sharpe": s["sharpe_session"], "maxdd": s["max_drawdown"],
        "med_ticks": s["median_ticks"], "under1": s["pct_trades_under_1_tick"],
        "gap_full": s["sharpe_session"] - base_s["sharpe_session"], "blocks_ahead": count_ahead(g), "min_gap": float(np.nanmin(g)), "mean_gap": float(np.nanmean(g)),
        "lomo_ahead": count_ahead(lo), "lomo_min": float(np.nanmin(lo)),
        "added_n": co["added"]["n"], "added_net": co["added"]["net"], "added_ticks": co["added"]["ticks"], "added_win": co["added"]["win"],
        "removed_n": co["removed"]["n"], "removed_net": co["removed"]["net"], "removed_ticks": co["removed"]["ticks"], "removed_win": co["removed"]["win"],
        "shared_n": co["shared"]["n"], "shared_net_delta": co["shared"]["net"] - (
            float(base_t[pd.to_datetime(base_t["entry_signal_ts"]).isin(set(pd.to_datetime(t["entry_signal_ts"])))]["net_pnl"].sum()) if len(t) and len(base_t) else 0.0
        ),
        "params": params,
    }


def phase_variants(w: int, e: float, x: float) -> list[tuple[str, str, Params]]:
    out = []
    for d in (0.25, 0.5, 1.0):  # H1: mid raised, open/close kept
        out.append(("H1", f"mid+{d:g} (open60/close60 at {e:g})", Params(w, e + d, x, open_minutes=60, open_entry_z=e, close_minutes=60, close_entry_z=e)))
    for m, d in itertools.product((30, 60), (0.25, 0.5)):  # H2: close lowered
        z = max(0.5, e - d)
        out.append(("H2", f"close{m} z{z:g}", Params(w, e, x, close_minutes=m, close_entry_z=z)))
    for m, d in itertools.product((15, 60), (-0.5, -0.25, 0.5, 1.0)):  # H3: open moved either way
        z = max(0.5, e + d)
        out.append(("H3", f"open{m} z{z:g}", Params(w, e, x, open_minutes=m, open_entry_z=z)))
    return out


def baseline_descriptives(st: Study, base_t: pd.DataFrame) -> pd.DataFrame:
    """Trades by entry phase with the capture split (overnight sign corrected), and by fill basis."""
    ts = asi8_ns(st.index)
    starts, ends = session_bounds(st.session_id)
    S = st.frame["spread"].to_numpy(float)
    from_open = (ts - ts[starts[st.session_id]]) / 60e9
    t = base_t.copy()
    ei = st.index.get_indexer(pd.DatetimeIndex(t["entry_ts"]))
    xi = st.index.get_indexer(pd.DatetimeIndex(t["exit_ts"]))
    t["entry_min"] = from_open[ei]
    sign = np.where(t["side"] == "short", -1.0, 1.0)  # a short profits when the spread FALLS
    t["capture_pts"] = sign * (S[xi] - S[ei])
    overnight = np.zeros(len(t))
    for k, (a, b) in enumerate(zip(ei, xi)):
        sa, sb = st.session_id[a], st.session_id[b]
        if sb > sa:
            overnight[k] = sign[k] * sum(S[starts[j]] - S[ends[j - 1]] for j in range(sa + 1, sb + 1))
    t["overnight_pts"] = overnight
    t["intraday_pts"] = t["capture_pts"] - overnight
    t["phase"] = pd.cut(t["entry_min"], [-1, 15, 60, 180, 330, 10_000], labels=["open<=15", "15-60", "60-180", "180-330", "last60"])
    by_phase = t.groupby("phase", observed=True).agg(n=("net_pnl", "size"), net=("net_pnl", "sum"), mean=("net_pnl", "mean"), win=("net_pnl", lambda v: (v > 0).mean()),
                                                  med_ticks=("ticks", "median"), capture=("capture_pts", "sum"), overnight=("overnight_pts", "sum"), intraday=("intraday_pts", "sum"))
    by_basis = t.groupby("tw_entry_basis").agg(n=("net_pnl", "size"), net=("net_pnl", "sum"), mean=("net_pnl", "mean"), win=("net_pnl", lambda v: (v > 0).mean()), med_ticks=("ticks", "median"))
    print("== baseline B1 trades by entry phase (minutes after the US open); capture split in spread points ==")
    print(by_phase.round(2).to_string())
    print(f"overnight share of capture {t['overnight_pts'].sum() / t['capture_pts'].sum():.2f}")
    print("\n== baseline B1 trades by CCF entry fill basis (open = a native CCF print at the fill bar; close = forward-filled) ==")
    print(by_basis.round(2).to_string())
    return t


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", default="ccf_umc")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--tag", default="study_ccf_session_structure")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 300)
    out_dir = paths.run_dir(args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "runs_cache.pkl"
    cache = pd.read_pickle(cache_path) if (args.reuse and cache_path.exists()) else {}
    st = Study(args.pair, cache)
    print(f"{st.spec.name}: {len(st.frame):,} bars, {len(st.end_pos)} sessions, {st.index[0]} -> {st.index[-1]}; blocks: " + ", ".join(nm for nm, _ in st.blocks))
    summary: dict = {"pair": st.spec.name, "sessions": int(len(st.end_pos)), "blocks": [nm for nm, _ in st.blocks]}

    bases = {k: st.run(Params(*cell)) for k, cell in BASE_CELLS.items()}
    for k, cell in BASE_CELLS.items():
        s = bases[k][1]
        print(f"{k} = w{cell[0]} e{cell[1]:g}/x{cell[2]:g}: {s['n_trades']} trades, net {s['net_pnl_twd']:,.0f}, sharpe {s['sharpe_session']:.3f}, DD {s['max_drawdown']:.3%}, median ticks {s['median_ticks']:.2f}, under1 {s['pct_trades_under_1_tick']:.2f}")
    print()
    baseline_descriptives(st, bases["B1"][2])

    # ---------------------------------------------------------------- H1-H3: phase thresholds
    show = ["variant", "trades", "net", "sharpe", "gap_full", "blocks_ahead", "min_gap", "lomo_ahead", "lomo_min", "med_ticks", "under1",
            "added_n", "added_net", "added_ticks", "added_win", "removed_n", "removed_net", "removed_ticks", "removed_win", "shared_net_delta"]
    phase_tables = {}
    for k, cell in BASE_CELLS.items():
        w, e, x = cell
        rows = []
        cands = {"base": bases[k][0]}
        for h, label, p in phase_variants(w, e, x):
            row = variant_row(st, f"{h} {label}", p, bases[k])
            rows.append(row)
            cands[row["variant"]] = st.run(p)[0]
        tab = pd.DataFrame(rows)
        phase_tables[k] = tab
        print(f"\n== H1-H3 phase thresholds on {k} (w{w} e{e:g}/x{x:g}); gaps are Sharpe minus the base, blocks of 12, leave-one-month-out of {len(st.months)} ==")
        print(tab[show].round(2).to_string(index=False))
        fwd = st.forward_only(cands, "base")
        print(f"\n-- forward-only selection within the phase family on {k}: pick on all months so far, trade the next --")
        print(fwd.round(2).to_string(index=False))
        tab.drop(columns=["params"]).to_csv(out_dir / f"phase_{k}.csv", index=False)
        fwd.to_csv(out_dir / f"phase_forward_{k}.csv", index=False)
        summary[f"phase_{k}"] = {r["variant"]: {"gap_full": r["gap_full"], "blocks_ahead": r["blocks_ahead"], "lomo_ahead": r["lomo_ahead"]} for r in rows}
        summary[f"phase_forward_{k}"] = {"months": len(fwd), "ahead": int((fwd["gap"] > 0).sum()) if len(fwd) else 0}

    # ---------------------------------------------------------------- H4: session-anchored means
    print("\n== H4 session-anchored means: gap vs sma at the SAME cell (window x entry x exit); blocks of 12 ==")
    mrows = []
    for w, e, x in itertools.product(MEAN_GRID["windows"], MEAN_GRID["entries"], MEAN_GRID["exits"]):
        base = st.run(Params(w, e, x))
        for kind, kk in itertools.product(("session_close", "session_mean"), MEAN_GRID["sessions"]):
            row = variant_row(st, f"{kind}{kk}", Params(w, e, x, mean_kind=kind, mean_sessions=kk), base)
            row.update({"window": w, "entry": e, "exit": x, "kind": kind, "K": kk, "base_sharpe": base[1]["sharpe_session"], "base_trades": base[1]["n_trades"]})
            mrows.append(row)
    mtab = pd.DataFrame(mrows)
    mtab["ahead_n"] = mtab["blocks_ahead"].str.split("/").str[0].astype(int)
    pivot = mtab.pivot_table(index=["kind", "K"], columns=["window", "entry", "exit"], values="gap_full", aggfunc="first")
    print(pivot.round(2).to_string())
    fam = mtab.groupby(["kind", "K"]).agg(cells=("gap_full", "size"), cells_ahead=("gap_full", lambda v: int((v > 0).sum())), mean_gap=("gap_full", "mean"),
                                         cells_7of12=("ahead_n", lambda v: int((v >= 7).sum())), trade_ratio=("trades", "sum")).assign(
        trade_ratio=lambda d: d["trade_ratio"] / mtab.groupby(["kind", "K"])["base_trades"].sum())
    print("\n-- per kind/K over the 16 cells: cells ahead, mean gap, cells with >= 7/12 blocks, trades relative to sma --")
    print(fam.round(2).to_string())
    for k, cell in BASE_CELLS.items():
        w, e, x = cell
        sub = mtab[(mtab["window"] == w) & (mtab["entry"] == e) & (mtab["exit"] == x)]
        print(f"\n-- drop-in at {k} (w{w} e{e:g}/x{x:g}) --")
        print(sub[show].round(2).to_string(index=False))
        cands = {"sma": bases[k][0], **{r["variant"]: st.run(r["params"])[0] for r in sub.to_dict("records")}}
        fwd = st.forward_only(cands, "sma")
        print(f"-- forward-only selection among the nine means at {k} --")
        print(fwd.round(2).to_string(index=False))
        fwd.to_csv(out_dir / f"mean_forward_{k}.csv", index=False)
        summary[f"mean_forward_{k}"] = {"months": len(fwd), "ahead": int((fwd["gap"] > 0).sum()) if len(fwd) else 0}
    mtab.drop(columns=["params"]).to_csv(out_dir / "mean_kinds.csv", index=False)
    summary["mean_kinds"] = {f"{r['kind']}{r['K']}@{r['window']}/{r['entry']:g}/{r['exit']:g}": {"gap_full": r["gap_full"], "blocks_ahead": r["blocks_ahead"], "lomo_ahead": r["lomo_ahead"]} for r in mrows}

    # ---------------------------------------------------------------- H5: combine the winners
    def passes(row, need_blocks: int, need_lomo: int) -> bool:
        return int(row["blocks_ahead"].split("/")[0]) >= need_blocks and int(row["lomo_ahead"].split("/")[0]) >= need_lomo and row["gap_full"] > 0

    print("\n== H5 combinations (only where a phase variant and a mean variant both pass at the same base cell) ==")
    combos = []
    for k, cell in BASE_CELLS.items():
        w, e, x = cell
        ph = [r for r in phase_tables[k].to_dict("records") if passes(r, 7, 6)]
        me = [r for r in mtab[(mtab["window"] == w) & (mtab["entry"] == e) & (mtab["exit"] == x)].to_dict("records") if passes(r, 7, 6)]
        if not ph or not me:
            print(f"{k}: phase passes {len(ph)}, mean passes {len(me)} -> nothing to combine")
            continue
        best_ph = max(ph, key=lambda r: (int(r["blocks_ahead"].split("/")[0]), r["min_gap"]))
        best_me = max(me, key=lambda r: (int(r["blocks_ahead"].split("/")[0]), r["min_gap"]))
        p = replace(best_ph["params"], mean_kind=best_me["params"].mean_kind, mean_sessions=best_me["params"].mean_sessions)
        combo = variant_row(st, f"{k}: {best_ph['variant']} + {best_me['variant']}", p, bases[k])
        r_c, _, _ = st.run(p)
        for other in (best_ph, best_me):
            g = st.gaps(r_c, st.run(other["params"])[0])
            combo[f"vs {other['variant']}"] = count_ahead(g)
        combos.append(combo)
        print(pd.DataFrame([combo])[show + [c for c in combo if c.startswith("vs ")]].round(2).to_string(index=False))
    if combos:
        pd.DataFrame(combos).drop(columns=["params"]).to_csv(out_dir / "combos.csv", index=False)

    # ---------------------------------------------------------------- verdicts
    print("\n== verdicts against the preregistered predictions ==")
    verdicts = {}
    for k in BASE_CELLS:
        tab = phase_tables[k]
        for h, need in (("H1", (8, 6)), ("H2", (7, 6)), ("H3", (8, 6))):
            sub = tab[tab["variant"].str.startswith(h)]
            ok = [r for r in sub.to_dict("records") if passes(r, *need)]
            verdicts[f"{h}@{k}"] = f"{len(ok)}/{len(sub)} variants pass ({', '.join(r['variant'] for r in ok) or 'none'})"
        sub = mtab[(mtab["window"] == BASE_CELLS[k][0]) & (mtab["entry"] == BASE_CELLS[k][1]) & (mtab["exit"] == BASE_CELLS[k][2])]
        ok = [r for r in sub.to_dict("records") if passes(r, 7, 6)]
        verdicts[f"H4@{k}"] = f"{len(ok)}/{len(sub)} means pass ({', '.join(r['variant'] for r in ok) or 'none'})"
    for key, text in verdicts.items():
        print(f"  {key}: {text}")
    summary["verdicts"] = verdicts
    pd.to_pickle(st.cache, cache_path)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
