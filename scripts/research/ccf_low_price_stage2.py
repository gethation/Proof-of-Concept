"""How to earn in ccf_umc's low region: stage two, the levers the diagnosis pointed at.

    python scripts/research/ccf_low_price_stage2.py

Hypotheses and falsification conditions are in docs/ccf_low_price_stage2_plan.md,
committed before this ran. Everything is scored on the tiered schedule
(ccf_umc_tiered -- the only cost model a low-region rule may be judged
under) on the low region's four blocks (Jan, Feb, Mar, Apr-May 8) against
B1t = w1560 e1.5/x0.5, with leave-one-month-out, forward-only selection
inside each family, the entry-cohort split, and the high region beside it.
Liquidity is out of scope by instruction: every number here assumes fills
the low region's book did not have (250% participation at 8 contracts).

Families:
  H1  the bar and the exit     entry {1.5, 2.0, 2.5} x exit {0, 0.25, 0.5} at w1560
  H2  a slower mean            window {1560, 2500, 3120, 3900} x entry {1.5, 2.0} x exit {0.25, 0.5}
  H3a the time stop            max_hold_sessions {1, 2} x entry {1.5, 2.0} x exit {0.25, 0.5}
  H3b the late entry           close {60, 120} min at entry {1.0, 1.5}, alone and with a 1-session stop
  H3c the open block           open {30, 60} min at entry {2.5, 3.0}
  H4  a session-anchored level session_mean / session_close over {4, 6} sessions
  H5  the passing pieces, combined
  H6  the same rules on the high region -- price-conditional, or just better?

A candidate: ahead of B1t in >= 3 of 4 low blocks AND >= 3 of 4 leave-one-out
folds AND low-region net >= 0.8 x B1t's AND the cohort split shows the
mechanism it was written for. Nothing is re-fitted per block.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params, load_spread_frame  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.ccf_low_price import B1, Study, Tee, cohort, fmt, trade_table  # noqa: E402

OUT = paths.run_dir("study_ccf_low_price_stage2")
NET_FLOOR = 0.8  # a candidate keeps at least this share of the base's low-region net
MIN_TRAIN_TRADES = 3  # forward-only selection needs at least this many on the blocks seen


def label(p: Params) -> str:
    s = f"w{p.window} e{p.entry_z:g}/x{p.exit_z:g}"
    if p.mean_kind != "sma":
        s += f" {p.mean_kind}{p.mean_sessions}"
    if p.open_entry_z is not None:
        s += f" open{p.open_minutes:g}z{p.open_entry_z:g}"
    if p.close_entry_z is not None:
        s += f" close{p.close_minutes:g}z{p.close_entry_z:g}"
    if p.max_hold_sessions is not None:
        s += f" hold{p.max_hold_sessions}"
    return s


class Stage2:
    def __init__(self):
        self.tiered = get_pair("ccf_umc_tiered")
        frame = load_spread_frame(paths.feature("ccf_umc", "spread_1m"), self.tiered)
        self.st = Study(frame, self.tiered)
        self.low_blocks = [0, 1, 2, 3]
        self.high_blocks = [4, 5, 6, 7]
        self.base = self.st.run(self.tiered, B1)
        self.base_t = trade_table(self.base["trades"])
        self.base_low = self.st.region_row(self.base, self.st.low)
        self.base_block = {b: self.st.score(self.base, self.st.block == b)["sharpe"] for b in range(8)}
        self.base_lomo = {b: self.st.score(self.base, self.st.low & (self.st.block != b))["sharpe"] for b in self.low_blocks}
        self.rows: list[dict] = []
        self.cohort_lines: dict[str, list[str]] = {}

    @staticmethod
    def ahead(a: float, b: float) -> bool:
        return bool(np.isfinite(a) and np.isfinite(b) and a > b)

    def evaluate(self, family: str, params: Params) -> dict:
        st = self.st
        r = st.run(self.tiered, params)
        t = trade_table(r["trades"])
        low = st.region_row(r, st.low)
        high = st.region_row(r, st.high)
        blocks = [st.score(r, st.block == b)["sharpe"] for b in range(8)]
        low_ahead = sum(self.ahead(blocks[b], self.base_block[b]) for b in self.low_blocks)
        high_ahead = sum(self.ahead(blocks[b], self.base_block[b]) for b in self.high_blocks)
        lomo = [st.score(r, st.low & (st.block != b))["sharpe"] for b in self.low_blocks]
        lomo_ahead = sum(self.ahead(lomo[k], self.base_lomo[b]) for k, b in enumerate(self.low_blocks))
        lo_t = t[t.region == "low"]
        base_lo = self.base_t[self.base_t.region == "low"]
        shared = set(lo_t["entry_signal_ts"]) & set(base_lo["entry_signal_ts"])
        added = lo_t[~lo_t["entry_signal_ts"].isin(shared)]
        removed = base_lo[~base_lo["entry_signal_ts"].isin(shared)]
        same = lo_t[lo_t["entry_signal_ts"].isin(shared)]
        same_base = base_lo[base_lo["entry_signal_ts"].isin(shared)]
        hold_h = (pd.DatetimeIndex(lo_t["exit_ts"]) - pd.DatetimeIndex(lo_t["entry_ts"])).total_seconds() / 3600 if len(lo_t) else np.array([])
        row = {
            "family": family, "variant": label(params), "params": params,
            "low_sharpe": low["sharpe"], "low_net": low["net"], "low_trades": low["trades"], "low_ann": low["ann_return"],
            "low_win": (lo_t.net_pnl > 0).mean() if len(lo_t) else np.nan,
            "low_median_ticks": lo_t["ticks"].median() if len(lo_t) else np.nan,
            "low_median_hold_h": float(np.median(hold_h)) if len(hold_h) else np.nan,
            "low_time_exits": int((lo_t["exit_reason"] == "time").sum()) if len(lo_t) else 0,
            "blocks": [round(blocks[b], 2) for b in self.low_blocks], "low_blocks_ahead": int(low_ahead),
            "lomo_ahead": int(lomo_ahead),
            "net_ratio": low["net"] / self.base_low["net"] if self.base_low["net"] else np.nan,
            "high_sharpe": high["sharpe"], "high_net": high["net"], "high_trades": high["trades"],
            "high_blocks_ahead": int(high_ahead),
            "shared_n": len(same), "shared_net": same["net_pnl"].sum(), "shared_net_base": same_base["net_pnl"].sum(),
            "added_n": len(added), "added_net": added["net_pnl"].sum(), "added_win": (added.net_pnl > 0).mean() if len(added) else np.nan,
            "removed_n": len(removed), "removed_net": removed["net_pnl"].sum(), "removed_win": (removed.net_pnl > 0).mean() if len(removed) else np.nan,
        }
        row["candidate"] = bool(low_ahead >= 3 and lomo_ahead >= 3 and row["net_ratio"] >= NET_FLOOR and params != B1)
        self.rows.append(row)
        self.cohort_lines[row["variant"]] = [
            cohort(same, "shared") + f"   (base on the same entries: net {fmt(same_base['net_pnl'].sum())})",
            cohort(added, "added"), cohort(removed, "removed"),
        ]
        return row

    def forward_only(self, family: str, variants: list[Params]) -> dict:
        """Choose on the low blocks seen so far, trade the next; stitch blocks 1-3."""
        st = self.st
        picks, net_sel, net_base = [], 0.0, 0.0
        for k in (1, 2, 3):
            train = st.low & (st.block < k)
            test = st.block == k
            best, best_s = None, -np.inf
            for p in variants:
                r = st.run(self.tiered, p)
                if st.score(r, train)["trades"] < MIN_TRAIN_TRADES:
                    continue
                s = st.score(r, train)["sharpe"]
                if np.isfinite(s) and s > best_s:
                    best, best_s = p, s
            if best is None:
                best = B1
            sel = st.score(st.run(self.tiered, best), test)
            bas = st.score(self.base, test)
            picks.append((st.block_names[k], label(best), round(sel["net"]), round(bas["net"])))
            net_sel += sel["net"]
            net_base += bas["net"]
        return {"family": family, "picks": picks, "net_selected": net_sel, "net_base": net_base}


def show(say, rows: list[dict]) -> None:
    cols = ["variant", "low_sharpe", "low_net", "low_trades", "low_win", "low_median_ticks", "low_median_hold_h",
            "low_time_exits", "blocks", "low_blocks_ahead", "lomo_ahead", "net_ratio", "high_sharpe", "high_net",
            "high_blocks_ahead", "candidate"]
    df = pd.DataFrame(rows)[cols]
    say(df.round(2).to_string(index=False))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    say = Tee(OUT / "report.txt")
    s2 = Stage2()
    st = s2.st
    say(f"base B1t on ccf_umc_tiered: low region Sharpe {s2.base_low['sharpe']:.2f} net {fmt(s2.base_low['net'])} "
        f"{s2.base_low['trades']} trades ann {s2.base_low['ann_return']:.1%}; low blocks {[round(s2.base_block[b], 2) for b in s2.low_blocks]}; "
        f"high blocks {[round(s2.base_block[b], 2) for b in s2.high_blocks]}")
    say(f"candidate bar: >= 3/4 low blocks ahead, >= 3/4 leave-one-out folds ahead, low net >= {NET_FLOOR:g} x base ({fmt(NET_FLOOR * s2.base_low['net'])})\n")

    families: dict[str, list[Params]] = {}
    families["H1 bar/exit"] = [Params(1560, e, x) for e in (1.5, 2.0, 2.5) for x in (0.0, 0.25, 0.5)]
    families["H2 window"] = [Params(w, e, x) for w in (1560, 2500, 3120, 3900) for e in (1.5, 2.0) for x in (0.25, 0.5)]
    families["H3a time stop"] = [Params(1560, e, x, max_hold_sessions=h) for h in (1, 2) for e in (1.5, 2.0) for x in (0.25, 0.5)]
    families["H3b late entry"] = [
        Params(1560, 1.5, 0.5, close_minutes=m, close_entry_z=z, max_hold_sessions=h)
        for m in (60.0, 120.0) for z in (1.0, 1.5) for h in (None, 1)
    ]
    families["H3c open block"] = [Params(1560, 1.5, 0.5, open_minutes=m, open_entry_z=z) for m in (30.0, 60.0) for z in (2.5, 3.0)]
    families["H4 session level"] = [
        replace(B1, mean_kind=kind, mean_sessions=k) for kind in ("session_mean", "session_close") for k in (4, 6)
    ]

    fo_rows = []
    for name, variants in families.items():
        say("=" * 100)
        say(name)
        say("=" * 100)
        rows = [s2.evaluate(name, p) for p in variants]
        show(say, rows)
        for row in rows:
            if row["candidate"] or row["params"] == B1:
                continue
            say(f"  {row['variant']:40s} cohorts: " + " | ".join(s2.cohort_lines[row["variant"]]))
        for row in rows:
            if row["candidate"]:
                say(f"  CANDIDATE {row['variant']}:")
                for line in s2.cohort_lines[row["variant"]]:
                    say("     " + line)
        fo = s2.forward_only(name, variants)
        fo_rows.append(fo)
        say(f"  forward-only: {fo['picks']}  -> stitched net {fmt(fo['net_selected'])} vs base {fmt(fo['net_base'])}")
        say()

    # H5: combine the best candidate of each of H1, H2, H3
    say("=" * 100)
    say("H5 combinations of the families' best candidates")
    say("=" * 100)
    best_of: dict[str, dict] = {}
    for row in s2.rows:
        fam = row["family"].split()[0]
        if fam not in ("H1", "H2", "H3a", "H3b", "H3c"):
            continue
        key = "H3" if fam.startswith("H3") else fam
        if row["candidate"] and (key not in best_of or row["low_sharpe"] > best_of[key]["low_sharpe"]):
            best_of[key] = row
    say("best candidate per family: " + (", ".join(f"{k}: {v['variant']}" for k, v in best_of.items()) or "none"))
    combo_rows = []
    if len(best_of) >= 2:
        for r_ in (2, 3):
            for keys in itertools.combinations(sorted(best_of), r_):
                p = B1
                for k in keys:
                    q = best_of[k]["params"]
                    if k == "H1":
                        p = replace(p, entry_z=q.entry_z, exit_z=q.exit_z)
                    elif k == "H2":
                        p = replace(p, window=q.window, entry_z=q.entry_z, exit_z=q.exit_z) if "H1" not in keys else replace(p, window=q.window)
                    else:
                        p = replace(p, max_hold_sessions=q.max_hold_sessions, open_minutes=q.open_minutes, open_entry_z=q.open_entry_z,
                                    close_minutes=q.close_minutes, close_entry_z=q.close_entry_z)
                row = s2.evaluate("H5 " + "+".join(keys), p)
                parts = [best_of[k] for k in keys]
                better = max(parts, key=lambda x: x["low_sharpe"])
                pb = [st.score(st.run(s2.tiered, better["params"]), st.block == b)["sharpe"] for b in s2.low_blocks]
                cb = [st.score(st.run(s2.tiered, p), st.block == b)["sharpe"] for b in s2.low_blocks]
                row["vs_best_part"] = better["variant"]
                row["beats_part_blocks"] = int(sum(s2.ahead(c, b) for c, b in zip(cb, pb)))
                row["net_vs_part"] = row["low_net"] / better["low_net"] if better["low_net"] else np.nan
                row["carried"] = bool(row["beats_part_blocks"] >= 3 and row["net_vs_part"] >= NET_FLOOR)
                combo_rows.append(row)
        show(say, combo_rows)
        for row in combo_rows:
            say(f"  {row['variant']:50s} vs {row['vs_best_part']}: ahead {row['beats_part_blocks']}/4 blocks, net x{row['net_vs_part']:.2f} -> {'carried' if row['carried'] else 'adds nothing'}")
    else:
        say("moot: fewer than two families produced a candidate")
    say()

    # Post hoc, NOT preregistered, and kept out of the verdicts: H5 combined
    # each family's best candidate by Sharpe, but the user's question is
    # about net, and the net-best H1 candidate (the fuller exit) was never
    # combined with the two weak passes. Three runs, labelled as what they
    # are: a look, not a test.
    say("=" * 100)
    say("E  post hoc (not preregistered; excluded from the verdicts): the net-best exit with the weak passes")
    say("=" * 100)
    post = [
        Params(1560, 1.5, 0.25, open_minutes=30.0, open_entry_z=2.5),
        replace(Params(1560, 1.5, 0.25), mean_kind="session_mean", mean_sessions=4),
        replace(Params(1560, 1.5, 0.25, open_minutes=30.0, open_entry_z=2.5), mean_kind="session_mean", mean_sessions=4),
    ]
    post_rows = [s2.evaluate("E post hoc", p) for p in post]
    show(say, post_rows)
    for row in post_rows:
        say(f"  {row['variant']:50s} cohorts: " + " | ".join(s2.cohort_lines[row["variant"]]))
    say()

    # H6 and the verdicts
    say("=" * 100)
    say("verdicts")
    say("=" * 100)
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in s2.rows])
    df.to_csv(OUT / "variants.csv", index=False)
    pd.DataFrame([{"variant": k, "line": ln} for k, lines in s2.cohort_lines.items() for ln in lines]).to_csv(OUT / "cohorts.csv", index=False)
    pd.DataFrame(fo_rows).to_csv(OUT / "forward_only.csv", index=False)
    cands = df[df.candidate & ~df.family.str.startswith("E ")]
    say(f"{len(cands)} candidate(s) of {int((~df.family.str.startswith('E ')).sum()) - 1} preregistered variants:")
    for _, c in cands.iterrows():
        say(f"  {c['family']:16s} {c['variant']:45s} low Sharpe {c['low_sharpe']:.2f} (base {s2.base_low['sharpe']:.2f}) net {fmt(c['low_net'])} "
            f"blocks {c['low_blocks_ahead']}/4 lomo {c['lomo_ahead']}/4 | high: Sharpe {c['high_sharpe']:.2f} (base {s2.st.region_row(s2.base, s2.st.high)['sharpe']:.2f}) "
            f"blocks ahead {c['high_blocks_ahead']}/4 -> {'helps both regions: a B1 question, not a low-price rule' if c['high_blocks_ahead'] >= 3 else 'low-region specific' if c['high_blocks_ahead'] <= 1 else 'mixed above 100'}")
    for fam in families:
        sub = df[df.family == fam]
        say(f"  {fam:16s} candidates {int(sub.candidate.sum())}/{len(sub)}; best low Sharpe {sub.low_sharpe.max():.2f} ({sub.loc[sub.low_sharpe.idxmax(), 'variant']}); "
            f"max blocks ahead {int(sub.low_blocks_ahead.max())}/4")
    say(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
