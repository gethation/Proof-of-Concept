"""Does the funding conclusion survive being leaned on?

    python scripts/research/funding_reliability.py

The headline from funding_study.py is that charging funding erases most of
what dropping the halt rule appeared to earn -- on Binance. On OKX it does
the opposite. Before either is repeated, five things have to be checked,
because this project has been misled by a whole-sample number before:

1. **Is the decisive event one event?** If a single settlement moves the
   conclusion, the conclusion has n=1 whatever the sample length says.
2. **Leave-one-out.** Drop the largest funding charge and re-read the 2x2.
   A finding that evaporates is a finding about one weekend.
3. **Does the disagreement between venues survive a common span?** OKX
   covers 2026-06-03 onward and Binance 2026-04-03; comparing conclusions
   drawn over different spans compares calendars, not venues. Restricted to
   the overlap, do they still disagree?
4. **Is the decisive event inside the other venue's blind spot?** If so,
   OKX's "funding is harmless" is not evidence against Binance's "funding
   is decisive" -- it is silence.
5. **Is any of it an artifact?** The 2026-06-30 gap is a TAIFEX capture
   hole, not a halt: the market was open and a position was not actually
   stuck. Funding charged across it is fictional and has to be named.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params, asi8_ns, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.funding_study import FROZEN, in_taifex_halt  # noqa: E402

PAIRS = ("qff_tsm", "qff_tsm_binance")


def funding_table(spec) -> pd.DataFrame:
    t = pd.read_csv(spec.funding_bars)
    t["timestamp"] = pd.DatetimeIndex(
        pd.to_datetime(t["timestamp"], utc=True, format="mixed")
    ).tz_convert("Asia/Taipei")
    t["bps"] = pd.to_numeric(t["funding_rate"]) * 1e4
    t["halt"] = in_taifex_halt(pd.DatetimeIndex(t["timestamp"]))
    return t


def run(pair: str, *, rule: bool, funding: bool, frame=None, spec=None):
    spec = spec or get_pair(pair)
    spec = replace(spec, weekend_force_close=rule)
    frame = frame if frame is not None else load_spread_frame(paths.feature(pair, "spread_1m"), spec)
    out = run_backtest(frame, spec, replace(FROZEN, funding=funding))
    return out, frame


def main() -> int:
    pd.set_option("display.width", 250)
    findings = {}

    print("=" * 78)
    print("1. IS THE DECISIVE EVENT ONE EVENT?")
    print("=" * 78)
    out, frame_b = run("qff_tsm_binance", rule=False, funding=True)
    t = out["trades"]
    t = t[t["funding_settlements"] > 0].copy()
    t["abs_funding"] = t["funding_twd"].abs()
    total = float(t["funding_twd"].sum())
    top = t.sort_values("abs_funding", ascending=False).head(3)
    print(f"net funding on the Binance rule-off run: {total:+,.0f} TWD over "
          f"{int(t.funding_settlements.sum())} settlements, {len(t)} trades")
    print(top[["entry_ts", "exit_ts", "side", "funding_settlements", "funding_twd", "net_pnl"]].to_string(index=False))
    biggest = top.iloc[0]
    print(f"\nthe single largest charge is {biggest.funding_twd:+,.0f} TWD = "
          f"{biggest.funding_twd / total:.0%} of the net, on one trade")
    findings["largest_single_charge_share_of_net"] = float(biggest.funding_twd / total)

    tab = funding_table(get_pair("qff_tsm_binance"))
    window = tab[(tab.timestamp > biggest.entry_ts) & (tab.timestamp <= biggest.exit_ts)]
    print(f"\nits {len(window)} settlements:")
    print(window[["timestamp", "bps", "halt"]].to_string(index=False))
    worst = window.reindex(window.bps.abs().sort_values(ascending=False).index).iloc[0]
    print(f"one settlement, {worst.timestamp}, is {worst.bps:+.2f} bps and "
          f"{'INSIDE' if worst.halt else 'outside'} the halt -- "
          f"{worst.bps / window.bps.sum():.0%} of the trade's whole funding")
    findings["decisive_settlement"] = str(worst.timestamp)
    findings["decisive_settlement_bps"] = float(worst.bps)
    findings["decisive_settlement_in_halt"] = bool(worst.halt)

    print()
    print("=" * 78)
    print("2. LEAVE-ONE-OUT: the 2x2 without that trade's funding")
    print("=" * 78)
    rows = []
    for rule in (True, False):
        for fund in (False, True):
            o, _ = run("qff_tsm_binance", rule=rule, funding=fund, frame=frame_b)
            tr = o["trades"]
            f = float(tr["funding_twd"].sum())
            excl = tr[tr["funding_twd"].abs() < biggest.abs_funding * 0.9]
            f_excl = float(excl["funding_twd"].sum())
            rows.append({
                "rule": "on" if rule else "off",
                "funding": fund,
                "net": o["summary"].get("net_pnl_twd", 0.0),
                "sharpe": o["summary"]["sharpe_session"],
                "funding_twd": f,
                "net_excl_biggest": o["summary"].get("net_pnl_twd", 0.0) + (f - f_excl),
            })
    two = pd.DataFrame(rows)
    print(two.round(2).to_string(index=False))
    on_n = two[(two.rule == "on") & (~two.funding)].iloc[0]
    off_f = two[(two.rule == "off") & (two.funding)].iloc[0]
    off_n = two[(two.rule == "off") & (~two.funding)].iloc[0]
    print(f"\nwith funding, dropping the rule is worth {off_f.net - on_n.net:+,.0f} "
          f"(sharpe {on_n.sharpe:.2f} -> {off_f.sharpe:.2f})")
    print(f"without funding it looked worth      {off_n.net - on_n.net:+,.0f} "
          f"(sharpe {on_n.sharpe:.2f} -> {off_n.sharpe:.2f})")
    print(f"EXCLUDING the one big trade's funding, dropping the rule is worth "
          f"{off_f.net_excl_biggest - on_n.net:+,.0f}")
    findings["rule_off_gain_no_funding"] = float(off_n.net - on_n.net)
    findings["rule_off_gain_with_funding"] = float(off_f.net - on_n.net)
    findings["rule_off_gain_excl_biggest"] = float(off_f.net_excl_biggest - on_n.net)

    print()
    print("=" * 78)
    print("3. THE VENUES ON THEIR COMMON SPAN")
    print("=" * 78)
    tabs = {p: funding_table(get_pair(p)) for p in PAIRS}
    lo = max(t.timestamp.min() for t in tabs.values())
    hi = min(t.timestamp.max() for t in tabs.values())
    print(f"overlap: {lo:%Y-%m-%d} .. {hi:%Y-%m-%d}")
    for p, tb in tabs.items():
        w = tb[(tb.timestamp >= lo) & (tb.timestamp <= hi)]
        h = w[w.halt]
        print(f"  {p:12s} n={len(w):3d}  mean {w.bps.mean():+.2f} bps  "
              f"sum {w.bps.sum():+8.1f}  |  in halt n={len(h):3d} mean {h.bps.mean():+.2f} "
              f"min {h.bps.min():+.2f} max {h.bps.max():+.2f}")
    common = pd.merge(
        tabs["qff_tsm"][["timestamp", "bps"]].rename(columns={"bps": "okx"}),
        tabs["qff_tsm_binance"][["timestamp", "bps"]].rename(columns={"bps": "bnc"}),
        on="timestamp",
    )
    print(f"\n  settlements at the same instant on both: {len(common)}")
    print(f"  correlation of the two venues' rates: {common.okx.corr(common.bnc):.3f}")
    print(f"  mean |difference|: {(common.okx - common.bnc).abs().mean():.2f} bps, "
          f"max {(common.okx - common.bnc).abs().max():.2f} bps")
    findings["venue_rate_correlation_common_span"] = float(common.okx.corr(common.bnc))

    print()
    print("=" * 78)
    print("4. IS THE DECISIVE EVENT INSIDE OKX'S BLIND SPOT?")
    print("=" * 78)
    okx = tabs["qff_tsm"]
    print(f"OKX funding begins {okx.timestamp.min():%Y-%m-%d}; the decisive settlement is "
          f"{worst.timestamp:%Y-%m-%d}")
    blind = worst.timestamp < okx.timestamp.min()
    print(f"-> the event that moves the Binance conclusion is "
          f"{'INSIDE' if blind else 'outside'} OKX's blind spot")
    if blind:
        print("   so OKX's 'funding is harmless' says nothing about it: OKX has no data there.")
    findings["decisive_event_in_okx_blind_spot"] = bool(blind)

    print()
    print("=" * 78)
    print("5. ARTIFACTS: funding charged across the TAIFEX capture hole")
    print("=" * 78)
    for pair in PAIRS:
        spec = replace(get_pair(pair), weekend_force_close=False)
        o, fr = run(pair, rule=False, funding=True)
        idx = pd.DatetimeIndex(fr["timestamp"])
        gaps = np.diff(asi8_ns(idx)) / 3.6e12
        pos = np.flatnonzero(gaps > 100)  # only the week-long capture hole qualifies
        tr = o["trades"]
        bad = 0.0
        for p in pos:
            span = (idx[p], idx[p + 1])
            hit = tr[(pd.DatetimeIndex(tr.entry_ts) <= span[0]) & (pd.DatetimeIndex(tr.exit_ts) >= span[1])]
            for _, r in hit.iterrows():
                print(f"  {pair}: trade {r.entry_ts:%Y-%m-%d} -> {r.exit_ts:%Y-%m-%d} rode a "
                      f"{gaps[p]:.0f}h capture hole, charged {r.funding_twd:+,.0f} TWD "
                      f"over {int(r.funding_settlements)} settlements -- fictional")
                bad += r.funding_twd
        if not pos.size:
            print(f"  {pair}: no capture hole longer than 100h in its span")
        findings[f"fictional_funding_{pair}"] = float(bad)

    print()
    print("=" * 78)
    print("6. IS THE ESCALATION A MECHANISM OR A ONE-OFF?")
    print("=" * 78)
    print("The decisive trade's settlements rise monotonically through the halt and")
    print("collapse to zero on reopening. If that shape repeats across halts -- even")
    print("small -- it is a mechanism: the perp premium builds with no futures leg able")
    print("to arbitrage it, funding escalates to force convergence, and reopening")
    print("resets it. If it appears once, it is an anecdote.")
    for pair in PAIRS:
        tb = tabs[pair]
        halts = tb[tb.halt].copy()
        # label each halt by the weekend it belongs to
        halts["weekend"] = pd.DatetimeIndex(halts.timestamp).tz_localize(None).to_period("W")
        rows2 = []
        for wk, g in halts.groupby("weekend"):
            g = g.sort_values("timestamp")
            if len(g) < 3:
                continue
            first_half = g.bps.iloc[: len(g) // 2].mean()
            second_half = g.bps.iloc[len(g) // 2 :].mean()
            # Spearman of rate against position in the halt: +1 = monotone rise
            # A halt whose rates are all identical has no rank order to correlate.
            if g.bps.nunique() < 2:
                rank_corr = np.nan
            else:
                rank_corr = pd.Series(np.arange(len(g))).corr(
                    g.bps.reset_index(drop=True), method="spearman"
                )
            after = tb[(tb.timestamp > g.timestamp.max()) & (~tb.halt)].head(1)
            rows2.append({
                "weekend": str(wk)[:10],
                "n": len(g),
                "first_half_bps": first_half,
                "second_half_bps": second_half,
                "rises": second_half > first_half,
                "rank_corr": rank_corr,
                "peak_bps": g.bps.max(),
                "next_open_bps": float(after.bps.iloc[0]) if len(after) else np.nan,
            })
        e = pd.DataFrame(rows2)
        if e.empty:
            print(f"  {pair}: no halt with 3+ settlements")
            continue
        nonzero = e[e.peak_bps.abs() > 0]
        print(f"\n  {pair}: {len(e)} halts with 3+ settlements, {len(nonzero)} with a nonzero peak")
        print(f"    second half above first half: {int(e.rises.sum())} of {len(e)} "
              f"({e.rises.mean():.0%}); among nonzero halts {int(nonzero.rises.sum())} of {len(nonzero)} "
              f"({nonzero.rises.mean() if len(nonzero) else float('nan'):.0%})")
        print(f"    mean rank-correlation of rate with position in the halt: "
              f"{e.rank_corr.mean():+.2f} (nonzero halts {nonzero.rank_corr.mean():+.2f})")
        print(f"    peak inside halt vs first settlement after reopening: "
              f"median peak {nonzero.peak_bps.median():.2f} bps -> median next-open "
              f"{nonzero.next_open_bps.median():.2f} bps")
        drops = nonzero[nonzero.next_open_bps < nonzero.peak_bps]
        print(f"    rate lower after reopening than at the halt peak: {len(drops)} of {len(nonzero)}")
        print(e.round(2).to_string(index=False))
        findings[f"escalation_rises_share_{pair}"] = float(nonzero.rises.mean()) if len(nonzero) else None
        findings[f"escalation_rank_corr_{pair}"] = float(nonzero.rank_corr.mean()) if len(nonzero) else None
        # What the halt-by-halt table shows instead: magnitude is regime-like,
        # not halt-like. Split the halts in half chronologically.
        half = len(e) // 2
        early, late = e.iloc[:half], e.iloc[half:]
        print(f"    REGIME, not halt: mean peak {early.peak_bps.mean():.2f} bps over the first "
              f"{len(early)} halts vs {late.peak_bps.mean():.2f} over the last {len(late)}")
        findings[f"peak_bps_early_half_{pair}"] = float(early.peak_bps.mean())
        findings[f"peak_bps_late_half_{pair}"] = float(late.peak_bps.mean())
        findings[f"halt_peak_above_reopen_{pair}"] = f"{len(drops)}/{len(nonzero)}"

    print()
    print("=" * 78)
    print("VERDICT")
    print("=" * 78)
    print(f"* Binance: dropping the halt rule looked worth {findings['rule_off_gain_no_funding']:+,.0f}; "
          f"with funding it is worth {findings['rule_off_gain_with_funding']:+,.0f}.")
    print(f"* But {findings['largest_single_charge_share_of_net']:.0%} of that funding is ONE trade, and "
          f"{findings['decisive_settlement_bps']:+.0f} bps of it is ONE settlement "
          f"({findings['decisive_settlement']}, "
          f"{'inside' if findings['decisive_settlement_in_halt'] else 'outside'} the halt).")
    print(f"* Excluding that trade, dropping the rule is still worth "
          f"{findings['rule_off_gain_excl_biggest']:+,.0f} -- so the mean effect is small and the "
          "conclusion rests on the tail, not on the average.")
    print(f"* The two venues' rates correlate {findings['venue_rate_correlation_common_span']:.2f} on their "
          "common span, so they are not interchangeable.")
    print(f"* The decisive event is {'inside' if findings['decisive_event_in_okx_blind_spot'] else 'outside'} "
          "OKX's blind spot, so OKX cannot corroborate or refute it.")
    print(f"* The escalation shape does NOT repeat: the second half of a halt beats the first in only "
          f"{findings.get('escalation_rises_share_qff_tsm_binance', float('nan')):.0%} of Binance's "
          f"nonzero halts (rank corr {findings.get('escalation_rank_corr_qff_tsm_binance', float('nan')):+.2f}), "
          "so 2026-04-27 is a tail draw, not a mechanism that can be counted on to recur.")
    print(f"* Magnitude is regime-like: Binance's mean halt peak was "
          f"{findings.get('peak_bps_early_half_qff_tsm_binance', float('nan')):.1f} bps over the first half of "
          f"its halts and {findings.get('peak_bps_late_half_qff_tsm_binance', float('nan')):.1f} over the last. "
          "The large-funding regime is April-May 2026; June onward is quiet -- and only Binance covers April.")
    print(f"* One thing that does generalise weakly: the peak inside a halt exceeds the first rate after "
          f"reopening in {findings.get('halt_peak_above_reopen_qff_tsm_binance', 'n/a')} of Binance's nonzero halts "
          f"and {findings.get('halt_peak_above_reopen_qff_tsm', 'n/a')} of OKX's -- whatever builds while the "
          "futures leg cannot arbitrage does get resolved on reopening, usually at trivial size.")
    print("* Conclusion that survives: funding's MEAN is a rounding error either way; its TAIL is")
    print("  real, sits in the halt, and was observed once in 23 weekends at 223 bps of a leg.")
    print("  One observation fixes neither its frequency nor its worst case, and the sample's")
    print("  only large-funding regime sits where OKX has no data at all.")

    out_dir = paths.run_dir("study_funding_reliability")
    out_dir.mkdir(parents=True, exist_ok=True)
    two.to_csv(out_dir / "two_by_two_leave_one_out.csv", index=False)
    common.to_csv(out_dir / "venue_common_span.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(findings, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
