"""What does the qff_tsm halt/weekend rule cost, and what does dropping it hide?

    python scripts/research/weekend_rule.py
    python scripts/research/weekend_rule.py --window 3120 --entry-z 1.5 --exit-z 0 \
        --night-entry-z 2.5 --night-exit-z 0.25

The rule -- the last session before any halt longer than halt_gap_hours takes
no new entries and force-closes on its final bar -- exists because the perp
trades through TAIFEX's halt while the futures leg is frozen. Turning it off
is a research switch, and the comparison is not symmetric, for one reason
that dominates everything below:

**the frame has no bars inside a halt.** Sessions are the only rows. A
position carried across a gap is marked at the last bar before it and the
first bar after; whatever the spread did in between -- however far it went,
however close the perp came to a margin call -- is invisible. So the
measured PnL of riding through is an endpoint-to-endpoint number, and the
measured drawdown of such a run is understated by construction.

This script therefore reports three things side by side:

1. the accounting (Sharpe, net, drawdown, per block) with the rule on and
   off, for the frozen configuration and for the original single-threshold
   one, so the "gain" is stated;
2. where the difference comes from -- entries the rule blocked, versus exits
   it forced -- so the gain is attributed rather than assumed;
3. the size of the unobservable jump: the spread move across every halt in
   units of the rolling sigma in force, and the subset of those the
   rule-off run actually held through. That distribution is the risk being
   bought, and no backtest number reflects it.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import (  # noqa: E402
    Params,
    asi8_ns,
    audit_trades,
    build_masks,
    compute_signals,
    load_spread_frame,
    run_backtest,
)
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import blocks_for, net_on, session_frame, sharpe_on, to_run  # noqa: E402

CONFIGS = {
    "REC w2340 1.5/0.25 n2.5": Params(2340, 1.5, 0.25, 2.5, 0.25),
    "B0  w2340 1.5/0.25": Params(2340, 1.5, 0.25),
    "B1  w3120 1.5/0 n2.5/0.25": Params(3120, 1.5, 0.0, 2.5, 0.25),
}


def halt_boundaries(spec, frame) -> pd.DataFrame:
    """Every gap longer than halt_gap_hours, with what moved across it.

    Two moves matter and they are not the same risk. ``jump_sigma`` is the
    spread's move -- the strategy's PnL. ``perp_move_pct`` is the overseas
    leg's own move in TWD: that leg is margined on its own at the exchange,
    the futures leg's offsetting gain sits in a different account, and the
    old two-account study found margin can only be transferred once a day on
    a weekday. So an adverse perp move across a halt is a margin event even
    when the pair is flat.

    ``business_days_inside`` separates a real halt from a data hole: a
    weekend has none, a holiday one or two, and anything more means the
    TAIFEX leg simply has no bars while the market was open.
    """
    index = pd.DatetimeIndex(frame["timestamp"])
    ts_ns = asi8_ns(index)
    gap_ns = np.diff(ts_ns)
    limit = int(spec.halt_gap_hours * 3600 * 1e9)
    pos = np.flatnonzero(gap_ns > limit)  # bar pos is the last before the gap
    sig = compute_signals(frame, spec, Params(2340, 1.5, 0.25))
    spread = sig["spread"]
    std = pd.Series(spread).rolling(2340, min_periods=2340).std(ddof=1).to_numpy()
    overseas_twd = (frame["overseas_close"] * frame["fx_close"]).to_numpy()
    business = [
        int(np.busday_count(index[p].date(), index[p + 1].date())) - 1 for p in pos
    ]
    return pd.DataFrame(
        {
            "last_bar": index[pos],
            "next_bar": index[pos + 1],
            "gap_hours": gap_ns[pos] / 3.6e12,
            "business_days_inside": np.maximum(business, 0),
            "spread_before": spread[pos],
            "spread_after": spread[pos + 1],
            "jump": spread[pos + 1] - spread[pos],
            "jump_sigma": (spread[pos + 1] - spread[pos]) / std[pos],
            "perp_move_pct": (overseas_twd[pos + 1] / overseas_twd[pos] - 1) * 100,
            "data_hole": np.asarray(business) >= 3,
        }
    )


def spans_halt(trades: pd.DataFrame, halts: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=bool)
    entry = pd.DatetimeIndex(trades["entry_ts"])
    exit_ = pd.DatetimeIndex(trades["exit_ts"])
    held = np.zeros(len(trades), dtype=bool)
    for last, nxt in zip(halts["last_bar"], halts["next_bar"]):
        held |= (entry <= last) & (exit_ >= nxt)
    return pd.Series(held, index=trades.index)


def entered_in_closeonly(trades: pd.DataFrame, spec, frame) -> pd.Series:
    """Trades whose entry sits in a session the rule would have made close-only."""
    if trades.empty:
        return pd.Series(dtype=bool)
    index = pd.DatetimeIndex(frame["timestamp"])
    on_spec = replace(spec, weekend_force_close=True)
    session_id, entry_allowed, *_ = build_masks(on_spec, index)
    blocked = pd.Series(~entry_allowed, index=index)
    return pd.Series(blocked.reindex(pd.DatetimeIndex(trades["entry_ts"])).to_numpy(), index=trades.index)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", default="qff_tsm")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)

    spec_on = get_pair(args.pair)
    if not spec_on.weekend_force_close:
        raise SystemExit(f"{args.pair} carries no halt rule; nothing to remove")
    spec_off = replace(spec_on, weekend_force_close=False)
    frame = load_spread_frame(paths.feature(spec_on.name, "spread_1m"), spec_on)
    index = pd.DatetimeIndex(frame["timestamp"])
    session_id, end_pos, starts = session_frame(spec_on, frame)
    capital = spec_on.capital_twd

    halts = halt_boundaries(spec_on, frame)
    print(f"{spec_on.name}: {len(frame):,} bars, {len(halts)} halts longer than "
          f"{spec_on.halt_gap_hours:g}h in the sample\n")

    rows, runs = [], {}
    for label, params in CONFIGS.items():
        for rule, spec in (("on", spec_on), ("off", spec_off)):
            out = run_backtest(frame, spec, params)
            audit_trades(frame, spec, out["trades"])
            trades, s = out["trades"], out["summary"]
            runs[(label, rule)] = (
                to_run(params, rule, out["equity"]["equity"].to_numpy(), trades["exit_ts"], index, session_id, end_pos, capital),
                trades,
            )
            held = spans_halt(trades, halts)
            extra = entered_in_closeonly(trades, spec_on, frame) if rule == "off" else pd.Series(False, index=trades.index)
            rows.append({
                "config": label,
                "rule": rule,
                "trades": s["n_trades"],
                "net": s.get("net_pnl_twd", 0.0),
                "sharpe": s["sharpe_session"],
                "maxdd": s["max_drawdown"],
                "win": s.get("win_rate", np.nan),
                "med_ticks": s.get("median_ticks", np.nan),
                "halt_exits": s.get("exit_reasons", {}).get("halt", 0),
                "held_through": int(held.sum()),
                "held_net": float(trades.loc[held, "net_pnl"].sum()) if held.any() else 0.0,
                "held_win": float((trades.loc[held, "net_pnl"] > 0).mean()) if held.any() else np.nan,
                "new_entries": int(extra.sum()),
                "new_entries_net": float(trades.loc[extra, "net_pnl"].sum()) if extra.any() else 0.0,
            })
    table = pd.DataFrame(rows)
    print("== Rule on vs off ==")
    print(table.round(3).to_string(index=False))

    print("\n== Where the difference comes from ==")
    for label in CONFIGS:
        on, off = table[(table.config == label) & (table.rule == "on")].iloc[0], table[(table.config == label) & (table.rule == "off")].iloc[0]
        print(f"{label}: net {on.net:,.0f} -> {off.net:,.0f} ({off.net - on.net:+,.0f}), "
              f"sharpe {on.sharpe:.2f} -> {off.sharpe:.2f}, dd {on.maxdd:.3f} -> {off.maxdd:.3f}")
        print(f"    positions carried through a halt: {off.held_through} "
              f"(net {off.held_net:+,.0f}, win {off.held_win:.2f})" if off.held_through else "    none carried through")
        print(f"    trades the rule had blocked entirely: {off.new_entries} (net {off.new_entries_net:+,.0f})")

    for scheme in ("three", "monthly"):
        ids, names = blocks_for(scheme, starts)
        print(f"\n== Per block ({scheme}): sharpe on / off, and the difference ==")
        out_rows = []
        for b, nm in enumerate(names):
            t = np.flatnonzero(ids == b)
            row = {"block": nm}
            for label in CONFIGS:
                a = sharpe_on(runs[(label, "on")][0], t)
                z = sharpe_on(runs[(label, "off")][0], t)
                row[label] = f"{a:5.2f} / {z:5.2f} ({z - a:+.2f})"
            out_rows.append(row)
        print(pd.DataFrame(out_rows).to_string(index=False))

    print("\n== The unobservable jump: what moved across each halt ==")
    h = halts.copy()
    holes = h[h.data_hole]
    print(f"  gaps: {len(h)} ({int(h.data_hole.sum())} are data holes, not halts -- "
          f"{'; '.join(f'{r.last_bar:%Y-%m-%d} +{r.gap_hours:.0f}h, {r.business_days_inside} business days inside' for _, r in holes.iterrows()) or 'none'})")
    real = h[~h.data_hole]
    print(f"  real halts: {len(real)}, gap hours median {real.gap_hours.median():.1f}, max {real.gap_hours.max():.1f}")
    print(f"  |spread jump| in sigma: median {real.jump_sigma.abs().median():.2f}, "
          f"90th pct {real.jump_sigma.abs().quantile(0.9):.2f}, max {real.jump_sigma.abs().max():.2f}")
    print(f"  |perp leg move| in %:   median {real.perp_move_pct.abs().median():.2f}, "
          f"90th pct {real.perp_move_pct.abs().quantile(0.9):.2f}, max {real.perp_move_pct.abs().max():.2f}"
          "   <- margined alone, on its own account")
    print("  largest five real halts by |spread jump|:")
    print(real.reindex(real.jump_sigma.abs().sort_values(ascending=False).index).head(5)
          [["last_bar", "gap_hours", "spread_before", "spread_after", "jump", "jump_sigma", "perp_move_pct"]].round(3).to_string(index=False))

    print("\n== Halts the rule-off run actually held through (frozen configuration) ==")
    _, off_trades = runs[("REC w2340 1.5/0.25 n2.5", "off")]
    held = spans_halt(off_trades, halts)
    if held.any():
        detail = []
        for _, tr in off_trades[held].iterrows():
            crossed = halts[(halts.last_bar >= tr["entry_ts"]) & (halts.next_bar <= tr["exit_ts"])]
            for _, hh in crossed.iterrows():
                # a short spread position gains when the spread falls
                adverse = hh.jump_sigma if tr["side"] == "short" else -hh.jump_sigma
                detail.append({
                    "entry_ts": tr["entry_ts"], "side": tr["side"], "exit_ts": tr["exit_ts"],
                    "gap_hours": hh.gap_hours, "data_hole": hh.data_hole,
                    "jump_sigma": hh.jump_sigma, "adverse_sigma": adverse,
                    "perp_move_pct": hh.perp_move_pct, "trade_net": tr["net_pnl"],
                })
        d = pd.DataFrame(detail)
        print(d.round(3).to_string(index=False))
        r = d[~d.data_hole]
        print(f"  real halts crossed: {len(r)} (plus {int(d.data_hole.sum())} across a data hole, where the "
              "market was in fact open and the position was not actually stuck)")
        print(f"  gap moved AGAINST the position in {int((r.adverse_sigma > 0).sum())} of {len(r)}; "
              f"worst adverse {r.adverse_sigma.max():+.2f} sigma, best favourable {r.adverse_sigma.min():+.2f} sigma")
        print(f"  worst perp-leg move while stuck: {r.perp_move_pct.abs().max():.2f}% "
              f"(median {r.perp_move_pct.abs().median():.2f}%)")
        print(f"  hours held with no bars and no ability to exit: "
              f"total {r.gap_hours.sum():.0f}, worst single {r.gap_hours.max():.0f}")
        hole_net = float(d.loc[d.data_hole, "trade_net"].sum())
        if hole_net:
            print(f"  net PnL of the trade(s) riding the data hole: {hole_net:+,.0f} "
                  "-- fictional, subtract it from the rule-off gain")
    else:
        print("  none")

    out_dir = paths.run_dir("study_weekend_rule")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "comparison.csv", index=False)
    halts.to_csv(out_dir / "halts.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "pair": spec_on.name, "halt_gap_hours": spec_on.halt_gap_hours, "n_halts": int(len(halts)),
        "jump_sigma_abs_median": float(halts.jump_sigma.abs().median()),
        "jump_sigma_abs_max": float(halts.jump_sigma.abs().max()),
        "note": "the frame has no bars inside a halt; rule-off drawdown is understated by construction",
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
