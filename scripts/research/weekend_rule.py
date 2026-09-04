"""What does the qff_tsm halt/weekend rule cost, and what does dropping it hide?

    python scripts/research/weekend_rule.py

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
3. the size of the jump the spread frame cannot see: the spread move across
   every halt in units of the sigma in force, and the subset of those the
   rule-off run actually held through. That distribution is the risk being
   bought, and no backtest number reflects it;
4. what the perp leg did INSIDE each halt. The spread frame stops at the
   TAIFEX clock, but the perp does not -- ``data/bars/okx`` has every minute
   of it. Reading those raw bars turns the endpoint move into a path, and
   the path is what a margin call answers to: the leg is collateralised on
   its own account in USDT, the futures leg's offsetting gain is in another
   account, and the old two-account study found a transfer can only be
   started once a day on a weekday. The maximum adverse excursion inside the
   gap, not the move from edge to edge, is the number that decides whether
   riding through is survivable.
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
from lib.barsio import read_ohlcv  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import blocks_for, net_on, session_frame, sharpe_on, to_run  # noqa: E402

PRIMARY = "REC dev_ewm995 1.5/0.25 n2.5"
CONFIGS = {
    PRIMARY: Params(2340, 1.5, 0.25, 2.5, 0.25, sigma_kind="dev_ewm", sigma_window=995),
    "2026-09-02 sma 1.5/0.25 n2.5": Params(2340, 1.5, 0.25, 2.5, 0.25),
    "B0  w2340 1.5/0.25": Params(2340, 1.5, 0.25),
    "B1  w3120 1.5/0 n2.5/0.25": Params(3120, 1.5, 0.0, 2.5, 0.25),
}


def halt_boundaries(spec, frame, params: Params) -> pd.DataFrame:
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
    # sigma in force is the one the configuration under test actually uses,
    # so jump_sigma is comparable to that run's own entry thresholds
    sig = compute_signals(frame, spec, params)
    spread, std = sig["spread"], sig["std"]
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


def perp_path_inside(spec, halts: pd.DataFrame) -> pd.DataFrame:
    """The perp leg's worst excursion inside each halt, from the raw perp bars.

    The spread frame stops when TAIFEX stops; the perp does not. Reading
    ``spec.overseas_bars`` between the two edge timestamps gives the path the
    backtest cannot see. Two numbers per halt, because they answer different
    questions: the move in USDT is what the perp's own margin account sees
    (it is collateralised in USDT), and the move in TWD is what the strategy's
    PnL sees once the FX leg is applied.

    ``up`` / ``down`` are the extreme excursions from the last pre-halt close,
    using the bars' own highs and lows, so a spike that reverted before the
    market reopened still counts -- that is exactly what an endpoint number
    misses and a margin call does not.
    """
    perp = read_ohlcv(spec.overseas_bars, "overseas leg")
    fx = read_ohlcv(spec.fx_bars, "FX leg") if spec.fx_mode == "bars" else None
    pts = pd.DatetimeIndex(perp["timestamp"])
    rows = []
    for _, h in halts.iterrows():
        inside = perp[(pts > h.last_bar) & (pts < h.next_bar)]
        if inside.empty:
            rows.append({"last_bar": h.last_bar, "bars_inside": 0})
            continue
        base = float(perp.loc[pts <= h.last_bar, "close"].iloc[-1])
        up = (float(inside["high"].max()) / base - 1) * 100
        down = (float(inside["low"].min()) / base - 1) * 100
        row = {
            "last_bar": h.last_bar,
            "bars_inside": int(len(inside)),
            "coverage": len(inside) / max(1.0, h.gap_hours * 60),
            "perp_up_pct": up,
            "perp_down_pct": down,
            "perp_max_abs_pct": max(abs(up), abs(down)),
            "perp_endpoint_pct": (float(inside["close"].iloc[-1]) / base - 1) * 100,
        }
        if fx is not None:
            fts = pd.DatetimeIndex(fx["timestamp"])
            fx_in = fx[(fts > h.last_bar) & (fts < h.next_bar)]
            prior = fx.loc[fts <= h.last_bar, "close"]
            if not fx_in.empty and not prior.empty:
                leg = pd.Series(inside["close"].to_numpy(), index=pd.DatetimeIndex(inside["timestamp"]))
                rate = pd.Series(fx_in["close"].to_numpy(), index=pd.DatetimeIndex(fx_in["timestamp"]))
                twd = leg * rate.reindex(leg.index, method="ffill").fillna(float(prior.iloc[-1]))
                base_twd = base * float(prior.iloc[-1])
                row["legTWD_up_pct"] = (float(twd.max()) / base_twd - 1) * 100
                row["legTWD_down_pct"] = (float(twd.min()) / base_twd - 1) * 100
        rows.append(row)
    return pd.DataFrame(rows)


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

    halts = halt_boundaries(spec_on, frame, CONFIGS[PRIMARY])
    print(f"{spec_on.name}: {len(frame):,} bars, {len(halts)} halts longer than "
          f"{spec_on.halt_gap_hours:g}h in the sample; jump_sigma uses {PRIMARY}'s own sigma\n")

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

    # ---- exposure the engine prices at zero ----
    print("\n== Perp funding: hours held, and the 8-hour intervals nobody is charged for ==")
    for label in CONFIGS:
        line = []
        for rule in ("on", "off"):
            tr = runs[(label, rule)][1]
            held_h = (pd.DatetimeIndex(tr["exit_ts"]) - pd.DatetimeIndex(tr["entry_ts"])).to_series()
            hours = float(held_h.dt.total_seconds().sum() / 3600)
            line.append(f"{rule}: {hours:,.0f} position-hours ~ {hours/8:.0f} funding intervals")
        print(f"  {label:30s} {line[0]}  |  {line[1]}")
    print("  The engine charges crossing, TAIFEX fees, tax and the overseas taker fee -- and no funding at all.")
    print("  Carrying a position through a 52-hour halt adds ~6 unpriced intervals per position; the sign of")
    print("  the rate is not even settled (OKX read as income, Binance as cost, venues correlate 0.38).")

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

    print(f"\n== Halts the rule-off run actually held through ({PRIMARY}) ==")
    _, off_trades = runs[(PRIMARY, "off")]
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

    # ---- what the perp leg did INSIDE the gap, from its own bars ----
    path = perp_path_inside(spec_on, halts)
    real_path = path.merge(halts[["last_bar", "gap_hours", "data_hole"]], on="last_bar")
    real_path = real_path[~real_path.data_hole & (real_path.bars_inside > 0)]
    print("\n== The perp leg INSIDE each halt, from the raw perp bars (the spread frame cannot see this) ==")
    print(f"  {len(real_path)} of {int((~halts.data_hole).sum())} real halts have perp coverage "
          f"(median {real_path.coverage.median()*100:.0f}% of the gap's minutes)")
    print(f"  worst excursion from the last pre-halt price, |%| in USDT: median {real_path.perp_max_abs_pct.median():.2f}, "
          f"90th pct {real_path.perp_max_abs_pct.quantile(0.9):.2f}, max {real_path.perp_max_abs_pct.max():.2f}")
    print(f"  the same halts measured edge to edge only: median {real_path.perp_endpoint_pct.abs().median():.2f}, "
          f"max {real_path.perp_endpoint_pct.abs().max():.2f}"
          f"   <- endpoint understates the path by {real_path.perp_max_abs_pct.max() / max(1e-9, real_path.perp_endpoint_pct.abs().max()):.1f}x at the max")
    if held.any():
        print("\n  For the halts this rule-off run actually held through, signed by the position:")
        detail2 = []
        for _, row in d[~d.data_hole].iterrows():
            hh = halts[(halts.last_bar >= row["entry_ts"]) & (halts.next_bar <= row["exit_ts"])]
            for _, one in hh.iterrows():
                pp = path[path.last_bar == one.last_bar]
                if pp.empty or not pp.iloc[0]["bars_inside"]:
                    continue
                pp = pp.iloc[0]
                # short spread = SHORT the perp: an adverse perp move is upward
                adverse = pp["perp_up_pct"] if row["side"] == "short" else -pp["perp_down_pct"]
                detail2.append({
                    "entry_ts": row["entry_ts"], "side": row["side"], "halt": one.last_bar,
                    "gap_h": one.gap_hours, "bars_inside": int(pp["bars_inside"]),
                    "perp_up_%": pp["perp_up_pct"], "perp_down_%": pp["perp_down_pct"],
                    "adverse_%": adverse, "endpoint_%": pp["perp_endpoint_pct"],
                })
        if detail2:
            dd = pd.DataFrame(detail2)
            print(dd.round(3).to_string(index=False))
            print(f"  worst adverse excursion while stuck: {dd['adverse_%'].max():.2f}% of the perp leg's notional")
            print(f"  on a leg funded at 30% of notional (the old two-account policy), that is "
                  f"{dd['adverse_%'].max()/30*100:.1f}% of the margin posted")
    path_dir = paths.run_dir("study_weekend_rule")
    path_dir.mkdir(parents=True, exist_ok=True)
    path.to_csv(path_dir / "perp_path_inside_halts.csv", index=False)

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
