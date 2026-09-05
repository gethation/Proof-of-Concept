"""What perpetual funding does to this strategy, and whether it changes the weekend rule.

    python scripts/research/funding_study.py --pair qff_tsm
    python scripts/research/funding_study.py --pair qff_tsm_binance

Three questions, in the order they have to be answered.

**1. Is funding structurally favourable?** The strategy shorts the perp when
the spread is high -- the perp rich against the futures leg -- and funding is
driven by the perp's premium to its own index. If the two line up, short-perp
positions systematically receive and the cost is really an income. If they do
not, funding is noise with a mean. Measured as the correlation between the
settlement rate and the position's sign, and as the split of paid against
received.

**2. Does it concentrate in the halt?** The reason this study exists: if
funding spikes while TAIFEX is shut, then holding through a weekend -- which
is what dropping the halt rule does -- costs more than the rule-off backtest
showed. The claim is tested on the rate series itself (every settlement,
independent of any trade) and then on the trades.

**3. Does it change a decision?** A 2x2 of halt rule on/off against funding
on/off, per block as well as whole-sample, because a mean effect of a few
hundred TWD on a 277k net can still move a Sharpe that the walk-forward
showed to be fragile.

Reliability is the point throughout: every number here is reported with the
count behind it, tails separately from means, and per block -- the
whole-sample figure alone has already misled this project once.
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
    audit_trades,
    build_masks,
    load_funding,
    load_spread_frame,
    run_backtest,
)
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import blocks_for, net_on, session_frame, sharpe_on, to_run  # noqa: E402

# The frozen configuration (README): the original single-threshold pair plus
# a higher night entry, the only rule that held its direction out of sample.
FROZEN = Params(2340, 1.5, 0.25, 2.5, 0.25)
HALT_START_MINUTE = 5 * 60  # Saturday 05:00 Taipei
DAY_OPEN_MINUTE = 8 * 60 + 45  # Monday 08:45 Taipei


def in_taifex_halt(stamps: pd.DatetimeIndex) -> np.ndarray:
    """Inside the weekend halt: Saturday 05:00 Taipei to Monday 08:45."""
    wd = np.asarray(stamps.weekday)
    minute = np.asarray(stamps.hour) * 60 + np.asarray(stamps.minute)
    return (
        ((wd == 5) & (minute >= HALT_START_MINUTE))
        | (wd == 6)
        | ((wd == 0) & (minute < DAY_OPEN_MINUTE))
    )


def describe(label: str, rates: pd.Series) -> dict:
    bps = rates * 1e4
    return {
        "group": label,
        "n": len(bps),
        "mean_bps": bps.mean(),
        "median_bps": bps.median(),
        "min_bps": bps.min(),
        "max_bps": bps.max(),
        "zero": (bps == 0).mean(),
        "sum_bps": bps.sum(),
    }


def rate_series_study(spec) -> pd.DataFrame:
    """Question 2 on the rate series alone -- no trades, no selection."""
    table = pd.read_csv(spec.funding_bars)
    stamps = pd.DatetimeIndex(
        pd.to_datetime(table["timestamp"], utc=True, format="mixed")
    ).tz_convert("Asia/Taipei")
    rate = pd.to_numeric(table["funding_rate"])
    halt = in_taifex_halt(stamps)
    rows = [describe("inside TAIFEX halt", rate[halt]), describe("market open", rate[~halt])]
    out = pd.DataFrame(rows)
    # Per weekend, so the number is the one a held position actually meets.
    weekend = pd.Series(rate[halt].to_numpy(), index=stamps[halt].tz_localize(None).to_period("W"))
    per_weekend = weekend.groupby(level=0).sum() * 1e4
    out.attrs["per_weekend"] = per_weekend
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", default="qff_tsm")
    ap.add_argument("--scheme", choices=["three", "monthly"], default="three")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)

    spec_on = get_pair(args.pair)
    if spec_on.funding_bars is None:
        raise SystemExit(f"{args.pair} declares no funding series")
    spec_off = replace(spec_on, weekend_force_close=False)
    frame = load_spread_frame(paths.feature(spec_on.name, "spread_1m"), spec_on)
    index = pd.DatetimeIndex(frame["timestamp"])
    session_id, end_pos, starts = session_frame(spec_on, frame)
    capital = spec_on.capital_twd

    info = load_funding(spec_on, index)
    print(f"=== {args.pair}: {len(frame):,} bars {index[0]:%Y-%m-%d}..{index[-1]:%Y-%m-%d} ===")
    print(f"funding series {spec_on.funding_bars.name}: {info['settlements']:,} settlements "
          f"{info['first']:%Y-%m-%d}..{info['last']:%Y-%m-%d}, {info['booked']:,} land on a bar")
    covered = int(info["count"].sum())
    span_stamps = ((index[-1] - index[0]).total_seconds() // (8 * 3600))
    print(f"COVERAGE CAVEAT: {covered:,} settlements inside the sample against ~{span_stamps:,.0f} "
          f"eight-hour stamps the span implies ({covered / span_stamps:.0%}); the rest are "
          "charged as zero and cannot be backfilled")

    print("\n== Q2 on the rate series alone: does funding concentrate in the halt? ==")
    rates = rate_series_study(spec_on)
    print(rates.round(3).to_string(index=False))
    pw = rates.attrs["per_weekend"]
    print(f"  per weekend summed: n={len(pw)}, mean {pw.mean():+.2f} bps, median {pw.median():+.2f}, "
          f"min {pw.min():+.2f}, max {pw.max():+.2f}")
    print(f"  at 1M TWD a leg that is: mean {1e6 * pw.mean() / 1e4:+,.0f} TWD, "
          f"worst {1e6 * pw.abs().max() / 1e4:,.0f} TWD in absolute terms")

    # ---- the 2x2, whole sample and per block ----
    runs, rows = {}, []
    for rule, spec in (("halt rule on", spec_on), ("halt rule off", spec_off)):
        for fund in (False, True):
            params = replace(FROZEN, funding=fund)
            out = run_backtest(frame, spec, params)
            audit_trades(frame, spec, out["trades"])
            t, s = out["trades"], out["summary"]
            key = (rule, fund)
            runs[key] = to_run(params, str(key), out["equity"]["equity"].to_numpy(), t["exit_ts"], index, session_id, end_pos, capital)
            rows.append({
                "rule": rule,
                "funding": fund,
                "trades": s["n_trades"],
                "net": s.get("net_pnl_twd", 0.0),
                "sharpe": s["sharpe_session"],
                "maxdd": s["max_drawdown"],
                "win": s.get("win_rate", np.nan),
                "funding_twd": s.get("funding_twd", 0.0),
                "settlements": s.get("funding_settlements", 0),
                "paid": s.get("funding_paid_twd", 0.0),
                "received": s.get("funding_received_twd", 0.0),
            })
    table = pd.DataFrame(rows)
    print("\n== Q3: halt rule x funding, whole sample ==")
    print(table.round(3).to_string(index=False))
    base = table[(table.rule == "halt rule on") & (~table.funding)].iloc[0]
    off_f = table[(table.rule == "halt rule off") & (table.funding)].iloc[0]
    print(f"  dropping the rule, funding charged: net {base.net:,.0f} -> {off_f.net:,.0f} "
          f"({off_f.net - base.net:+,.0f}), sharpe {base.sharpe:.2f} -> {off_f.sharpe:.2f}")
    on_f = table[(table.rule == "halt rule on") & (table.funding)].iloc[0]
    off_n = table[(table.rule == "halt rule off") & (~table.funding)].iloc[0]
    print(f"  of which funding accounts for: {off_f.net - off_n.net:+,.0f} with the rule off, "
          f"{on_f.net - base.net:+,.0f} with it on")

    for scheme in ("three", "monthly"):
        ids, names = blocks_for(scheme, starts)
        print(f"\n== Q3 per block ({scheme}): sharpe, rule off minus rule on, each at funding on/off ==")
        out_rows = []
        for b, nm in enumerate(names):
            t = np.flatnonzero(ids == b)
            row = {"block": nm}
            for fund in (False, True):
                a = sharpe_on(runs[("halt rule on", fund)], t)
                z = sharpe_on(runs[("halt rule off", fund)], t)
                row[f"funding={fund}"] = f"{a:5.2f} -> {z:5.2f} ({z - a:+.2f})"
            row["funding cost of the rule-off run"] = (
                f"{net_on(runs[('halt rule off', True)], t) - net_on(runs[('halt rule off', False)], t):+,.0f}"
            )
            out_rows.append(row)
        print(pd.DataFrame(out_rows).to_string(index=False))

    # ---- Q1: is funding favourable, given the side the strategy takes? ----
    print("\n== Q1: funding against position side, on the rule-off run (most exposure) ==")
    out = run_backtest(frame, spec_off, replace(FROZEN, funding=True))
    t = out["trades"]
    t = t[t["funding_settlements"] > 0]
    perp_side = np.where(t["side"] == "short", "short perp", "long perp")
    g = t.assign(perp_side=perp_side).groupby("perp_side").agg(
        trades=("funding_twd", "size"),
        settlements=("funding_settlements", "sum"),
        funding_twd=("funding_twd", "sum"),
        mean_per_trade=("funding_twd", "mean"),
        worst=("funding_twd", "max"),
        best=("funding_twd", "min"),
    )
    print(g.round(1).to_string())
    paid = float(t.loc[t.funding_twd > 0, "funding_twd"].sum())
    recv = float(-t.loc[t.funding_twd < 0, "funding_twd"].sum())
    print(f"  paid {paid:,.0f} / received {recv:,.0f} -> net {paid - recv:+,.0f} TWD over "
          f"{int(t.funding_settlements.sum())} settlements on {len(t)} trades")
    print(f"  share of trades where funding was an income: {(t.funding_twd < 0).mean():.0%}")
    print(f"  funding as a share of the trade's own gross: median "
          f"{(t.funding_twd.abs() / t.gross_pnl.abs()).median():.2%}, "
          f"90th pct {(t.funding_twd.abs() / t.gross_pnl.abs()).quantile(0.9):.2%}")
    biggest = t.reindex(t.funding_twd.abs().sort_values(ascending=False).index).head(5)
    print("  five largest funding charges (sign: + paid, - received):")
    print(biggest[["entry_ts", "exit_ts", "side", "funding_settlements", "funding_twd", "net_pnl"]]
          .to_string(index=False))

    out_dir = paths.run_dir(f"study_funding_{args.pair}")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "two_by_two.csv", index=False)
    rates.to_csv(out_dir / "rate_by_halt.csv", index=False)
    g.to_csv(out_dir / "by_side.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "pair": args.pair,
                "settlements_in_sample": covered,
                "coverage_share": covered / span_stamps,
                "net_funding_frozen_rule_on": float(on_f.net - base.net),
                "net_funding_frozen_rule_off": float(off_f.net - off_n.net),
                "caveat": "settlements missing from the venue's horizon are charged as zero",
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
