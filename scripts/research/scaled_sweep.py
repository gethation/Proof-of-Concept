"""Compare scaled-entry ladders against the plain engine on the same thresholds.

    python scripts/research/scaled_sweep.py --window 3120 --entry-z 1.5 --exit-z 0 \
        --night-entry-z 2.5 --night-exit-z 0.25 --tag round1 \
        --config "split50=split:0.5,0.5:0.5:0.5" \
        --config "split75=split:0.75,0.25:0.5:0.5"

Each --config is LABEL=MODE:WEIGHTS:DAY_RUNGS:NIGHT_RUNGS (rung lists may be
empty or "none"). Every run first passes the equivalence gate (no-rung run
bit-identical to engine.py on the real frame). The table carries, per ladder:
Sharpe on session returns, max drawdown, net, positions and fills, how often
a rung filled, and two consistency views -- months in which the ladder is
ahead of the plain run, and the first-70% / last-30% split of the equity
curve (a time split of one run, not a re-fit).

A reference row runs the repo's original single-threshold best
(w2340 e1.5/x0.25, all sessions, plain) so every round is also read against
the pre-session-threshold baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params, load_spread_frame  # noqa: E402
from backtest.scaled import Ladder, gate_against_engine, parse_floats, run_scaled, session_sharpe  # noqa: E402
from backtest.engine import build_masks  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import format_taipei  # noqa: E402

REFERENCE = ("B0 plain w2340 e1.5/x0.25", Params(2340, 1.5, 0.25))


def parse_config(text: str) -> tuple[str, Ladder]:
    """LABEL=MODE:WEIGHTS:DAY_RUNGS:NIGHT_RUNGS[:TIME_FALLBACK_MINUTES]"""
    label, spec = text.split("=", 1)
    mode, weights, day, night, time = (spec.split(":") + ["", "", "", ""])[:5]
    fallback = float(time) if time.strip() else None
    return label.strip(), Ladder(
        parse_floats(weights), parse_floats(day), parse_floats(night), mode.strip() or "split", fallback
    )


def monthly_net(positions: pd.DataFrame) -> pd.Series:
    if positions.empty:
        return pd.Series(dtype=float)
    month = pd.DatetimeIndex(positions["exit_ts"]).strftime("%Y-%m")
    return positions.groupby(month)["net_pnl"].sum()


def split_stats(equity: np.ndarray, session_id: np.ndarray, frac: float = 0.7) -> dict:
    cut = int(len(equity) * frac)
    return {
        "net_first70": float(equity[cut - 1] - equity[0]),
        "net_last30": float(equity[-1] - equity[cut - 1]),
        "sharpe_first70": session_sharpe(equity[:cut], session_id[:cut]),
        "sharpe_last30": session_sharpe(equity[cut:], session_id[cut:]),
    }


def row_from(label: str, params: Params, ladder: Ladder, out: dict, session_id: np.ndarray, capital: float) -> dict:
    s = out["summary"]
    eq = out["equity"]["equity"].to_numpy()
    row = {
        "label": label,
        "window": params.window,
        "thresholds": (
            f"d{params.entry_z:g}/{params.exit_z:g}"
            + (f" n{params.night_entry_z:g}/{params.night_exit_z:g}" if params.session_specific else "")
        ),
        "ladder": ladder.label(),
        "peak_x": ladder.peak_exposure_multiple(),
        "positions": s["n_positions"],
        "fills": s["n_fills"],
        "rung_share": s.get("rung_fill_share", 0.0),
        "deployed": s.get("deployed_share_mean", 1.0),
        "net": s.get("net_pnl_twd", 0.0),
        "t1_net": s.get("tranche1_net_twd", s.get("net_pnl_twd", 0.0)),
        "rungs_net": s.get("rungs_net_twd", 0.0),
        "rung_pc": s.get("rungs_net_per_contract_mean", float("nan")),
        "t1_pc": s.get("tranche1_net_per_contract_mean", float("nan")),
        "return": s.get("period_return", 0.0),
        "sharpe": s["sharpe_session"],
        "maxdd": s["max_drawdown"],
        "win": s.get("win_rate", float("nan")),
        "med_ticks": s.get("median_ticks", float("nan")),
        "late_rungs": s.get("rung_fills_after_exit_signal", 0),
        "time_rungs": s.get("n_time_rung_fills", 0),
    }
    row.update(split_stats(eq, session_id))
    return row


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pair", default="qff_tsm")
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--entry-z", type=float, required=True)
    p.add_argument("--exit-z", type=float, required=True)
    p.add_argument("--night-entry-z", type=float, default=None)
    p.add_argument("--night-exit-z", type=float, default=None)
    p.add_argument("--config", action="append", default=[], help="LABEL=MODE:WEIGHTS:DAY_RUNGS:NIGHT_RUNGS[:TIME_MIN]")
    p.add_argument("--no-reference", action="store_true")
    p.add_argument(
        "--leg-notional-twd",
        type=float,
        default=None,
        help="Override the per-leg notional (capital scales with it): a realism check at fewer contracts.",
    )
    p.add_argument("--tag", required=True)
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    spec = get_pair(args.pair)
    if args.leg_notional_twd:
        from dataclasses import replace

        spec = replace(spec, leg_notional_twd=args.leg_notional_twd, capital_twd=2 * args.leg_notional_twd)
        print(f"leg notional override: {args.leg_notional_twd:,.0f} TWD/leg, capital {spec.capital_twd:,.0f}")
    params = Params(args.window, args.entry_z, args.exit_z, args.night_entry_z, args.night_exit_z)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    index = pd.DatetimeIndex(frame["timestamp"])
    session_id = build_masks(spec, index)[0]

    gate = gate_against_engine(frame, spec, params)
    if not gate["passed"]:
        raise SystemExit(f"EQUIVALENCE GATE FAILED: {gate['problems']}")
    print(f"equivalence gate: PASS ({gate['n_trades']} trades identical to engine.py)\n")

    runs: list[tuple[str, Params, Ladder]] = []
    if not args.no_reference:
        runs.append((REFERENCE[0], REFERENCE[1], Ladder()))
    runs.append(("B1 plain, same thresholds", params, Ladder()))
    for text in args.config:
        label, ladder = parse_config(text)
        runs.append((label, params, ladder))

    out_dir = paths.run_dir(f"study_scaled_{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, months = [], {}
    for label, p, ladder in runs:
        out = run_scaled(frame, spec, p, ladder)
        capital = spec.capital_twd * ladder.peak_exposure_multiple()
        rows.append(row_from(label, p, ladder, out, session_id, capital))
        months[label] = monthly_net(out["positions"])
        sub = out_dir / label.replace(" ", "_").replace("/", "-").replace(",", "_")
        sub.mkdir(exist_ok=True)
        for name, df in (("positions", out["positions"]), ("fills", out["fills"])):
            disk = df.copy()
            for col in disk.columns:
                if col.endswith("_ts") and not disk.empty:
                    disk[col] = format_taipei(pd.to_datetime(disk[col]))
            disk.to_csv(sub / f"{name}.csv", index=False)
        eq = out["equity"].copy()
        eq["timestamp"] = format_taipei(eq["timestamp"])
        eq.to_csv(sub / "equity.csv", index=False)
        (sub / "summary.json").write_text(json.dumps(out["summary"], indent=2, default=str), encoding="utf-8")

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    cols = [
        "label", "ladder", "peak_x", "positions", "fills", "rung_share", "deployed", "net", "t1_net",
        "rungs_net", "t1_pc", "rung_pc", "return", "sharpe", "maxdd", "win", "med_ticks", "late_rungs",
        "time_rungs",
    ]
    print(f"== {spec.name} {rows[-1]['thresholds']} w{args.window}: ladders vs plain ==")
    print(table[cols].round(3).to_string(index=False))
    print("\n== time split of the same run: first 70% / last 30% of bars ==")
    print(table[["label", "net_first70", "sharpe_first70", "net_last30", "sharpe_last30"]].round(3).to_string(index=False))

    month_table = pd.DataFrame(months).fillna(0.0)
    base_label = "B1 plain, same thresholds"
    print("\n== monthly net by ladder (months ahead of B1 in the last row) ==")
    print(month_table.round(0).to_string())
    ahead = {c: int((month_table[c] > month_table[base_label]).sum()) for c in month_table.columns if c != base_label}
    print("ahead of B1:", ahead, f"of {len(month_table)} months")

    table.to_csv(out_dir / "grid.csv", index=False)
    month_table.to_csv(out_dir / "monthly.csv")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
