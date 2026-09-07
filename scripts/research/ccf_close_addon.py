"""ccf_umc H6: is the close-hour signal worth a second tranche?

    python scripts/research/ccf_close_addon.py

docs/ccf_session_structure_plan.md, H6 (written before the runs): a signal
in the last hour while a position of the same side is already open marks a
deviation that failed to revert intraday but has the gap ahead; adding a
tranche then earns the gap on double size. Predicts: rung fills earn at
least the first tranche's per-contract edge, and Sharpe is ahead of the
plain run in >= 7 of 12 blocks (here 14: the sample runs to September).
Falsified if the close-rung fills are net-negative.

The scaled engine's new close rung (backtest/scaled.py, Ladder.close_rung_
minutes / close_rung_z) fires the next tranche on a bar inside the last N
minutes of a session while the entry condition is still on. It is compared,
on the two base cells, against the plain run, the frozen-delta ladders never
tried on this pair, an add-on (doubled exposure) form, and one combination.
Outputs land in data/runs/study_ccf_close_addon/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params, load_spread_frame  # noqa: E402
from backtest.scaled import Ladder, run_scaled  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import session_frame, sharpe_on, to_run, trades_on  # noqa: E402

BASE_CELLS = {"B1": (1560, 1.5, 0.5), "B2": (2500, 1.0, 0.5)}
MIN_TRAIN_TRADES = 10


def months_blocks(starts: pd.DatetimeIndex, per_block: int) -> tuple[np.ndarray, list[str]]:
    key = starts.year * 12 + (starts.month - 1)
    ids = ((key - key.min()) // per_block).to_numpy()
    names = []
    for b in range(ids.max() + 1):
        sel = starts[ids == b]
        names.append(f"{sel[0].strftime('%b')}-{sel[-1].strftime('%b')}" if per_block > 1 else sel[0].strftime("%b"))
    return ids, names


def count_ahead(gaps) -> str:
    g = np.asarray(gaps, dtype=float)
    return f"{int(np.nansum(g > 0))}/{int(np.isfinite(g).sum())}"


def ladders() -> dict[str, Ladder]:
    out = {
        "plain": Ladder(),
        "split50_r0.25": Ladder((0.5, 0.5), (0.25,), (0.25,)),
        "split50_r0.5": Ladder((0.5, 0.5), (0.5,), (0.5,)),
        "split34_66_r0.25": Ladder((0.34, 0.66), (0.25,), (0.25,)),
    }
    for m in (30, 60):
        for z in (None, 1.0, 2.0):
            out[f"close{m}_z{'entry' if z is None else f'{z:g}'}"] = Ladder((0.5, 0.5), (99.0,), (99.0,), close_rung_minutes=m, close_rung_z=z)
    out["addon_close60"] = Ladder((1.0, 1.0), (99.0,), (99.0,), mode="addon", close_rung_minutes=60)
    out["split50_r0.5+close60"] = Ladder((0.5, 0.5), (0.5,), (0.5,), close_rung_minutes=60)
    return out


def main() -> int:
    pd.set_option("display.width", 300)
    spec = get_pair("ccf_umc")
    frame = load_spread_frame(paths.feature("ccf_umc", "spread_1m"), spec)
    index = pd.DatetimeIndex(frame["timestamp"])
    session_id, end_pos, starts = session_frame(spec, frame)
    month = (starts.year * 12 + starts.month - 1).to_numpy()
    months = np.unique(month)
    bi, mo = months_blocks(starts, 2), months_blocks(starts, 1)
    blocks = [(nm, np.flatnonzero(ids == b)) for ids, names in (bi, mo) for b, nm in enumerate(names)]
    out_dir = paths.run_dir("study_ccf_close_addon")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"ccf_umc: {len(frame):,} bars, {len(end_pos)} sessions; blocks: " + ", ".join(nm for nm, _ in blocks))
    summary: dict = {}

    for k, cell in BASE_CELLS.items():
        params = Params(*cell)
        runs, rows = {}, []
        for name, ladder in ladders().items():
            res = run_scaled(frame, spec, params, ladder)
            pos, fills, s = res["positions"], res["fills"], res["summary"]
            capital = spec.capital_twd * ladder.peak_exposure_multiple()
            r = to_run(params, name, res["equity"]["equity"].to_numpy(), pos["exit_ts"] if len(pos) else [], index, session_id, end_pos, capital)
            runs[name] = r
            close_fills = fills[fills["trigger"] == "close"] if len(fills) else fills
            rows.append({
                "ladder": name, "positions": s["n_positions"], "fills": s["n_fills"], "rung_fills": s.get("n_rung_fills", 0),
                "close_fills": int(len(close_fills)), "close_net": float(close_fills["net_pnl"].sum()) if len(close_fills) else 0.0,
                "close_pc": float(close_fills["net_per_contract"].median()) if len(close_fills) else np.nan,
                "close_win": float((close_fills["net_pnl"] > 0).mean()) if len(close_fills) else np.nan,
                "t1_pc": s.get("tranche1_net_per_contract_mean", np.nan), "rung_pc": s.get("rungs_net_per_contract_mean", np.nan),
                "net": s.get("net_pnl_twd", 0.0), "return": s.get("period_return", 0.0), "sharpe": s["sharpe_session"], "maxdd": s["max_drawdown"],
                "med_ticks": s.get("median_ticks", np.nan), "under1": s.get("pct_positions_under_1_tick", np.nan), "peak_x": ladder.peak_exposure_multiple(),
            })
        base = runs["plain"]
        for row in rows:
            r = runs[row["ladder"]]
            g = [sharpe_on(r, sess) - sharpe_on(base, sess) for _, sess in blocks]
            lo = [sharpe_on(r, np.flatnonzero(month != m)) - sharpe_on(base, np.flatnonzero(month != m)) for m in months]
            row.update({"gap_full": row["sharpe"] - rows[0]["sharpe"], "blocks_ahead": count_ahead(g), "min_gap": float(np.nanmin(g)), "lomo_ahead": count_ahead(lo), "lomo_min": float(np.nanmin(lo))})
        tab = pd.DataFrame(rows)
        print(f"\n== H6 on {k} (w{cell[0]} e{cell[1]:g}/x{cell[2]:g}): ladders vs plain; close_* columns describe the close-rung fills ==")
        print(tab.round(2).to_string(index=False))
        # forward-only among the ladders
        frows = []
        for i in range(2, len(months)):
            train = np.flatnonzero(month < months[i])
            test = np.flatnonzero(month == months[i])
            scores = {n: sharpe_on(r, train) for n, r in runs.items() if trades_on(r, train) >= MIN_TRAIN_TRADES}
            if not scores:
                continue  # too little history to choose on
            pick = max(scores, key=scores.get)
            frows.append({"test_month": mo[1][i], "pick": pick, "pick_train": scores[pick], "pick_test": sharpe_on(runs[pick], test), "plain_test": sharpe_on(base, test), "gap": sharpe_on(runs[pick], test) - sharpe_on(base, test)})
        fwd = pd.DataFrame(frows)
        print(f"-- forward-only selection among the ladders on {k} --")
        print(fwd.round(2).to_string(index=False))
        tab.to_csv(out_dir / f"ladders_{k}.csv", index=False)
        fwd.to_csv(out_dir / f"forward_{k}.csv", index=False)
        close_rows = tab[tab["ladder"].str.contains("close")]
        summary[k] = {
            "ladders": {r["ladder"]: {"gap_full": r["gap_full"], "blocks_ahead": r["blocks_ahead"], "lomo_ahead": r["lomo_ahead"], "close_fills": r["close_fills"], "close_net": r["close_net"]} for r in rows},
            "forward_ahead": f"{int((fwd['gap'] > 0).sum())}/{len(fwd)}",
            "H6_pass": [r["ladder"] for r in close_rows.to_dict("records")
                        if r["close_fills"] > 0 and r["close_net"] > 0 and r["close_pc"] >= r["t1_pc"] and int(r["blocks_ahead"].split("/")[0]) >= 9 and int(r["lomo_ahead"].split("/")[0]) >= 7],
        }
        print(f"H6 verdict on {k}: {summary[k]['H6_pass'] or 'no close-rung ladder passes'}")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
