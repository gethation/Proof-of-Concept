"""The preregistered grid of docs/tmf_ewtperp_plan.md, run through the engine.

    python scripts/research/tmf_ewtperp_grid.py

18 cells (window 300/1000/2000 x entry 1.5/2.0/2.5 x exit 0.0/0.5), funding
always charged. Each cell runs at the engine's fills and with both legs filled
at their last price 1 and 5 minutes after the engine's fill bar (signals,
exits and costs unchanged; the umc_perp_grid_check method). Cost
sensitivities (perp crossing x0.5 / x1.5, perp fee 2 bps, TMF fee NT$88, MEXC's book and fee) run
at the engine's fills and at +5. Writes data/runs/study_tmf_ewtperp/.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402

OUT = paths.RUNS / "study_tmf_ewtperp"
WINDOWS = (300, 1000, 2000)
ENTRIES = (1.5, 2.0, 2.5)
EXITS = (0.0, 0.5)
DELAYS = (0, 1, 5)


def delayed(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """Fill prices = each leg's last price k minutes after the engine's fill bar opens."""
    if k == 0:
        return frame
    f = frame.copy()
    for col, src in (("tw_open", "tw_close_filled"), ("overseas_open", "overseas_close"), ("fx_open", "fx_close")):
        f[col] = frame[src].shift(-(k - 1)).ffill().to_numpy()
    return f


def row(summary: dict, trades: pd.DataFrame) -> dict:
    keys = ("n_trades", "net_pnl_twd", "gross_pnl_twd", "total_costs_twd", "funding_twd", "period_return",
            "sharpe_session", "max_drawdown", "win_rate", "pct_trades_under_1_tick", "median_ticks")
    out = {k: summary.get(k, 0.0 if k in ("n_trades", "net_pnl_twd") else np.nan) for k in keys}
    if len(trades):
        hold = (trades["exit_ts"] - trades["entry_ts"]).dt.total_seconds() / 3600
        out["hold_h_median"] = float(hold.median())
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = get_pair("tmf_ewtperp")
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    print(f"frame {len(frame):,} bars {frame['timestamp'].iloc[0]} .. {frame['timestamp'].iloc[-1]}; "
          f"TMF native {1 - frame['tw_was_filled'].mean():.1%}", flush=True)
    frames = {k: delayed(frame, k) for k in DELAYS}
    variants = {
        "base": (spec, 1.0),
        "disp_x0.5": (spec, 0.5),
        "disp_x1.5": (spec, 1.5),
        "perp_fee_2bps": (replace(spec, overseas_fee_bps=2.0), 1.0),
        "tmf_fee_88": (replace(spec, taifex_fee_twd=88.0), 1.0),
        "mexc_cost": (replace(spec, overseas_fee_bps=2.0), 0.34),
    }
    rows, monthly = [], []
    for w in WINDOWS:
        for e in ENTRIES:
            for x in EXITS:
                cell = f"w{w}_e{e:g}_x{x:g}"
                for vname, (vspec, scale) in variants.items():
                    for k in DELAYS:
                        if vname != "base" and k == 1:
                            continue
                        p = Params(w, e, x, funding=True, displacement_scale=scale)
                        r = run_backtest(frames[k], vspec, p)
                        t = r["trades"]
                        rows.append({"cell": cell, "window": w, "entry_z": e, "exit_z": x, "variant": vname,
                                     "fill": f"+{k}m" if k else "engine", **row(r["summary"], t)})
                        if vname == "base" and len(t):
                            m = t.groupby(t["exit_ts"].dt.strftime("%Y-%m"))["net_pnl"].sum()
                            monthly.append({"cell": cell, "fill": f"+{k}m" if k else "engine", **m.to_dict()})
                print(f"  {cell}: engine {rows[-13]['net_pnl_twd']:,.0f} / +5m "
                      f"{[r for r in rows if r['cell'] == cell and r['variant'] == 'base' and r['fill'] == '+5m'][0]['net_pnl_twd']:,.0f}",
                      flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "grid.csv", index=False)
    mon = pd.DataFrame(monthly).fillna(0.0)
    mon.to_csv(OUT / "monthly.csv", index=False)

    base = res[res["variant"] == "base"]
    piv = base.pivot_table(index="cell", columns="fill", values="net_pnl_twd")[["engine", "+1m", "+5m"]]
    ret = base.pivot_table(index="cell", columns="fill", values="period_return")[["engine", "+1m", "+5m"]] * 100
    shp = base.pivot_table(index="cell", columns="fill", values="sharpe_session")[["engine", "+5m"]]
    n = base.pivot_table(index="cell", columns="fill", values="n_trades")[["engine"]]
    table = pd.concat({"net": piv.round(0), "return_%": ret.round(2), "sharpe": shp.round(2), "trades": n}, axis=1)
    table = table.sort_values(("net", "+5m"), ascending=False)
    sens = res[res["variant"] != "base"].pivot_table(index="cell", columns=["variant", "fill"], values="net_pnl_twd").round(0)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        text = ["base cost, funding charged (TWD; return on 900k capital)", table.to_string(),
                "\ncost sensitivity, net TWD", sens.reindex(table.index).to_string(),
                "\nmonthly net (TWD), base cost", mon.set_index(["cell", "fill"]).round(0).reindex(
                    [(c, f) for c in table.index[:6] for f in ("engine", "+5m")]).to_string()]
    alive = bool((piv["+5m"] > 0).any())
    text.append(f"\nkill rule: any cell positive at +5m with base cost -> {alive} "
                f"({int((piv['+5m'] > 0).sum())} of {len(piv)} cells)")
    (OUT / "report.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
