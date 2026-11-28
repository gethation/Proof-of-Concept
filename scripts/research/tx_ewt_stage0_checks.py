"""Checks on the stage-0 toy trades of the TX-vs-EWT study before stage 1.

The toy measures gross capture on the spread's price series. Three things in
that series are not money a real position earns, so their share of the gross
is measured here:

- the TX front-month roll: the continuous series jumps by the calendar
  spread on the third Wednesday, which a position rolled at the calendar
  spread does not capture;
- EWT ex-dividend gaps: the IBKR TRADES bars are unadjusted, and a short EWT
  position pays the dividend it appears to gain;
- the USDTWD term: in the project's notional-FX book the trade is FX-neutral,
  so the part of the spread's move that came from the FX quote is not PnL.

    python scripts/research/tx_ewt_stage0_checks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tx_ewt_stage0 as st  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402


def main() -> int:
    frames = st.build_frames()
    base = frames["_base"]
    tx = st.read_bars(st.TX_BARS, "trade_count")
    raw = pd.read_csv(st.TX_BARS, usecols=["timestamp", "contract_month"])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    cm = raw.set_index("timestamp")["contract_month"]
    cm = cm[~cm.index.duplicated()]
    base = base.join(cm.rename("tx_month"), how="left")
    base["tx_month"] = base.groupby("session")["tx_month"].ffill()

    betas = pd.read_csv(st.OUT / "stage0_betas.csv", index_col=0)
    betas.index = pd.to_datetime(betas.index).date

    trades = pd.read_csv(st.OUT / "stage0_trades.csv")
    for c in ("signal_ts", "entry_ts", "exit_ts"):
        trades[c] = pd.to_datetime(trades[c], utc=True).dt.tz_convert(TAIPEI_TZ)
    trades = trades[trades["cell"].str.startswith(("S1", "S2"))].copy()

    def at(ts: pd.Series, col: str) -> np.ndarray:
        return base[col].reindex(pd.DatetimeIndex(ts)).to_numpy()

    l_tx_in, l_tx_out = np.log(at(trades["entry_ts"], "tx")), np.log(at(trades["exit_ts"], "tx"))
    l_ewt_in, l_ewt_out = np.log(at(trades["entry_ts"], "close")), np.log(at(trades["exit_ts"], "close"))
    l_fx_in, l_fx_out = np.log(at(trades["entry_ts"], "fx")), np.log(at(trades["exit_ts"], "fx"))
    l_q_in, l_q_out = np.log(at(trades["entry_ts"], "qff")), np.log(at(trades["exit_ts"], "qff"))
    side = trades["side"].to_numpy()
    is_s2 = trades["cell"].str.startswith("S2").to_numpy()
    sess = trades["signal_ts"].dt.tz_convert(st.NY).dt.date
    b1 = np.where(is_s2, sess.map(betas["b_tx"]).to_numpy(dtype=float), 1.0)
    b2 = np.where(is_s2, sess.map(betas["b_qff"]).to_numpy(dtype=float), 0.0)
    d_tx, d_ewt, d_fx, d_q = l_tx_out - l_tx_in, l_ewt_out - l_ewt_in, l_fx_out - l_fx_in, l_q_out - l_q_in
    # gross = side * (s_in - s_out) = -side * ds.
    # S1: s = l_tx - l_ewt_usd - l_fx.  S2: s = l_ewt_usd + l_fx - b1 l_tx - b2 l_qff.
    sign = np.where(is_s2, -1.0, 1.0)
    trades["g_tx"] = -side * sign * b1 * d_tx * 1e4
    trades["g_ewt"] = side * sign * d_ewt * 1e4
    trades["g_fx"] = side * sign * d_fx * 1e4
    trades["g_qff"] = np.where(is_s2, side * b2 * d_q * 1e4, 0.0)
    trades["g_check"] = trades[["g_tx", "g_ewt", "g_fx", "g_qff"]].sum(axis=1) - trades["gross_bps"]
    trades["roll"] = at(trades["entry_ts"], "tx_month") != at(trades["exit_ts"], "tx_month")

    # EWT ex-dividend: the overnight EWT gap that TX does not share.
    first = base.groupby("session").head(1)
    last = base.groupby("session").tail(1)
    gap = pd.DataFrame({
        "ewt_gap_bps": (np.log(first["close"].to_numpy()[1:]) - np.log(last["close"].to_numpy()[:-1])) * 1e4,
        "tx_gap_bps": (np.log(first["tx"].to_numpy()[1:]) - np.log(last["tx"].to_numpy()[:-1])) * 1e4,
        "fx_gap_bps": (np.log(first["fx"].to_numpy()[1:]) - np.log(last["fx"].to_numpy()[:-1])) * 1e4,
        "tx_month_change": first["tx_month"].to_numpy()[1:] != last["tx_month"].to_numpy()[:-1],
    }, index=first.index[1:])
    gap["s1_gap_bps"] = gap["tx_gap_bps"] - gap["ewt_gap_bps"] - gap["fx_gap_bps"]
    print("largest overnight S1 gaps (session open vs previous close), bps")
    print(gap.reindex(gap["s1_gap_bps"].abs().sort_values(ascending=False).index).head(12).round(1).to_string())
    big = gap.index[(gap["s1_gap_bps"].abs() > 60) & ~gap["tx_month_change"]]
    print(f"\nnon-roll overnight S1 gaps beyond 60 bps: {len(big)}: {[str(t.date()) for t in big]}")

    in_gap = np.zeros(len(trades), dtype=bool)
    for t in big:
        in_gap |= ((trades["entry_ts"] < t) & (trades["exit_ts"] >= t)).to_numpy()
    trades["big_gap"] = in_gap
    # What a real FX-neutral position earns: the toy's gross less the FX term,
    # and nothing on trades held across a TX roll (the series' jump is the
    # calendar spread, not PnL; their genuine part is dropped with it).
    trades["net_real"] = np.where(trades["roll"], 0.0, trades["gross_bps"] - trades["g_fx"]) - trades["rt_cost_bps"]
    trades["month"] = trades["entry_ts"].dt.strftime("%m")

    print(f"\ncomponent check (max |sum - gross|): {trades['g_check'].abs().max():.4f} bps")
    rows = []
    for cell, g in trades.groupby("cell", sort=False):
        if not cell.endswith(("_d0", "_d1", "_d5")):
            continue
        cost = g["rt_cost_bps"]
        nr = g["net_real"]
        ex_nov = g.loc[g["month"] != "11", "net_real"]
        monthly = g.groupby("month")["net_real"].sum()
        rows.append({
            "cell": cell, "trades": len(g), "gross": g["gross_bps"].mean(),
            "g_fx": g["g_fx"].mean(), "net_toy": (g["gross_bps"] - cost).mean(),
            "roll_trades": int(g["roll"].sum()), "roll_gross_sum": g.loc[g["roll"], "gross_bps"].sum(),
            "net_real": nr.mean(), "net_real_sd": nr.std(), "t": nr.mean() / nr.std() * np.sqrt(len(nr)),
            "net_real_sum": nr.sum(), "nov_share": g.loc[g["month"] == "11", "net_real"].sum() / nr.sum(),
            "ex_nov_mean": ex_nov.mean(), "ex_nov_t": ex_nov.mean() / ex_nov.std() * np.sqrt(len(ex_nov)),
            "pos_months": int((monthly > 0).sum()), "months": len(monthly),
            "big_gap_trades": int(g["big_gap"].sum()), "big_gap_net_sum": g.loc[g["big_gap"], "net_real"].sum(),
        })
    out = pd.DataFrame(rows)
    with pd.option_context("display.width", 260, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print("\nper trade, bps of notional; net_real = toy gross - FX term - roll trades' gross - cost")
        print(out.to_string(index=False))
        for k in ("d0", "d5"):
            pv = trades[trades["cell"].str.endswith(k)].pivot_table(index="cell", columns="month", values="net_real", aggfunc="sum")
            print(f"\nmonthly net_real sum, {k}")
            print(pv.round(0).to_string())
    out.to_csv(st.OUT / "stage0_checks.csv", index=False)
    trades.to_csv(st.OUT / "stage0_checks_trades.csv", index=False)

    fx = base["fx"]
    changes = (fx.groupby(base["session"]).diff().fillna(0) != 0).groupby(base["session"]).mean()
    print(f"\nFX quote changes per US-session minute: median share {changes.median():.2f}; "
          f"sd of 1m log changes: FX {np.log(fx).diff().std() * 1e4:.2f} bps, EWT {np.log(base['close']).diff().std() * 1e4:.2f}, "
          f"TX {np.log(base['tx']).diff().std() * 1e4:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
