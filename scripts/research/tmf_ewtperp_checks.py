"""Where tmf_ewtperp's profit comes from, and whether a month-by-month choice keeps it.

    python scripts/research/tmf_ewtperp_checks.py

1. Holding pattern: trades that stay inside one TAIFEX session against trades
   held across the 05:00-08:45 or 13:45-17:25 gap (the perp keeps trading
   while TMF is shut, so the next open can snap the spread back).
2. Stale perp fills: the perp has no trade in about a third of minutes, and a
   kline's open then is the last trade, not a quote. Trades are split by
   whether every perp fill sat on a minute with a Binance trade.
3. Walk-forward and leave-one-month-out on +5 minute fills: each month's cell
   is chosen on other months' +5 minute net only, from the 18 preregistered
   cells, and judged on that month.

Writes data/runs/study_tmf_ewtperp/checks.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402
from tmf_ewtperp_grid import DELAYS, ENTRIES, EXITS, OUT, WINDOWS, delayed  # noqa: E402

TOP = ((2000, 1.5, 0.5), (2000, 2.0, 0.5), (2000, 2.5, 0.5), (1000, 2.5, 0.5))


def pattern(t: pd.DataFrame) -> pd.Series:
    def sess(ts: pd.Series) -> pd.Series:
        m = ts.dt.hour * 60 + ts.dt.minute
        day = (m >= 525) & (m <= 825)
        start = ts.dt.normalize() - pd.to_timedelta(np.where(m <= 300, 1, 0), unit="D")
        return start.dt.strftime("%Y-%m-%d") + np.where(day, "D", "N")
    se, sx = sess(t["entry_ts"]), sess(t["exit_ts"])
    xm = t["exit_ts"].dt.hour * 60 + t["exit_ts"].dt.minute
    across = np.where(xm.between(525, 825), "across 05:00-08:45", "across 13:45-17:25")
    return pd.Series(np.where(se == sx, "one session", across), index=t.index)


def main() -> int:
    spec = get_pair("tmf_ewtperp")
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    frames = {k: delayed(frame, k) for k in DELAYS}
    perp = pd.read_csv(spec.overseas_bars, usecols=["timestamp", "volume"])
    perp["timestamp"] = pd.to_datetime(perp["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    traded = perp.set_index("timestamp")["volume"] > 0
    lines = []

    def emit(title, obj):
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    rows, stale_rows = [], []
    for w, e, x in TOP:
        cell = f"w{w}_e{e:g}_x{x:g}"
        for k in (0, 5):
            t = run_backtest(frames[k], spec, Params(w, e, x, funding=True))["trades"].copy()
            t["pattern"] = pattern(t)
            g = t.groupby("pattern")["net_pnl"].agg(["size", "sum", "mean"])
            g["share_%"] = g["sum"] / t["net_pnl"].sum() * 100
            g.insert(0, "fill", "+5m" if k else "engine")
            g.insert(0, "cell", cell)
            rows.append(g)
            # the minute whose price each perp fill used
            lag = pd.Timedelta(minutes=max(k - 1, 0))
            ok_in = traded.reindex(t["entry_ts"] + lag).fillna(False).to_numpy()
            ok_out = traded.reindex(t["exit_ts"] + lag).fillna(False).to_numpy()
            both = ok_in & ok_out
            stale_rows.append({"cell": cell, "fill": "+5m" if k else "engine", "trades": len(t),
                               "both_fills_traded": int(both.sum()), "net_both_traded": t.loc[both, "net_pnl"].sum(),
                               "net_mean_both": t.loc[both, "net_pnl"].mean(),
                               "net_mean_stale": t.loc[~both, "net_pnl"].mean(),
                               "net_total": t["net_pnl"].sum()})
    emit("net PnL (TWD) by holding pattern", pd.concat(rows).round(0))
    emit("perp fills on minutes with a Binance trade vs a stale last price (TWD)", pd.DataFrame(stale_rows).round(0))

    # monthly +5m net of every cell
    per = {}
    for w in WINDOWS:
        for e in ENTRIES:
            for x in EXITS:
                t = run_backtest(frames[5], spec, Params(w, e, x, funding=True))["trades"]
                per[f"w{w}_e{e:g}_x{x:g}"] = t.groupby(t["exit_ts"].dt.strftime("%Y-%m"))["net_pnl"].sum()
    m = pd.DataFrame(per).T.fillna(0.0)
    months = list(m.columns)
    wf, lomo = [], []
    for i, mo in enumerate(months):
        if i > 0:
            pick = m[months[:i]].sum(axis=1).idxmax()
            wf.append({"month": mo, "picked_on_earlier": pick, "net_+5m": m.loc[pick, mo],
                       "grid_median": m[mo].median(), "grid_best": m[mo].max()})
        others = [c for c in months if c != mo]
        pick = m[others].sum(axis=1).idxmax()
        lomo.append({"month": mo, "picked_on_others": pick, "net_+5m": m.loc[pick, mo], "grid_median": m[mo].median()})
    wf, lomo = pd.DataFrame(wf), pd.DataFrame(lomo)
    emit("walk-forward on +5m fills (cell picked on earlier months' +5m net)", wf.round(0))
    emit("walk-forward total", f"{wf['net_+5m'].sum():,.0f} TWD over {len(wf)} months "
         f"({wf['net_+5m'].sum() / spec.capital_twd:.1%} of capital); grid median sum {wf['grid_median'].sum():,.0f}")
    emit("leave-one-month-out on +5m fills", lomo.round(0))
    emit("leave-one-month-out total", f"{lomo['net_+5m'].sum():,.0f} TWD; months positive {(lomo['net_+5m'] > 0).sum()} of {len(lomo)}")
    emit("cells positive at +5m in every month", f"{int((m > 0).all(axis=1).sum())} of {len(m)}: "
         f"{list(m.index[(m > 0).all(axis=1)])}")
    (OUT / "checks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
