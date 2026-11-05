"""Bitget's UMC perp as the only leg, against mexc and the composite over the same days.

    python scripts/research/umc_perp_bitget_check.py

ccf_umcperp_bitget starts at bitget's first bar (2026-10-19 11:30). The
other two legs are cut to the same first bar, so all three warm up and
trade over the same days. For a handful of cells, it prints each leg's net
with every fill at the engine's bar and then k = 1, 5, 15 minutes later
(both legs at their last price, as in umc_perp_grid_check.py).

Bitget prints in about a quarter of TAIFEX-session minutes. A minute
without a trade carries the last price forward, so a fill there is priced at
a trade that may be many minutes old. For bitget's best cells, the last
table gives that age at each fill and splits the net by whether either fill
was stale.

Writes data/runs/grid_ccf_umcperp_bitget/check.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from umc_perp_grid_check import delayed, pattern  # noqa: E402

LEGS = {"bitget": "ccf_umcperp_bitget", "mexc": "ccf_umcperp_mexc", "composite": "ccf_umcperp"}
CELLS = ((1170, 1.5, 0.0), (1170, 1.5, 0.25), (1170, 1.5, 0.5), (780, 1.5, 0.0), (1950, 1.5, 0.5), (2340, 1.5, 0.5))
DELAYS = (0, 1, 5, 15)


def price_age(frame_ts: pd.Series) -> pd.Series:
    """Minutes since bitget's last trade, per minute (0 = it traded that minute)."""
    bars = pd.read_csv(paths.BARS / "umc_perp" / "bitget_twumc_1m.csv", parse_dates=["timestamp"])
    bars = bars.set_index("timestamp").tz_convert(frame_ts.dt.tz)
    last = pd.Series(bars.index.where(bars["volume"] > 0), index=bars.index).ffill()
    return (bars.index.to_series() - last).dt.total_seconds() / 60


def main() -> int:
    lines = []

    def emit(title: str, obj) -> None:
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    frames = {}
    for leg, name in LEGS.items():
        spec = get_pair(name)
        frames[leg] = (spec, load_spread_frame(paths.feature(name, "spread_1m"), spec))
    start = frames["bitget"][1]["timestamp"].iloc[0]
    for leg, (spec, f) in frames.items():
        frames[leg] = (spec, f[f["timestamp"] >= start].reset_index(drop=True))
    end = frames["bitget"][1]["timestamp"].iloc[-1]

    rows = []
    for leg, (spec, frame) in frames.items():
        for w, e, x in CELLS:
            row = {"leg": leg, "cell": f"w{w} e{e:g} x{x:g}"}
            for k in DELAYS:
                r = run_backtest(delayed(frame, k) if k else frame, spec, Params(w, e, x))
                if k == 0:
                    row["trades"] = len(r["trades"])
                    row["sharpe"] = r["summary"]["sharpe_session"]
                row["engine" if k == 0 else f"fill+{k}m"] = r["summary"].get("net_pnl_twd", 0.0)
            rows.append(row)
    out = pd.DataFrame(rows)
    emit(f"net TWD by fill timing, {start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M}, all legs on the same bars",
         out.round(1).to_string(index=False))
    emit("summed over these cells (TWD)",
         out.groupby("leg")[["engine"] + [f"fill+{k}m" for k in DELAYS[1:]]].sum().round(0))

    spec, frame = frames["bitget"]
    age = price_age(frame["timestamp"])
    emit("share of frame minutes in which bitget traded",
         f"{(age.reindex(frame['timestamp']) == 0).mean():.0%}")
    for w, e, x in CELLS[:3]:
        t = run_backtest(frame, spec, Params(w, e, x))["trades"].copy()
        t["entry_age_min"] = age.reindex(t["entry_ts"]).to_numpy()
        t["exit_age_min"] = age.reindex(t["exit_ts"]).to_numpy()
        stale = (t["entry_age_min"] > 0) | (t["exit_age_min"] > 0)
        show = t[["side", "entry_ts", "exit_ts", "entry_age_min", "exit_age_min", "net_pnl"]].copy()
        show.insert(3, "pattern", pattern(t))
        show["entry_ts"] = show["entry_ts"].dt.strftime("%m-%d %H:%M")
        show["exit_ts"] = show["exit_ts"].dt.strftime("%m-%d %H:%M")
        ages = pd.concat([t["entry_age_min"], t["exit_age_min"]])
        emit(f"bitget w{w} e{e:g} x{x:g}: age of the perp price at each fill (minutes since its last trade)",
             show.round(0).to_string(index=False)
             + f"\nage at fills: median {ages.median():.0f}, 75% {ages.quantile(.75):.0f}, max {ages.max():.0f}"
             + f"\nstale fills {(ages > 0).sum()} of {len(ages)}; net of trades with both fills fresh "
               f"{t.loc[~stale, 'net_pnl'].sum():,.0f} ({(~stale).sum()} trades), with a stale fill "
               f"{t.loc[stale, 'net_pnl'].sum():,.0f} ({stale.sum()} trades)")
    run = paths.run_dir("grid_ccf_umcperp_bitget")
    (run / "check.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
