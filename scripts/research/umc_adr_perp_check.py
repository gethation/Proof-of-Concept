"""Does CCF vs an ADR-linked UMC perp survive the perp's real prints and costs?

    python scripts/research/umc_adr_perp_check.py --pair ccf_umcadr_okx

grid.py fills the perp leg at the next bar's open. The perp prints in only
13-24% of minutes, so most of those opens are the LAST trade carried forward:
a price nobody may be quoting any more. This re-runs the whole grid with the
perp leg filled at its next REAL print at or after the engine's fill bar (the
open of the first minute with volume), CCF unchanged, and with the perp's half
book-crossing raised from the registry's optimistic 10 bps to 25 and 40 bps.
It also splits the top cells' net by where the entry fell: TAIFEX day session
(the ADR is shut), US RTH, or the night session outside RTH.

Writes data/runs/grid_<pair>/real_print.csv and real_print.txt.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import _perp_tiers, get_pair  # noqa: E402

HALF_BPS = (10.0, 25.0, 40.0)


def real_print(frame: pd.DataFrame, bars: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Perp fill = open of the first traded minute at or after the fill bar."""
    b = pd.read_csv(bars)
    b.index = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert(frame["timestamp"].dt.tz)
    traded_open = b["open"].where(b["volume"] > 0)
    nxt = traded_open.bfill()
    ix = pd.DatetimeIndex(frame["timestamp"])
    f = frame.copy()
    f["overseas_open"] = nxt.reindex(ix).ffill().to_numpy()
    stale = (b["volume"].reindex(ix).fillna(0) <= 0).to_numpy()
    return f, stale


def segment(ts: pd.Series) -> pd.Series:
    ny = ts.dt.tz_convert("America/New_York")
    mny = ny.dt.hour * 60 + ny.dt.minute
    m = ts.dt.hour * 60 + ts.dt.minute
    rth = (ny.dt.dayofweek < 5) & (mny >= 570) & (mny < 960)
    day = (m >= 525) & (m <= 825)
    return pd.Series(np.select([rth, day], ["US RTH", "CCF day"], "night ex-RTH"), index=ts.index)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args(argv)
    spec = get_pair(args.pair)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    run = paths.run_dir(f"grid_{spec.name}")
    grid = pd.read_csv(run / "grid.csv")
    surv = pd.read_csv(run / "survivors.csv").head(args.top)
    rp, stale = real_print(frame, spec.overseas_bars)
    ts_pos = pd.Series(np.arange(len(frame)), index=pd.DatetimeIndex(frame["timestamp"]))
    lines: list[str] = []

    def emit(title: str, obj) -> None:
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    rows = []
    for _, c in grid.iterrows():
        p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
        row = {"window": p.window, "entry_z": p.entry_z, "exit_z": p.exit_z}
        for h in HALF_BPS:
            s = replace(spec, price_tiers=_perp_tiers(h))
            for name, f in (("engine", frame), ("real", rp)):
                sm = run_backtest(f, s, p)["summary"]
                row[f"{name}_{h:g}_n"] = sm["n_trades"]
                row[f"{name}_{h:g}_net"] = sm.get("net_pnl_twd", 0.0)
                row[f"{name}_{h:g}_sharpe"] = sm.get("sharpe_session", np.nan)
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(run / "real_print.csv", index=False)
    summ = []
    for h in HALF_BPS:
        for name in ("engine", "real"):
            k = d[d[f"{name}_{h:g}_n"] >= 10]
            summ.append({"perp half bps": h, "fills": name, "cells>=10 trades": len(k),
                         "share net>0": (k[f"{name}_{h:g}_net"] > 0).mean(),
                         "median net": k[f"{name}_{h:g}_net"].median(),
                         "best net": k[f"{name}_{h:g}_net"].max(),
                         "best sharpe": k[f"{name}_{h:g}_sharpe"].max()})
    emit(f"{spec.name}: whole grid ({len(d)} cells), engine fills vs perp at its next real print",
         pd.DataFrame(summ).round(2).to_string(index=False))
    emit("top 8 cells by net, real-print fills at 10 bps",
         d.sort_values("real_10_net", ascending=False).head(8)[
             ["window", "entry_z", "exit_z", "engine_10_n", "engine_10_net", "real_10_n", "real_10_net",
              "real_25_net", "real_40_net"]].round(0).to_string(index=False))

    seg_rows = []
    for _, c in surv.iterrows():
        p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
        cell = f"w{p.window} e{p.entry_z:g} x{p.exit_z:g}"
        for name, f in (("engine", frame), ("real", rp)):
            t = run_backtest(f, spec, p)["trades"]
            if not len(t):
                continue
            pos = ts_pos.reindex(pd.DatetimeIndex(t["entry_ts"])).to_numpy()
            t = t.assign(seg=segment(t["entry_ts"]).to_numpy(),
                         stale_entry=np.where(np.isnan(pos), False, stale[np.nan_to_num(pos).astype(int)]))
            g = t.groupby("seg")["net_pnl"].sum()
            seg_rows.append({"cell": cell, "fills": name, "trades": len(t), "net": t["net_pnl"].sum(),
                             **{f"net {k}": g.get(k, 0.0) for k in ("CCF day", "US RTH", "night ex-RTH")},
                             "entries on a stale perp bar": t["stale_entry"].mean(),
                             "net of stale entries": t.loc[t["stale_entry"], "net_pnl"].sum()})
    emit("top screen survivors: net by where the entry fell (10 bps)",
         pd.DataFrame(seg_rows).round(2).to_string(index=False))
    (run / "real_print.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
