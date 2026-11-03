"""Where the ccf_umcperp grid's profit comes from, and whether it survives a later fill.

    python scripts/research/umc_perp_grid_check.py [--pair ccf_umcperp] [--top 6]

grid.py ranks (window, entry_z, exit_z) on the engine's own fills: signal at
a bar's close, fill at the next bar's open. tw_perp_basis.py found that the
CCF/perp basis's in-session swings are mostly last-trade bounce, which a fill
one minute later still harvests. So for the screen's survivors this prints:

1. P&L by holding pattern. The one effect that survived next-bucket fills in
   tw_perp_basis.py is the night-to-open catch-up (perp drifts at night, snaps
   back at the 09:00 TW open), so a trade opened at night and closed in the
   next day session is separated from trades opened and closed within one
   session.
2. The same cells with every fill moved later: both legs filled at their last
   price k minutes after the engine's fill bar (k = 1, 5, 15). Signals,
   exits and costs are unchanged; only the fill prices move. A cell whose
   profit is bounce loses it by k = 5.

Writes data/runs/grid_<pair>/check.txt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402

DELAYS = (1, 5, 15)


def session_of(ts: pd.Series) -> pd.Series:
    m = ts.dt.hour * 60 + ts.dt.minute
    return pd.Series(np.where((m >= 525) & (m <= 825), "day", "night"), index=ts.index)


def pattern(t: pd.DataFrame) -> pd.Series:
    """night->day = opened at night, closed in the next day session; else same-session or longer."""
    es, xs = session_of(t["entry_ts"]), session_of(t["exit_ts"])
    hold = (t["exit_ts"] - t["entry_ts"]).dt.total_seconds() / 3600
    out = np.where((es == "night") & (xs == "day") & (hold < 18), "night->day",
          np.where((es == xs) & (hold < 13), es + " only", "longer"))
    return pd.Series(out, index=t.index)


def delayed(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """Fill prices = each leg's last price k minutes after the engine's fill bar opens."""
    f = frame.copy()
    for col, src in (("tw_open", "tw_close_filled"), ("overseas_open", "overseas_close"), ("fx_open", "fx_close")):
        f[col] = frame[src].shift(-(k - 1)).ffill().to_numpy()
    return f


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", default="ccf_umcperp")
    ap.add_argument("--top", type=int, default=6)
    args = ap.parse_args(argv)
    spec = get_pair(args.pair)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    run = paths.run_dir(f"grid_{spec.name}")
    grid = pd.read_csv(run / "grid.csv")
    surv = pd.read_csv(run / "survivors.csv").head(args.top)
    lines = []

    def emit(title: str, obj) -> None:
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    rows, by_pattern = [], []
    for _, c in surv.iterrows():
        p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
        cell = f"w{p.window} e{p.entry_z:g} x{p.exit_z:g}"
        base = run_backtest(frame, spec, p)
        t = base["trades"].copy()
        t["pattern"] = pattern(t)
        g = t.groupby("pattern")["net_pnl"].agg(["size", "sum", "mean"])
        g["share"] = g["sum"] / t["net_pnl"].sum() * 100
        g.insert(0, "cell", cell)
        by_pattern.append(g)
        row = {"cell": cell, "trades": len(t), "net_engine": base["summary"]["net_pnl_twd"],
               "sharpe_engine": base["summary"]["sharpe_session"]}
        for k in DELAYS:
            r = run_backtest(delayed(frame, k), spec, p)
            row[f"net_fill+{k}m"] = r["summary"].get("net_pnl_twd", 0.0)
            row[f"sharpe_fill+{k}m"] = r["summary"].get("sharpe_session", np.nan)
            # the same delay, counting only trades that do not cross the open
            td = r["trades"]
            if len(td):
                row[f"net_fill+{k}m_ex_night->day"] = td.loc[pattern(td) != "night->day", "net_pnl"].sum()
        rows.append(row)
    emit(f"{spec.name}: net P&L (TWD) by holding pattern, top {args.top} screen survivors",
         pd.concat(by_pattern).round(0))
    emit("fills moved later (TWD; Sharpe per session)", pd.DataFrame(rows).set_index("cell").round(2).T)

    best = surv.iloc[0]
    p = Params(int(best["window"]), float(best["entry_z"]), float(best["exit_z"]))
    t = run_backtest(frame, spec, p)["trades"].copy()
    t["pattern"] = pattern(t)
    show = t[["side", "entry_ts", "exit_ts", "pattern", "tw_entry", "tw_exit", "tw_entry_basis",
              "gross_pnl", "net_pnl", "ticks"]].copy()
    show["entry_ts"] = show["entry_ts"].dt.strftime("%m-%d %H:%M")
    show["exit_ts"] = show["exit_ts"].dt.strftime("%m-%d %H:%M")
    emit(f"trades of the top cell w{p.window} e{p.entry_z:g} x{p.exit_z:g}", show.round(1).to_string(index=False))

    # the whole grid: how much of each cell's net is night->day trades
    share = []
    for _, c in grid.iterrows():
        if c["n_trades"] < 5:
            continue
        tt = run_backtest(frame, spec, Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"])))["trades"]
        pat = pattern(tt)
        share.append({"window": c["window"], "entry_z": c["entry_z"], "exit_z": c["exit_z"],
                      "net": tt["net_pnl"].sum(), "night->day": tt.loc[pat == "night->day", "net_pnl"].sum(),
                      "same session": tt.loc[pat.str.endswith("only"), "net_pnl"].sum(),
                      "longer": tt.loc[pat == "longer", "net_pnl"].sum()})
    s = pd.DataFrame(share)
    emit("whole grid (cells with >= 5 trades): net by pattern, summed over cells (TWD)",
         s[["net", "night->day", "same session", "longer"]].sum().round(0))
    emit("cells profitable on same-session trades alone", f"{(s['same session'] > 0).mean():.0%} of {len(s)}")

    # the whole grid again with fills 5 minutes later: the ranking that survives the bounce
    late = delayed(frame, 5)
    rows = []
    for _, c in grid.iterrows():
        r = run_backtest(late, spec, Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"])))
        sm = r["summary"]
        rows.append({"window": c["window"], "entry_z": c["entry_z"], "exit_z": c["exit_z"],
                     "trades": sm["n_trades"], "net_engine": c["net_pnl_twd"],
                     "net_fill+5m": sm.get("net_pnl_twd", 0.0), "sharpe_fill+5m": sm.get("sharpe_session", np.nan),
                     "median_ticks_fill+5m": sm.get("median_ticks", np.nan),
                     "win_rate_fill+5m": sm.get("win_rate", np.nan)})
    d = pd.DataFrame(rows)
    d.to_csv(run / "grid_fill5m.csv", index=False)
    emit("whole grid with fills 5 minutes later: top 12 by Sharpe (>= 10 trades)",
         d[d["trades"] >= 10].sort_values("sharpe_fill+5m", ascending=False).head(12).round(2).to_string(index=False))
    emit("whole grid with fills 5 minutes later: share of cells (>= 10 trades) still net positive",
         f"{(d.loc[d['trades'] >= 10, 'net_fill+5m'] > 0).mean():.0%} of {(d['trades'] >= 10).sum()}; "
         f"engine fills {(d.loc[d['trades'] >= 10, 'net_engine'] > 0).mean():.0%}")
    (run / "check.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
