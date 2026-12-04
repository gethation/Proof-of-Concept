"""CCF against gate's TWUMC_USDT, next to mexc and bitget on the same days.

    python scripts/research/gate_twumc_check.py

All three pairs trade one CCF lot under the same cost rule (CCF half tick by
price tier plus an assumed perp half crossing) and are cut to gate's first
frame bar, 2026-11-05 17:25, so the venues differ only in their prints and
their taker fee. Prints:

1. Liquidity: share of minutes with a perp trade, and traded shares / USD per
   hour, in CCF's day and night sessions (weekdays).
2. Whole 144-cell grid per venue under:
   - engine fills at 10 / 25 / 40 / 60 bps of perp half crossing;
   - the perp leg filled at its next REAL print (the first traded minute at
     or after the engine's fill bar), at 25 and 40 bps;
   - every fill 5 minutes late (both legs at their last price), at 25 bps.
3. The top cells per venue (Sharpe, >= 10 trades, engine fills at 25 bps):
   late fills, real-print fills, and how stale the perp was at the fills.

Writes data/runs/grid_ccf_umcperp_gate/check.txt.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import _perp_tiers, get_pair  # noqa: E402
from tw_perp_pair_check import price_age  # noqa: E402
from umc_adr_perp_check import real_print  # noqa: E402
from umc_perp_grid_check import delayed  # noqa: E402

VENUES = {"gate": "ccf_umcperp_gate", "mexc": "ccf_umcperp_mexc_lot", "bitget": "ccf_umcperp_bitget_lot"}
START = "2026-11-05 17:25:00+08:00"
WINDOWS = (390, 780, 1170, 1560, 1950, 2340, 3120, 3900)
ENTRY = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
EXIT = (0.0, 0.25, 0.5)
HALF_BPS = (10.0, 25.0, 40.0, 60.0)
BASE_BPS = 25.0
TOP = 6


def session(ts: pd.DatetimeIndex) -> np.ndarray:
    m = ts.hour * 60 + ts.minute
    wd = ts.dayofweek
    day = (wd < 5) & (m >= 525) & (m < 825)
    night = ((wd < 5) & (m >= 1045)) | ((wd >= 1) & (wd <= 5) & (m < 300))
    return np.select([day, night], ["CCF day", "CCF night"], "closed")


def liquidity(spec, end: pd.Timestamp) -> dict:
    b = pd.read_csv(spec.overseas_bars)
    b.index = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert("Asia/Taipei")
    b = b[(b.index >= pd.Timestamp(START)) & (b.index <= end)]
    s = session(b.index)
    out = {}
    for name in ("CCF day", "CCF night"):
        x = b[s == name]
        hours = len(x) / 60
        out[f"{name}: minutes traded"] = f"{(x['volume'] > 0).mean():.1%}"
        out[f"{name}: shares/h"] = round(x["volume"].sum() / hours)
        out[f"{name}: USD/h"] = round((x["volume"] * x["close"]).sum() / hours)
    return out


def main() -> int:
    lines: list[str] = []

    def emit(title: str, obj) -> None:
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    specs, frames = {}, {}
    for v, name in VENUES.items():
        spec = get_pair(name)
        f = load_spread_frame(paths.feature(name, "spread_1m"), spec)
        f = f[f["timestamp"] >= pd.Timestamp(START)].reset_index(drop=True)
        specs[v], frames[v] = spec, f
    end = frames["gate"]["timestamp"].iloc[-1]
    emit(f"window {START[:16]} .. {end:%Y-%m-%d %H:%M}, one CCF lot, perp half crossing ASSUMED",
         pd.DataFrame({v: liquidity(specs[v], end) for v in VENUES}))

    rows = []
    for v in VENUES:
        spec, frame = specs[v], frames[v]
        rp, _ = real_print(frame, spec.overseas_bars)
        late5 = delayed(frame, 5)
        tiered = {h: replace(spec, price_tiers=_perp_tiers(h)) for h in HALF_BPS}
        variants = [(f"engine {h:g}", frame, tiered[h]) for h in HALF_BPS]
        variants += [(f"real print {h:g}", rp, tiered[h]) for h in (BASE_BPS, 40.0)]
        variants += [(f"+5 min {BASE_BPS:g}", late5, tiered[BASE_BPS])]
        for w in WINDOWS:
            for e in ENTRY:
                for x in EXIT:
                    p = Params(w, e, x)
                    for label, f, s in variants:
                        sm = run_backtest(f, s, p)["summary"]
                        rows.append({"venue": v, "variant": label, "window": w, "entry_z": e, "exit_z": x,
                                     "n": sm["n_trades"], "net": sm.get("net_pnl_twd", 0.0),
                                     "sharpe": sm.get("sharpe_session", np.nan)})
    g = pd.DataFrame(rows)
    run = paths.run_dir("grid_ccf_umcperp_gate")
    g.to_csv(run / "check_grid.csv", index=False)
    k = g[g["n"] >= 10]
    summ = k.groupby(["venue", "variant"], sort=False).agg(
        cells=("net", "size"), share_pos=("net", lambda s: (s > 0).mean()), median_net=("net", "median"),
        best_net=("net", "max"), summed_net=("net", "sum"))
    emit("whole grid, cells with >= 10 trades in that variant (net TWD at one lot)", summ.round(2))

    top_rows = []
    for v in VENUES:
        spec, frame = specs[v], frames[v]
        base = g[(g["venue"] == v) & (g["variant"] == f"engine {BASE_BPS:g}") & (g["n"] >= 10)]
        age = price_age(spec.overseas_bars, frame["timestamp"].dt.tz)
        rp, _ = real_print(frame, spec.overseas_bars)
        for _, c in base.sort_values("sharpe", ascending=False).head(TOP).iterrows():
            p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
            t = run_backtest(frame, spec, p)["trades"]
            ages = pd.concat([age.reindex(t["entry_ts"]), age.reindex(t["exit_ts"])])
            row = {"venue": v, "cell": f"w{p.window} e{p.entry_z:g} x{p.exit_z:g}", "trades": len(t),
                   "sharpe": c["sharpe"], "engine": c["net"]}
            for kmin in (1, 5, 15):
                row[f"+{kmin} min"] = run_backtest(delayed(frame, kmin), spec, p)["summary"].get("net_pnl_twd", 0.0)
            row["real print"] = run_backtest(rp, spec, p)["summary"].get("net_pnl_twd", 0.0)
            row["stale fills"] = f"{int((ages > 0).sum())}/{len(ages)}"
            row["median age min"] = ages.median()
            row["max age min"] = ages.max()
            top_rows.append(row)
    emit(f"top {TOP} cells per venue by Sharpe (>= 10 trades, engine fills, {BASE_BPS:g} bps), net TWD",
         pd.DataFrame(top_rows).round(1).to_string(index=False))
    (run / "check.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
