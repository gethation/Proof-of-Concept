"""The overnight study's variants as return curves from July and from August, for a dashboard.

    python scripts/research/umc_overnight_viz.py

Re-runs the preregistered set exactly as ``umc_overnight.backtests`` builds
it, puts every variant on one day index the same way, and rebases each curve
at the RTH close of the day before each start (2026-06-30 for July,
2026-07-31 for August): the return on a day is the net PnL since then over
the pair's capital (positions are a fixed notional, so PnL does not depend
on equity). Checks each variant's full-sample net and trade
count against ``variants.csv`` before writing. Writes
data/runs/study_umc_overnight/viz/{curves,summary}.json.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lib.pairs import get_pair  # noqa: E402
from research.umc_overnight import (  # noqa: E402
    BASE,
    OUT,
    daily_equity,
    daily_sharpe,
    day_key,
    load_frames,
    run_variant,
    scaled_ovn_book,
)

VIZ = OUT / "viz"
# period start -> the day whose RTH close the curve is rebased at
STARTS = {
    "2026-07-01": pd.Timestamp("2026-06-30", tz="Asia/Taipei"),
    "2026-08-01": pd.Timestamp("2026-07-31", tz="Asia/Taipei"),
}


def variants(frames: dict[str, pd.DataFrame]) -> dict[str, tuple]:
    """The preregistered set, as umc_overnight.backtests builds it."""
    rth, both = frames["ccf_umc"], frames["ccf_umc_ovn"]
    rth_bars = len(rth) / day_key(rth["timestamp"]).nunique()
    both_bars = len(both) / day_key(both["timestamp"]).nunique()
    w_time = int(round(1560 * both_bars / rth_bars / 10) * 10)
    rth_only = {"entry_sessions": "rth", "exit_sessions": "rth"}
    rth_in = {"entry_sessions": "rth"}
    out = {"B0": (rth, "ccf_umc", BASE, {}, ("B0", 1560, 1.0, None))}
    books = {1.0: both, 1.5: scaled_ovn_book(both, 1.5), 2.0: scaled_ovn_book(both, 2.0)}
    for w in (1560, w_time):
        p = replace(BASE, window=w)
        out[f"B0p_w{w}"] = (both, "ccf_umc_ovn", p, rth_only, ("B0p", w, 1.0, None))
        for k, frame_k in books.items():
            sfx = "" if k == 1.0 else f"_book{k:g}"
            out[f"H1_rthin_w{w}{sfx}"] = (frame_k, "ccf_umc_ovn", p, rth_in, ("H1", w, k, None))
            for ox in (0.0, -0.5, -1.0):
                out[f"H2_rthin_w{w}_ox{ox:g}{sfx}"] = (
                    frame_k, "ccf_umc_ovn", replace(p, ovn_exit_z=ox), rth_in, ("H2", w, k, ox)
                )
            out[f"H3_all_w{w}{sfx}"] = (frame_k, "ccf_umc_ovn", p, {}, ("H3", w, k, None))
    return out


def max_drawdown(curve: pd.Series, capital: float) -> float:
    """Deepest fall from a running peak, in fractions of capital."""
    eq = capital + curve
    return float((eq / eq.cummax() - 1).min())


def main() -> int:
    frames = load_frames()
    capital = get_pair("ccf_umc").capital_twd
    ref = pd.read_csv(OUT / "variants.csv").set_index("variant")
    dailies, trades, meta = {}, {}, {}
    for name, (frame, pair, params, over, tag) in variants(frames).items():
        result = run_variant(frame, pair, params, **over)
        t = result["trades"]
        if len(t) != int(ref.loc[name, "trades"]) or not np.isclose(t["net_pnl"].sum(), ref.loc[name, "net"]):
            raise RuntimeError(f"{name} no longer matches variants.csv")
        dailies[name], trades[name], meta[name] = daily_equity(result["equity"]), t, tag
        print(f"  {name}: {len(t)} trades, net {t['net_pnl'].sum():,.0f}", flush=True)

    days = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in dailies.values()])))
    dailies = {n: d.reindex(days).ffill().fillna(capital) for n, d in dailies.items()}
    curves, summary = [], []
    for start, base_day in STARTS.items():
        if base_day not in days:
            raise RuntimeError(f"{base_day.date()} is not a day in the frames")
        span = days[days >= base_day]
        for name, d in dailies.items():
            family, window, book, ox = meta[name]
            pnl = d.loc[span] - d.loc[base_day]
            for day, v in pnl.items():
                curves.append({
                    "key": f"{name} {start} {day:%Y-%m-%d}", "variant": name, "start": start,
                    "family": family, "window": window, "book": book, "day": f"{day:%Y-%m-%d}",
                    "pnl": round(float(v)), "ret": round(float(v) / capital, 5),
                })
            t = trades[name]
            # base_day's RTH session closes before 06:00 Taipei the next morning
            entered = pd.DatetimeIndex(pd.to_datetime(t["entry_ts"])) > base_day + pd.Timedelta(hours=30)
            summary.append({
                "variant": name, "start": start, "family": family, "window": window, "book": book,
                "ox": ox, "pnl_since": round(float(pnl.iloc[-1])),
                "ret_since": round(float(pnl.iloc[-1]) / capital, 5),
                "sharpe_since": round(daily_sharpe(d.loc[span]), 2),
                "max_dd_since": round(max_drawdown(pnl, capital), 4),
                "trades_entered_since": int(entered.sum()),
                "net_full": round(float(t["net_pnl"].sum())),
                "sharpe_full": round(daily_sharpe(d), 2),
            })

    VIZ.mkdir(parents=True, exist_ok=True)
    for name, rows in (("curves", curves), ("summary", summary)):
        path = VIZ / f"{name}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"wrote {path} ({len(rows)} rows)")
    print(pd.DataFrame(summary).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
