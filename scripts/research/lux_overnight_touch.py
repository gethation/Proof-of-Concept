"""How big is UMC's overnight touch, live? Project Lux's recorded window against H3.

    python scripts/research/lux_overnight_touch.py
    python scripts/research/lux_overnight_touch.py --store <path to Lux's sqlite3>

Project Lux's phase A (``[overnight_window] record = true``, from 2026-10-27)
writes one ``overnight_bars`` row per minute of TAIFEX's day session: the
minute's time-averaged ADR half-spread and the touch (best bid/ask and their
sizes) at the minute's end, on IBKR's OVERNIGHT venue. The store is opened
read-only; the live loop keeps writing to it. Sizes are read as ADRs: the
values run ~100 to ~8,000, which as lots of 100 would be up to 800,000 ADRs.

It compares the half-spread with the IBKR BID_ASK bars the backtest charges
(the last 60 days of them), and asks how many of H3's overnight fills the
recorded touch would have held: each fill is matched to the share of live
minutes in its phase whose needed side (bid when selling the ADR, ask when
buying it) holds the size. Writes data/runs/study_b0p_walk_forward/lux_touch.json.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params  # noqa: E402
from lib import paths  # noqa: E402
from research.umc_overnight import load_frames, run_variant  # noqa: E402

LUX_STORE = Path(r"C:\Users\huang\workplace\Project-Lux\data\live_ccf_umc_execute.sqlite3")
OUT = paths.run_dir("study_b0p_walk_forward")
ADR_PER_CCF = 2000 // 5  # a CCF contract is 2,000 UMC shares, an ADR is 5
NEEDS = {"1 CCF": ADR_PER_CCF, "backtest leg": 1700, "15 CCF": 15 * ADR_PER_CCF}
H3_CELLS = [(1560, 1.5, 0.5), (1560, 1.25, 0.5)]  # the fixed cell, and the one net ranking settled on


def phase_of(ts: pd.Series) -> np.ndarray:
    m = ts.dt.hour * 60 + ts.dt.minute
    return np.select([m < 9 * 60, m < 9 * 60 + 30], ["08:45-09:00", "09:00-09:30"], "09:30-13:45")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=LUX_STORE)
    args = parser.parse_args(argv)
    con = sqlite3.connect(f"file:{args.store}?mode=ro", uri=True, timeout=5)
    ob = pd.read_sql("SELECT * FROM overnight_bars ORDER BY timestamp", con)
    closes = pd.read_sql(
        "SELECT payload_json FROM events WHERE event_type = 'overnight_window_close' ORDER BY event_id", con
    )
    con.close()
    ts = pd.to_datetime(ob["timestamp"])
    ob["phase"] = phase_of(ts)
    ob["half_c"] = ob["umc_half_spread"] * 100

    live_half = {ph: {"minutes": int(len(x)), "median_c": float(x.half_c.median()),
                      "p75_c": float(x.half_c.quantile(0.75))} for ph, x in ob.groupby("phase")}
    ba = pd.read_csv(paths.UMC_OVN_BIDASK_1M)
    bt = pd.to_datetime(ba["timestamp"])
    m = bt.dt.hour * 60 + bt.dt.minute
    keep = (m >= 8 * 60 + 45) & (m <= 13 * 60 + 45) & (bt >= bt.max().normalize() - pd.Timedelta(days=60))
    ba, bt = ba[keep].copy(), bt[keep]
    ba["phase"] = phase_of(bt)
    ba["half_c"] = (ba["avg_ask"] - ba["avg_bid"]) / 2 * 100
    hist_half = {ph: {"minutes": int(len(x)), "median_c": float(x.half_c.median()),
                      "p75_c": float(x.half_c.quantile(0.75))} for ph, x in ba.groupby("phase")}

    touch = {}
    for label, need in NEEDS.items():
        touch[label] = {ph: {"bid": float((x.umc_bid_size >= need).mean()), "ask": float((x.umc_ask_size >= need).mean())}
                        for ph, x in [("all", ob), *ob.groupby("phase")]}

    frames = load_frames()
    h3 = {}
    for w, e, x in H3_CELLS:
        t = run_variant(frames["ccf_umc_ovn"], "ccf_umc_ovn", Params(window=w, entry_z=e, exit_z=x))["trades"]
        fills = pd.DataFrame(
            # short the spread = sell the ADR at entry (hit the bid), buy it back at exit
            [(r.entry_session, r.entry_ts, "bid" if r.side == "short" else "ask", r.qty) for r in t.itertuples()]
            + [(r.exit_session, r.exit_ts, "ask" if r.side == "short" else "bid", r.qty) for r in t.itertuples()],
            columns=["session", "ts", "side", "qty"],
        )
        ovn = fills[fills.session == "ovn"].copy()
        ovn["phase"] = phase_of(pd.to_datetime(ovn["ts"]))
        held = {}
        for label, need in NEEDS.items():
            share = [float((ob.loc[ob.phase == f.phase, f"umc_{f.side}_size"] >= need).mean()) for f in ovn.itertuples()]
            held[label] = float(np.mean(share))
        h3[f"w{w} e{e:g}/x{x:g}"] = {
            "trades": int(len(t)), "fills": int(len(fills)), "overnight_fills": int(len(ovn)),
            "overnight_by_phase": {k: int(v) for k, v in ovn.phase.value_counts().sort_index().items()},
            "overnight_by_side": {k: int(v) for k, v in ovn.side.value_counts().items()},
            "median_overnight_qty": float(ovn.qty.median()),
            "share_held_at_touch": held,
        }

    result = {
        "store": str(args.store), "minutes": int(len(ob)),
        "days": sorted(set(ts.dt.strftime("%Y-%m-%d"))),
        "window_closes": [json.loads(p) for p in closes.payload_json],
        "book_age_seconds": {"median": float(ob.book_age_seconds.median()), "p90": float(ob.book_age_seconds.quantile(0.9))},
        "touch_size_quantiles": {c: {str(q): float(ob[c].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
                                 for c in ("umc_bid_size", "umc_ask_size")},
        "half_spread_live": live_half, "half_spread_history_60d": hist_half,
        "touch_holds": touch, "h3": h3,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lux_touch.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("minutes", "days", "book_age_seconds", "half_spread_live",
                                             "half_spread_history_60d", "h3")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
