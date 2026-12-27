"""Does the engine decide what the Lux dry-run decided, on the dry-run's own minutes?

    python scripts/research/tmf_ewtperp_dryrun_check.py --store <live_tmf_ewtperp_dryrun.sqlite3> [--until ...]
        [--ex-settle-minutes 60]

docs/tmf_ewtperp_realism.md. Read-only on the Lux store (sqlite mode=ro). Two
checks on the bars since the dry-run's last start:

1. Mechanics. The engine is fed exactly what Lux had: its seed bars and live
   bars' spreads, and, as the measured book, each live bar's own directional
   spreads (disp_sell = spread - short_spread, disp_buy = long_spread - spread).
   Its z, z_short and z_long must then be Lux's to 1e-9 once the one known
   difference is taken out -- the engine's sample std (ddof=1) against Lux's
   population std, a factor sqrt(n / (n-1)) -- and it must take the trades Lux
   took. Seed bars carry no book, so they get an unpayable width: the engine
   cannot trade inside Lux's warmup.
2. The cost table. The same minutes with the width taken from S0's table
   (tmf_ewtperp_realistic.py) instead of the bar's own book: how far the table
   is from the book it stands for, and whether the decisions change.

A store whose bars cross an ex-dividend needs the rule that Lux ran with:
--ex-settle-minutes is its trading_calendar.us_leg_ex_settle_minutes, and left
out means a Lux whose window averaged across the drop, as the dry-run's did on
2026-12-15. The store keeps every bar as it was quoted either way.

The fills here are not priced (the frame carries fair, not the perp and FX
separately, so FX is 1 and the perp leg is fair x 0.074); only decisions and z
are compared.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import Params, compute_signals, run_backtest  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402
import tmf_ewtperp_realistic as realistic  # noqa: E402

UNPAYABLE = 1e3  # spread units: no z clears it


def load(store: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True, timeout=30)
    seed = pd.read_sql(
        "SELECT timestamp, ccf_close_filled, ccf_was_filled, umc_twd_fair, spread FROM warmup_bars ORDER BY timestamp", db
    )
    bars = pd.read_sql(
        "SELECT timestamp, ccf_close_filled, ccf_was_filled, umc_twd_fair, spread, spread_mean, spread_std, "
        "spread_zscore, short_spread, long_spread, short_zscore, long_zscore FROM bars ORDER BY row_index",
        db,
    )
    trades = pd.read_sql("SELECT entry_time, exit_time, direction FROM trades ORDER BY trade_id", db)
    return seed, bars, trades


def frame_of(seed: pd.DataFrame, live: pd.DataFrame, ratio: float) -> pd.DataFrame:
    both = pd.concat([seed.assign(live=False), live.assign(live=True)], ignore_index=True)
    f = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(both["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ),
            "tw_close": both["ccf_close_filled"],
            "tw_close_filled": both["ccf_close_filled"],
            "tw_was_filled": both["ccf_was_filled"].astype(bool),
            "tw_open": both["ccf_close_filled"],
            "overseas_open": both["umc_twd_fair"] * ratio,
            "overseas_close": both["umc_twd_fair"] * ratio,
            "fx_open": 1.0,
            "fx_close": 1.0,
            "fair": both["umc_twd_fair"],
            "spread": both["spread"],
        }
    )
    sell = (both["spread"] - both["short_spread"]).where(both["live"], UNPAYABLE)
    buy = (both["long_spread"] - both["spread"]).where(both["live"], UNPAYABLE)
    f["disp_sell"], f["disp_buy"], f["live"] = sell.to_numpy(float), buy.to_numpy(float), both["live"].to_numpy()
    return f


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--until", default=None, help="S0 cut for the cost table (Taipei time)")
    parser.add_argument("--ex-settle-minutes", type=float, default=None,
                        help="Lux's us_leg_ex_settle_minutes, if it was set (default: not)")
    args = parser.parse_args(argv)
    realistic.UNTIL = pd.Timestamp(args.until, tz=TAIPEI_TZ) if args.until else None

    spec = get_pair("tmf_ewtperp")
    window, entry_z, exit_z = realistic.CELL
    seed, bars, lux_trades = load(args.store)
    live = bars[bars["timestamp"] > seed["timestamp"].max()].reset_index(drop=True)
    if live[["short_spread", "long_spread"]].isna().any().any():
        raise SystemExit("a live bar without a two-sided book: the check needs every one")
    f = frame_of(seed, live, spec.share_ratio)
    if (f.loc[f["live"], ["disp_sell", "disp_buy"]] <= 0).any().any():
        raise SystemExit("a live bar whose book is inside its own mid: refusing")
    params = Params(window, entry_z, exit_z, book_cost="frame", ex_settle_minutes=args.ex_settle_minutes,
                    funding=args.ex_settle_minutes is not None)  # the rule needs it; nothing here is priced
    sig = compute_signals(f.drop(columns="live"), spec, params)
    is_live = f["live"].to_numpy()
    n = window
    shrink = np.sqrt((n - 1) / n)  # engine z / Lux z: sample std over population std
    print(f"store {args.store}")
    print(f"seed {len(seed)} bars to {seed['timestamp'].max()}, live {len(live)} bars "
          f"{live['timestamp'].iloc[0]} .. {live['timestamp'].iloc[-1]}")
    worst = {}
    for engine_key, lux_key in (("z", "spread_zscore"), ("z_short", "short_zscore"), ("z_long", "long_zscore")):
        diff = np.abs(sig[engine_key][is_live] - live[lux_key].to_numpy() * shrink)
        worst[engine_key] = float(np.nanmax(diff))
    mean_diff = float(np.nanmax(np.abs(sig["mean"][is_live] - live["spread_mean"].to_numpy())))
    print(f"1. mechanics: worst |engine - Lux x sqrt((n-1)/n)|: " + ", ".join(f"{k} {v:.2g}" for k, v in worst.items())
          + f"; mean {mean_diff:.2g}")
    ok = max(worst.values()) < 1e-9 and mean_diff < 1e-9
    near = np.abs(np.abs(np.concatenate([sig["z_short"][is_live], sig["z_long"][is_live]])) - entry_z) < 0.002
    run = run_backtest(f.drop(columns="live"), spec, params)
    engine_trades = run["trades"]
    print(f"   trades: engine {len(engine_trades)}, Lux {len(lux_trades)}; bars within 0.002 of the entry line: {int(near.sum())}")
    for _, t in engine_trades.iterrows():
        print(f"   engine {t['side']:5s} {t['entry_signal_ts']} -> {t['exit_signal_ts']} ({t['exit_reason']})")
    for _, t in lux_trades.iterrows():
        print(f"   Lux    {t['direction']} {t['entry_time']} -> {t['exit_time']}")
    print("   PASS" if ok else "   FAIL")

    profile, fallback, coverage = realistic.build_profile()
    modelled, _ = realistic.attach_book(f.drop(columns=["live", "disp_sell", "disp_buy"]), profile, fallback, "med")
    seg = realistic.entry_segment(f["timestamp"])[is_live]
    err = {}
    for side in ("disp_sell", "disp_buy"):
        e = (modelled[side].to_numpy()[is_live] - f[side].to_numpy()[is_live]) * 100  # bps
        err[side] = e
    table = pd.DataFrame({"segment": seg, "sell_err_bps": err["disp_sell"], "buy_err_bps": err["disp_buy"],
                          "sell_book_bps": f["disp_sell"].to_numpy()[is_live] * 100, "buy_book_bps": f["disp_buy"].to_numpy()[is_live] * 100})
    print("2. the cost table against the bar's own book (bps; table - book), by segment:")
    print(table.groupby("segment").agg(bars=("sell_err_bps", "size"), sell_book=("sell_book_bps", "median"),
                                       sell_err_med=("sell_err_bps", "median"), sell_err_abs=("sell_err_bps", lambda s: s.abs().median()),
                                       buy_book=("buy_book_bps", "median"), buy_err_med=("buy_err_bps", "median"),
                                       buy_err_abs=("buy_err_bps", lambda s: s.abs().median())).round(2).to_string())
    modelled.loc[~is_live, ["disp_sell", "disp_buy"]] = UNPAYABLE
    table_run = run_backtest(modelled, spec, params)["trades"]
    print(f"   trades with the table's width: {len(table_run)}")
    for _, t in table_run.iterrows():
        print(f"   table  {t['side']:5s} {t['entry_signal_ts']} -> {t['exit_signal_ts']} ({t['exit_reason']})")
    print(f"   (S0 table from {len(coverage)} weekday sessions; it includes these same minutes, so this is in-sample)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
