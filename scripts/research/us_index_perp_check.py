"""UNF/SPF against Binance's QQQ/SPY perps: what the grid's best cells rest on.

    python scripts/research/us_index_perp_check.py --pair unf_qqq_binance [--top 6]
    python scripts/research/us_index_perp_check.py --pair spf_spy_binance

Every money figure is also given as a return on the pair's capital (the two
legs' gross notional, unlevered; see lib/pairs.py).

1. **Does the futures price move while nobody trades?** For consecutive
   futures prints (same contract, same session) the log change between them
   is regressed on the perp leg's log change over the same minutes. A slope
   near 0 means the next print lands where the last one was whatever the
   perp did -- the book stood still and a stale print was executable. A slope
   near 1 means the next print has caught up with the perp: the book moved,
   and a fill at the stale print would not have been there.

2. **The top cells** (by Sharpe, at least 30 trades), net and return under:
   * engine      -- fills at the next bar; a futures leg with no print there
                    fills at its last print (the "sparse = unchanged" view);
   * fresh/stale -- the engine's trades split by whether both futures fills
                    were on a real print;
   * next print  -- both legs fill at the next minute in which the future
                    actually traded (the perp at that same minute's open);
   * fresh signal + next print -- the perp leg is also frozen between futures
                    prints, so a signal can only come from two real prices of
                    the same minute, and fills are at the next print;
   * +1 / +5 min -- both legs at their last price k minutes after the fill bar;
   * maker perp  -- Binance maker 2 bps instead of taker 5 (the perp leg
                    resting and filled at no extra cost);
   * futures book 3 ticks wide -- the futures half-crossing x3;
   * funding     -- Binance funding charged.
3. Monthly return by exit month, engine and next print, for the best cell.

Writes data/runs/grid_<pair>/check.txt.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from umc_perp_grid_check import delayed  # noqa: E402

GAP_BUCKETS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 60)]


# --------------------------------------------------------------------------
# frame variants
# --------------------------------------------------------------------------


def next_print(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill prices = the next minute with a real futures print, both legs."""
    f = frame.copy()
    n = len(f)
    native = f["tw_open"].notna().to_numpy()
    pos = pd.Series(np.where(native, np.arange(n), np.nan)).bfill()
    pos = pos.fillna(n - 1).astype(int).to_numpy()
    tw_open = frame["tw_open"].to_numpy()
    tw_fill = np.where(np.isfinite(tw_open[pos]), tw_open[pos], frame["tw_close_filled"].to_numpy()[pos])
    f["tw_open"] = tw_fill
    for col in ("overseas_open", "fx_open"):
        f[col] = frame[col].to_numpy()[pos]
    return f


def fresh_signal(frame: pd.DataFrame, spec) -> pd.DataFrame:
    """Hold the perp leg at its value in the last minute the future printed."""
    f = frame.copy()
    native = ~frame["tw_was_filled"].to_numpy()
    held = frame["overseas_close"].where(native).ffill().fillna(frame["overseas_close"])
    f["overseas_close"] = held.to_numpy()
    fair = f["overseas_close"] * f["fx_close"] / spec.share_ratio
    f["fair"] = fair
    f["spread"] = (fair - f["tw_close_filled"]) / (fair + f["tw_close_filled"]) * 200
    return f


def with_futures_crossing(spec, scale: float):
    """Scale only the futures half tick inside the displacement."""
    regimes = []
    for r in spec.regimes:
        half_tick = 0.5 * r.tick_size_twd / r.displacement_ref_price * 100
        regimes.append(dataclasses.replace(r, displacement=r.displacement + (scale - 1) * half_tick))
    return dataclasses.replace(spec, regimes=tuple(regimes))


# --------------------------------------------------------------------------
# 1. does the price move between prints
# --------------------------------------------------------------------------


def print_to_print(spec, frame: pd.DataFrame) -> pd.DataFrame:
    fut = pd.read_csv(spec.tw_bars)
    fut["timestamp"] = pd.to_datetime(fut["timestamp"], utc=True).dt.tz_convert(frame["timestamp"].dt.tz)
    # The futures prints sit somewhere inside their minutes, so each end of
    # the perp's change is taken at the middle of the minute (open+close)/2;
    # close(i) -> open(j) would shrink a 1-minute gap to nothing.
    indexed = frame.set_index("timestamp")
    leg = (indexed["overseas_open"] + indexed["overseas_close"]) / 2
    leg_open = leg
    fut = fut[fut["timestamp"].isin(leg.index)].reset_index(drop=True)
    # session break = a gap of more than 60 frame minutes or a contract change
    prev = fut.shift(1)
    gap = (fut["timestamp"] - prev["timestamp"]).dt.total_seconds() / 60
    same = fut["contract_month"].eq(prev["contract_month"]) & (gap <= 60)
    r_fut = np.log(fut["open"] / prev["close"]) * 1e4
    r_leg = (
        np.log(leg_open.reindex(fut["timestamp"]).to_numpy() / leg.reindex(prev["timestamp"]).to_numpy()) * 1e4
    )
    out = pd.DataFrame({"gap": gap, "r_fut": r_fut, "r_leg": r_leg})[same.to_numpy()]
    return out.dropna()


def regress(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, hi in GAP_BUCKETS:
        t = table[(table["gap"] >= lo) & (table["gap"] <= hi)]
        if len(t) < 30:
            continue
        x, y = t["r_leg"].to_numpy(), t["r_fut"].to_numpy()
        beta = float((x * y).sum() / (x * x).sum())
        resid = y - beta * x
        r2 = 1 - (resid**2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append(
            {
                "gap_min": f"{lo}-{hi}" if lo != hi else f"{lo}",
                "pairs": len(t),
                "slope_fut_on_perp": round(beta, 3),
                "R2": round(float(r2), 3),
                "sd_perp_move_bps": round(float(x.std()), 1),
                "sd_fut_move_bps": round(float(y.std()), 1),
                "sd_unexplained_bps": round(float(resid.std()), 1),
            }
        )
    return pd.DataFrame(rows).set_index("gap_min")


# --------------------------------------------------------------------------
# 2. top cells
# --------------------------------------------------------------------------


def stats(result: dict, capital: float, days: float) -> dict:
    s = result["summary"]
    net = s.get("net_pnl_twd", 0.0)
    return {
        "trades": s.get("n_trades", 0),
        "net_twd": net,
        "return_%": 100 * net / capital,
        "ann_simple_%": 100 * net / capital * 365 / days,
        "maxDD_%": 100 * s.get("max_drawdown", 0.0),
        "sharpe": s.get("sharpe_session", np.nan),
    }


def monthly(trades: pd.DataFrame, capital: float) -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    month = trades["exit_ts"].dt.strftime("%Y-%m")
    return trades.groupby(month)["net_pnl"].sum() / capital * 100


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--min-trades", type=int, default=30)
    args = ap.parse_args(argv)
    spec = get_pair(args.pair)
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    run = paths.run_dir(f"grid_{spec.name}")
    grid = pd.read_csv(run / "grid.csv")
    capital = spec.capital_twd
    days = (frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]).total_seconds() / 86400
    lines: list[str] = []

    def emit(title: str, obj) -> None:
        text = obj.to_string() if hasattr(obj, "to_string") else str(obj)
        lines.append(f"\n=== {title} ===\n{text}")
        print(lines[-1], flush=True)

    native = ~frame["tw_was_filled"]
    emit(
        f"{spec.name}: frame {frame['timestamp'].iloc[0]:%Y-%m-%d %H:%M} .. "
        f"{frame['timestamp'].iloc[-1]:%Y-%m-%d %H:%M} ({days:.1f} days), capital {capital:,.0f} TWD",
        f"frame minutes with a futures print: {native.mean():.1%}; "
        f"median minutes since the last print: "
        f"{frame.assign(k=native.cumsum()).groupby('k').cumcount().median():.0f}",
    )

    table = print_to_print(spec, frame)
    emit(
        "1. futures change between consecutive prints vs the perp's change over the same minutes "
        "(bps; slope 0 = book stood still, 1 = book followed the perp)",
        regress(table),
    )

    variants = {
        "engine": (frame, spec),
        "next_print": (next_print(frame), spec),
        "fresh_signal+next_print": (next_print(fresh_signal(frame, spec)), spec),
        "fresh_signal+next_print, perp maker": (
            next_print(fresh_signal(frame, spec)),
            dataclasses.replace(spec, overseas_fee_bps=2.0),
        ),
        "fill+1m": (delayed(frame, 1), spec),
        "fill+5m": (delayed(frame, 5), spec),
        "perp_maker_2bps": (frame, dataclasses.replace(spec, overseas_fee_bps=2.0)),
        "fut_book_3ticks": (frame, with_futures_crossing(spec, 3.0)),
    }
    top = (
        grid[grid["n_trades"] >= args.min_trades]
        .sort_values("sharpe_session", ascending=False)
        .head(args.top)
    )
    rows, splits, months = [], [], {}
    for rank, (_, c) in enumerate(top.iterrows()):
        p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
        cell = f"w{p.window} e{p.entry_z:g} x{p.exit_z:g}"
        for name, (f, s) in variants.items():
            r = run_backtest(f, s, p)
            rows.append({"cell": cell, "variant": name, **stats(r, capital, days)})
            if name == "engine":
                t = r["trades"]
                fresh = t["tw_entry_basis"].eq("open") & t["tw_exit_basis"].eq("open")
                hold = (t["exit_ts"] - t["entry_ts"]).dt.total_seconds() / 60
                splits.append(
                    {
                        "cell": cell,
                        "trades": len(t),
                        "both_fills_on_a_print": int(fresh.sum()),
                        "return_%_fresh": 100 * t.loc[fresh, "net_pnl"].sum() / capital,
                        "return_%_stale": 100 * t.loc[~fresh, "net_pnl"].sum() / capital,
                        "bps_per_trade_fresh": 1e4 * t.loc[fresh, "net_pnl"].sum()
                        / max(t.loc[fresh, "entry_notional"].sum(), 1),
                        "bps_per_trade_stale": 1e4 * t.loc[~fresh, "net_pnl"].sum()
                        / max(t.loc[~fresh, "entry_notional"].sum(), 1),
                        "median_hold_min": hold.median(),
                        "trades_per_day": len(t) / days,
                    }
                )
                if rank == 0:
                    months["engine"] = monthly(t, capital)
            if name == "next_print" and rank == 0:
                months["next_print"] = monthly(r["trades"], capital)
            if name == "fresh_signal+next_print" and rank == 0:
                months["fresh_signal+next_print"] = monthly(r["trades"], capital)
        r = run_backtest(frame, spec, dataclasses.replace(p, funding=True))
        rows.append({"cell": cell, "variant": "engine+funding", **stats(r, capital, days)})

    out = pd.DataFrame(rows)
    emit(
        f"2. top {args.top} cells by Sharpe (>= {args.min_trades} trades): return on {capital:,.0f} TWD",
        out.pivot_table(index="variant", columns="cell", values="return_%", sort=False).round(1),
    )
    emit("   annualised (simple, x365/days), %", out.pivot_table(
        index="variant", columns="cell", values="ann_simple_%", sort=False).round(0))
    emit("   trades", out.pivot_table(index="variant", columns="cell", values="trades", sort=False))
    emit("   max drawdown, % of capital", out.pivot_table(
        index="variant", columns="cell", values="maxDD_%", sort=False).round(2))
    emit("   engine trades split by futures fill basis", pd.DataFrame(splits).set_index("cell").round(2).T)
    if months:
        emit(f"3. monthly return % (exit month), {rows[0]['cell']}", pd.DataFrame(months).round(2))
    emit(
        "whole grid (engine fills)",
        f"{(grid['net_pnl_twd'] > 0).mean():.0%} of {len(grid)} cells net positive; "
        f"best return {100 * grid['period_return'].max():.1f}%, median {100 * grid['period_return'].median():.1f}%",
    )

    # 4. the whole grid on real prices only, taker and maker perp
    real = next_print(fresh_signal(frame, spec))
    maker = dataclasses.replace(spec, overseas_fee_bps=2.0)
    cells = []
    for _, c in grid.iterrows():
        p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
        for fee_name, s in (("taker", spec), ("maker", maker)):
            r = run_backtest(real, s, p)
            cells.append({"window": p.window, "entry_z": p.entry_z, "exit_z": p.exit_z,
                          "perp_fee": fee_name, **stats(r, capital, days)})
    whole = pd.DataFrame(cells)
    whole.to_csv(run / "grid_fresh_signal_next_print.csv", index=False)
    summary = whole.groupby("perp_fee").agg(
        cells=("return_%", "size"),
        positive=("return_%", lambda x: int((x > 0).sum())),
        best_return_pct=("return_%", "max"),
        median_return_pct=("return_%", "median"),
    )
    emit("4. whole grid, fresh signal + next-print fills (real prices only), return %", summary.round(2))
    best = whole.sort_values("return_%", ascending=False).head(5)
    emit("   best five cells", best.round(2).to_string(index=False))

    out.to_csv(run / "check_variants.csv", index=False)
    (run / "check.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
