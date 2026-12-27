"""How close is the backtest to the Lux dry-run, trade by trade and in TWD?

    python scripts/research/tmf_ewtperp_dryrun_fit.py --store <live_tmf_ewtperp_dryrun.sqlite3>

docs/tmf_ewtperp_realism.md. Read-only on the Lux store (sqlite mode=ro).
tmf_ewtperp_dryrun_check.py asks whether the engine decides what Lux decided
since its last start; this asks about the money, over the whole record, and then
carries what the record measured back to the June-November backtest.

1. The record. Every bar with the statistics, the spread and the book Lux
   recorded, one lot, the account's fee, filled at the signal
   (Params.fill_at="signal"). The engine must take Lux's trades on Lux's minutes
   and end within a few TWD of each.
2. The approximations. The same bars, giving up one recorded thing at a time:
   the engine's own window for the statistics, a later moment for the fill, a
   table for the book. What each costs is how far a backtest that has to do
   without it stands from the dry-run. The next bar's open is the first quote Lux
   recorded in the next minute, about a second on.
3. The rule after the ex-dividend (--ex-settle-minutes), which the dry-run did
   not have.
4. The history. The registered cell on 2026-06..11 with the book the dry-run met,
   minute by minute of the clock, in place of three sessions of samples.

What Lux made is worked out here from the prices its simulated orders filled at.
Its own column for that, executed_net_pnl_twd, is wrong on the rows a dry-run
wrote before the fill price was kept in USD: it converts a TWD price to TWD again.

Lux books no funding in a dry-run; every table says what it would have been.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest.engine import Params, audit_trades, load_spread_frame, run_backtest, signal_stats  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from tmf_ewtperp_dryrun_check import UNPAYABLE, frame_of  # noqa: E402
from tmf_ewtperp_grid import delayed  # noqa: E402
from tmf_ewtperp_realistic import (  # noqa: E402
    ACCOUNT_FEE_BPS,
    CELL,
    OUT as REALISTIC,
    TMF_HALF_POINTS,
    session_keys,
)

OUT = paths.RUNS / "study_tmf_ewtperp_dryrun_fit"
SAME_TRADE_TWD = 15.0  # part 1 passes when no trade is further from Lux than this
PERP = "EWT_PERP"
PERP_SYMBOL, FX_SYMBOL = "EWT/USDT:USDT", "USDT/TWD"


def first_quotes(db: sqlite3.Connection, bars: pd.DataFrame, ratio: float) -> pd.DataFrame:
    """The first quote of each bar's minute, as the bar would state it: the open.

    The last quote of the minute must be the bar itself, which is what says these
    are the quotes the bars were made of.
    """
    minute = bars["timestamp"].str.slice(0, 16)
    out = {}
    for name, pick in (("open", "min"), ("close", "max")):
        ticks = pd.read_sql(
            "SELECT source, symbol, substr(observed_at, 1, 16) AS minute, price, "
            f"{pick}(tick_id) FROM market_ticks GROUP BY source, symbol, minute", db
        )
        at = ticks.set_index(["source", "symbol", "minute"])["price"]
        leg = {
            source: at.reindex(pd.MultiIndex.from_arrays([[source] * len(bars), symbol, minute])).to_numpy(dtype=float)
            for source, symbol in (("binance", [PERP_SYMBOL] * len(bars)), ("bitopro", [FX_SYMBOL] * len(bars)),
                                   ("fubon_ccf", bars["ccf_symbol"]))
        }
        out[f"tw_{name}"] = leg["fubon_ccf"]
        out[f"fair_{name}"] = leg["binance"] * leg["bitopro"] / ratio
    quotes = pd.DataFrame(out)
    if quotes.isna().any().any():
        raise SystemExit("a bar without quotes in its own minute")
    if not (np.allclose(quotes["tw_close"], bars["ccf_close_filled"], rtol=1e-12, atol=0)
            and np.allclose(quotes["fair_close"], bars["umc_twd_fair"], rtol=1e-12, atol=0)):
        raise SystemExit("the last quotes of a minute are not its bar: these are not the bars' quotes")
    return quotes


def load(store: Path, ratio: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True, timeout=30)
    columns = "timestamp, ccf_close_filled, ccf_was_filled, umc_twd_fair, spread, ccf_symbol"
    seed = pd.read_sql(f"SELECT {columns} FROM warmup_bars ORDER BY timestamp", db)
    bars = pd.read_sql(
        f"SELECT {columns}, spread_mean, spread_std, short_spread, long_spread FROM bars ORDER BY row_index", db
    )
    trades = pd.read_sql(
        "SELECT trade_id, entry_idx, exit_idx, entry_time, exit_time, direction, umc_units, ccf_units, "
        "gross_pnl_twd, total_fee_twd, net_pnl_twd FROM trades ORDER BY trade_id", db
    )
    legs = pd.read_sql("SELECT row_index, broker, price FROM execution_legs", db)
    bars = bars.join(first_quotes(db, bars, ratio)[["tw_open", "fair_open"]])
    db.close()
    legs["leg"] = np.where(legs["broker"] == PERP, "perp", "tmf")
    price = legs.set_index(["row_index", "leg"])["price"]
    if price.index.has_duplicates:
        raise SystemExit("two orders for one leg on one bar: this reads single fills only")
    # both legs' prices are TWD (the perp's is per EWT), as the orders were priced
    trades["filled_net"] = [
        t.umc_units * (price[t.exit_idx, "perp"] - price[t.entry_idx, "perp"])
        + t.ccf_units * (price[t.exit_idx, "tmf"] - price[t.entry_idx, "tmf"])
        - t.total_fee_twd
        for t in trades.itertuples()
    ]
    for side in ("entry", "exit"):
        trades[f"{side}_ts"] = pd.to_datetime(trades[f"{side}_time"], utc=True).dt.tz_convert("Asia/Taipei")
    trades["side"] = np.where(trades["direction"].str.startswith("long_umc"), "long", "short")
    return seed, bars, trades


def contracts(seed: pd.DataFrame, bars: pd.DataFrame, ratio: float) -> list[pd.DataFrame]:
    """One frame per TMF contract, each as Lux held it: the last with the seed
    its statistics started from. The seed of an earlier contract is not kept, so
    that one's window fills on its own first bars."""
    out = []
    for symbol, part in bars.groupby("ccf_symbol", sort=False):
        own = seed[(seed["ccf_symbol"] == symbol) & (seed["timestamp"] < part["timestamp"].iloc[0])]
        f = frame_of(own, part, ratio)
        for column, quote, scale in (("tw_open", "tw_open", 1.0), ("overseas_open", "fair_open", ratio)):
            f.loc[f["live"], column] = part[quote].to_numpy(dtype=float) * scale
        f["stat_mean"] = np.concatenate([np.full(len(own), np.nan), part["spread_mean"]])
        f["stat_std"] = np.concatenate([np.full(len(own), np.nan), part["spread_std"]])
        out.append(f)
    return out


def clock_table(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """The median width of each side per half hour of the clock, bps, both legs."""
    live = pd.concat([f[f["live"]] for f in frames], ignore_index=True)
    _, key, opened = session_keys(live["timestamp"])
    return (
        live.assign(key=key, opened=opened)
        .groupby("key")
        .agg(sell=("disp_sell", "median"), buy=("disp_buy", "median"), bars=("live", "size"),
             sessions=("opened", "nunique"))
        .mul({"sell": 100, "buy": 100, "bars": 1, "sessions": 1})
    )


def with_table(frame: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """``frame`` priced by the clock; half hours the dry-run never traded take the
    night's level outside US hours. Seed bars stay unpayable."""
    is_day, key, _ = session_keys(frame["timestamp"])
    quiet = table[table.index.str.startswith("N ") & ~table.index.isin(_us_hours())]
    out, missing = frame.copy(), None
    for column, name in (("disp_sell", "sell"), ("disp_buy", "buy")):
        width = pd.Series(key).map(table[name]).to_numpy(dtype=float, copy=True)
        missing = np.isnan(width)
        if (missing & is_day).any():
            raise SystemExit("the day session's half hours must all be measured")
        width[missing] = quiet[name].median()
        out[column] = width / 100
        if "live" in frame:
            out.loc[~frame["live"].to_numpy(), column] = UNPAYABLE
    return out, int(missing.sum())


def _us_hours() -> list[str]:
    return [f"N {h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 30) if (h, m) >= (9, 30)]


def run(frames: list[pd.DataFrame], spec, params: Params) -> pd.DataFrame:
    """The trades over the contracts, one after the other: flat at each one's end."""
    out = []
    for f in frames:
        f = f.drop(columns="live")
        trades = run_backtest(f, spec, params)["trades"]
        audit_trades(f, spec, trades, book_cost=params.book_cost, fill_at=params.fill_at)
        out.append(trades)
    return pd.concat([t for t in out if len(t)], ignore_index=True)


def beside(lux: pd.DataFrame, engine: pd.DataFrame) -> pd.DataFrame:
    """Lux's trades and the engine's, joined on the minute and side of entry."""
    e = engine.assign(
        entry_ts=engine["entry_signal_ts"], exit_ts=engine["exit_signal_ts"].fillna(engine["exit_ts"]),
        net=engine["net_pnl"] + engine["funding_twd"], funding=-engine["funding_twd"],
    )[["entry_ts", "side", "exit_ts", "net", "funding"]]
    both = lux[["entry_ts", "side", "exit_ts", "filled_net"]].merge(
        e, on=["entry_ts", "side"], how="outer", suffixes=("_lux", "_engine")
    )
    both["diff"] = both["net"] - both["filled_net"]
    return both.sort_values("entry_ts").reset_index(drop=True)


def show(both: pd.DataFrame) -> str:
    when = lambda s: s.dt.strftime("%m-%d %H:%M").fillna("-")  # noqa: E731
    return both.assign(
        entry_ts=when(both["entry_ts"]), exit_ts_lux=when(both["exit_ts_lux"]), exit_ts_engine=when(both["exit_ts_engine"])
    ).to_string(index=False, na_rep="-", float_format=lambda v: f"{v:,.1f}")


def verdict(name: str, both: pd.DataFrame) -> dict:
    lux, engine = both["filled_net"].notna(), both["net"].notna()
    return {
        "run": name,
        "trades": int(engine.sum()),
        "same_entry": int((lux & engine).sum()),
        "same_entry_and_exit": int((lux & engine & (both["exit_ts_lux"] == both["exit_ts_engine"])).sum()),
        "lux_only": int((lux & ~engine).sum()),
        "engine_only": int((engine & ~lux).sum()),
        "net_twd": both["net"].sum(),
        "off_from_lux_twd": both["net"].sum() - both["filled_net"].sum(),
        "worst_same_trade_twd": both["diff"].abs().max(),
        "funding_twd": both["funding"].sum(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--ex-settle-minutes", type=float, default=60.0, help="part 3's rule (Lux's setting)")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    listed = get_pair("tmf_ewtperp")
    spec = replace(listed, tw_lots=1, overseas_fee_bps=ACCOUNT_FEE_BPS)
    window, entry_z, exit_z = CELL
    seed, bars, lux = load(args.store, spec.share_ratio)
    if bars[["short_spread", "long_spread"]].isna().any().any():
        raise SystemExit("a bar without a two-sided book: the fit needs every one")
    frames = contracts(seed, bars, spec.share_ratio)
    lines = [
        f"store {args.store.name}: {len(bars):,} bars {bars['timestamp'].iloc[0]} .. {bars['timestamp'].iloc[-1]}",
        f"Lux: {len(lux)} trades; net at the fills {lux['filled_net'].sum():+,.0f} TWD, at mid {lux['net_pnl_twd'].sum():+,.0f}",
        "",
    ]

    # 1. the record
    base = Params(window, entry_z, exit_z, book_cost="frame", fill_at="signal", sigma_ddof=0, funding=True)
    record = beside(lux, run(frames, spec, replace(base, stats_source="frame", sigma_ddof=1)))
    record.to_csv(OUT / "trades.csv", index=False)
    first = verdict("the record", record)
    ok = (first["same_entry_and_exit"] == len(lux) == first["trades"]
          and first["worst_same_trade_twd"] <= SAME_TRADE_TWD)
    lines += ["1. the record: Lux's statistics, book and moment of fill. Net TWD at the fills, before funding",
              show(record), f"   {'PASS' if ok else 'FAIL'}: worst trade {first['worst_same_trade_twd']:.1f} TWD off", ""]

    # 2. one recorded thing less at a time
    table = clock_table(frames)
    table.to_csv(OUT / "book_by_clock.csv")
    priced = [with_table(f, table)[0] for f in frames]
    s0 = pd.read_csv(REALISTIC / "book_cost_profile.csv").set_index("key")
    points = np.where(s0.index.str.startswith("D "), TMF_HALF_POINTS["day"], TMF_HALF_POINTS["night"])
    tmf = points / bars["ccf_close_filled"].median() * 1e4
    s0 = pd.DataFrame({"sell": s0["sell_med"] + tmf, "buy": s0["buy_med"] + tmf})
    variants = {
        "own window": (frames, spec, base),
        "own window, next open": (frames, spec, replace(base, fill_at="next_open")),
        "own window, a minute later": ([delayed(f, 1) for f in frames], spec, replace(base, fill_at="next_open")),
        "own window, five minutes later": ([delayed(f, 5) for f in frames], spec, replace(base, fill_at="next_open")),
        "own window, clock table": (priced, spec, base),
        "own window, clock table of 3 sessions": ([with_table(f, s0)[0] for f in frames], spec, base),
        "own window, the registered 12 bps and fee": (frames, replace(listed, tw_lots=1), replace(base, book_cost="regime")),
    }
    rows = [first]
    for name, (fs, s, p) in variants.items():
        if p.book_cost == "regime":
            # a regime width cannot keep the seed out of the market: cut its trades instead
            trades = run(fs, s, p)
            starts = [(f["timestamp"][f["live"]].iloc[0], f["timestamp"].iloc[-1]) for f in fs]
            trades = trades[[any(a <= ts <= b for a, b in starts) for ts in trades["entry_signal_ts"]]]
        else:
            trades = run(fs, s, p)
        rows.append(verdict(name, beside(lux, trades)))

    # 3. the rule Lux has now
    ruled = [run([f], spec, replace(base, ex_settle_minutes=args.ex_settle_minutes)) for f in frames]
    after = beside(lux, pd.concat(ruled, ignore_index=True))
    rows.append(verdict(f"own window, ex-dividend rule {args.ex_settle_minutes:g} min", after))
    fit = pd.DataFrame(rows)
    fit.to_csv(OUT / "fit.csv", index=False)
    # how far the engine's own statistics are from the recorded ones
    gaps = []
    for f in frames:
        mean, std, _ = signal_stats(f["spread"].to_numpy(), pd.DatetimeIndex(f["timestamp"]), spec, base)
        gaps.append(pd.DataFrame({"mean": np.abs(mean - f["stat_mean"]), "sigma": np.abs(std / f["stat_std"] - 1)}).dropna())
    gap = pd.concat(gaps)
    lines += [
        "2. and 3. one recorded thing less at a time (net at the fills, before funding)",
        fit.to_string(index=False, float_format=lambda v: f"{v:,.0f}"),
        f"   own window against Lux's, {len(gap):,} bars: mean off {gap['mean'].median():.2g} at the median and "
        f"{gap['mean'].max():.2g} at worst, sigma {gap['sigma'].median():.2%} and {gap['sigma'].max():.2%}",
        "", "3. trades under the ex-dividend rule", show(after), "",
    ]

    # 4. the history, with the book the dry-run met
    history = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    met, guessed = with_table(history, table)
    cell = Params(window, entry_z, exit_z, funding=True)
    spec4 = replace(listed, overseas_fee_bps=ACCOUNT_FEE_BPS)
    out = []
    for name, f, s, p in (
        ("registered: 12 bps, fee 5", history, listed, cell),
        ("the dry-run's book, fee 4", met, spec4, replace(cell, book_cost="frame")),
    ):
        for fill, k in (("signal", 0), ("next open", 0), ("+1m", 1), ("+5m", 5)):
            r = run_backtest(delayed(f, k), s, replace(p, fill_at="signal" if fill == "signal" else "next_open"))
            out.append({"book": name, "fill": fill, "trades": r["summary"]["n_trades"], "net_twd": r["summary"]["net_pnl_twd"],
                        "return_pct": r["summary"]["period_return"] * 100, "max_dd_pct": r["summary"]["max_drawdown"] * 100})
    study = pd.read_csv(REALISTIC / "cell.csv").query("variant == 'realistic'")
    out[4:4] = [
        {"book": "3 sessions' book, fee 4 (the study's)", "fill": {"engine": "next open"}.get(c.fill, c.fill),
         "trades": c.n_trades, "net_twd": c.net_pnl_twd, "return_pct": c.period_return * 100,
         "max_dd_pct": c.max_drawdown * 100}
        for c in study.itertuples()
    ]
    hist = pd.DataFrame(out)
    hist.to_csv(OUT / "history.csv", index=False)
    lines += [
        f"4. the history, w{window} e{entry_z:g} x{exit_z:g}, {history['timestamp'].iloc[0]:%Y-%m-%d} .. "
        f"{history['timestamp'].iloc[-1]:%Y-%m-%d}, funding charged; {guessed:,} of {len(history):,} bars in half hours "
        "the dry-run never traded",
        hist.to_string(index=False, float_format=lambda v: f"{v:,.1f}"),
        "", "the dry-run's book by the clock (bps a side, both legs; D = Taipei, N = New York)",
        table.round(2).to_string(),
    ]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
