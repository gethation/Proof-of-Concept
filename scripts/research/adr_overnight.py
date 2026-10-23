"""Three more TAIFEX stock futures against their ADRs, in the overnight window.

    python scripts/research/adr_overnight.py tw_book       # TAIFEX time & sales
    python scripts/research/adr_overnight.py feasibility   # phase 0, per pair
    python scripts/research/adr_overnight.py grid          # the preregistered grid
    python scripts/research/adr_overnight.py robust        # the plan's checks on the grid's cells

The question (2026-10-24): how much can ASE (3711, OZF / mini VPF ~ ASX),
Chunghwa Telecom (2412, DLF ~ CHT) and ChipMOS (8150, QUF ~ IMOS) earn, traded
while TAIFEX's day session and the ADR's IBKR OVERNIGHT session are both open?
These futures have no night session, so that window is the only one there is.
``docs/adr_overnight_plan.md`` holds the hypotheses, written after
``tw_book`` and ``feasibility`` and before ``grid``. Outputs go to
``data/runs/study_adr_overnight/``.

Every pair runs on the us_ovn frame: one session per Taipei day, ADR price
the quote mid, each fill charged half the bar's quoted ADR spread plus half
the futures tick at the bar's price. The engine's ``sharpe_session`` is
therefore a daily Sharpe here.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import (  # noqa: E402
    TRADING_DAYS_PER_YEAR,
    Params,
    audit_trades,
    load_spread_frame,
    run_backtest,
)
from ingest.taifex_ticks import (  # noqa: E402
    normalize_time_sales,
    read_csv_from_zip,
    select_front_month_ticks,
)
from lib import paths  # noqa: E402
from lib.pairs import TAIFEX_STOCK_TICKS, get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

OUT = paths.run_dir("study_adr_overnight")
PAIRS = ("ozf_asx", "vpf_asx", "dlf_cht", "quf_imos")
# CCF's day session is the reference book: the futures leg ccf_umc_ovn trades
# in the same hours, on a contract whose book was measured live.
PRODUCTS = ("OZF", "VPF", "DLF", "QUF", "CCF")
DAY_START = 8 * 60 + 45
DAY_END = 13 * 60 + 45


def tick_at(price: np.ndarray) -> np.ndarray:
    floors = np.array([f for f, _ in TAIFEX_STOCK_TICKS])
    ticks = np.array([t for _, t in TAIFEX_STOCK_TICKS])
    return ticks[np.searchsorted(floors, np.asarray(price, dtype=float), side="right") - 1]


def write_json(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {path}")


# --------------------------------------------------------------------------
# tw_book: the futures legs' books, from time & sales
# --------------------------------------------------------------------------


def load_day_ticks(cache: Path) -> pd.DataFrame:
    """Front-month OUTRIGHT prints in the day session, every product, every
    cached zip. Spread legs are dropped: their prices are implied, not a
    print against the book."""
    if cache.exists():
        return pd.read_pickle(cache)
    zips = sorted(paths.TAIFEX_RAW.glob("Daily_*.zip"))
    parts = {p: [] for p in PRODUCTS}
    for k, path in enumerate(zips):
        trade_date = path.stem.removeprefix("Daily_").replace("_", "-")
        raw = read_csv_from_zip(path)
        for product in PRODUCTS:
            parts[product].append(normalize_time_sales(raw, path, trade_date, product))
        if (k + 1) % 20 == 0:
            print(f"  read {k + 1}/{len(zips)} zips", flush=True)
    frames = []
    for product in PRODUCTS:
        t = pd.concat([p for p in parts[product] if not p.empty], ignore_index=True)
        t = t[t["leg_order"] == 0]
        t = select_front_month_ticks(t)
        t = t.assign(product=product)
        frames.append(t)
    ticks = pd.concat(frames, ignore_index=True)
    ts = pd.DatetimeIndex(ticks["timestamp"])
    minute = np.asarray(ts.hour) * 60 + np.asarray(ts.minute)
    ticks = ticks[(minute >= DAY_START) & (minute <= DAY_END)].copy()
    ticks = ticks.sort_values(["product", "timestamp", "_row_order"], kind="mergesort")
    ticks = ticks[["product", "source_trade_date", "timestamp", "contract_month", "price", "volume"]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    ticks.reset_index(drop=True).to_pickle(cache)
    return ticks.reset_index(drop=True)


def book_stats(t: pd.DataFrame) -> dict:
    """Day-session book facts from consecutive prints of one product.

    A one-tick book shows up as trade-to-trade changes of zero or one tick
    and a Roll half-spread near half a tick; a wider book as two-tick and
    larger bounces. Changes are measured within a trade date only, in the
    tick of the earlier print's tier.
    """
    t = t.sort_values("timestamp", kind="mergesort")
    price = t["price"].to_numpy(dtype=float)
    day = t["source_trade_date"].to_numpy()
    same = day[1:] == day[:-1]
    tick = tick_at(price[:-1])
    # in ticks of the earlier print's tier, rounded: 0.1-grid prices divide
    # by 0.1 into 0.9999... in floating point
    d = np.round((price[1:] - price[:-1]) / tick, 6)
    dp = d[same]
    nz = dp[dp != 0]
    # Roll: half-spread = sqrt(-cov(dp_t, dp_t-1)) on tick-normalised changes,
    # consecutive pairs inside one trade date, so a tier change cannot scale it
    pair_ok = same[1:] & same[:-1]
    a, b = d[1:][pair_ok], d[:-1][pair_ok]
    cov = float(np.cov(a, b)[0, 1]) if len(a) > 2 else float("nan")
    roll_half_ticks = float(np.sqrt(-cov)) if cov < 0 else 0.0
    days = pd.Series(t["source_trade_date"]).nunique()
    minutes = pd.DatetimeIndex(t["timestamp"]).floor("min")
    per_day = t.groupby("source_trade_date").agg(
        prints=("price", "size"),
        contracts=("volume", "sum"),
    )
    per_day["minutes"] = pd.Series(minutes, index=t.index).groupby(t["source_trade_date"]).nunique()
    month = pd.to_datetime(per_day.index).strftime("%Y-%m")
    price_bps = 1e4 * tick_at(price) / price
    return {
        "days": int(days),
        "prints_per_day_median": float(per_day["prints"].median()),
        "contracts_per_day_median": float(per_day["contracts"].median()),
        "minutes_with_a_print_per_day_median": float(per_day["minutes"].median()),
        "minutes_with_a_print_by_month_median": per_day["minutes"].groupby(month).median().to_dict(),
        "contracts_per_day_by_month_median": per_day["contracts"].groupby(month).median().to_dict(),
        "price_median": float(np.median(price)),
        "price_by_month_median": pd.Series(price, index=pd.DatetimeIndex(t["timestamp"]).strftime("%Y-%m"))
        .groupby(level=0).median().to_dict(),
        "tick_bps_median": float(np.median(price_bps)),
        "change_zero_share": float(np.mean(dp == 0)) if len(dp) else float("nan"),
        "nonzero_one_tick_share": float(np.mean(np.abs(nz) == 1)) if len(nz) else float("nan"),
        "nonzero_two_tick_share": float(np.mean(np.abs(nz) == 2)) if len(nz) else float("nan"),
        "nonzero_over_two_tick_share": float(np.mean(np.abs(nz) > 2)) if len(nz) else float("nan"),
        "roll_half_spread_ticks": roll_half_ticks,
    }


def tw_book() -> dict:
    # data/features is ignored and rebuilt: a pure function of data/raw
    cache = paths.FEATURES / "_cache" / "adr_overnight_day_ticks.pkl"
    ticks = load_day_ticks(cache)
    out = {}
    for product, t in ticks.groupby("product"):
        out[product] = book_stats(t)
        s = out[product]
        print(
            f"{product}: {s['days']} days, {s['prints_per_day_median']:.0f} prints / "
            f"{s['contracts_per_day_median']:.0f} contracts / {s['minutes_with_a_print_per_day_median']:.0f} "
            f"minutes a day; one-tick {s['nonzero_one_tick_share']:.1%}, two {s['nonzero_two_tick_share']:.1%}, "
            f">2 {s['nonzero_over_two_tick_share']:.1%}; Roll half {s['roll_half_spread_ticks']:.2f} ticks; "
            f"tick {s['tick_bps_median']:.1f} bps at {s['price_median']:.1f}"
        )
    write_json("tw_book.json", out)
    return out


# --------------------------------------------------------------------------
# feasibility: phase 0, per pair, on the us_ovn frames
# --------------------------------------------------------------------------


def load_frame(name: str) -> pd.DataFrame:
    return load_spread_frame(paths.feature(name, "spread_1m"), get_pair(name))


def read_ibkr(path: Path) -> pd.DataFrame:
    q = pd.read_csv(path)
    q["timestamp"] = pd.to_datetime(q["timestamp"], utc=True, format="mixed").dt.tz_convert(TAIPEI_TZ)
    return q


def window_clock_minutes(spec, frame: pd.DataFrame) -> pd.Series:
    """Per frame day: minutes from that day's first native futures bar to
    13:45 that sit inside the ADR's overnight session -- the window as the
    builder defines it, before any quote filter."""
    from features.spread import in_overnight_session

    tw = read_ibkr(spec.tw_bars)
    ts = pd.DatetimeIndex(tw["timestamp"])
    minute = np.asarray(ts.hour) * 60 + np.asarray(ts.minute)
    day_tw = tw[(minute >= DAY_START) & (minute <= DAY_END)]
    first = day_tw.groupby(pd.DatetimeIndex(day_tw["timestamp"]).normalize())["timestamp"].min()
    days = pd.DatetimeIndex(frame["timestamp"]).normalize().unique()
    out = {}
    for day in days:
        clock = pd.date_range(first[day], day + pd.Timedelta(minutes=DAY_END), freq="min")
        out[day] = int(in_overnight_session(clock).sum())
    return pd.Series(out)


def deviation(spread: pd.Series, window: int) -> pd.Series:
    return spread - spread.rolling(window).mean()


def half_life_bars(dev: np.ndarray, same_day: np.ndarray) -> float:
    """AR(1) on the deviation, consecutive bars inside one window only."""
    x, y = dev[:-1], dev[1:]
    ok = same_day & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 100:
        return float("nan")
    phi = float(np.dot(x[ok], y[ok]) / np.dot(x[ok], x[ok]))
    return float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else float("inf")


def gap_slopes(frame: pd.DataFrame, window: int) -> dict:
    """Of a deviation at a window's last bar, how much is left at the next
    window's first 15 minutes, its 11:00 bar and its last bar -- a
    no-intercept regression slope, all days and the large-deviation days."""
    sp = frame["spread"]
    dev = deviation(sp, window)
    sd = sp.rolling(window).std()
    ts = pd.DatetimeIndex(frame["timestamp"])
    day = ts.normalize()
    g = pd.DataFrame({"dev": dev.to_numpy(), "sd": sd.to_numpy(), "day": day, "ts": ts})
    by_day = g.groupby("day")
    last = by_day.tail(1).set_index("day")
    first15 = g[ts - day <= pd.Timedelta(minutes=9 * 60 + 15)].groupby("day")["dev"].mean()
    mid = g[(ts - day >= pd.Timedelta(hours=11)) & (ts - day < pd.Timedelta(hours=11, minutes=15))].groupby("day")["dev"].mean()
    days = list(last.index)
    rows = []
    for a, b in zip(days, days[1:]):
        rows.append(
            {
                "close_dev": last.loc[a, "dev"],
                "close_sd": last.loc[a, "sd"],
                "next_open15": first15.get(b, np.nan),
                "next_mid": mid.get(b, np.nan),
                "next_close": last.loc[b, "dev"],
            }
        )
    r = pd.DataFrame(rows).dropna()

    def slope(col: str, sub: pd.DataFrame) -> float:
        x, y = sub["close_dev"].to_numpy(), sub[col].to_numpy()
        return float(np.dot(x, y) / np.dot(x, x)) if len(sub) > 5 else float("nan")

    big = r[r["close_dev"].abs() > 1.5 * r["close_sd"]]
    # inside one window: of the deviation at its open (to 09:15), how much is
    # left at its own close -- the transfer studies' portable test
    same = pd.DataFrame({"open": first15, "close": last["dev"]}).dropna()
    x, y = same["open"].to_numpy(), same["close"].to_numpy()
    within = float(np.dot(x, y) / np.dot(x, x)) if len(same) > 5 else float("nan")
    return {
        "window": window,
        "within_window_slope_close_on_open": within,
        "days": int(len(r)),
        "slope_next_open15": slope("next_open15", r),
        "slope_next_11h": slope("next_mid", r),
        "slope_next_close": slope("next_close", r),
        "large_days": int(len(big)),
        "large_median_left_open15": float((big["next_open15"] / big["close_dev"]).median()) if len(big) else float("nan"),
        "large_median_left_close": float((big["next_close"] / big["close_dev"]).median()) if len(big) else float("nan"),
    }


def pair_facts(name: str) -> dict:
    spec = get_pair(name)
    frame = load_frame(name)
    ts = pd.DatetimeIndex(frame["timestamp"])
    day = ts.normalize()
    month = ts.strftime("%Y-%m")
    out: dict = {"pair": name, "share_ratio": spec.share_ratio, "multiplier": spec.multiplier}

    # 1. coverage: days, rows, and the share of window minutes quoted two-sided
    rows_per_day = pd.Series(1, index=day).groupby(level=0).sum()
    clock = window_clock_minutes(spec, frame)
    tw_all = read_ibkr(spec.tw_bars)
    tw_days = pd.DatetimeIndex(tw_all["timestamp"]).normalize()
    tw_day_bars = pd.Series(1, index=tw_days).groupby(level=0).sum()
    out["coverage"] = {
        "first": str(ts[0]),
        "last": str(ts[-1]),
        "futures_days": int(len(tw_day_bars)),
        "frame_days": int(len(rows_per_day)),
        "rows": int(len(frame)),
        "rows_per_day_median": float(rows_per_day.median()),
        "quoted_share_of_window_median": float((rows_per_day / clock.reindex(rows_per_day.index)).median()),
        "frame_days_by_month": rows_per_day.groupby(rows_per_day.index.strftime("%Y-%m")).size().to_dict(),
    }

    # 2. the ratio and the level
    implied = frame["overseas_close"] * frame["fx_close"] / frame["tw_close_filled"]
    out["level"] = {
        "implied_share_ratio_median": float(implied.median()),
        "implied_share_ratio_p05": float(implied.quantile(0.05)),
        "implied_share_ratio_p95": float(implied.quantile(0.95)),
        "spread_median": float(frame["spread"].median()),
        "spread_by_month_median": frame["spread"].groupby(month).median().round(3).to_dict(),
    }

    # 3. the ADR book, quoted
    mid = frame["overseas_close"]
    half = frame["overseas_half_spread"]
    half_bps = half / mid * 1e4
    minute = np.asarray(ts.hour) * 60 + np.asarray(ts.minute)
    phase = pd.cut(
        minute,
        bins=[0, 9 * 60, 9 * 60 + 30, 11 * 60, 12 * 60 + 30, 24 * 60],
        labels=["08:45-09:00", "09:00-09:30", "09:30-11:00", "11:00-12:30", "12:30-13:45"],
        right=False,
    )
    out["adr_book"] = {
        "half_spread_cents_median": float((half * 100).median()),
        "half_spread_cents_p25": float((half * 100).quantile(0.25)),
        "half_spread_cents_p75": float((half * 100).quantile(0.75)),
        "half_spread_cents_p90": float((half * 100).quantile(0.90)),
        "half_spread_bps_median": float(half_bps.median()),
        "half_spread_bps_by_month_median": half_bps.groupby(month).median().round(1).to_dict(),
        "half_spread_bps_by_phase_median": pd.Series(half_bps.to_numpy(), index=phase)
        .groupby(level=0, observed=True).median().round(1).to_dict(),
    }

    # 4. cost of one round trip, both legs, crossing only (% of notional)
    tw = frame["tw_close_filled"].to_numpy()
    tick = tick_at(tw)
    tw_half_pct = tick / 2 / tw * 100
    adr_half_pct = half_bps.to_numpy() / 100
    rt = 2 * (tw_half_pct + adr_half_pct)
    out["round_trip_crossing_pct"] = {
        "median": float(np.median(rt)),
        "p25": float(np.percentile(rt, 25)),
        "p75": float(np.percentile(rt, 75)),
        "futures_half_tick_share_median": float(np.median(tw_half_pct / (tw_half_pct + adr_half_pct))),
        "by_month_median": pd.Series(rt, index=month).groupby(level=0).median().round(3).to_dict(),
        "futures_tick_bps_by_month_median": pd.Series(tick / tw * 1e4, index=month).groupby(level=0).median().round(1).to_dict(),
    }

    # 5. liquidity, both legs, against one leg's position
    contracts = np.maximum(np.round(spec.leg_notional_twd / (spec.multiplier * tw)), 1)
    adr_qty = contracts * spec.multiplier * tw / (mid.to_numpy() * frame["fx_close"].to_numpy())
    trades = read_ibkr(spec.overseas_bars)
    tr = trades.set_index("timestamp").reindex(ts)
    printed = (tr["volume"].fillna(0) > 0).to_numpy()
    vol_day = pd.Series(tr["volume"].fillna(0).to_numpy(), index=day).groupby(level=0).sum()
    native = ~frame["tw_was_filled"].to_numpy()
    out["liquidity"] = {
        "adr_window_minutes_with_a_print": float(printed.mean()),
        "adr_window_minutes_with_a_print_by_month": pd.Series(printed, index=month).groupby(level=0).mean().round(3).to_dict(),
        "adr_window_volume_per_day_median": float(vol_day.median()),
        "adr_window_volume_per_day_by_month_median": vol_day.groupby(vol_day.index.strftime("%Y-%m")).median().round(0).to_dict(),
        "adr_window_days_with_no_print": int((vol_day == 0).sum()),
        "adr_per_leg_median": float(np.median(adr_qty)),
        "position_over_window_volume_median": float(np.median(adr_qty) / vol_day[vol_day > 0].median())
        if (vol_day > 0).any() else float("inf"),
        "contracts_per_leg_median": float(np.median(contracts)),
        "futures_rows_with_a_native_bar": float(native.mean()),
        "futures_staleness_minutes_p50": float(np.median(frame["tw_staleness_minutes"])),
        "futures_staleness_minutes_p90": float(np.percentile(frame["tw_staleness_minutes"], 90)),
    }

    # 6. dynamics: how big a deviation is, against what a round trip costs
    sp = frame["spread"]
    same_day = (day[1:] == day[:-1])
    dyn = {}
    for w in (300, 900, 1500):
        sd = sp.rolling(w).std()
        dev = deviation(sp, w)
        dyn[str(w)] = {
            "rolling_sd_median": float(sd.median()),
            "round_trip_in_sd_median": float(np.nanmedian(rt / sd.to_numpy())),
            "abs_dev_p90_in_round_trips": float(np.nanpercentile(np.abs(dev.to_numpy()) / rt, 90)),
            "half_life_bars": half_life_bars(dev.to_numpy(), same_day),
        }
    within = sp.groupby(day).std()
    dyn["within_window_sd_median"] = float(within.median())
    dyn["window_mean_change_abs_median"] = float(sp.groupby(day).mean().diff().abs().median())
    out["dynamics"] = dyn
    out["gap"] = [gap_slopes(frame, w) for w in (300, 900)]
    return out


def feasibility(pairs: tuple[str, ...] = PAIRS) -> dict:
    out = {name: pair_facts(name) for name in pairs}
    for name, f in out.items():
        c, b, r, l, d = f["coverage"], f["adr_book"], f["round_trip_crossing_pct"], f["liquidity"], f["dynamics"]
        print(
            f"{name}: {c['frame_days']}/{c['futures_days']} days, {c['rows_per_day_median']:.0f} rows/day "
            f"({c['quoted_share_of_window_median']:.0%} quoted); ratio {f['level']['implied_share_ratio_median']:.3f}; "
            f"ADR half {b['half_spread_cents_median']:.1f}c = {b['half_spread_bps_median']:.0f} bps; "
            f"round trip {r['median']:.2f}%; ADR prints {l['adr_window_minutes_with_a_print']:.0%} of minutes, "
            f"{l['adr_window_volume_per_day_median']:.0f}/day vs {l['adr_per_leg_median']:.0f} a leg; "
            f"futures native {l['futures_rows_with_a_native_bar']:.0%}; sd900 {d['900']['rolling_sd_median']:.3f}, "
            f"round trip = {d['900']['round_trip_in_sd_median']:.2f} sd"
        )
    if pairs == PAIRS:
        write_json("feasibility.json", out)
    else:
        print(json.dumps(out, indent=1, default=float))
    return out


# --------------------------------------------------------------------------
# grid: the preregistered sweep, carry and flat, per pair
# --------------------------------------------------------------------------

# Rows per window-day are ~280-300 (08:45-13:45, less any unquoted minute),
# so these are about 1, 2, 3 and 5 days of the window.
WINDOWS = [300, 600, 900, 1500]
ENTRY_Z = [1.5, 2.0, 2.5, 3.0]
EXIT_Z = [0.0, 0.5]
MIN_TRADES = 15
MIN_MEDIAN_TICKS = 2.0
MAX_SUB_TICK_SHARE = 0.15


def daily_equity(equity: pd.DataFrame) -> pd.Series:
    ts = pd.DatetimeIndex(equity["timestamp"])
    return pd.Series(equity["equity"].to_numpy(), index=ts.normalize()).groupby(level=0).last()


def sharpe_of(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def daily_returns(equity: pd.DataFrame, capital: float) -> pd.Series:
    """Session-end to session-end returns -- on us_ovn one session is one
    Taipei day, so this is the series behind the engine's sharpe_session
    (robust checks the two agree). ``capital`` converts them to TWD."""
    return daily_equity(equity).pct_change().dropna()


def daily_pnl(equity: pd.DataFrame, capital: float) -> pd.Series:
    """TWD equity change per session, the first against the starting capital."""
    d = daily_equity(equity)
    return d.diff().fillna(d.iloc[0] - capital)


def fill_liquidity(trades: pd.DataFrame, spec, frame: pd.DataFrame) -> dict:
    """Each fill's ADR quantity against that day's window volume, and whether
    the ADR printed at all in the fill minute."""
    if trades.empty:
        return {}
    tr = read_ibkr(spec.overseas_bars).set_index("timestamp")
    ts = pd.DatetimeIndex(frame["timestamp"])
    vol = tr["volume"].reindex(ts).fillna(0)
    day_vol = pd.Series(vol.to_numpy(), index=ts.normalize()).groupby(level=0).sum()
    fills = pd.concat([trades["entry_ts"], trades["exit_ts"]], ignore_index=True)
    qty = pd.concat([trades["qty"], trades["qty"]], ignore_index=True)
    fd = pd.DatetimeIndex(fills).normalize()
    share = qty.to_numpy() / day_vol.reindex(fd).to_numpy()
    printed = vol.reindex(pd.DatetimeIndex(fills)).to_numpy() > 0
    return {
        "fill_qty_median": float(qty.median()),
        "fill_over_day_window_volume_median": float(np.nanmedian(np.where(np.isfinite(share), share, np.inf))),
        "fills_on_a_day_with_no_print": float(np.mean(day_vol.reindex(fd).to_numpy() == 0)),
        "fills_in_a_minute_with_a_print": float(np.mean(printed)),
    }


def run_cell(name: str, frame: pd.DataFrame, params: Params) -> dict:
    spec = get_pair(name)
    result = run_backtest(frame, spec, params)
    audit_trades(frame, spec, result["trades"], displacement_scale=params.displacement_scale)
    return result


def cell_row(name: str, params: Params, result: dict) -> dict:
    s = result["summary"]
    t = result["trades"]
    hold = (
        (pd.DatetimeIndex(t["exit_ts"]) - pd.DatetimeIndex(t["entry_ts"])).total_seconds() / 3600
        if len(t) else pd.Index([])
    )
    return {
        "pair": name,
        "flat": params.session_flat,
        "window": params.window,
        "entry_z": params.entry_z,
        "exit_z": params.exit_z,
        "book": params.displacement_scale,
        "n_trades": s["n_trades"],
        "net_pnl_twd": s.get("net_pnl_twd", 0.0),
        "gross_pnl_twd": s.get("gross_pnl_twd", 0.0),
        "fill_costs_twd": s.get("fill_costs_twd", 0.0),
        "crossing_cost_share": s.get("crossing_cost_share", float("nan")),
        "sharpe_daily": s["sharpe_session"],
        "max_drawdown": s["max_drawdown"],
        "win_rate": s.get("win_rate", float("nan")),
        "median_ticks": s.get("median_ticks", float("nan")),
        "pct_under_1_tick": s.get("pct_trades_under_1_tick", float("nan")),
        "median_hold_hours": float(np.median(hold)) if len(hold) else float("nan"),
        "tw_entry_close_basis": s.get("tw_entry_fill_close_basis", float("nan")),
        "tw_exit_close_basis": s.get("tw_exit_fill_close_basis", float("nan")),
        "session_end_exits": int((t["exit_reason"] == "session_end").sum()) if len(t) else 0,
    }


def screen(table: pd.DataFrame) -> pd.DataFrame:
    """grid.py's four gates, on one (pair, flat) grid. Gate 4 compares the
    mean daily Sharpe of the cells one step away with the grid median."""
    table = table.copy()
    median = float(table["sharpe_daily"].median(skipna=True))
    lookup = table.set_index(["window", "entry_z", "exit_z"])["sharpe_daily"]
    axes = {"window": WINDOWS, "entry_z": ENTRY_Z, "exit_z": EXIT_Z}
    ok_nb = []
    for _, row in table.iterrows():
        vals = []
        for dim, values in axes.items():
            pos = values.index(row[dim])
            for step in (-1, 1):
                if 0 <= pos + step < len(values):
                    key = {d: row[d] for d in axes}
                    key[dim] = values[pos + step]
                    v = lookup.get((key["window"], key["entry_z"], key["exit_z"]))
                    if v is not None and np.isfinite(v):
                        vals.append(float(v))
        ok_nb.append(bool(vals) and float(np.mean(vals)) >= median)
    table["gate_trades"] = table["n_trades"] >= MIN_TRADES
    table["gate_median_ticks"] = table["median_ticks"] >= MIN_MEDIAN_TICKS
    table["gate_sub_tick"] = table["pct_under_1_tick"] <= MAX_SUB_TICK_SHARE
    table["gate_neighbours"] = ok_nb
    table["passes_screen"] = (
        table["gate_trades"] & table["gate_median_ticks"] & table["gate_sub_tick"] & table["gate_neighbours"]
    )
    return table


def grid() -> pd.DataFrame:
    rows = []
    for name in PAIRS:
        frame = load_frame(name)
        for flat in (False, True):
            for w in WINDOWS:
                for e in ENTRY_Z:
                    for x in EXIT_Z:
                        params = Params(window=w, entry_z=e, exit_z=x, session_flat=flat)
                        result = run_cell(name, frame, params)
                        rows.append(cell_row(name, params, result))
            print(f"{name} flat={flat}: done", flush=True)
    table = pd.concat(
        [screen(g) for _, g in pd.DataFrame(rows).groupby(["pair", "flat"], sort=False)],
        ignore_index=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "grid.csv", index=False)
    print(f"wrote {OUT / 'grid.csv'}")
    for (name, flat), g in table.groupby(["pair", "flat"], sort=False):
        best = g.sort_values("sharpe_daily", ascending=False).iloc[0]
        print(
            f"{name:9s} {'flat ' if flat else 'carry'}: {int(g['passes_screen'].sum())} of {len(g)} pass; "
            f"cells net>0 {int((g['net_pnl_twd'] > 0).sum())}; best Sharpe {best['sharpe_daily']:.2f} at "
            f"w{int(best['window'])} e{best['entry_z']:g}/x{best['exit_z']:g}: {int(best['n_trades'])} trades, "
            f"net {best['net_pnl_twd']:,.0f}, median {best['median_ticks']:.2f} ticks, "
            f"{best['pct_under_1_tick']:.0%} <1 tick"
        )
    return table


# --------------------------------------------------------------------------
# robust: the plan's checks, on the cells the grid hands over
# --------------------------------------------------------------------------


def robust_cells(table: pd.DataFrame) -> list[tuple[str, Params]]:
    """Every screened cell, and -- whether or not anything passed -- each
    (pair, flat) grid's best-Sharpe cell among those with >= 15 trades, so
    the checks say what the best the grid found is worth, not only whether
    it passed."""
    picks = []
    for (name, flat), g in table.groupby(["pair", "flat"], sort=False):
        chosen = g[g["passes_screen"]]
        enough = g[g["n_trades"] >= MIN_TRADES]
        if len(enough):
            chosen = pd.concat([chosen, enough.sort_values("sharpe_daily", ascending=False).head(1)])
        for _, r in chosen.drop_duplicates(["window", "entry_z", "exit_z"]).iterrows():
            picks.append(
                (name, Params(window=int(r["window"]), entry_z=float(r["entry_z"]),
                              exit_z=float(r["exit_z"]), session_flat=bool(flat)))
            )
    return picks


def walk_forward(name: str, frame: pd.DataFrame, flat: bool) -> dict:
    """Choose the cell on every month before a test month (expanding; best
    daily Sharpe among cells with >= 10 trades in the training months), score
    it on the test month. Every cell runs once on the full frame; months are
    read off its daily returns -- walk-forward invariance makes that the same
    as running on prefixes."""
    spec = get_pair(name)
    series = {}
    pnl = {}
    trades_by = {}
    for w in WINDOWS:
        for e in ENTRY_Z:
            for x in EXIT_Z:
                p = Params(window=w, entry_z=e, exit_z=x, session_flat=flat)
                res = run_backtest(frame, spec, p)
                series[(w, e, x)] = daily_returns(res["equity"], spec.capital_twd)
                pnl[(w, e, x)] = daily_pnl(res["equity"], spec.capital_twd)
                trades_by[(w, e, x)] = pd.DatetimeIndex(res["trades"]["exit_ts"]).normalize() if len(res["trades"]) else pd.DatetimeIndex([])
    months = sorted(set(next(iter(series.values())).index.strftime("%Y-%m")))
    oos = []
    oos_pnl = []
    picks = {}
    for k in range(2, len(months)):
        train, test = months[:k], months[k]
        best, best_s = None, -np.inf
        for key, r in series.items():
            in_train = r.index.strftime("%Y-%m").isin(train)
            n = int(trades_by[key].strftime("%Y-%m").isin(train).sum())
            if n < 10:
                continue
            s = sharpe_of(r[in_train])
            if np.isfinite(s) and s > best_s:
                best, best_s = key, s
        if best is None:
            continue
        picks[test] = {"cell": list(best), "train_sharpe": best_s}
        r = series[best]
        oos.append(r[r.index.strftime("%Y-%m") == test])
        q = pnl[best]
        oos_pnl.append(q[q.index.strftime("%Y-%m") == test])
        picks[test]["test_net_twd"] = float(oos_pnl[-1].sum())
    if not oos:
        return {"months_scored": 0}
    stitched = pd.concat(oos)
    return {
        "months_scored": len(oos),
        "oos_sharpe": sharpe_of(stitched),
        "oos_net_twd": float(pd.concat(oos_pnl).sum()),
        "picks": picks,
    }


def robust() -> pd.DataFrame:
    table = pd.read_csv(OUT / "grid.csv")
    rows = []
    monthly = []
    frames = {}
    for name, params in robust_cells(table):
        frame = frames.setdefault(name, load_frame(name))
        spec = get_pair(name)
        label = f"{name}_w{params.window}_e{params.entry_z:g}_x{params.exit_z:g}{'_flat' if params.session_flat else ''}"
        base = run_cell(name, frame, params)
        base["trades"].to_csv(OUT / f"trades_{label}.csv", index=False)
        row = cell_row(name, params, base)
        row["label"] = label
        row["passed_screen"] = bool(
            table[(table["pair"] == name) & (table["flat"] == params.session_flat)
                  & (table["window"] == params.window) & (table["entry_z"] == params.entry_z)
                  & (table["exit_z"] == params.exit_z)]["passes_screen"].iloc[0]
        )
        for k in (1.5, 2.0):
            res = run_cell(name, frame, replace(params, displacement_scale=k))
            row[f"net_book{k:g}"] = res["summary"].get("net_pnl_twd", 0.0)
            row[f"sharpe_book{k:g}"] = res["summary"]["sharpe_session"]
        # H6: no entries in each window's first 45 minutes, the widest ADR book
        blocked = run_cell(name, frame, replace(params, open_minutes=45.0, open_entry_z=99.0))
        bs = blocked["summary"]
        row["open45_n_trades"] = bs["n_trades"]
        row["open45_net_twd"] = bs.get("net_pnl_twd", 0.0)
        row["open45_sharpe"] = bs["sharpe_session"]
        row["open45_median_ticks"] = bs.get("median_ticks", float("nan"))
        r = daily_returns(base["equity"], spec.capital_twd)
        if abs(sharpe_of(r) - base["summary"]["sharpe_session"]) > 1e-9:
            raise RuntimeError(f"{label}: daily returns do not reproduce the engine's Sharpe")
        m = r.index.strftime("%Y-%m")
        by_month = r.groupby(m)
        day_pnl = daily_pnl(base["equity"], spec.capital_twd)
        month_pnl = day_pnl.groupby(day_pnl.index.strftime("%Y-%m")).sum()
        for month, g in by_month:
            monthly.append({"label": label, "month": month, "net_twd": float(month_pnl.get(month, 0.0)),
                            "sharpe": sharpe_of(g)})
        lomo = [sharpe_of(r[m != month]) for month in sorted(set(m))]
        row["months_positive"] = int((month_pnl > 0).sum())
        row["months"] = int(len(month_pnl))
        row["lomo_min_sharpe"] = float(np.nanmin(lomo))
        row["lomo_max_sharpe"] = float(np.nanmax(lomo))
        half = len(r) // 2
        row["sharpe_first_half"] = sharpe_of(r.iloc[:half])
        row["sharpe_second_half"] = sharpe_of(r.iloc[half:])
        row.update(fill_liquidity(base["trades"], spec, frame))
        rows.append(row)
        print(
            f"{label}: {row['n_trades']} trades, net {row['net_pnl_twd']:,.0f}, Sharpe {row['sharpe_daily']:.2f}; "
            f"x1.5 {row['net_book1.5']:,.0f} / x2 {row['net_book2']:,.0f}; months+ {row['months_positive']}/{row['months']}; "
            f"halves {row['sharpe_first_half']:.2f} / {row['sharpe_second_half']:.2f}", flush=True
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "robust.csv", index=False)
    pd.DataFrame(monthly).to_csv(OUT / "robust_monthly.csv", index=False)
    wf = {}
    for name in PAIRS:
        frame = frames.setdefault(name, load_frame(name))
        for flat in (False, True):
            key = f"{name}{'_flat' if flat else ''}"
            wf[key] = walk_forward(name, frame, flat)
            print(f"walk-forward {key}: {wf[key].get('months_scored')} months, "
                  f"OOS Sharpe {wf[key].get('oos_sharpe', float('nan')):.2f}, "
                  f"net {wf[key].get('oos_net_twd', float('nan')):,.0f}", flush=True)
    write_json("walk_forward.json", wf)
    return out


# --------------------------------------------------------------------------
# posthoc: not in the plan -- where a carried ozf_asx trade's money is made
# --------------------------------------------------------------------------


def gap_split(frame: pd.DataFrame, spec, trades: pd.DataFrame) -> pd.DataFrame:
    """Per trade: the mark-to-market change across every gap it was held
    through (a window's last bar close to the next window's first bar close),
    the rest of its gross, and its costs. Marks on the notional book, as the
    engine's equity is."""
    ts = pd.DatetimeIndex(frame["timestamp"])
    tw = frame["tw_close_filled"].to_numpy()
    os_ = frame["overseas_close"].to_numpy()
    fx = frame["fx_close"].to_numpy()
    day = ts.normalize()
    last = np.flatnonzero(np.r_[day[1:] != day[:-1], True])
    rows = []
    for _, t in trades.iterrows():
        e, x = ts.get_loc(t["entry_ts"]), ts.get_loc(t["exit_ts"])
        tw_dir, os_dir = (1, -1) if t["side"] == "short" else (-1, 1)

        def mark(i: int) -> float:
            return (
                (tw[i] - t["tw_entry"]) * spec.multiplier * t["contracts"] * tw_dir
                + os_dir * t["qty"] * (os_[i] * fx[i] - t["os_entry"] * t["fx_entry"])
            )

        gaps = [i for i in last if e <= i < x]
        gap_pnl = sum(mark(i + 1) - mark(i) for i in gaps)
        costs = t["gross_pnl"] - t["net_pnl"]
        tw_leg = (t["tw_exit"] - t["tw_entry"]) * spec.multiplier * t["contracts"] * tw_dir
        entry_minute = (t["entry_ts"] - t["entry_ts"].normalize()).total_seconds() / 60
        rows.append(
            {
                "entry_ts": t["entry_ts"],
                "exit_ts": t["exit_ts"],
                "side": t["side"],
                "entry_minute": entry_minute,
                "entry_phase": "open45" if entry_minute < 9 * 60 + 30 else "later",
                "gaps_held": len(gaps),
                "tw_leg": tw_leg,
                "adr_leg": t["gross_pnl"] - tw_leg,
                "gross": t["gross_pnl"],
                "gap_pnl": gap_pnl,
                "window_pnl": t["gross_pnl"] - gap_pnl,
                "costs": costs,
                "net": t["net_pnl"],
            }
        )
    return pd.DataFrame(rows)


def posthoc() -> dict:
    out = {}
    name = "ozf_asx"
    spec = get_pair(name)
    frame = load_frame(name)
    table = pd.read_csv(OUT / "grid.csv")
    carry = table[(table["pair"] == name) & (~table["flat"])]
    rows = []
    monthly = []
    for _, r in carry.iterrows():
        p = Params(window=int(r["window"]), entry_z=float(r["entry_z"]), exit_z=float(r["exit_z"]))
        res = run_backtest(frame, spec, p)
        day_pnl = daily_pnl(res["equity"], spec.capital_twd)
        month_pnl = day_pnl.groupby(day_pnl.index.strftime("%Y-%m")).sum()
        monthly.append({"window": p.window, "entry_z": p.entry_z, "exit_z": p.exit_z, **month_pnl.round(0).to_dict()})
        g = gap_split(frame, spec, res["trades"])
        held = g[g["gaps_held"] > 0]
        rows.append(
            {
                "window": p.window, "entry_z": p.entry_z, "exit_z": p.exit_z,
                "n_trades": len(g), "carried": len(held),
                "gross": g["gross"].sum(), "gap_pnl": g["gap_pnl"].sum(),
                "window_pnl": g["window_pnl"].sum(), "costs": g["costs"].sum(), "net": g["net"].sum(),
                "net_same_day_trades": g.loc[g["gaps_held"] == 0, "net"].sum(),
                "net_carried_trades": held["net"].sum(),
            }
        )
    split = pd.DataFrame(rows)
    split.to_csv(OUT / "posthoc_gap_split.csv", index=False)
    # month by month, every carry cell, and what the window's open looked like
    monthly = pd.DataFrame(monthly)
    monthly.to_csv(OUT / "posthoc_monthly_all_carry_cells.csv", index=False)
    months = [c for c in monthly.columns if c.startswith("20")]
    early = [m for m in months if "2026-03" <= m <= "2026-07"]
    late = [m for m in months if m >= "2026-08"]
    ts_ = pd.DatetimeIndex(frame["timestamp"])
    k = frame.groupby(ts_.normalize()).cumcount().to_numpy()
    dev = (frame["spread"] - frame["spread"].rolling(600).mean()).to_numpy()
    half_pct = (frame["overseas_half_spread"] / frame["overseas_close"] * 100).to_numpy()
    opening = pd.DataFrame({"m": ts_.strftime("%Y-%m"), "dev": np.abs(dev), "half": half_pct})[k < 15]
    out["by_month"] = {
        "median_cell_net_twd": monthly[months].median().round(0).to_dict(),
        "cells_late_monthly_mean_below_early": int(
            (monthly[late].sum(axis=1) / 2.5 < monthly[early].sum(axis=1) / len(early)).sum()
        ),
        "late_months_counted_as": 2.5,  # October's bars end on the 15th
        "open15_abs_dev_w600_p90": opening.groupby("m")["dev"].quantile(0.9).round(2).to_dict(),
        "open15_adr_half_pct_median": opening.groupby("m")["half"].median().round(2).to_dict(),
    }
    # the best carry cell, trade by trade
    best = carry.sort_values("sharpe_daily", ascending=False).iloc[0]
    p = Params(window=int(best["window"]), entry_z=float(best["entry_z"]), exit_z=float(best["exit_z"]))
    trades = run_backtest(frame, spec, p)["trades"]
    g = gap_split(frame, spec, trades)
    g.to_csv(OUT / "posthoc_best_carry_trades.csv", index=False)
    by_phase = g.groupby("entry_phase").agg(
        n=("net", "size"), net=("net", "sum"), gross=("gross", "sum"), costs=("costs", "sum"),
        tw_leg=("tw_leg", "sum"), adr_leg=("adr_leg", "sum"), gap_pnl=("gap_pnl", "sum"),
        win=("net", lambda v: float((v > 0).mean())),
    )
    print(by_phase.round(0))
    out["best_carry_cell"] = {
        "cell": [p.window, p.entry_z, p.exit_z],
        "by_entry_phase": by_phase.round(1).to_dict(orient="index"),
        "entry_minute_counts": g["entry_minute"].map(lambda m: f"{int(m // 60):02d}:{int(m % 60):02d}").value_counts().head(8).to_dict(),
        "tw_leg_total": float(g["tw_leg"].sum()),
        "adr_leg_total": float(g["adr_leg"].sum()),
        "gap_pnl_total": float(g["gap_pnl"].sum()),
        "gross_total": float(g["gross"].sum()),
        "costs_total": float(g["costs"].sum()),
    }
    # How fast the edge decays if the ADR entry fills k bars later than the
    # engine's next-bar fill (same-day bars only; the futures fill and every
    # cost unchanged): the ADR price moved against the trade in the meantime.
    ts = pd.DatetimeIndex(frame["timestamp"])
    day = ts.normalize()
    mid = frame["overseas_close"].to_numpy()
    fxc = frame["fx_close"].to_numpy()
    lag_rows = []
    for k in (1, 2, 5, 10, 30):
        delta = []
        for _, t in trades.iterrows():
            i = ts.get_loc(t["entry_ts"])
            j = min(i + k, len(ts) - 1)
            if day[j] != day[i] or ts[j] >= t["exit_ts"]:
                j = i  # no later bar in the same window before the exit: unchanged
            os_dir = -1 if t["side"] == "short" else 1
            # buying (selling) the ADR at a later mid: the change in the leg's PnL
            delta.append(-os_dir * t["qty"] * (mid[j] * fxc[j] - mid[i] * fxc[i]))
        delta = np.array(delta)
        lag_rows.append({"lag_bars": k, "gross_change_twd": float(delta.sum()),
                         "net_after": float(trades["net_pnl"].sum() + delta.sum()),
                         "open45_change_twd": float(delta[(g["entry_phase"] == "open45").to_numpy()].sum())})
    lag = pd.DataFrame(lag_rows)
    print(lag.round(0).to_string(index=False))
    out["best_carry_cell"]["adr_entry_lag"] = lag.round(1).to_dict(orient="records")
    # H6 beyond the one cell the plan named: the open block on every carry cell
    sweep = []
    for _, r in carry.iterrows():
        q = Params(window=int(r["window"]), entry_z=float(r["entry_z"]), exit_z=float(r["exit_z"]),
                   open_minutes=45.0, open_entry_z=99.0)
        s_ = run_backtest(frame, spec, q)["summary"]
        sweep.append({"window": q.window, "entry_z": q.entry_z, "exit_z": q.exit_z,
                      "net": r["net_pnl_twd"], "net_open45_blocked": s_.get("net_pnl_twd", 0.0),
                      "n": r["n_trades"], "n_open45_blocked": s_["n_trades"]})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "posthoc_open45_all_carry_cells.csv", index=False)
    out["open45_block_all_carry_cells"] = {
        "cells_net_falls": int((sweep["net_open45_blocked"] < sweep["net"]).sum()),
        "cells": int(len(sweep)),
        "net_kept_median": float((sweep["net_open45_blocked"] / sweep["net"]).median()),
        "trades_kept_median": float((sweep["n_open45_blocked"] / sweep["n"]).median()),
    }
    out["gap_split_all_carry_cells"] = {
        "gap_share_of_gross_median": float((split["gap_pnl"] / split["gross"]).median()),
        "cells_where_window_pnl_net_of_costs_is_negative": int(((split["window_pnl"] - split["costs"]) < 0).sum()),
        "cells": int(len(split)),
    }
    print(split.round(0).to_string(index=False))
    write_json("posthoc.json", out)
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["tw_book", "feasibility", "grid", "robust", "posthoc"])
    parser.add_argument("--pairs", default=None, help="feasibility only: a comma list, printed not written")
    args = parser.parse_args(argv)
    if args.step == "feasibility" and args.pairs:
        feasibility(tuple(args.pairs.split(",")))
    else:
        globals()[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
