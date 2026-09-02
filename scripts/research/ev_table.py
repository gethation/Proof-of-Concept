"""Expected-value table for a second tranche: what one more contract earns,
conditional on the state it is added in.

    python scripts/research/ev_table.py --pair qff_tsm --window 2340 --entry-z 1.5 --exit-z 0.25
    python scripts/research/ev_table.py --pair qff_tsm --window 2340 --entry-z 2 --exit-z 0 \
        --entry-sessions night --exit-sessions night
    python scripts/research/ev_table.py --self-test

The question. A baseline trade is open. At some later bar the spread has gone
further out (or not), the rolling mean has drifted after it (or not), and it
is some time of day. If ONE MORE CONTRACT were added at the next bar's open
and closed together with the baseline trade -- same exit bar, same fill
basis -- what would it net? Tabulate that by state, and the add rule becomes
a threshold read off the table instead of a rule guessed first and backtested
second.

The state is measured in the FROZEN frame of the entry, not the rolling one:

    d      = (spread - mean@signal) / std@signal, oriented so that d > 0 means
             "further from the mean in the direction that opened the trade"
             (adverse to the position), for either side
    delta  = d - d@signal : how far beyond the entry level the spread has gone,
             in entry-time sigmas. The rolling z cannot see a slow drift (its
             mean follows the spread); delta can. And for any common exit,
             PnL(unit added at delta) - PnL(unit at entry) ~ delta x sigma x N/100
             up to the leg arithmetic, so delta is the natural ladder coordinate.
    zshift = oriented rolling z now - oriented rolling z at signal: what the
             engine's own z would have said. delta up with zshift flat is the
             hidden-drift case; delta flat with zshift down is goalpost drift.
    session: tw_day | night_pre_us | us_cash | night_post_us | night_us_closed,
             NYSE regular hours taken on the New York clock (DST-safe) with the
             exchange's full-day closures listed below.
    elapsed_minutes since the tranche-1 fill (wall clock) and elapsed_bars.

The label is the net TWD PnL of one contract (and its matching overseas qty)
filled at bar i+1's open after a state read at bar i's close, charged full
entry costs there and full exit costs at the baseline exit, closed at the
baseline trade's own exit fill. Also in ticks at the tick in force at the add.
Eligibility mirrors the engine: the fill bar must allow entries and follow the
signal bar within the entry-delay budget, and must precede the exit fill.

Two tables come out:

1. bar-level EV by (delta bin x session), by hidden-drift class, and by
   elapsed time for the near-entry ("hovering") bars. Bars inside one trade
   are one cluster, so the standard error is clustered by trade and a
   trade-weighted mean is reported beside the bar-weighted one.
2. first-touch: for each delta threshold, the FIRST eligible bar per trade at
   which delta >= threshold, with and without excluding us_cash. That is what
   a ladder rung would actually do -- fire once -- so it is the pre-check for
   any ladder rule, with the tranche-1 unit PnL of the same trades beside it.

Consistency guard: the unit PnL of a hypothetical add placed exactly at the
baseline's own entry fill, times the baseline's contract count, must equal the
engine's recorded net PnL for that trade (exact under the bps fee model; the
IBKR per-share minimum breaks proportionality, so under that model the guard
is reported, not enforced).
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
    DAY_END_MINUTE,
    DAY_START_MINUTE,
    Params,
    asi8_ns,
    build_masks,
    compute_signals,
    fill_prices,
    leg_costs,
    load_spread_frame,
    resolve_regimes,
    run_backtest,
)
from lib import paths  # noqa: E402
from lib.pairs import PairSpec, get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ, format_taipei  # noqa: E402

NY_TZ = "America/New_York"
NYSE_OPEN_MINUTE = 9 * 60 + 30
NYSE_CLOSE_MINUTE = 16 * 60
# NYSE full-day closures. A missing entry mislabels one night as us_cash;
# extend when the sample grows past this list.
NYSE_HOLIDAYS = frozenset(
    {
        "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
        "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
        "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
        "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    }
)

SESSIONS = ["tw_day", "night_pre_us", "us_cash", "night_post_us", "night_us_closed"]
DELTA_EDGES = [-np.inf, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, np.inf]
ELAPSED_EDGES = [0, 60, 180, 360, 720, 1440, np.inf]
FIRST_TOUCH_THRESHOLDS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
D_CAP = 3.5  # beyond this the old study found reversion edge gone/reversed
NEAR = 0.25  # half-width of "near entry" in sigma units


# --------------------------------------------------------------------------
# state helpers
# --------------------------------------------------------------------------


def rolling_stats(spread: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    rolling = pd.Series(spread).rolling(window, min_periods=window)
    return rolling.mean().to_numpy(), rolling.std(ddof=1).to_numpy()


def session_buckets(index: pd.DatetimeIndex) -> np.ndarray:
    """One of SESSIONS per bar. TAIFEX day bars are tw_day; night bars are
    split on the New York clock into before / during / after NYSE regular
    hours, or night_us_closed on an NYSE weekend or holiday."""
    minute = np.asarray(index.hour) * 60 + np.asarray(index.minute)
    day = (minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)
    ny = index.tz_convert(NY_TZ)
    ny_minute = np.asarray(ny.hour) * 60 + np.asarray(ny.minute)
    ny_open = (np.asarray(ny.weekday) < 5) & ~np.isin(
        np.asarray(ny.strftime("%Y-%m-%d")), sorted(NYSE_HOLIDAYS)
    )
    rth = ny_open & (ny_minute >= NYSE_OPEN_MINUTE) & (ny_minute < NYSE_CLOSE_MINUTE)
    out = np.where(
        day,
        "tw_day",
        np.where(
            rth,
            "us_cash",
            np.where(
                ~ny_open,
                "night_us_closed",
                np.where(ny_minute < NYSE_OPEN_MINUTE, "night_pre_us", "night_post_us"),
            ),
        ),
    )
    return out.astype(object)


def classify(delta: np.ndarray, zshift: np.ndarray) -> np.ndarray:
    """The reading of (frozen delta, rolling z shift) as a drift class."""
    out = np.full(len(delta), "near_entry", dtype=object)
    out[(delta >= NEAR) & (zshift >= NEAR)] = "both_up"
    out[(delta >= NEAR) & (zshift < NEAR)] = "drift_hidden"
    out[(delta < NEAR) & (delta > -NEAR) & (zshift <= -NEAR)] = "goalpost"
    out[delta <= -NEAR] = "retraced"
    out[~np.isfinite(zshift)] = "z_invalid"
    return out


# --------------------------------------------------------------------------
# one contract, filled at j, closed with the baseline
# --------------------------------------------------------------------------


def unit_leg(
    spec: PairSpec,
    arrays: dict,
    disp_base: np.ndarray,
    disp_ref: np.ndarray,
    j: int,
    side: int,
) -> dict:
    """One contract entered at bar j's open on the given side."""
    tw_price, tw_basis, os_price, fx = fill_prices(arrays, j)
    notional = spec.multiplier * tw_price
    qty = notional / (os_price * fx)
    tw_dir, os_dir = (1, -1) if side < 0 else (-1, 1)
    costs = leg_costs(
        spec,
        tw_price=tw_price,
        overseas_price=os_price,
        fx=fx,
        contracts=1,
        qty=qty,
        disp_base=float(disp_base[j]),
        disp_ref=float(disp_ref[j]),
        overseas_is_sell=os_dir < 0,
    )
    return {
        "tw_price": tw_price,
        "tw_basis": tw_basis,
        "os_price": os_price,
        "fx": fx,
        "qty": qty,
        "tw_dir": tw_dir,
        "os_dir": os_dir,
        "entry_costs": sum(costs.values()),
        "notional": notional,
    }


def exit_prices(arrays: dict, i: int, at_close: bool) -> tuple[float, float, float]:
    if at_close:
        return (
            float(arrays["tw_close_filled"][i]),
            float(arrays["overseas_close"][i]),
            float(arrays["fx_close"][i]),
        )
    tw_price, _basis, os_price, fx = fill_prices(arrays, i)
    return tw_price, os_price, fx


def unit_net(
    spec: PairSpec,
    unit: dict,
    disp_base: np.ndarray,
    disp_ref: np.ndarray,
    exit_i: int,
    exit_px: tuple[float, float, float],
) -> tuple[float, float, float]:
    """(net, gross, costs) in TWD for the unit closed at the baseline exit."""
    tw_exit, os_exit, fx_exit = exit_px
    costs = leg_costs(
        spec,
        tw_price=tw_exit,
        overseas_price=os_exit,
        fx=fx_exit,
        contracts=1,
        qty=unit["qty"],
        disp_base=float(disp_base[exit_i]),
        disp_ref=float(disp_ref[exit_i]),
        overseas_is_sell=unit["os_dir"] > 0,
    )
    tw_pnl = (tw_exit - unit["tw_price"]) * spec.multiplier * unit["tw_dir"]
    os_pnl = unit["os_dir"] * unit["qty"] * (os_exit * fx_exit - unit["os_price"] * unit["fx"])
    gross = tw_pnl + os_pnl
    total_costs = unit["entry_costs"] + sum(costs.values())
    return gross - total_costs, gross, total_costs


# --------------------------------------------------------------------------
# the study
# --------------------------------------------------------------------------


def build_bars(
    frame: pd.DataFrame, spec: PairSpec, params: Params
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(bars, trades, guard) -- one row per eligible add-signal bar."""
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    sig = compute_signals(frame, spec, params)
    index = sig["index"]
    spread, z = sig["spread"], sig["z"]
    mean, std = rolling_stats(spread, params.window)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_check = (spread - mean) / std
    if not np.allclose(z_check, z, equal_nan=True, rtol=1e-9, atol=1e-12):
        raise RuntimeError("rolling stats do not reproduce the engine's z")

    disp_base, disp_ref, tick_size = resolve_regimes(spec, index)
    _sid, entry_allowed, _close_allowed, _force, _halt = build_masks(spec, index)
    arrays = {
        "tw_open": frame["tw_open"].to_numpy(dtype=float),
        "tw_close_filled": frame["tw_close_filled"].to_numpy(dtype=float),
        "overseas_open": frame["overseas_open"].to_numpy(dtype=float),
        "overseas_close": frame["overseas_close"].to_numpy(dtype=float),
        "fx_open": frame["fx_open"].to_numpy(dtype=float),
        "fx_close": frame["fx_close"].to_numpy(dtype=float),
    }
    ts_ns = asi8_ns(index)
    max_delay_ns = int(spec.max_entry_delay_minutes * 60 * 1e9)
    sessions = session_buckets(index)

    guard = {"checked": 0, "max_abs_err": 0.0, "enforced": spec.overseas_fee_model == "bps"}
    rows: list[dict] = []
    if trades.empty:
        return pd.DataFrame(), trades, guard

    sig_idx = index.get_indexer(pd.DatetimeIndex(trades["entry_signal_ts"]))
    ent_idx = index.get_indexer(pd.DatetimeIndex(trades["entry_ts"]))
    exit_idx = index.get_indexer(pd.DatetimeIndex(trades["exit_ts"]))
    if (sig_idx < 0).any() or (ent_idx < 0).any() or (exit_idx < 0).any():
        raise RuntimeError("trade timestamps not found in the frame index")

    for t, trade in trades.reset_index(drop=True).iterrows():
        side = -1 if trade["side"] == "short" else 1
        orient = -side  # d > 0 == further out in the direction that opened the trade
        s_i, e_i, x_i = int(sig_idx[t]), int(ent_idx[t]), int(exit_idx[t])
        at_close = trade["exit_reason"] != "signal"
        mean_e, std_e = float(mean[s_i]), float(std[s_i])
        d_entry = orient * (spread[s_i] - mean_e) / std_e
        z_entry = orient * z[s_i]
        exit_px = exit_prices(arrays, x_i, at_close)

        # guard: a unit at the baseline's own fill must reproduce its record
        base_unit = unit_leg(spec, arrays, disp_base, disp_ref, e_i, side)
        base_net, _g, _c = unit_net(spec, base_unit, disp_base, disp_ref, x_i, exit_px)
        err = abs(base_net * trade["contracts"] - trade["net_pnl"])
        guard["checked"] += 1
        guard["max_abs_err"] = max(guard["max_abs_err"], float(err))
        if guard["enforced"] and err > 1e-6 * max(1.0, abs(trade["net_pnl"])):
            raise RuntimeError(
                f"trade {t}: unit PnL x contracts {base_net * trade['contracts']:.4f} "
                f"!= recorded net {trade['net_pnl']:.4f}"
            )

        for i in range(e_i, x_i - 1):
            j = i + 1
            if j >= x_i or not entry_allowed[j]:
                continue
            if (ts_ns[j] - ts_ns[i]) > max_delay_ns:
                continue
            unit = unit_leg(spec, arrays, disp_base, disp_ref, j, side)
            net, gross, costs = unit_net(spec, unit, disp_base, disp_ref, x_i, exit_px)
            d = orient * (spread[i] - mean_e) / std_e
            z_now = orient * z[i] if np.isfinite(z[i]) else np.nan
            rows.append(
                {
                    "trade": t,
                    "side": trade["side"],
                    "entry_signal_ts": index[s_i],
                    "signal_ts": index[i],
                    "fill_ts": index[j],
                    "exit_ts": index[x_i],
                    "elapsed_minutes": (ts_ns[i] - ts_ns[e_i]) / 60e9,
                    "elapsed_bars": i - e_i,
                    "session": sessions[i],
                    "d_entry": d_entry,
                    "d": d,
                    "delta": d - d_entry,
                    "z_entry": z_entry,
                    "z_roll": z_now,
                    "zshift": z_now - z_entry if np.isfinite(z_now) else np.nan,
                    "tw_fill_basis": unit["tw_basis"],
                    "unit_net": net,
                    "unit_gross": gross,
                    "unit_costs": costs,
                    "unit_ticks": net / (float(tick_size[j]) * spec.multiplier),
                    "base_unit_net": base_net,
                    "base_net_pnl": trade["net_pnl"],
                    "base_contracts": int(trade["contracts"]),
                }
            )

    bars = pd.DataFrame(rows)
    if not bars.empty:
        bars["klass"] = classify(bars["delta"].to_numpy(), bars["zshift"].to_numpy())
    return bars, trades, guard


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------


def cell_stats(group: pd.DataFrame) -> pd.Series:
    """Bar-weighted and trade-weighted means, clustered SE, win rate."""
    per_trade = group.groupby("trade")["unit_net"].mean()
    n_trades = len(per_trade)
    se = per_trade.std(ddof=1) / np.sqrt(n_trades) if n_trades > 1 else np.nan
    return pd.Series(
        {
            "n_bars": len(group),
            "n_trades": n_trades,
            "bar_mean": group["unit_net"].mean(),
            "trade_mean": per_trade.mean(),
            "trade_se": se,
            "median": group["unit_net"].median(),
            "win_rate": (group["unit_net"] > 0).mean(),
            "mean_ticks": group["unit_ticks"].mean(),
        }
    )


def table_by(bars: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame()
    out = bars.groupby(keys, observed=True).apply(cell_stats, include_groups=False)
    return out.reset_index()


def with_bins(bars: pd.DataFrame) -> pd.DataFrame:
    bars = bars.copy()
    bars["delta_bin"] = pd.cut(bars["delta"], DELTA_EDGES, right=False)
    bars["elapsed_bin"] = pd.cut(bars["elapsed_minutes"], ELAPSED_EDGES, right=False)
    bars["d_over_cap"] = bars["d"] > D_CAP
    return bars


def first_touch(bars: pd.DataFrame) -> pd.DataFrame:
    """What a rung at each threshold would have done, firing once per trade."""
    if bars.empty:
        return pd.DataFrame()
    base_unit = bars.groupby("trade")["base_unit_net"].first()
    rows = []
    for policy in ("all", "no_us_cash"):
        pool = bars if policy == "all" else bars[bars["session"] != "us_cash"]
        for theta in FIRST_TOUCH_THRESHOLDS:
            hit = pool[pool["delta"] >= theta].sort_values("signal_ts")
            touch = hit.groupby("trade").head(1)
            untouched = base_unit.drop(touch["trade"].to_numpy())
            n = len(touch)
            rows.append(
                {
                    "policy": policy,
                    "threshold": theta,
                    "n_touched": n,
                    "n_trades": len(base_unit),
                    "unit2_mean": touch["unit_net"].mean() if n else np.nan,
                    "unit2_median": touch["unit_net"].median() if n else np.nan,
                    "unit2_win": (touch["unit_net"] > 0).mean() if n else np.nan,
                    "unit2_sum": touch["unit_net"].sum(),
                    "unit1_mean_same_trades": touch["base_unit_net"].mean() if n else np.nan,
                    "unit2_minus_unit1_mean": (
                        (touch["unit_net"] - touch["base_unit_net"]).mean() if n else np.nan
                    ),
                    "unit1_mean_untouched": untouched.mean() if len(untouched) else np.nan,
                    "unit1_win_untouched": (untouched > 0).mean() if len(untouched) else np.nan,
                    "d_at_touch_mean": touch["d"].mean() if n else np.nan,
                    "n_touch_over_cap": int((touch["d"] > D_CAP).sum()),
                    "unit2_sum_over_cap": touch.loc[touch["d"] > D_CAP, "unit_net"].sum(),
                    "elapsed_at_touch_median": (
                        touch["elapsed_minutes"].median() if n else np.nan
                    ),
                    "us_cash_share": (touch["session"] == "us_cash").mean() if n else np.nan,
                }
            )
    return pd.DataFrame(rows)


def print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n== {title} ==")
    if table.empty:
        print("  (empty)")
        return
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))


# --------------------------------------------------------------------------
# self-tests (synthetic frames from the engine's own helpers)
# --------------------------------------------------------------------------


def self_test() -> None:
    from backtest.engine import _base_spread, _minutes, _synthetic_frame, _synthetic_spec

    failures: list[str] = []

    def check(name: str, fn) -> None:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failures.append(name)
            print(f"  FAIL {name}: {exc}")

    def test_identity_direction():
        # spike 3.0, step further to 3.5 and 4.0, then a hard reversion. A
        # unit added further out must net strictly more, for the same exit.
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = _base_spread(80)
        s[30:36] = 3.0
        s[36:42] = 3.5
        s[42:48] = 4.0
        s[48:] = -3.0
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", 80))
        bars, trades, guard = build_bars(frame, spec, params)
        assert len(trades) == 1 and trades.iloc[0]["side"] == "short"
        assert guard["checked"] == 1 and guard["max_abs_err"] < 1e-6, guard
        assert not bars.empty
        assert (bars["fill_ts"] > bars["signal_ts"]).all()
        assert (bars["fill_ts"] < trades.iloc[0]["exit_ts"]).all()
        assert (bars["fill_ts"] > trades.iloc[0]["entry_ts"]).all()
        assert (bars["delta"].diff().dropna() >= -1e-12).all(), "delta must be monotone here"
        # the last eligible bar's fill lands on the reversion bar's open; drop it
        steady = bars.iloc[:-1]
        by_level = steady.groupby(steady["delta"].round(6))["unit_net"].first()
        assert by_level.nunique() >= 3 and by_level.is_monotonic_increasing, by_level
        assert steady["unit_net"].iloc[-1] > steady["unit_net"].iloc[0]
        # flat TW price: every unit pays identical costs, so the ordering is
        # pure spread distance
        assert np.allclose(steady["unit_costs"], steady["unit_costs"].iloc[0])

    def test_hidden_drift():
        # a slow linear ramp: the rolling z plateaus while frozen delta grows.
        # On a ramp of slope k with window w the rolling z settles at
        # (w-1)/2 / sqrt(w(w+1)/12) ~ 1.49 for w=10; enter just under that
        # so the signal fires as z arrives at the plateau and zshift ~ 0.
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=1.4, exit_z=0.0)
        ramp = 0.05 * np.arange(1, 61)
        s = np.concatenate([_base_spread(30), ramp, [-5.0], _base_spread(9)])
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", len(s)))
        bars, trades, _guard = build_bars(frame, spec, params)
        assert trades.iloc[0]["side"] == "short", trades[["side", "entry_signal_ts"]]
        assert trades.iloc[0]["exit_reason"] == "signal"
        bars = bars[bars["trade"] == 0]
        on_ramp = bars[bars["z_roll"].notna()].iloc[5:]
        z_range = on_ramp["z_roll"].max() - on_ramp["z_roll"].min()
        assert z_range < 0.6, f"rolling z should plateau on a ramp, range {z_range:.2f}"
        assert on_ramp["delta"].iloc[-1] > 2.0, on_ramp["delta"].iloc[-1]
        assert (on_ramp["klass"].iloc[-10:] == "drift_hidden").all(), on_ramp["klass"].tail()

    def test_goalpost():
        # spread jumps and STAYS: rolling z decays while frozen delta is 0.
        spec = _synthetic_spec()
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        s = np.concatenate([_base_spread(30), np.full(40, 3.0), np.full(10, -5.0)])
        frame = _synthetic_frame(s, _minutes("2026-01-05 09:00", len(s)))
        bars, trades, _guard = build_bars(frame, spec, params)
        assert len(trades) == 1
        assert (bars["delta"].abs() < 1e-9).all()
        finite = bars[bars["z_roll"].notna()]
        assert (finite["zshift"] < -NEAR).all()
        assert (finite["klass"] == "goalpost").all(), finite["klass"].unique()
        # once the window is all 3.0 the rolling std is 0 and z is undefined
        assert (bars.loc[bars["z_roll"].isna(), "klass"] == "z_invalid").all()

    def test_session_buckets():
        stamps = pd.DatetimeIndex(
            [
                "2026-07-14 10:00", "2026-07-14 21:29", "2026-07-14 21:30",
                "2026-07-15 03:59", "2026-07-15 04:00", "2026-01-13 22:29",
                "2026-01-13 22:30", "2026-04-03 22:00", "2026-07-03 22:00",
            ]
        ).tz_localize(TAIPEI_TZ)
        got = list(session_buckets(stamps))
        want = [
            "tw_day", "night_pre_us", "us_cash", "us_cash", "night_post_us",
            "night_pre_us", "us_cash", "night_us_closed", "night_us_closed",
        ]
        assert got == want, list(zip(got, want))

    def test_entry_mask_respected():
        # night-only entries on the TAIFEX grid: no add may fill on a day bar,
        # and none may fill across a gap wider than the entry-delay budget.
        spec = _synthetic_spec(
            session_model="taifex_grid",
            entry_sessions="night",
            exit_sessions="night",
            weekend_force_close=False,
        )
        params = Params(window=10, entry_z=2.0, exit_z=0.0)
        stamps = (
            _minutes("2026-01-05 17:25", 200)  # 17:25 -> 20:44
            .append(_minutes("2026-01-06 08:45", 60))
            .append(_minutes("2026-01-06 17:25", 40))
        )
        s = _base_spread(len(stamps))
        s[150:] = 3.0
        s[-10:] = -5.0
        frame = _synthetic_frame(s, stamps)
        bars, trades, _guard = build_bars(frame, spec, params)
        assert len(trades) == 1, len(trades)
        fills = pd.DatetimeIndex(bars["fill_ts"])
        minute = fills.hour * 60 + fills.minute
        assert not ((minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE)).any()
        gaps = pd.Series(bars["fill_ts"].to_numpy() - bars["signal_ts"].to_numpy())
        assert gaps.max() <= pd.Timedelta(minutes=15), gaps.max()
        assert set(bars["session"]) <= {"night_pre_us", "us_cash", "night_post_us"}

    for name, fn in [
        ("identity direction and guard", test_identity_direction),
        ("hidden drift: z plateaus, delta grows", test_hidden_drift),
        ("goalpost drift classified", test_goalpost),
        ("session buckets on the NY clock", test_session_buckets),
        ("entry mask and delay budget respected", test_entry_mask_respected),
    ]:
        check(name, fn)
    if failures:
        raise SystemExit(f"self-test failures: {failures}")
    print("all self-tests passed")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pair")
    parser.add_argument("--window", type=int)
    parser.add_argument("--entry-z", type=float)
    parser.add_argument("--exit-z", type=float)
    parser.add_argument("--night-entry-z", type=float, default=None)
    parser.add_argument("--night-exit-z", type=float, default=None)
    parser.add_argument("--spread-file", type=Path, default=None)
    parser.add_argument("--entry-sessions", choices=["all", "day", "night"], default=None)
    parser.add_argument("--exit-sessions", choices=["all", "night"], default=None)
    parser.add_argument("--overseas-fee", choices=["bps", "ibkr"], default=None)
    parser.add_argument("--tag", default=None, help="Output directory name under data/runs/")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not (args.pair and args.window and args.entry_z is not None and args.exit_z is not None):
        raise SystemExit("--pair, --window, --entry-z and --exit-z are required")

    spec = get_pair(args.pair)
    if args.entry_sessions:
        spec = replace(spec, entry_sessions=args.entry_sessions)
    if args.exit_sessions:
        spec = replace(spec, exit_sessions=args.exit_sessions)
    if args.overseas_fee:
        spec = replace(
            spec, overseas_fee_model={"bps": "bps", "ibkr": "ibkr_adr"}[args.overseas_fee]
        )
    params = Params(
        window=args.window,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        night_entry_z=args.night_entry_z,
        night_exit_z=args.night_exit_z,
    )
    frame = load_spread_frame(args.spread_file or paths.feature(spec.name, "spread_1m"), spec)

    bars, trades, guard = build_bars(frame, spec, params)
    night_desc = (
        f" night e{params.night_entry_z:g}/x{params.night_exit_z:g}"
        if params.session_specific
        else ""
    )
    print(
        f"{spec.name} w{params.window}/e{params.entry_z:g}/x{params.exit_z:g}{night_desc} "
        f"entries={spec.entry_sessions} exits={spec.exit_sessions} "
        f"fee={spec.overseas_fee_model}: {len(trades)} baseline trades, "
        f"{len(bars):,} eligible add bars"
    )
    print(
        f"guard (unit x contracts == recorded net): checked {guard['checked']}, "
        f"max abs err {guard['max_abs_err']:.6f} TWD, "
        f"{'enforced' if guard['enforced'] else 'REPORTED ONLY (per-share fee minimum)'}"
    )
    if bars.empty:
        print("no eligible bars; nothing to tabulate")
        return 0

    bars = with_bins(bars)
    # Which session the BASELINE trade was opened in -- with session-specific
    # thresholds the two populations were selected by different rules.
    bars["entry_session"] = trades["entry_session"].to_numpy()[bars["trade"].to_numpy()]
    by_delta_entry = table_by(bars, ["delta_bin", "entry_session"])
    touches_by_entry = {
        name: first_touch(bars[bars["entry_session"] == name])
        for name in sorted(bars["entry_session"].unique())
    }
    by_delta_session = table_by(bars, ["delta_bin", "session"])
    by_delta = table_by(bars, ["delta_bin"])
    by_class_session = table_by(bars, ["klass", "session"])
    by_session = table_by(bars, ["session"])
    hover_by_elapsed = table_by(bars[bars["delta"].abs() < NEAR], ["elapsed_bin"])
    by_elapsed = table_by(bars, ["elapsed_bin"])
    over_cap = table_by(bars, ["d_over_cap"])
    touches = first_touch(bars)

    print_table("EV per contract by frozen delta (all sessions)", by_delta)
    print_table("EV per contract by session (all deltas)", by_session)
    print_table("EV per contract by frozen delta x session", by_delta_session)
    print_table("EV per contract by (delta, zshift) class x session", by_class_session)
    print_table("Hovering bars (|delta| < 0.25) by elapsed minutes -- the time branch", hover_by_elapsed)
    print_table("All bars by elapsed minutes", by_elapsed)
    print_table(f"Bars beyond the cap (d > {D_CAP})", over_cap)
    print_table("First touch per trade: one rung at each threshold, fired once", touches)
    print_table("EV per contract by frozen delta x ENTRY session of the baseline trade", by_delta_entry)
    for name, table in touches_by_entry.items():
        print_table(f"First touch, trades OPENED in the {name} session", table)

    tag = args.tag or (
        f"study_ev_{spec.name}_w{params.window}_e{params.entry_z:g}_x{params.exit_z:g}"
        + (f"_ne{params.night_entry_z:g}" if params.night_entry_z is not None else "")
        + (f"_nx{params.night_exit_z:g}" if params.night_exit_z is not None else "")
        + ("_day" if spec.entry_sessions == "day" else "")
        + ("_night" if spec.entry_sessions == "night" else "")
        + (f"_fee{args.overseas_fee}" if args.overseas_fee else "")
    )
    out = paths.run_dir(tag)
    out.mkdir(parents=True, exist_ok=True)
    disk = bars.copy()
    for column in ("entry_signal_ts", "signal_ts", "fill_ts", "exit_ts"):
        disk[column] = format_taipei(pd.to_datetime(disk[column]))
    for column in ("delta_bin", "elapsed_bin"):
        disk[column] = disk[column].astype(str)
    disk.to_csv(out / "bars.csv", index=False)
    for name, table in [
        ("ev_by_delta_session", by_delta_session),
        ("ev_by_delta", by_delta),
        ("ev_by_class_session", by_class_session),
        ("ev_by_session", by_session),
        ("hover_by_elapsed", hover_by_elapsed),
        ("ev_by_elapsed", by_elapsed),
        ("first_touch", touches),
        ("ev_by_delta_entry_session", by_delta_entry),
        *[(f"first_touch_entry_{k}", v) for k, v in touches_by_entry.items()],
    ]:
        table.to_csv(out / f"{name}.csv", index=False)
    summary = {
        "pair": spec.name,
        "params": {
            "window": params.window,
            "entry_z": params.entry_z,
            "exit_z": params.exit_z,
            "night_entry_z": params.night_entry_z,
            "night_exit_z": params.night_exit_z,
        },
        "entry_sessions": spec.entry_sessions,
        "exit_sessions": spec.exit_sessions,
        "overseas_fee_model": spec.overseas_fee_model,
        "n_baseline_trades": int(len(trades)),
        "n_eligible_bars": int(len(bars)),
        "guard": guard,
        "unit": "one TAIFEX contract and its matching overseas qty; PnL in TWD net of all costs",
        "d_cap": D_CAP,
        "near_half_width": NEAR,
        "delta_edges": [float(e) for e in DELTA_EDGES],
        "elapsed_edges_minutes": [float(e) for e in ELAPSED_EDGES],
        "first_touch_thresholds": FIRST_TOUCH_THRESHOLDS,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
