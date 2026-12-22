"""backtest/engine.py on synthetic frames: what each rule does, worked out by hand."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from backtest.engine import (
    DAY_END_MINUTE,
    DAY_START_MINUTE,
    NIGHT_END_MINUTE,
    NIGHT_START_MINUTE,
    TRADING_DAYS_PER_YEAR,
    Params,
    audit_fx_ledger,
    audit_trades,
    build_masks,
    compute_signals,
    minute_of_day,
    ovn_bars,
    params_from_args,
    parse_args,
    recorded_params,
    resolve_displacement,
    resolve_regimes,
    roll_bars,
    run_backtest,
    sharpe_sample_bars,
    signal_stats,
    spec_from_args,
    stamp_overrides,
    taifex_night_bars,
    taifex_session_keys,
)
from lib.pairs import PriceTier, Regime, get_pair
from synthetic import base_spread, minutes, synthetic_frame, synthetic_funding, synthetic_spec


def expected_first_signal(spread: np.ndarray, spec, params) -> int:
    """Recompute the first entry-signal bar independently of the engine."""
    series = pd.Series(spread)
    mean = series.rolling(params.window, min_periods=params.window).mean()
    std = series.rolling(params.window, min_periods=params.window).std(ddof=1)
    disp = (
        spec.regimes[0].displacement
        * spec.regimes[0].displacement_ref_price
        / 100.0
    )
    z_short = (series - mean) / std - disp / std
    z_long = (series - mean) / std + disp / std
    hits = ((z_short > params.entry_z) | (z_long < -params.entry_z)).to_numpy()
    return int(np.flatnonzero(hits)[0])


def test_one_trade():
    """one trade at the expected bar"""
    spec = synthetic_spec()
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    s = base_spread(60)
    s[30:36] = 3.0  # spike: short-the-spread entry
    s[36:] = -3.0  # hard reversion: exit
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", 60))
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    assert len(trades) == 1, f"expected 1 trade, got {len(trades)}"
    first = expected_first_signal(s, spec, params)
    assert trades.iloc[0]["entry_signal_ts"] == frame["timestamp"][first]
    assert trades.iloc[0]["entry_ts"] == frame["timestamp"][first + 1], (
        "fill must be the first bar after the signal"
    )
    assert trades.iloc[0]["side"] == "short"
    assert trades.iloc[0]["tw_entry_basis"] == "open"
    assert trades.iloc[0]["exit_reason"] == "signal"
    audit_trades(frame, spec, trades)


def test_displacement_gates_entry():
    """displacement gates entry"""
    # Same tape, but displacement so wide that z_short never clears the
    # threshold: the executable spread cannot reach the plain spread's z.
    spec = synthetic_spec(
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.5,
                displacement=1.0,
                displacement_ref_price=100.0,
            ),
        )
    )
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    s = base_spread(60)
    s[30:36] = 1.0  # crosses plain z, not z_short
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", 60))
    result = run_backtest(frame, spec, params)
    assert len(result["trades"]) == 0, "displacement must gate this entry"


def test_entry_delay_cancel():
    """entry delay cancels"""
    spec = synthetic_spec()
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    s = np.concatenate([base_spread(30), [3.0], base_spread(10)])
    stamps = minutes("2026-01-05 09:00", 31).append(
        minutes("2026-01-05 09:51", 10)  # next bar 20 minutes after signal
    )
    frame = synthetic_frame(s, stamps)
    result = run_backtest(frame, spec, params)
    assert len(result["trades"]) == 0, "delayed entry must cancel, not chase"
    assert result["summary"]["cancelled_entries_delay"] == 1


def test_fill_basis_labelled():
    """missing open is labelled close-basis"""
    spec = synthetic_spec()
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    s = base_spread(60)
    s[30:36] = 3.0
    s[36:] = -3.0
    first = expected_first_signal(s, spec, params)
    frame = synthetic_frame(
        s,
        minutes("2026-01-05 09:00", 60),
        tw_open_missing=frozenset({first + 1}),
    )
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["tw_entry_basis"] == "close", (
        "a missing native open must be labelled a close-basis fill"
    )
    audit_trades(frame, spec, trades)


def test_weekend_force_close():
    """weekend halt force-close (taifex grid)"""
    spec = synthetic_spec(
        session_model="taifex_grid", weekend_force_close=True
    )
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    # Friday day session, Friday night session, Monday day session.
    fri_day = minutes("2026-01-09 08:45", 100)
    fri_night = minutes("2026-01-09 17:25", 100)
    mon_day = minutes("2026-01-12 08:45", 60)
    stamps = fri_day.append([fri_night, mon_day])
    s = base_spread(len(stamps))
    s[50:] = 3.0  # entry mid Friday-day; never reverts, so only the halt closes it
    frame = synthetic_frame(s, stamps)
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    assert len(trades) >= 1
    first = trades.iloc[0]
    assert first["exit_reason"] == "halt"
    assert first["exit_ts"] == fri_night[-1], (
        "forced close must land on the last bar before the halt"
    )
    # No entries inside the close-only Friday night session: any later
    # trade must have been entered on Monday.
    for _, trade in trades.iloc[1:].iterrows():
        assert trade["entry_ts"] >= mon_day[0]
    audit_trades(frame, spec, trades)


def test_roll_break_closes_on_the_last_print():
    """roll break closes on the old contract's last print, labelled roll"""
    # A roll between a day session and the night that follows, on a 15:00
    # clock. The old contract prints for the last time at bar 80 of the
    # day session; bars 81..99 are the grid's forward-fill. The position
    # must be closed on bar 80 -- a futures price and an overseas price
    # of the same minute -- not on bar 99 against a price 19 minutes old.
    day = minutes("2026-01-09 08:45", 100)
    night = minutes("2026-01-09 15:00", 100)
    stamps = day.append(night)
    s = base_spread(len(stamps))
    s[50:] = 3.0
    frame = synthetic_frame(s, stamps)
    filled = np.zeros(len(stamps), dtype=bool)
    filled[81:100] = True
    frame["tw_was_filled"] = filled
    frame.loc[filled, "tw_close"] = np.nan
    frame.loc[filled, "tw_open"] = np.nan
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    base = dict(session_model="taifex_grid", night_start_minute=15 * 60)
    rolled_spec = synthetic_spec(**base, roll_breaks=("2026-01-09 15:00",))
    rolled = run_backtest(frame, rolled_spec, params)["trades"]
    first = rolled.iloc[0]
    assert first["exit_reason"] == "roll"
    assert first["exit_ts"] == day[80], f"closed at {first['exit_ts']}, not the last print"
    # nothing is opened between the last print and the break, and no
    # order signalled before the break fills after it
    entries = pd.DatetimeIndex(rolled["entry_ts"])
    assert not ((entries >= day[80]) & (entries < night[0])).any()
    signals = pd.DatetimeIndex(rolled["entry_signal_ts"])
    assert not ((signals < night[0]) & (entries >= night[0])).any()
    audit_trades(frame, rolled_spec, rolled)
    plain = run_backtest(frame, synthetic_spec(**base), params)["trades"]
    assert plain.iloc[0]["exit_ts"] > day[-1], "no roll, no forced close"
    assert not (plain["exit_reason"] == "roll").any()
    # a roll outside the frame, or declared on a pair that has none in
    # range, changes nothing
    far = synthetic_spec(**base, roll_breaks=("2027-01-09 15:00",))
    pd.testing.assert_frame_equal(run_backtest(frame, far, params)["trades"], plain)


def test_roll_cancels_an_order_from_the_old_contract():
    """roll break: an order from the old contract is cancelled"""
    # A roll inside a session: the old contract prints last on bar 60,
    # bars 61-62 are forward-fill, the new contract starts on bar 63. A
    # signal on bar 59 would by default fill on bar 60. With the roll
    # that bar is the closing one -- and the order must be cancelled
    # there, not held three minutes and filled on the new contract at a
    # price its signal never saw.
    stamps = minutes("2026-01-09 17:25", 100)
    s = base_spread(len(stamps))
    s[59] = 3.0
    frame = synthetic_frame(s, stamps)
    filled = np.zeros(len(stamps), dtype=bool)
    filled[61:63] = True
    frame["tw_was_filled"] = filled
    frame.loc[filled, "tw_close"] = np.nan
    frame.loc[filled, "tw_open"] = np.nan
    params = Params(window=10, entry_z=2.0, exit_z=2.0)
    plain = run_backtest(frame, synthetic_spec(session_model="taifex_grid"), params)
    assert len(plain["trades"]) == 1 and plain["trades"]["entry_ts"].iloc[0] == stamps[60]
    rolled_spec = synthetic_spec(
        session_model="taifex_grid", roll_breaks=(str(stamps[63]),)
    )
    close_bar, block = roll_bars(rolled_spec, stamps, ~filled)
    assert np.flatnonzero(close_bar).tolist() == [60]
    assert np.flatnonzero(block).tolist() == [60, 61, 62]
    rolled = run_backtest(frame, rolled_spec, params)
    assert rolled["trades"].empty, "the order must die at the roll"
    assert (
        rolled["summary"]["cancelled_entries_delay"]
        == plain["summary"]["cancelled_entries_delay"] + 1
    )
    # A "signal" on the last forward-filled bar is the old contract's
    # stale price against a live overseas leg. It must not be taken at
    # all: the next bar is the new contract and would fill it.
    late = base_spread(len(stamps))
    late[62] = 3.0
    late_frame = synthetic_frame(late, stamps)
    late_frame["tw_was_filled"] = filled
    late_frame.loc[filled, "tw_close"] = np.nan
    late_frame.loc[filled, "tw_open"] = np.nan
    taken = run_backtest(late_frame, synthetic_spec(session_model="taifex_grid"), params)["trades"]
    assert len(taken) == 1 and taken["entry_ts"].iloc[0] == stamps[63]
    assert run_backtest(late_frame, rolled_spec, params)["trades"].empty


def test_night_start_clock():
    """night-session start is per pair (15:00 clock)"""
    # 15:00-17:24 bars are night bars on a 15:00 clock and refused on the
    # default 17:25 one.
    stamps = minutes("2026-01-09 15:00", 30)
    assert taifex_night_bars(stamps, 15 * 60).all()
    assert not taifex_night_bars(stamps).any()
    keys = taifex_session_keys(stamps, 15 * 60)
    assert (keys == keys[0]).all()
    try:
        taifex_session_keys(stamps)
    except RuntimeError:
        pass
    else:
        raise AssertionError("15:00 bars must be outside the default clock")
    # and the masks follow the pair: a night-only entry policy on a 15:00
    # clock admits the 15:00 bar
    spec = synthetic_spec(session_model="taifex_grid", night_start_minute=15 * 60, entry_sessions="night")
    both = minutes("2026-01-09 13:00", 30).append(stamps)
    entry_ok = build_masks(spec, both)[1]
    assert not entry_ok[:30].any() and entry_ok[30:].all()


def test_weekend_rule_off_rides_through():
    """weekend rule off: position rides through the halt"""
    # Same tape as test_weekend_force_close, rule off: the position must
    # survive the halt and the close-only session must accept entries.
    spec_on = synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
    spec_off = synthetic_spec(session_model="taifex_grid", weekend_force_close=False)
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    fri_day = minutes("2026-01-09 08:45", 100)
    fri_night = minutes("2026-01-09 17:25", 100)
    mon_day = minutes("2026-01-12 08:45", 60)
    stamps = fri_day.append([fri_night, mon_day])
    s = base_spread(len(stamps))
    s[50:] = 3.0
    s[240:] = -3.0  # reversion only on Monday
    s[241::2] = -2.9
    frame = synthetic_frame(s, stamps)
    on = run_backtest(frame, spec_on, params)["trades"]
    off = run_backtest(frame, spec_off, params)["trades"]
    assert on.iloc[0]["exit_reason"] == "halt"
    assert off.iloc[0]["exit_reason"] != "halt", "rule off must not force-close"
    assert off.iloc[0]["exit_ts"] >= mon_day[0], "the position must ride into Monday"
    assert off.iloc[0]["entry_ts"] == on.iloc[0]["entry_ts"], "entries unchanged"
    assert not (off["exit_reason"] == "halt").any()
    audit_trades(frame, spec_off, off)


def test_tick_regime_at_entry():
    """tick regime resolved at entry"""
    regimes = (
        Regime("2000-01-01", tick_size_twd=5.0, displacement=0.0001,
               displacement_ref_price=100.0),
        Regime("2026-02-01", tick_size_twd=1.0, displacement=0.0001,
               displacement_ref_price=100.0),
    )
    spec = synthetic_spec(regimes=regimes)
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    s = base_spread(60)
    s[30:36] = 3.0
    s[36:] = -3.0
    for start, expected_tick_value in (
        ("2026-01-05 09:00", 5.0 * spec.multiplier),
        ("2026-03-02 09:00", 1.0 * spec.multiplier),
    ):
        frame = synthetic_frame(s, minutes(start, 60))
        trades = run_backtest(frame, spec, params)["trades"]
        assert len(trades) == 1
        assert trades.iloc[0]["tick_value_twd"] == expected_tick_value, (
            "ticks must use the tick in force at the trade's ENTRY time"
        )
        audit_trades(frame, spec, trades)


def test_price_tiers_empty_is_default():
    """price tiers: a one-tier schedule is the date path bit for bit"""
    # A schedule whose only tier repeats the date regime is the date path
    # bit for bit, in the signals, the trades and the audit.
    spec = synthetic_spec()
    tiered = synthetic_spec(price_tiers=(PriceTier(0.0, 0.5, 0.0001, 100.0),))
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    s = base_spread(60)
    s[30:36] = 3.0
    s[36:] = -3.0
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", 60))
    base = compute_signals(frame, spec, params)
    same = compute_signals(frame, tiered, params)
    for key in ("displacement", "z_short", "z_long", "valid", "tick_size"):
        assert np.array_equal(base[key], same[key], equal_nan=True), key
    one = run_backtest(frame, spec, params)["trades"]
    two = run_backtest(frame, tiered, params)["trades"]
    pd.testing.assert_frame_equal(one, two)
    assert len(two) == 1
    audit_trades(frame, tiered, two)


def test_price_tiers_follow_the_bar_price():
    """price tiers follow the bar's own price"""
    # The tier is the bar's own TW close. A tape that steps from 60 to
    # 120 TWD half way changes tick and book at the step, and each fill
    # reads its own bar's tier: the gate, the charge, the tick value the
    # trade is reported in, and the independent audit.
    tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
    spec = synthetic_spec(price_tiers=tiers)
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    n = 120
    s = base_spread(n)
    s[30:36] = 3.0
    s[36:60] = -3.0  # first episode, below 100
    s[90:96] = 3.0
    s[96:] = -3.0  # second episode, above 100
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", n))
    tw = np.where(np.arange(n) < 60, 60.0, 120.0)
    fair = tw * (200 + s) / (200 - s)
    for column in ("tw_close", "tw_close_filled", "tw_open"):
        frame[column] = tw
    for column in ("overseas_open", "overseas_close", "fair"):
        frame[column] = fair
    frame["spread"] = (fair - tw) / (fair + tw) * 200
    sig = compute_signals(frame, spec, params)
    assert (sig["tick_size"][:60] == 0.1).all() and (sig["tick_size"][60:] == 0.5).all()
    assert np.allclose(sig["displacement"][:60], 0.10 * 60.0 / 60.0)
    assert np.allclose(sig["displacement"][60:], 0.20 * 120.0 / 120.0)
    trades = run_backtest(frame, spec, params)["trades"]
    assert len(trades) == 2, "one trade in each tier"
    assert trades.iloc[0]["tick_value_twd"] == 0.1 * spec.multiplier
    assert trades.iloc[1]["tick_value_twd"] == 0.5 * spec.multiplier
    for k, disp in ((0, 0.10), (1, 0.20)):
        trade = trades.iloc[k]
        expected = trade["entry_notional"] * disp / 100
        assert abs(trade["entry_cost_crossing"] - expected) < 1e-9, (
            "the crossing charge must be the fill bar's own tier"
        )
    audit_trades(frame, spec, trades)
    # Without the schedule the same tape is scored in the date regime's
    # 0.5 tick throughout -- the tier, not the tape, set the first trade's
    # tick value.
    dated = run_backtest(frame, synthetic_spec(), params)["trades"]
    assert dated.iloc[0]["tick_value_twd"] == 0.5 * spec.multiplier
    # Two schedules deciding one bar is refused.
    both = synthetic_spec(
        price_tiers=tiers,
        regimes=(
            Regime("2000-01-01", 0.5, 0.0001, 100.0),
            Regime("2026-01-05 09:30", 1.0, 0.0001, 100.0),
        ),
    )
    try:
        compute_signals(frame, both, params)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a price schedule beside two date regimes must be refused")


def test_price_tier_is_the_fills_own():
    """price tiers: a fill is costed in the tier of its own fill price"""
    # A fill bar that opens at 99.9 and closes at 100.0 straddles the
    # tier boundary. The fill is at the open, so it is costed and
    # reported in the 0.1 tier; reading the tier off the bar's close
    # would charge the 0.5-tick book from a price the fill had not seen.
    tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
    spec = synthetic_spec(price_tiers=tiers)
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    n = 60
    s = base_spread(n)
    s[30:36] = 3.0
    s[36:] = -3.0
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", n))
    sig0 = compute_signals(frame, synthetic_spec(), params)
    fill_i = expected_first_signal(s, synthetic_spec(), params) + 1
    assert np.isfinite(sig0["z"][fill_i])
    tw_close = np.full(n, 99.0)
    tw_open = np.full(n, 99.0)
    tw_open[fill_i], tw_close[fill_i] = 99.9, 100.0
    frame["tw_close"] = frame["tw_close_filled"] = tw_close
    frame["tw_open"] = tw_open
    fair_c = tw_close * (200 + s) / (200 - s)
    frame["overseas_close"] = frame["fair"] = fair_c
    frame["overseas_open"] = tw_open * (200 + s) / (200 - s)
    frame["spread"] = (fair_c - tw_close) / (fair_c + tw_close) * 200
    sig = compute_signals(frame, spec, params)
    assert sig["tick_size"][fill_i] == 0.5, "the bar's close sits in the upper tier"
    trades = run_backtest(frame, spec, params)["trades"]
    assert len(trades) >= 1
    first = trades.iloc[0]
    assert first["entry_ts"] == frame["timestamp"].iloc[fill_i]
    assert first["tw_entry"] == 99.9 and first["tw_entry_basis"] == "open"
    assert first["tick_value_twd"] == 0.1 * spec.multiplier, (
        "a fill at 99.9 is reported in the 0.1 tick, whatever the bar closed at"
    )
    expected = first["entry_notional"] * (0.10 * 60.0 / 99.9) / 100
    assert abs(first["entry_cost_crossing"] - expected) < 1e-9, (
        "the crossing charge must be the tier of the fill's own price"
    )
    audit_trades(frame, spec, trades)
    # The audit is independent: a trade recorded in the close's tier fails it.
    wrong = trades.copy()
    wrong.loc[wrong.index[0], "tick_value_twd"] = 0.5 * spec.multiplier
    try:
        audit_trades(frame, spec, wrong)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the audit must refuse a tick value read off the bar's close")


def test_window_hole_invalidates():
    """window spanning a hole takes no entries"""
    spec = synthetic_spec()
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    early = minutes("2026-01-05 09:00", 15)
    late = minutes("2026-01-12 09:00", 20)  # 7-day hole
    stamps = early.append(late)
    s = base_spread(len(stamps))
    s[20:26] = 3.0  # spike 5 bars after the hole: window spans it
    frame = synthetic_frame(s, stamps)
    result = run_backtest(frame, spec, params)
    assert len(result["trades"]) == 0, (
        "a window spanning a data hole must not produce entries"
    )


def test_hole_guard_off_trades_through_the_hole():
    """hole guard off: the window counts bars, as live does"""
    # The same tape as above: with the guard off the window counts bars,
    # as the live system's does, and the spike after the hole trades.
    spec = synthetic_spec()
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    stamps = minutes("2026-01-05 22:30", 15).append(minutes("2026-01-12 22:30", 20))
    s = base_spread(len(stamps))
    s[20:26] = 3.0
    frame = synthetic_frame(s, stamps)
    assert run_backtest(frame, spec, params)["trades"].empty
    off = run_backtest(frame, spec, replace(params, hole_guard=False))
    assert len(off["trades"]) >= 1, "with the guard off the window ignores the calendar"
    assert off["summary"]["params"]["hole_guard"] is False
    audit_trades(frame, spec, off["trades"])
    # on a tape with no hole the switch changes nothing at all
    whole = synthetic_frame(s, minutes("2026-01-05 22:30", len(s)))
    a = run_backtest(whole, spec, params)
    b = run_backtest(whole, spec, replace(params, hole_guard=False))
    pd.testing.assert_frame_equal(a["trades"], b["trades"])
    assert (a["equity"]["equity"].to_numpy() == b["equity"]["equity"].to_numpy()).all()


def test_sigma_ddof_population():
    """sigma_ddof=0 is the population std; refused where it means nothing"""
    # ddof=0 is the population std the live indicator keeps: the same
    # mean, a sigma smaller by sqrt((w-1)/w), so z larger by its inverse.
    spec = synthetic_spec()
    rng = np.random.default_rng(7)
    s = rng.normal(0.0, 0.2, 80)
    frame = synthetic_frame(s, minutes("2026-01-05 22:30", 80))
    w = 10
    sample = compute_signals(frame, spec, Params(w, 2.0, 0.0))
    population = compute_signals(frame, spec, Params(w, 2.0, 0.0, sigma_ddof=0))
    ok = np.isfinite(sample["std"])
    assert np.array_equal(sample["mean"][ok], population["mean"][ok])
    assert np.allclose(population["std"][ok], sample["std"][ok] * np.sqrt((w - 1) / w))
    by_hand = np.array([np.std(frame["spread"].to_numpy()[i - w + 1 : i + 1]) for i in range(w - 1, 80)])
    assert np.allclose(population["std"][w - 1 :], by_hand)
    assert np.allclose(population["z"][ok], sample["z"][ok] * np.sqrt(w / (w - 1)))
    assert "sigma_ddof" not in recorded_params(Params(w, 2.0, 0.0))
    assert recorded_params(Params(w, 2.0, 0.0, sigma_ddof=0))["sigma_ddof"] == 0
    for bad in (Params(w, 2.0, 0.0, sigma_ddof=2), Params(w, 2.0, 0.0, sigma_ddof=0, sigma_kind="dev_ewm")):
        try:
            compute_signals(frame, spec, bad)
        except ValueError:
            continue
        raise AssertionError("a meaningless sigma_ddof must be refused")


def test_fixed_lots():
    """tw_lots sizes by contracts, audited"""
    # tw_lots sizes by contracts: the lot count is fixed and the notional
    # follows the price, where notional sizing does the opposite.
    s = base_spread(60)
    s[30:36], s[36:] = 3.0, -3.0
    stamps = minutes("2026-01-05 22:30", 60)
    params = Params(10, 2.0, 0.0)
    for price in (100.0, 250.0):
        frame = synthetic_frame(s, stamps, tw_price=price)
        fixed = synthetic_spec(tw_lots=3)
        t = run_backtest(frame, fixed, params)
        assert (t["trades"]["contracts"] == 3).all() and len(t["trades"]) >= 1
        assert np.allclose(t["trades"]["entry_notional"], 3 * 1000 * price)
        assert t["summary"]["tw_lots"] == 3
        audit_trades(frame, fixed, t["trades"])
        by_notional = run_backtest(frame, synthetic_spec(), params)
        assert (by_notional["trades"]["contracts"] == round(1_000_000 / (1000 * price))).all()
        assert "tw_lots" not in by_notional["summary"]
    # the audit sizes for itself: a trade recorded at the wrong lot count fails it
    wrong = t["trades"].copy()
    wrong["contracts"] = 2
    try:
        audit_trades(frame, fixed, wrong)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the audit must re-derive the lot count")


def test_stats_from_frame():
    """statistics read from the frame: fed its own, the engine is itself"""
    # Fed its own statistics back through the frame, the engine is itself:
    # same z, same trades, same equity. That is what makes a replay on a
    # live system's recorded statistics a statement about the decision
    # rule and nothing else.
    spec = synthetic_spec()
    s = base_spread(60)
    s[30:36], s[36:] = 3.0, -3.0
    frame = synthetic_frame(s, minutes("2026-01-05 22:30", 60))
    params = Params(10, 2.0, 0.0)
    own = compute_signals(frame, spec, params)
    fed = frame.assign(stat_mean=own["mean"], stat_std=own["std"])
    back = compute_signals(fed, spec, replace(params, stats_source="frame"))
    for key in ("z_short", "z_long"):
        assert np.array_equal(own[key], back[key], equal_nan=True), key
    assert np.array_equal(own["valid"], back["valid"])
    a = run_backtest(frame, spec, params)
    b = run_backtest(fed, spec, replace(params, stats_source="frame"))
    assert not a["trades"].empty
    pd.testing.assert_frame_equal(a["trades"], b["trades"])
    assert (a["equity"]["equity"].to_numpy() == b["equity"]["equity"].to_numpy()).all()
    assert "statistics" not in a["summary"] and b["summary"]["statistics"]["bars_with_statistics"] == 51
    audit_trades(fed, spec, b["trades"])
    # a bar the frame gives no statistic takes no entry signal
    blank = fed.copy()
    blank.loc[25:40, ["stat_mean", "stat_std"]] = np.nan
    none = run_backtest(blank, spec, replace(params, stats_source="frame"))["trades"]
    blank_bars = set(range(25, 41))
    stamps = pd.DatetimeIndex(fed["timestamp"])

    def signal_bars(trades):
        if trades.empty:
            return set()
        return set(stamps.get_indexer(pd.DatetimeIndex(trades["entry_signal_ts"])).tolist())

    assert signal_bars(b["trades"]) & blank_bars, "the test needs a signal inside the blanked range"
    assert not (signal_bars(none) & blank_bars), "a bar with no statistic must not signal"
    # different statistics are a different run: a sigma twice as wide halves z
    wide = compute_signals(fed.assign(stat_std=own["std"] * 2), spec, replace(params, stats_source="frame"))
    ok = np.isfinite(own["z"])
    assert np.allclose(wide["z"][ok], own["z"][ok] / 2)
    one_negative = own["std"].copy()
    one_negative[20] = -0.1
    for bad in (frame, fed.assign(stat_std=one_negative), fed.assign(stat_std=0.0), fed.assign(stat_mean=np.nan)):
        try:
            compute_signals(bad, spec, replace(params, stats_source="frame"))
        except RuntimeError:
            continue
        raise AssertionError("missing, negative or empty statistics must be refused")


def test_profiles_are_command_lines():
    """a profile is a command line: expanded, overridable, refused when unknown"""
    from lib.profiles import PROFILES, expand_profile

    # no --profile: the argv comes back as it went in
    plain = ["--pair", "ccf_umc", "--window", "1560", "--entry-z", "1.5", "--exit-z", "0.5"]
    assert expand_profile(plain) == (plain, None)
    # a profile is its flags, on its own registry entry; what the user
    # typed beside it comes after, and so wins
    argv, profile = expand_profile(["--profile", "live", "--pair", "ccf_umc", "--entry-z", "2"])
    assert profile is PROFILES["live"]["ccf_umc"]
    assert argv == [*profile.argv, "--entry-z", "2"]
    args = parse_args(argv)
    assert args.pair == "ccf_umc_ovn" and args.entry_z == 2.0 and args.window == 1560
    assert expand_profile(["--pair=qff_tsm", "--profile=live"])[1] is PROFILES["live"]["qff_tsm"]
    for bad in (["--profile", "live"], ["--profile", "live", "--pair", "nope"], ["--profile", "nope", "--pair", "ccf_umc"]):
        try:
            expand_profile(bad)
        except SystemExit:
            continue
        raise AssertionError(f"{bad} must be refused")
    # every profile parses, names a registered pair and builds a Params
    # the estimators accept
    for by_pair in PROFILES.values():
        for profile in by_pair.values():
            args = parse_args(profile.argv)
            spec = spec_from_args(args)
            params = params_from_args(args)
            assert spec.name == profile.pair
            rng = np.random.default_rng(3)
            frame = synthetic_frame(rng.normal(0, 0.2, 40), minutes("2026-01-05 22:30", 40))
            signal_stats(frame["spread"].to_numpy(), pd.DatetimeIndex(frame["timestamp"]), spec, replace(params, window=10, sigma_window=None if params.sigma_kind == "sma" else 10))


def test_overseas_fee_bps_override():
    """--overseas-fee-bps overrides a bps leg, recorded only when given"""
    base = parse_args(["--pair", "qff_tsm_binance", "--window", "10", "--entry-z", "2", "--exit-z", "0"])
    assert spec_from_args(base) == get_pair("qff_tsm_binance"), "no override: the registry entry itself"
    four = parse_args(["--pair", "qff_tsm_binance", "--overseas-fee-bps", "4"])
    spec = spec_from_args(four)
    assert spec.overseas_fee_bps == 4.0 and get_pair("qff_tsm_binance").overseas_fee_bps != 4.0
    summary: dict = {}
    stamp_overrides(summary, four)
    assert summary == {"overseas_fee_bps": 4.0}
    stamp_overrides(summary := {}, base)
    assert summary == {}, "nothing overridden, nothing recorded"
    try:
        spec_from_args(parse_args(["--pair", "ccf_umc", "--overseas-fee-bps", "4"]))
    except SystemExit:
        pass
    else:
        raise AssertionError("a bps rate on a per-share leg must be refused")


def test_day_only_entries():
    """day-only entries: night signal cancels, day fills"""
    spec = synthetic_spec(session_model="taifex_grid", entry_sessions="day")
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    thu_night = minutes("2026-01-08 17:25", 100)
    fri_day = minutes("2026-01-09 08:45", 100)
    stamps = thu_night.append(fri_day)
    s = base_spread(len(stamps))
    s[50:56] = 3.0  # night spike: signal fires, fill is blocked, cancels
    s[150:] = 3.0  # day spike: fills normally
    frame = synthetic_frame(s, stamps)
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    assert result["summary"]["cancelled_entries_delay"] >= 1, (
        "the night-session signal must cancel, not fill"
    )
    assert len(trades) >= 1, "the day-session signal must still trade"
    minute_of_day = pd.DatetimeIndex(trades["entry_ts"])
    entry_minute = minute_of_day.hour * 60 + minute_of_day.minute
    assert (
        (entry_minute >= DAY_START_MINUTE) & (entry_minute <= DAY_END_MINUTE)
    ).all(), "every entry must sit inside the day session"
    assert trades.iloc[0]["entry_ts"] == stamps[151]
    audit_trades(frame, spec, trades)


def test_night_only_trading():
    """night-only trading: day exit waits for the night session"""
    spec = synthetic_spec(
        session_model="taifex_grid",
        entry_sessions="night",
        exit_sessions="night",
        weekend_force_close=True,
    )
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    mon_night = minutes("2026-01-05 17:25", 120)
    tue_day = minutes("2026-01-06 08:45", 100)
    tue_night = minutes("2026-01-06 17:25", 120)
    stamps = mon_night.append([tue_day, tue_night])
    s = base_spread(len(stamps))
    s[50:] = 3.0  # Monday-night spike: short entry at a night bar
    # Reversion arrives during the Tuesday DAY session; keep it wiggling
    # so the rolling std never collapses to zero.
    s[150:] = -3.0
    s[151::2] = -2.9
    frame = synthetic_frame(s, stamps)
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    assert len(trades) >= 1
    first = trades.iloc[0]
    entry = pd.Timestamp(first["entry_ts"])
    entry_minute = entry.hour * 60 + entry.minute
    assert (
        entry_minute >= NIGHT_START_MINUTE or entry_minute <= NIGHT_END_MINUTE
    ), "entry must sit inside the night session"
    assert first["exit_ts"] >= tue_night[0], (
        "the exit condition holds all Tuesday day session, but the fill "
        "must wait for the night session"
    )
    audit_trades(frame, spec, trades)


def test_no_lookahead_fill_index():
    """no lookahead in fill indices"""
    spec = synthetic_spec()
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    s = base_spread(60)
    s[30:36] = 3.0
    s[36:] = -3.0
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", 60))
    trades = run_backtest(frame, spec, params)["trades"]
    for _, trade in trades.iterrows():
        assert trade["entry_ts"] > trade["entry_signal_ts"], "lookahead entry"
        if trade["exit_reason"] == "signal":
            assert trade["exit_ts"] > trade["exit_signal_ts"], "lookahead exit"


def test_session_thresholds_inherit():
    """session thresholds: None/equal inherit bit for bit"""
    # Night params of None must be the single-threshold engine bit for
    # bit, and explicit night params equal to the day ones likewise.
    spec = synthetic_spec(session_model="taifex_grid")
    mon_night = minutes("2026-01-05 17:25", 120)
    tue_day = minutes("2026-01-06 08:45", 200)
    stamps = mon_night.append(tue_day)
    s = base_spread(len(stamps))
    s[50:56] = 3.0  # night spike
    s[56:120] = -3.0
    s[57:120:2] = -2.9
    s[170:176] = 3.0  # day spike
    s[176:] = -3.0
    s[177::2] = -2.9
    frame = synthetic_frame(s, stamps)
    base = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
    assert len(base) >= 2 and set(base["entry_session"]) == {"day", "night"}
    same_none = run_backtest(frame, spec, Params(10, 2.0, 0.0, None, None))["trades"]
    same_explicit = run_backtest(frame, spec, Params(10, 2.0, 0.0, 2.0, 0.0))["trades"]
    assert base.equals(same_none), "None night params must not change a trade"
    assert base.equals(same_explicit), "equal night params must not change a trade"
    try:
        run_backtest(frame, synthetic_spec(), Params(10, 2.0, 0.0, 2.5, None))
    except RuntimeError:
        pass
    else:
        raise AssertionError("night params on a us_rth pair must be refused")


def test_night_threshold_applies_to_night_signals():
    """night_entry_z judges night signals only"""
    spec = synthetic_spec(session_model="taifex_grid")
    mon_night = minutes("2026-01-05 17:25", 120)
    tue_day = minutes("2026-01-06 08:45", 200)
    stamps = mon_night.append(tue_day)
    s = base_spread(len(stamps))
    s[50:56] = 0.3  # night spike: z ~ 3 on its first bar, then decays
    s[170:176] = 3.0  # day spike: z >> 4
    s[176:] = -3.0
    s[177::2] = -2.9
    frame = synthetic_frame(s, stamps)
    loose = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
    assert loose.iloc[0]["entry_session"] == "night", "z~3 must clear entry 2.0 at night"
    strict = run_backtest(frame, spec, Params(10, 2.0, 0.0, night_entry_z=4.0))["trades"]
    assert len(strict) >= 1
    assert (strict["entry_session"] == "day").all(), (
        "night_entry_z=4.0 must block the z~3 night signal; day signals unchanged"
    )
    assert strict.iloc[0]["entry_ts"] == stamps[171]
    audit_trades(frame, spec, strict)


def test_exit_threshold_follows_entry_session():
    """exit threshold follows the entry session"""
    spec = synthetic_spec(session_model="taifex_grid")
    # Night-entered short: with exit 0.0 the first negative wiggle exits;
    # with night_exit_z=5.0 nothing ever does, so only the end of data
    # closes it.
    mon_night = minutes("2026-01-05 17:25", 120)
    tue_day = minutes("2026-01-06 08:45", 100)
    stamps = mon_night.append(tue_day)
    s = base_spread(len(stamps))
    s[50:56] = 3.0
    s[56:] = -3.0
    s[57::2] = -2.9
    frame = synthetic_frame(s, stamps)
    loose = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
    strict = run_backtest(frame, spec, Params(10, 2.0, 0.0, night_exit_z=5.0))["trades"]
    assert loose.iloc[0]["entry_session"] == "night"
    assert loose.iloc[0]["exit_reason"] == "signal"
    assert strict.iloc[0]["entry_session"] == "night"
    assert strict.iloc[0]["exit_reason"] == "end_of_data", (
        "a night-opened position must use night_exit_z"
    )
    assert strict.iloc[0]["exit_z_used"] == 5.0
    # The same tape in the DAY session: night_exit_z is irrelevant.
    day_stamps = minutes("2026-01-06 08:45", 220)
    day_frame = synthetic_frame(s[:220], day_stamps)
    a = run_backtest(day_frame, spec, Params(10, 2.0, 0.0))["trades"]
    b = run_backtest(day_frame, spec, Params(10, 2.0, 0.0, night_exit_z=5.0))["trades"]
    assert a.iloc[0]["entry_session"] == "day"
    assert a.equals(b), "night_exit_z must not touch a day-opened position"


def test_estimator_defaults_identical():
    """estimator defaults are the original engine bit for bit"""
    # Explicit default estimator fields are the original engine bit for
    # bit, in every trade and every equity mark.
    spec = synthetic_spec(session_model="taifex_grid")
    stamps = minutes("2026-01-05 17:25", 120).append(minutes("2026-01-06 08:45", 200))
    s = base_spread(len(stamps))
    s[50:56] = 3.0
    s[56:120] = -3.0
    s[57:120:2] = -2.9
    s[170:176] = 3.0
    s[176:] = -3.0
    s[177::2] = -2.9
    frame = synthetic_frame(s, stamps)
    base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
    explicit = run_backtest(
        frame, spec, Params(10, 2.0, 0.0, mean_kind="sma", sigma_kind="sma", sigma_window=10)
    )
    assert len(base["trades"]) >= 2
    assert base["trades"].equals(explicit["trades"]), "explicit defaults changed a trade"
    assert np.array_equal(
        base["equity"]["equity"].to_numpy(), explicit["equity"]["equity"].to_numpy()
    ), "explicit defaults changed the equity curve"
    assert Params(10, 2.0, 0.0).estimator_default
    assert Params(10, 2.0, 0.0).estimator_label() == ""
    assert not Params(10, 2.0, 0.0, sigma_window=5).estimator_default
    assert (
        Params(10, 2.0, 0.0, mean_kind="ewm", sigma_kind="dev_ewm", sigma_window=5).estimator_label()
        == "_mewm_sdev_ewm5"
    )
    for bad in (Params(10, 2.0, 0.0, mean_kind="median"), Params(10, 2.0, 0.0, sigma_kind="atr")):
        try:
            run_backtest(frame, spec, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown estimator kind must be refused")


def test_estimators_match_reference():
    """every estimator matches an independent loop"""
    # Every estimator against a plain loop that does not use pandas'
    # rolling/ewm machinery, on a noisy tape with both session types.
    spec = synthetic_spec(session_model="taifex_grid")
    stamps = minutes("2026-01-05 17:25", 150).append(minutes("2026-01-06 08:45", 150))
    index = pd.DatetimeIndex(stamps)
    night = taifex_night_bars(index)
    rng = np.random.default_rng(3)
    s = rng.normal(0, 1.0, len(stamps)).cumsum() * 0.1 + rng.normal(0, 0.5, len(stamps))
    n, w, sw = len(s), 20, 8
    pos = np.arange(n)
    ref_mean = np.full(n, np.nan)
    for i in range(w - 1, n):
        ref_mean[i] = s[i - w + 1 : i + 1].mean()
    dev = s - ref_mean

    def loop_sigma(kind: str) -> np.ndarray:
        ref = np.full(n, np.nan)
        for i in range(n):
            if kind == "sma" and i >= sw - 1:
                ref[i] = s[i - sw + 1 : i + 1].std(ddof=1)
            elif kind == "dev_rms" and i >= w + sw - 2:
                ref[i] = np.sqrt(np.mean(dev[i - sw + 1 : i + 1] ** 2))
            elif kind == "dev_expanding" and i >= w + sw - 2:
                ref[i] = np.sqrt(np.mean(dev[w - 1 : i + 1] ** 2))
            elif kind == "session_rms":
                same = pos[(night == night[i]) & (pos <= i)]
                if len(same) >= sw and np.isfinite(dev[same[-sw:]]).all():
                    ref[i] = np.sqrt(np.mean(dev[same[-sw:]] ** 2))
            elif kind == "dev_ewm" and i >= w + sw - 2:
                ages = np.arange(i - (w - 1) + 1)  # every valid deviation, newest first
                wts = (1 - 2.0 / (sw + 1)) ** ages
                ref[i] = np.sqrt(np.sum(wts * dev[i - ages] ** 2) / np.sum(wts))
        return ref

    for kind in ("sma", "dev_rms", "dev_expanding", "session_rms", "dev_ewm"):
        params = Params(w, 2.0, 0.0, sigma_kind=kind, sigma_window=sw)
        mean, std, _ = signal_stats(s, index, spec, params)
        assert np.allclose(mean, ref_mean, equal_nan=True)
        assert np.allclose(std, loop_sigma(kind), equal_nan=True), f"{kind} sigma differs from the loop"
    mean, _, _ = signal_stats(s, index, spec, Params(w, 2.0, 0.0, mean_kind="ewm"))
    ref = np.full(n, np.nan)
    for i in range(w - 1, n):
        ages = np.arange(i + 1)
        wts = (1 - 2.0 / (w + 1)) ** ages
        ref[i] = np.sum(wts * s[i - ages]) / np.sum(wts)
    assert np.allclose(mean, ref, equal_nan=True), "ewm mean differs from the loop"


def test_session_sigma_scales_per_session():
    """session sigma scales each session on its own"""
    # Night noise 3x day noise: the session estimator sees two scales
    # where the mixed one sees their blend.
    spec = synthetic_spec(session_model="taifex_grid")
    pieces = []
    for day in pd.date_range("2026-01-05", periods=6, freq="D"):
        d = day.strftime("%Y-%m-%d")
        pieces += [minutes(f"{d} 08:45", 60), minutes(f"{d} 17:25", 60)]
    stamps = pieces[0].append(pieces[1:])
    night = taifex_night_bars(stamps)
    rng = np.random.default_rng(5)
    s = np.where(night, 3.0, 1.0) * rng.normal(0, 1, len(stamps))
    w, sw = 30, 240  # sigma spans four sessions of its own type
    by_session = signal_stats(
        s, stamps, spec, Params(w, 2.0, 0.0, sigma_kind="session_rms", sigma_window=sw)
    )[1]
    mixed = signal_stats(s, stamps, spec, Params(w, 2.0, 0.0, sigma_kind="dev_rms", sigma_window=sw))[1]

    def ratio(std: np.ndarray) -> float:
        ok = np.isfinite(std)
        return float(np.median(std[night & ok]) / np.median(std[~night & ok]))

    assert 2.4 < ratio(by_session) < 3.6, f"session sigma night/day {ratio(by_session):.2f}, expected ~3"
    assert 0.8 < ratio(mixed) < 1.25, f"mixed sigma night/day {ratio(mixed):.2f}, expected ~1"
    try:
        signal_stats(s, stamps, synthetic_spec(), Params(w, 2.0, 0.0, sigma_kind="session_rms"))
    except RuntimeError:
        pass
    else:
        raise AssertionError("session_rms on a us_rth pair must be refused")


def test_estimator_footprint_spans_hole():
    """estimator footprint spanning a hole takes no entries"""
    spec = synthetic_spec()
    early = minutes("2026-01-05 09:00", 20)
    late = minutes("2026-01-12 09:00", 40)  # 7-day hole before position 20
    stamps = early.append(late)
    s = base_spread(len(stamps))
    s[31:35] = 3.0  # 11 bars after the hole: a 10-bar window has cleared it
    frame = synthetic_frame(s, stamps)
    base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
    assert len(base["trades"]) == 1, "the plain window has cleared the hole"
    # dev_rms over 8 bars reaches 10 + 8 - 1 = 17 bars back: still across it
    wide = run_backtest(frame, spec, Params(10, 2.0, 0.0, sigma_kind="dev_rms", sigma_window=8))
    assert len(wide["trades"]) == 0, "a sigma footprint spanning the hole must block the entry"


def test_displacement_scale_default_identical():
    """displacement scale 1.0 is the default path"""
    # The knob must not be a new code path: the scale left implicit and the
    # scale spelled out as 1.0 must produce the same trades bit for bit.
    spec = synthetic_spec()
    s = base_spread(60)
    s[30:36] = 3.0
    s[36:] = -3.0
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", 60))
    implicit = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
    explicit = run_backtest(
        frame, spec, Params(10, 2.0, 0.0, displacement_scale=1.0)
    )["trades"]
    assert not implicit.empty, "this tape must trade"
    assert implicit.equals(explicit), "scale 1.0 must be the default path"


def test_displacement_scale_prices_and_gates():
    """displacement scale moves gate and charge together"""
    # One multiply has to reach BOTH channels: the per-bar book width the
    # entry gate is shifted by, and the TWD charged at every fill. A knob
    # that moved only the charge would price a book it did not trade against.
    spec = synthetic_spec()
    s = base_spread(60)
    s[30:36] = 3.0
    s[36:] = -3.0
    frame = synthetic_frame(s, minutes("2026-01-05 09:00", 60))
    k = 3.0
    base = compute_signals(frame, spec, Params(10, 2.0, 0.0))
    scaled = compute_signals(
        frame, spec, Params(10, 2.0, 0.0, displacement_scale=k)
    )
    assert np.allclose(scaled["displacement"], base["displacement"] * k), (
        "the resolved per-bar book width must scale exactly"
    )
    one = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
    three = run_backtest(
        frame, spec, Params(10, 2.0, 0.0, displacement_scale=k)
    )["trades"]
    assert len(one) == len(three) == 1, "this tape must trade at both scales"
    for column in ("entry_cost_crossing", "exit_cost_crossing"):
        assert abs(three.iloc[0][column] - one.iloc[0][column] * k) < 1e-9, (
            f"{column} must scale with the book width"
        )
    # The independent re-derivation must agree at the scaled width too.
    audit_trades(frame, spec, three, displacement_scale=k)
    # Widened far enough the same tape is untradeable: the gate follows the
    # scale, not just the charge.
    wide = run_backtest(
        frame, spec, Params(10, 2.0, 0.0, displacement_scale=1e6)
    )["trades"]
    assert wide.empty, "a book this wide must gate every entry"


def _book_tape(kind: str = "short") -> pd.DataFrame:
    s = base_spread(60)
    if kind == "short":
        s[30:36], s[36:] = 3.0, -3.0
    else:
        s[30:36], s[36:] = -3.0, 3.0
    return synthetic_frame(s, minutes("2026-01-05 22:30", 60))


def test_book_frame_regime_values_identical():
    """measured book fed the regime's width is the default path"""
    # The measured-book path fed the regime's own per-bar width must be the
    # default path bit for bit: same gate, same charge, same trades.
    spec = synthetic_spec()
    frame = _book_tape()
    regime = compute_signals(frame, spec, Params(10, 2.0, 0.0))
    fed = frame.copy()
    fed["disp_sell"] = regime["displacement"]
    fed["disp_buy"] = regime["displacement"]
    measured = compute_signals(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))
    for key in ("z_short", "z_long", "valid"):
        assert np.array_equal(regime[key], measured[key], equal_nan=key != "valid"), key
    one = run_backtest(frame, spec, Params(10, 2.0, 0.0))
    two = run_backtest(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))
    assert not one["trades"].empty, "this tape must trade"
    assert one["trades"].equals(two["trades"]), "the regime's width read from the frame is the default path"
    assert (one["equity"]["equity"].to_numpy() == two["equity"]["equity"].to_numpy()).all()
    audit_trades(fed, spec, two["trades"], book_cost="frame")
    # and the default run says nothing about a book it did not measure
    assert "book" not in one["summary"] and "book_cost" not in one["summary"]["params"]
    assert one["summary"]["displacement_provenance"] == spec.displacement_provenance


def test_book_frame_sides_gate_and_charge():
    """measured book: each side gates and is charged its own width"""
    # Each side trades against its own width: a short spread opens by
    # SELLING the overseas leg (disp_sell) and closes by buying it back
    # (disp_buy); the long spread is the mirror. The gate and the charge
    # must both follow the side, at the fill's own bar.
    spec = synthetic_spec()
    frame = _book_tape("short")
    sell, buy = 0.003, 0.011
    fed = frame.assign(disp_sell=sell, disp_buy=buy)
    t = run_backtest(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
    assert len(t) == 1 and t.iloc[0]["side"] == "short", "this tape opens one short"
    row = t.iloc[0]
    assert abs(row["entry_cost_crossing"] - row["entry_notional"] * sell / 100) < 1e-9
    exit_notional = row["contracts"] * spec.multiplier * row["tw_exit"]
    assert abs(row["exit_cost_crossing"] - exit_notional * buy / 100) < 1e-9
    audit_trades(fed, spec, t, book_cost="frame")
    # the audit re-reads the widths from the frame: against a frame whose
    # sell side is wider than the one the run was charged, it must object
    try:
        audit_trades(fed.assign(disp_sell=2 * sell), spec, t, book_cost="frame")
    except RuntimeError:
        pass
    else:
        raise AssertionError("the audit must re-read the side widths from the frame")
    # A wide SELL side blocks the short (the tape's later low may still open
    # a long, which buys); a wide BUY side does not block it.
    blocked = run_backtest(fed.assign(disp_sell=1e3), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
    assert not (blocked["side"] == "short").any(), "a wide sell side must gate every short entry"
    opened = run_backtest(fed.assign(disp_buy=1e3), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
    assert len(opened) == 1 and opened.iloc[0]["side"] == "short", "the buy side must not gate a short entry"
    # And the mirror: the long spread opens on the BUY side.
    long_tape = _book_tape("long")
    no_long = run_backtest(long_tape.assign(disp_sell=sell, disp_buy=1e3), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
    assert not (no_long["side"] == "long").any(), "a wide buy side must gate every long entry"
    lt = run_backtest(long_tape.assign(disp_sell=sell, disp_buy=buy), spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
    assert len(lt) == 1 and lt.iloc[0]["side"] == "long"
    assert abs(lt.iloc[0]["entry_cost_crossing"] - lt.iloc[0]["entry_notional"] * buy / 100) < 1e-9


def test_book_frame_refuses_missing_or_empty():
    """measured book: missing, zero, NaN or unknown is refused"""
    spec = synthetic_spec()
    frame = _book_tape()
    for bad in (frame, frame.assign(disp_sell=0.01), frame.assign(disp_sell=0.01, disp_buy=0.0),
                frame.assign(disp_sell=np.nan, disp_buy=0.01)):
        try:
            compute_signals(bad, spec, Params(10, 2.0, 0.0, book_cost="frame"))
        except RuntimeError:
            continue
        raise AssertionError("a missing, zero or NaN width must be refused")
    try:
        compute_signals(frame, spec, Params(10, 2.0, 0.0, book_cost="guess"))
    except ValueError:
        return
    raise AssertionError("an unknown book_cost must be refused")


def test_book_frame_names_the_book_it_used():
    """measured book: the summary names the book it used"""
    # The registry's provenance describes a width a measured run never
    # read; the summary must describe the frame's instead, and two
    # measurements must be two records.
    spec = synthetic_spec()
    frame = _book_tape()
    a = run_backtest(frame.assign(disp_sell=0.003, disp_buy=0.011), spec, Params(10, 2.0, 0.0, book_cost="frame"))["summary"]
    b = run_backtest(frame.assign(disp_sell=0.004, disp_buy=0.011), spec, Params(10, 2.0, 0.0, book_cost="frame"))["summary"]
    assert a["params"]["book_cost"] == "frame"
    assert a["displacement_provenance"] != spec.displacement_provenance
    assert a["book"]["median_disp_sell"] == 0.003 and a["book"]["median_disp_buy"] == 0.011
    assert a["book"]["fingerprint"] != b["book"]["fingerprint"]


def test_book_frame_replaces_the_overnight_book():
    """measured book replaces the overnight book, not the fill's tick"""
    # On an overnight bar of a tiered pair the default width is half the
    # fill's tick plus the quote. A measured frame replaces all of it for
    # the charge; the tick a trade is counted in is still the fill's own.
    tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
    spec = synthetic_spec(session_model="us_ovn", price_tiers=tiers)
    stamps = minutes("2026-01-06 09:00", 60)
    s = base_spread(60)
    s[30:36], s[36:] = 3.0, -3.0
    frame = synthetic_frame(s, stamps)
    frame["overseas_half_spread"] = 0.02
    fed = frame.assign(disp_sell=0.004, disp_buy=0.006)
    t = run_backtest(fed, spec, Params(10, 2.0, 0.0, book_cost="frame"))["trades"]
    assert len(t) >= 1
    row = t.iloc[0]
    assert abs(row["entry_cost_crossing"] - row["entry_notional"] * 0.004 / 100) < 1e-9
    assert abs(row["tick_value_twd"] - 0.5 * 1000) < 1e-9
    audit_trades(fed, spec, t, book_cost="frame")
    default = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"]
    assert abs(default.iloc[0]["entry_cost_crossing"] - 10 * 1000 * (0.25 + 0.02)) < 1e-6


def _funding_case(rates_at: dict[int, float], *, side_up: bool, extra_stamps=None):
    """One trade on a 60-bar tape, with funding at the given bar offsets.

    ``side_up`` picks a long-spread trade (which is LONG the perp) or a
    short-spread one (SHORT the perp), so the sign convention can be
    tested from both sides. Returns (trades_off, trades_on, frame, spec).
    """
    stamps = minutes("2026-01-05 09:00", 60)
    s = base_spread(60)
    if side_up:
        s[30:36] = -3.0  # spread far below the mean: long the spread, long the perp
        s[36:] = 3.0
    else:
        s[30:36] = 3.0
        s[36:] = -3.0
    frame = synthetic_frame(s, stamps)
    params_off = Params(window=10, entry_z=2.0, exit_z=0.0)
    params_on = Params(window=10, entry_z=2.0, exit_z=0.0, funding=True)
    fstamps = [stamps[i] for i in rates_at] + list(extra_stamps or [])
    frates = list(rates_at.values()) + [0.001] * len(extra_stamps or [])
    order = np.argsort([t.value for t in fstamps])
    path = synthetic_funding(
        pd.DatetimeIndex([fstamps[k] for k in order]),
        [frates[k] for k in order],
    )
    spec = synthetic_spec(funding_bars=path)
    off = run_backtest(frame, spec, params_off)["trades"]
    on = run_backtest(frame, spec, params_on)
    audit_trades(frame, spec, off)
    audit_trades(frame, spec, on["trades"])
    return off, on, frame, spec


def test_funding_off_is_identical():
    """funding off is bit-identical to declaring none"""
    # A pair that declares funding, run with the flag off, must produce
    # exactly what a pair declaring none produces.
    off, on, frame, spec = _funding_case({35: 0.001}, side_up=False)
    plain = run_backtest(frame, synthetic_spec(), Params(10, 2.0, 0.0))["trades"]
    shared = [c for c in plain.columns if c in off.columns]
    assert off[shared].equals(plain[shared]), "declaring funding changed the off path"
    assert (off["funding_twd"] == 0).all()
    assert (off["funding_settlements"] == 0).all()


def test_funding_sign_long_pays_short_receives():
    """funding sign: long perp pays, short perp receives"""
    for side_up, expect_sign in ((True, +1.0), (False, -1.0)):
        off, on, _, _ = _funding_case({35: 0.001}, side_up=side_up)
        trades = on["trades"]
        assert len(trades) == 1 and trades.iloc[0]["funding_settlements"] == 1
        paid = trades.iloc[0]["funding_twd"]
        assert np.sign(paid) == expect_sign, (
            f"long-perp must pay and short-perp must receive positive funding; "
            f"side_up={side_up} gave {paid}"
        )
        # net moves the other way from what was paid
        assert abs((trades.iloc[0]["net_pnl"] - off.iloc[0]["net_pnl"]) + paid) < 1e-6
        assert abs(on["summary"]["funding_twd"] - paid) < 1e-9


def test_funding_boundaries():
    """funding counts only settlements inside the hold"""
    # Settlements at the entry fill bar and after the exit must not count;
    # only the one inside the hold does. Entry signals at 30, fills at 31.
    off, on, _, _ = _funding_case({31: 0.001, 35: 0.001, 59: 0.001}, side_up=False)
    trade = on["trades"].iloc[0]
    exit_i = 37  # signal at 36, fill at 37
    assert trade["funding_settlements"] == 1, (
        f"only the settlement strictly inside the hold counts, got "
        f"{trade['funding_settlements']}"
    )
    assert on["summary"]["funding_settlements"] == 1
    assert exit_i < 59


def test_funding_booked_at_next_bar():
    """a settlement between bars books at the later bar"""
    # A settlement between two bars -- which is where two of the three
    # daily stamps land on the TAIFEX clock -- books at the later bar.
    stamps = minutes("2026-01-05 09:00", 60)
    between = stamps[34] + pd.Timedelta(seconds=30)
    off, on, _, _ = _funding_case({}, side_up=False, extra_stamps=[between])
    trade = on["trades"].iloc[0]
    assert trade["funding_settlements"] == 1, "a settlement between bars must still be booked"
    assert abs(trade["funding_twd"]) > 0


def test_funding_ledger_and_zero_rate():
    """ledger identity survives funding; zero rate is free"""
    off, on, frame, spec = _funding_case({35: 0.001, 36: -0.002}, side_up=False)
    equity = on["equity"]["equity"].to_numpy()
    total = float(on["trades"]["net_pnl"].sum())
    assert abs(equity[-1] - spec.capital_twd - total) < 1e-6, (
        "the ledger identity must survive funding: final equity - capital = sum of net"
    )
    # a zero rate is a settlement that counts but costs nothing
    off0, on0, _, _ = _funding_case({35: 0.0}, side_up=False)
    assert on0["trades"].iloc[0]["funding_settlements"] == 1
    assert on0["trades"].iloc[0]["funding_twd"] == 0.0
    assert abs(on0["trades"].iloc[0]["net_pnl"] - off0.iloc[0]["net_pnl"]) < 1e-9


def test_funding_requires_a_series():
    """funding on a pair with no series is refused"""
    try:
        run_backtest(
            synthetic_frame(base_spread(40), minutes("2026-01-05 09:00", 40)),
            synthetic_spec(),
            Params(10, 2.0, 0.0, funding=True),
        )
    except RuntimeError as exc:
        assert "declares no funding series" in str(exc)
    else:
        raise AssertionError("--funding on a pair with no funding series must be refused")


def test_phase_thresholds():
    """phase thresholds: None/equal inherit, open blocks, close admits"""
    # All-None and phase thresholds equal to entry_z are the previous
    # engine bit for bit; a high open threshold blocks the open-window
    # signal only; a low close threshold admits a late signal only.
    spec = synthetic_spec()  # us_rth: one session per calendar day
    stamps = minutes("2026-01-05 09:00", 120).append(minutes("2026-01-06 09:00", 120))
    s = base_spread(len(stamps))
    s[40:46] = 3.0  # mid-session spike on day 1
    s[46:71] = -3.0  # its reversion
    s[47:71:2] = -2.9
    # day 1's last 10 minutes: z ~ 1.7, between 1.0 and 2.0; the plateau
    # runs into day 2's first bars so the session boundary is not a jump
    s[110:123] = 0.22
    s[123:129] = 3.0  # day 2, minutes 3-8: an open-window spike
    s[129:200] = -3.0
    s[130:200:2] = -2.9
    frame = synthetic_frame(s, stamps)
    base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
    same = run_backtest(
        frame, spec,
        Params(10, 2.0, 0.0, open_minutes=15, open_entry_z=2.0, close_minutes=15, close_entry_z=2.0),
    )
    assert base["trades"].equals(same["trades"]), "phase thresholds equal to entry_z changed a trade"
    assert np.array_equal(base["equity"]["equity"].to_numpy(), same["equity"]["equity"].to_numpy())
    signals = pd.DatetimeIndex(base["trades"]["entry_signal_ts"])
    assert stamps[40] in signals and stamps[123] in signals, "base must take the mid and the open spike"
    assert not ((signals >= stamps[110]) & (signals < stamps[120])).any(), "z~1.6 must not clear 2.0"
    blocked = pd.DatetimeIndex(
        run_backtest(frame, spec, Params(10, 2.0, 0.0, open_minutes=15, open_entry_z=10.0))["trades"]["entry_signal_ts"]
    )
    assert stamps[40] in blocked, "the mid-session spike is outside the open window"
    assert not ((blocked >= stamps[120]) & (blocked < stamps[135])).any(), "open threshold 10 must block the open window"
    loose = run_backtest(frame, spec, Params(10, 2.0, 0.0, close_minutes=15, close_entry_z=1.0))
    late = pd.DatetimeIndex(loose["trades"]["entry_signal_ts"])
    assert stamps[110] in late, "close threshold 1.0 must admit the late z~1.6 signal"
    assert loose["summary"]["entries_by_phase"].get("close", 0) >= 1
    assert loose["summary"]["params"]["phase"]["close_entry_z"] == 1.0
    assert "phase" not in base["summary"]["params"], "the default run must not record a phase block"
    assert Params(10, 2.0, 0.0, open_minutes=15, open_entry_z=2.5).phase_label() == "_o15z2.5"
    for bad in (
        Params(10, 2.0, 0.0, open_minutes=15),
        Params(10, 2.0, 0.0, close_entry_z=1.0),
        Params(10, 2.0, 0.0, open_minutes=-5, open_entry_z=1.0),
    ):
        try:
            run_backtest(frame, spec, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("phase fields must come in pairs with positive minutes")


def test_session_means_match_reference():
    """session-anchored means match an independent loop"""
    # The two session-anchored means against a plain loop, frozen within
    # each session, defined only once k sessions have completed.
    spec = synthetic_spec()
    pieces = [minutes(f"2026-01-{d:02d} 09:00", 30) for d in range(5, 12)]
    stamps = pieces[0].append(pieces[1:])
    rng = np.random.default_rng(11)
    s = rng.normal(0, 1, len(stamps)).cumsum() * 0.2 + rng.normal(0, 0.5, len(stamps))
    n, k, w = len(s), 3, 20
    position = np.arange(n)
    for kind in ("session_close", "session_mean"):
        mean, _, first_used = signal_stats(s, stamps, spec, Params(w, 2.0, 0.0, mean_kind=kind, mean_sessions=k))
        ref = np.full(n, np.nan)
        ref_first = np.full(n, -1)
        for i in range(n):
            sess = i // 30
            if sess >= k:
                prev = [np.arange(30 * j, 30 * (j + 1)) for j in range(sess - k, sess)]
                ref[i] = (
                    np.mean([s[r[-1]] for r in prev]) if kind == "session_close"
                    else np.mean(np.concatenate([s[r] for r in prev]))
                )
                ref_first[i] = 30 * (sess - k)
        assert np.allclose(mean, ref, equal_nan=True), f"{kind} level differs from the loop"
        for j in range(k, 7):
            assert np.ptp(mean[30 * j : 30 * (j + 1)]) == 0.0, f"{kind} must hold still within a session"
        sigma_first = np.where(position >= w - 1, position - w + 1, -1)
        expected = np.where((ref_first >= 0) & (sigma_first >= 0), np.minimum(ref_first, sigma_first), -1)
        assert np.array_equal(first_used, expected), f"{kind} first_used differs from the loop"
    assert Params(w, 2.0, 0.0, mean_kind="session_close", mean_sessions=4).estimator_label() == "_msession_close4"
    for bad in (
        Params(w, 2.0, 0.0, mean_kind="session_close"),
        Params(w, 2.0, 0.0, mean_kind="session_mean", mean_sessions=0),
        Params(w, 2.0, 0.0, mean_sessions=3),
    ):
        try:
            signal_stats(s, stamps, spec, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("mean_sessions must go with a session mean, and be >= 1")


def test_session_mean_reach_spans_hole():
    """a session mean's reach across a hole takes no entries"""
    # A session mean reaches back k completed sessions; if that reach
    # straddles a data hole the bar is invalid, exactly like a window.
    spec = synthetic_spec()
    days = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-19", "2026-01-20", "2026-01-21"]
    pieces = [minutes(f"{d} 09:00", 30) for d in days]
    stamps = pieces[0].append(pieces[1:])
    frame = synthetic_frame(base_spread(len(stamps)), stamps)
    sig = compute_signals(frame, spec, Params(10, 2.0, 0.0, mean_kind="session_close", mean_sessions=2))
    valid = sig["valid"]
    sid = build_masks(spec, pd.DatetimeIndex(stamps))[0]
    assert not valid[sid <= 1].any(), "no level before two sessions have completed"
    assert valid[sid == 2].all(), "session 3 uses sessions 1-2, no hole between"
    assert not valid[sid == 3].any() and not valid[sid == 4].any(), "a reach across the 12-day hole is invalid"
    assert valid[sid == 5].all(), "session 6 uses sessions 4-5, both after the hole"


def with_fx(frame: pd.DataFrame, fx) -> pd.DataFrame:
    """Re-quote the overseas leg under an FX path, holding parity: fair (and
    so the spread and every signal) is unchanged; the USD price moves
    inversely to FX, as the ADR does against a TWD-priced share."""
    out = frame.copy()
    fx = np.asarray(fx, dtype=float)
    out["fx_open"] = fx
    out["fx_close"] = fx
    out["overseas_open"] = out["fair"] / fx
    out["overseas_close"] = out["fair"] / fx
    return out


def one_trade_tape(side_up: bool, fx_path) -> pd.DataFrame:
    # Signal at bar 30, fill 31; exit signal 36, fill 37 (the funding tape).
    s = base_spread(60)
    s[30:36], s[36:] = (-3.0, 3.0) if side_up else (3.0, -3.0)
    return with_fx(synthetic_frame(s, minutes("2026-01-05 09:00", 60)), fx_path)


def accounts(**kw) -> Params:
    return Params(10, 2.0, 0.0, fx_accounting="accounts", **kw)


def test_fx_notional_default_identical():
    """fx notional is the default path bit for bit; stray fx knobs refused"""
    # Explicit "notional" is the original engine bit for bit; account-level
    # knobs without "accounts" are refused, not ignored.
    spec = synthetic_spec()
    fx = np.where(np.arange(60) < 34, 30.0, 30.3)
    frame = one_trade_tape(False, fx)
    base = run_backtest(frame, spec, Params(10, 2.0, 0.0))
    explicit = run_backtest(frame, spec, Params(10, 2.0, 0.0, fx_accounting="notional"))
    assert len(base["trades"]) == 1
    assert base["trades"].equals(explicit["trades"]), "explicit notional changed a trade"
    assert np.array_equal(
        base["equity"]["equity"].to_numpy(), explicit["equity"]["equity"].to_numpy()
    ), "explicit notional changed the equity curve"
    assert json.dumps(base["summary"], default=str) == json.dumps(explicit["summary"], default=str)
    assert "fx_accounts" not in base["summary"] and "fx" not in base["summary"]["params"]
    assert "fx_term_twd" not in base["trades"].columns
    assert Params(10, 2.0, 0.0).fx_label() == ""
    # Under parity, notional accounting cannot see FX at all: the same
    # trade on a flat FX path nets the same.
    flat = run_backtest(one_trade_tape(False, np.full(60, 30.0)), spec, Params(10, 2.0, 0.0))
    assert abs(flat["trades"]["net_pnl"].iloc[0] - base["trades"]["net_pnl"].iloc[0]) < 1e-6
    for bad in (
        Params(10, 2.0, 0.0, usd_capital_twd=1e5),
        Params(10, 2.0, 0.0, fx_sweep="monthly"),
        Params(10, 2.0, 0.0, fx_cost_bps=5.0),
        Params(10, 2.0, 0.0, fx_accounting="usd"),
        accounts(fx_sweep="weekly"),
        accounts(usd_capital_twd=spec.capital_twd + 1),
        accounts(fx_cost_bps=-1.0),
    ):
        try:
            run_backtest(frame, spec, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} must be refused")


def test_fx_accounts_flat_fx_is_notional():
    """fx accounts on a flat FX path is the notional book"""
    # With FX constant there is nothing for the two books to disagree on.
    spec = synthetic_spec()
    for side_up in (True, False):
        frame = one_trade_tape(side_up, np.full(60, 30.0))
        notional = run_backtest(frame, spec, Params(10, 2.0, 0.0))
        acct = run_backtest(frame, spec, accounts(usd_capital_twd=7e5))
        assert len(acct["trades"]) == 1
        assert abs(acct["trades"]["net_pnl"].iloc[0] - notional["trades"]["net_pnl"].iloc[0]) < 1e-6
        assert acct["trades"]["fx_term_twd"].iloc[0] == 0.0
        assert np.allclose(
            acct["equity"]["equity"].to_numpy(), notional["equity"]["equity"].to_numpy(), atol=1e-6
        ), "flat FX: the account equity must be the notional equity"
        audit_trades(frame, spec, acct["trades"])
        audit_fx_ledger(acct, spec)


def test_fx_accounts_trade_carries_fx():
    """fx accounts: a trade carries its USD leg's FX, by hand"""
    # TWD weakens 1% (30 -> 30.3) inside the hold. The long-spread trade is
    # long the USD-priced leg, which parity marks 1% lower in USD: the
    # account book loses 1% of the notional that notional accounting hands
    # back; the short-spread trade gains it. Contracts 10 x 1000 x 100 =
    # 1,000,000 TWD of notional.
    spec = synthetic_spec()
    fx = np.where(np.arange(60) < 34, 30.0, 30.3)
    for side_up, sign in ((True, 1.0), (False, -1.0)):
        frame = one_trade_tape(side_up, fx)
        notional = run_backtest(frame, spec, Params(10, 2.0, 0.0))["trades"].iloc[0]
        acct = run_backtest(frame, spec, accounts(usd_capital_twd=5e5, fx_cost_bps=10.0))
        t = acct["trades"].iloc[0]
        assert t["fx_entry"] == 30.0 and t["fx_exit"] == 30.3
        assert abs(t["fx_term_twd"] - sign * 10_000.0) < 1e-6, t["fx_term_twd"]
        assert abs(t["net_pnl"] - (notional["net_pnl"] - t["fx_term_twd"])) < 1e-6
        # The whole account by hand: TWD flows, USD flows converted once at
        # the last bar, the principal converted out at 30.0 and back at 30.3.
        tw_costs = sum(t[f"{w}_cost_{k}"] for w in ("entry", "exit") for k in ("crossing", "taifex_fee", "taifex_tax"))
        usd_flows = t["os_pnl_usd"] - t["entry_cost_overseas"] / 30.0 - t["exit_cost_overseas"] / 30.3
        tw_pnl = (t["tw_exit"] - t["tw_entry"]) * spec.multiplier * t["contracts"] * (-sign)
        home = (5e5 / 30.0 + usd_flows) * 30.3
        cost = (5e5 + abs(home)) * 10.0 / 10_000
        expected = spec.capital_twd - 5e5 + tw_pnl - tw_costs + home - cost
        final = acct["equity"]["equity"].iloc[-1]
        assert abs(final - expected) < 1e-6, f"final equity {final} vs by hand {expected}"
        fxs = acct["summary"]["fx_accounts"]
        assert fxs["conversions"] == 2 and abs(fxs["conversion_cost_twd"] - cost) < 1e-9
        assert abs(fxs["fx_revaluation_principal_twd"] - 5e5 / 30.0 * 0.3) < 1e-6
        assert abs(acct["summary"]["period_return"] - (final - spec.capital_twd) / spec.capital_twd) < 1e-15
        audit_trades(frame, spec, acct["trades"])
        audit_fx_ledger(acct, spec)
        # The audit reads the mode off the columns: a trade stripped of its
        # FX columns is judged as notional and no longer reconciles.
        try:
            audit_trades(frame, spec, acct["trades"].drop(columns=["fx_term_twd", "os_pnl_usd"]))
        except RuntimeError:
            pass
        else:
            raise AssertionError("the audit must catch an account-mode net read as notional")


def test_fx_accounts_principal_marked():
    """fx accounts: the USD principal is marked and repatriated"""
    # No trades: the USD principal alone is the position. 600k TWD out at
    # 30.0, home at 31.5 = +5%, marked on the way; notional sees nothing.
    spec = synthetic_spec()
    stamps = minutes("2026-01-05 09:00", 60)
    frame = with_fx(synthetic_frame(base_spread(60), stamps), np.where(np.arange(60) < 30, 30.0, 31.5))
    acct = run_backtest(frame, spec, accounts(usd_capital_twd=6e5))
    notional = run_backtest(frame, spec, Params(10, 2.0, 0.0))
    assert len(acct["trades"]) == 0
    eq = acct["equity"]["equity"].to_numpy()
    assert abs(eq[29] - spec.capital_twd) < 1e-6 and abs(eq[30] - spec.capital_twd - 30_000.0) < 1e-6
    assert abs(eq[-1] - spec.capital_twd - 30_000.0) < 1e-6
    assert (notional["equity"]["equity"] == spec.capital_twd).all()
    assert abs(acct["summary"]["fx_accounts"]["fx_revaluation_twd"] - 30_000.0) < 1e-6
    audit_fx_ledger(acct, spec)


def test_fx_accounts_monthly_sweep():
    """fx accounts: monthly sweep restores the principal, by hand"""
    # One trade each side of a month end (bar 180 is 2026-02-01 00:00).
    # The sweep at bar 179 brings trade 1's USD home at that bar's FX and
    # restores the principal; trade 2's USD comes home at the last bar.
    spec = synthetic_spec()
    stamps = minutes("2026-01-31 21:00", 240)
    s = base_spread(240)
    s[40:46] = 3.0
    s[46:] = -3.0
    s[47::2] = -2.9
    s[200:206] = 3.0
    s[206:] = -3.0
    s[207::2] = -2.9
    bar = np.arange(240)
    fx = np.select([bar < 44, bar < 120, bar < 204], [30.0, 30.6, 30.3], 29.7)
    frame = with_fx(synthetic_frame(s, stamps), fx)
    c, bps = 4e5, 5.0
    acct = run_backtest(frame, spec, accounts(usd_capital_twd=c, fx_sweep="monthly", fx_cost_bps=bps))
    trades = acct["trades"]
    assert len(trades) == 2
    assert trades["exit_ts"].iloc[0] < stamps[179] and trades["entry_ts"].iloc[1] > stamps[180]
    assert (trades["fx_term_twd"].abs() > 0).all(), "FX must move inside both holds"

    def flows(t):
        usd = t["os_pnl_usd"] - t["entry_cost_overseas"] / t["fx_entry"] - t["exit_cost_overseas"] / t["fx_exit"]
        twd = (t["tw_exit"] - t["tw_entry"]) * spec.multiplier * t["contracts"] * (1 if t["side"] == "short" else -1)
        twd -= sum(t[f"{w}_cost_{k}"] for w in ("entry", "exit") for k in ("crossing", "taifex_fee", "taifex_tax"))
        return twd, usd

    (twd1, usd1), (twd2, usd2) = flows(trades.iloc[0]), flows(trades.iloc[1])
    sweep = usd1 * 30.3  # bar 179 sits in the 30.3 stretch
    home = (c / 30.0 + usd2) * 29.7
    cost = (c + abs(sweep) + abs(home)) * bps / 10_000
    expected = spec.capital_twd - c + twd1 + twd2 + sweep + home - cost
    final = acct["equity"]["equity"].iloc[-1]
    assert abs(final - expected) < 1e-6, f"final equity {final} vs by hand {expected}"
    fxs = acct["summary"]["fx_accounts"]
    assert fxs["conversions"] == 3
    assert abs(fxs["conversion_cost_twd"] - cost) < 1e-9
    assert abs(fxs["fx_revaluation_principal_twd"] - c / 30.0 * (29.7 - 30.0)) < 1e-6
    # Each trade's USD was valued in its net at its own fills' FX and went
    # home at the sweep's (trade 1) or the last bar's (trade 2).
    def valued(t):
        return t["os_pnl_usd"] * t["fx_exit"] - t["entry_cost_overseas"] - t["exit_cost_overseas"]

    on_pnl = usd1 * 30.3 - valued(trades.iloc[0]) + usd2 * 29.7 - valued(trades.iloc[1])
    assert abs(fxs["fx_revaluation_usd_pnl_twd"] - on_pnl) < 1e-6
    audit_trades(frame, spec, trades)
    audit_fx_ledger(acct, spec)


# us_rth_ovn: an RTH session (US date 01-05), the overnight window on
# Taipei 01-06, then the next RTH session -- in that order on the clock.
def ovn_stamps(rth_a: int, ovn: int, rth_b: int) -> pd.DatetimeIndex:
    return (
        minutes("2026-01-05 22:30", rth_a)
        .append(minutes("2026-01-06 09:00", ovn))
        .append(minutes("2026-01-06 22:30", rth_b))
    )


def ovn_frame(s: np.ndarray, stamps: pd.DatetimeIndex, half: float) -> pd.DataFrame:
    frame = synthetic_frame(s, stamps)
    frame["overseas_half_spread"] = np.where(ovn_bars(stamps), half, np.nan)
    return frame


def test_ovn_sessions_in_clock_order():
    """us_rth_ovn: RTH, overnight, RTH are sessions in clock order"""
    spec = synthetic_spec(session_model="us_rth_ovn")
    stamps = ovn_stamps(40, 40, 40)
    session_id = build_masks(spec, stamps)[0]
    assert (session_id == np.repeat([0, 1, 2], 40)).all(), "RTH, overnight, RTH must be sessions 0, 1, 2"
    assert ovn_bars(stamps).sum() == 40 and ovn_bars(stamps)[40:80].all()
    # the plain us_rth model sees the same bars as two US dates
    flat = build_masks(synthetic_spec(), stamps)[0]
    assert flat[39] != flat[40] or flat[79] != flat[80]


def test_ovn_quoted_book_prices_the_fill():
    """us_rth_ovn: an overnight fill pays half a tick + its quoted half-spread"""
    # Short entry on the last RTH bars, hard reversion on the first
    # overnight bar: the entry pays the registry book, the exit the
    # overnight one -- half a tick plus the quoted half-spread.
    spec = synthetic_spec(session_model="us_rth_ovn")
    stamps = ovn_stamps(60, 30, 10)
    s = base_spread(100)
    s[55:60] = 3.0
    s[60:] = -3.0
    s[61::2] = -2.9
    frame = ovn_frame(s, stamps, half=0.02)
    disp, ref, _ = resolve_displacement(spec, frame)
    ovn = ovn_bars(stamps)
    assert np.allclose(disp[ovn], 100 * (0.25 + 0.02)) and (ref[ovn] == 1.0).all()
    assert (disp[~ovn] == 0.0001).all() and (ref[~ovn] == 100.0).all()
    plain = synthetic_frame(s, stamps)
    for got, want in zip(resolve_displacement(synthetic_spec(), plain), resolve_regimes(synthetic_spec(), stamps)):
        assert np.array_equal(got, want), "us_rth must resolve exactly as before"
    result = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))
    trades = result["trades"]
    assert len(trades) == 1, f"expected 1 trade, got {len(trades)}"
    t = trades.iloc[0]
    assert t["entry_session"] == "rth" and t["exit_session"] == "ovn"
    assert t["entry_ts"] == stamps[56] and t["exit_ts"] == stamps[61]
    assert abs(t["entry_cost_crossing"] - 10 * 1000 * 100 * 0.0001 / 100) < 1e-9
    assert abs(t["exit_cost_crossing"] - 10 * 1000 * (0.25 + 0.02)) < 1e-6
    audit_trades(frame, spec, trades)
    for bad in (np.nan, 0.0):
        broken = frame.copy()
        broken.loc[70, "overseas_half_spread"] = bad
        try:
            resolve_displacement(spec, broken)
        except RuntimeError:
            continue
        raise AssertionError(f"an overnight bar with half-spread {bad} must be refused")


def test_ovn_entry_policies():
    """us_rth_ovn: rth / ovn entry policies"""
    stamps = ovn_stamps(40, 40, 40)
    s = base_spread(120)
    s[50:56] = 3.0  # spike inside the overnight window
    s[56:] = -3.0
    s[57::2] = -2.9
    frame = ovn_frame(s, stamps, half=0.0001)
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    base = run_backtest(frame, synthetic_spec(session_model="us_rth_ovn"), params)
    assert len(base["trades"]) == 1 and base["trades"]["entry_session"].iloc[0] == "ovn"
    rth_only = run_backtest(
        frame, synthetic_spec(session_model="us_rth_ovn", entry_sessions="rth"), params
    )
    assert rth_only["trades"].empty, "an overnight signal must not open under entry_sessions='rth'"
    assert rth_only["summary"]["cancelled_entries_delay"] >= 1
    ovn_only = run_backtest(
        frame, synthetic_spec(session_model="us_rth_ovn", entry_sessions="ovn"), params
    )
    assert len(ovn_only["trades"]) == 1
    try:
        run_backtest(frame, synthetic_spec(), replace(params, ovn_exit_z=0.0))
    except RuntimeError:
        pass
    else:
        raise AssertionError("ovn_exit_z on a pair with no overnight window must be refused")
    try:
        run_backtest(
            frame,
            synthetic_spec(
                session_model="us_rth_ovn", entry_sessions="rth", exit_sessions="rth"
            ),
            replace(params, ovn_exit_z=0.0),
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("ovn_exit_z where no exit may happen overnight must be refused")
    try:
        build_masks(synthetic_spec(session_model="us_rth_ovn", exit_sessions="rth"), stamps)
    except RuntimeError:
        pass
    else:
        raise AssertionError("exit_sessions='rth' without entry_sessions='rth' must be refused")


def test_ovn_exit_threshold_on_overnight_bars_only():
    """ovn_exit_z judges exits on overnight bars only"""
    # Short opened on the last RTH bars; the spread falls back to its
    # mean in the window but never overshoots. A strict exit (2.0) holds
    # to the end of the data; ovn_exit_z=0 exits on the window's bars.
    spec = synthetic_spec(session_model="us_rth_ovn")
    stamps = ovn_stamps(60, 30, 10)
    s = base_spread(100)
    s[55:60] = 3.0
    frame = ovn_frame(s, stamps, half=0.0001)
    strict = Params(window=10, entry_z=2.0, exit_z=2.0)
    held = run_backtest(frame, spec, strict)["trades"]
    assert len(held) == 1 and held["exit_reason"].iloc[0] == "end_of_data"
    out = run_backtest(frame, spec, replace(strict, ovn_exit_z=0.0))["trades"]
    assert len(out) == 1 and out["exit_reason"].iloc[0] == "signal"
    assert out["exit_session"].iloc[0] == "ovn"
    assert out["entry_ts"].iloc[0] == held["entry_ts"].iloc[0], "the entry must not move"
    # the same threshold leaves an RTH-only frame's exits alone
    rth = frame[~ovn_bars(stamps)].reset_index(drop=True)
    a = run_backtest(rth, spec, strict)["trades"]
    b = run_backtest(rth, spec, replace(strict, ovn_exit_z=0.0))["trades"]
    assert a.equals(b)
    audit_trades(frame, spec, out)


def test_ovn_model_without_a_window_is_us_rth():
    """us_rth_ovn with no overnight bar is us_rth, trades equity and Sharpe"""
    # The default-path proof for the model: on a frame with no overnight
    # bar, us_rth_ovn is us_rth -- the same trades (it only adds the
    # exit_session column), the same equity bar for bar, the same Sharpe.
    stamps = (
        minutes("2026-01-05 22:30", 60)
        .append(minutes("2026-01-06 22:30", 60))
        .append(minutes("2026-01-07 22:30", 60))
    )
    s = base_spread(180)
    s[30:36] = 3.0
    s[36:70] = -3.0
    s[37:70:2] = -2.9
    s[90:96] = 3.0
    s[96:130] = -3.0
    s[97:130:2] = -2.9
    s[150:156] = 3.0
    s[156:] = -3.0
    frame = synthetic_frame(s, stamps)
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    plain = run_backtest(frame, synthetic_spec(), params)
    assert np.isfinite(plain["summary"]["sharpe_session"])
    both = run_backtest(
        frame.assign(overseas_half_spread=np.nan),
        synthetic_spec(session_model="us_rth_ovn"),
        params,
    )
    assert len(plain["trades"]) >= 2
    assert (both["trades"]["exit_session"] == "rth").all()
    pd.testing.assert_frame_equal(both["trades"].drop(columns="exit_session"), plain["trades"])
    assert np.array_equal(both["equity"]["equity"].to_numpy(), plain["equity"]["equity"].to_numpy())
    assert both["summary"]["sharpe_session"] == plain["summary"]["sharpe_session"]


def test_ovn_sharpe_samples_once_a_day():
    """us_rth_ovn: sharpe_session samples once a trading day"""
    # Three RTH sessions with two windows between them. sharpe_session
    # reads equity at the RTH closes -- one sample per trading day, the
    # scale us_rth reports on -- not at every session end.
    stamps = (
        minutes("2026-01-05 22:30", 40)
        .append(minutes("2026-01-06 09:00", 40))
        .append(minutes("2026-01-06 22:30", 40))
        .append(minutes("2026-01-07 09:00", 40))
        .append(minutes("2026-01-07 22:30", 40))
    )
    spec = synthetic_spec(session_model="us_rth_ovn")
    session_id = build_masks(spec, stamps)[0]
    assert session_id[-1] == 4, "five sessions"
    sample = sharpe_sample_bars(spec, stamps, session_id)
    assert np.flatnonzero(sample).tolist() == [39, 119, 199], "the three RTH closes"
    every = sharpe_sample_bars(synthetic_spec(), stamps, session_id)
    assert np.flatnonzero(every).tolist() == [39, 79, 119, 159, 199]
    s = base_spread(200)
    s[50:56] = 3.0
    s[56:130] = -3.0
    s[57:130:2] = -2.9
    s[130:136] = 3.0
    s[136:] = -3.0
    frame = ovn_frame(s, stamps, half=0.0001)
    result = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))
    eq = result["equity"]["equity"].to_numpy()[[39, 119, 199]]
    r = np.diff(eq) / eq[:-1]
    by_hand = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    assert abs(result["summary"]["sharpe_session"] - by_hand) < 1e-12
    # a frame that ends inside a window keeps its last bar, so no PnL is dropped
    short = sharpe_sample_bars(spec, stamps[:150], session_id[:150])
    assert np.flatnonzero(short).tolist() == [39, 119, 149]


def test_ovn_nothing_fills_after_the_day_close():
    """us_rth_ovn: nothing fills on the 13:45 row"""
    # The window's clock includes 13:45, but TAIFEX stops at 13:45:00. An
    # exit signal on the 13:44 bar must not fill on the 13:45 row at a
    # forward-filled futures price; it fills at the next RTH open.
    stamps = (
        minutes("2026-01-05 22:30", 60)
        .append(minutes("2026-01-06 13:16", 30))  # 13:16 .. 13:45
        .append(minutes("2026-01-06 22:30", 10))
    )
    assert stamps[89].strftime("%H:%M") == "13:45"
    spec = synthetic_spec(session_model="us_rth_ovn")
    masks = build_masks(spec, stamps)
    assert not masks[1][89] and not masks[2][89], "the 13:45 row takes no fill"
    assert masks[1][88] and masks[2][88]
    s = base_spread(100)
    s[55:60] = 3.0
    s[60:88] = 2.9  # stays out through the window ...
    s[88:] = -3.0  # ... and reverts on the 13:44 bar
    frame = ovn_frame(s, stamps, half=0.0001)
    trades = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))["trades"]
    assert len(trades) >= 1
    first = trades.iloc[0]
    assert first["exit_signal_ts"] == stamps[88], "the exit signal is the 13:44 bar's"
    assert first["exit_ts"] == stamps[90], "and it fills at the RTH open, not at 13:45"
    assert first["exit_session"] == "rth"
    assert not (trades["entry_ts"] == stamps[89]).any()


def test_ovn_exit_z_used_is_the_threshold_that_fired():
    """ovn_exit_z: exit_z_used is the threshold that fired"""
    spec = synthetic_spec(session_model="us_rth_ovn")
    stamps = ovn_stamps(60, 30, 10)
    s = base_spread(100)
    s[55:60] = 3.0
    frame = ovn_frame(s, stamps, half=0.0001)
    strict = Params(window=10, entry_z=2.0, exit_z=2.0)
    out = run_backtest(frame, spec, replace(strict, ovn_exit_z=0.0))["trades"]
    assert out["exit_reason"].iloc[0] == "signal" and out["exit_session"].iloc[0] == "ovn"
    assert out["exit_z_used"].iloc[0] == 0.0, "the overnight threshold fired, so it is the one recorded"
    held = run_backtest(frame, spec, strict)["trades"]
    assert held["exit_z_used"].iloc[0] == 2.0


def test_ovn_fill_reads_its_own_tier():
    """us_rth_ovn: an overnight fill reads the tier of its own price"""
    # Price tiers on an overnight bar: the futures half of the book is
    # half the tick of the tier holding the FILL price, plus the quote.
    tiers = (PriceTier(0.0, 0.1, 0.10, 60.0), PriceTier(100.0, 0.5, 0.20, 120.0))
    spec = synthetic_spec(session_model="us_rth_ovn", price_tiers=tiers)
    stamps = ovn_stamps(60, 30, 10)
    s = base_spread(100)
    s[55:60] = 3.0
    s[60:] = -3.0
    s[61::2] = -2.9
    frame = ovn_frame(s, stamps, half=0.02)
    # the exit fill bar (61, overnight) opens at 99.9 and closes at 100.0
    tw_close = np.full(100, 99.0)
    tw_open = np.full(100, 99.0)
    tw_open[61], tw_close[61] = 99.9, 100.0
    frame["tw_close"] = frame["tw_close_filled"] = tw_close
    frame["tw_open"] = tw_open
    fair_c = tw_close * (200 + s) / (200 - s)
    frame["overseas_close"] = frame["fair"] = fair_c
    frame["overseas_open"] = tw_open * (200 + s) / (200 - s)
    frame["spread"] = (fair_c - tw_close) / (fair_c + tw_close) * 200
    disp, ref, tick = resolve_displacement(spec, frame)
    assert tick[61] == 0.5 and abs(disp[61] - 100 * (0.25 + 0.02)) < 1e-12
    trades = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))["trades"]
    t = trades.iloc[0]
    assert t["exit_ts"] == stamps[61] and t["tw_exit"] == 99.9
    expected = t["contracts"] * spec.multiplier * (0.1 / 2 + 0.02)
    assert abs(t["exit_cost_crossing"] - expected) < 1e-6, (
        "an overnight fill at 99.9 pays half a 0.1 tick plus the quote"
    )
    audit_trades(frame, spec, trades)


# us_ovn: the overnight window alone, two Taipei days, a tiered tick.
def us_ovn_stamps(a: int, b: int) -> pd.DatetimeIndex:
    return minutes("2026-01-06 09:00", a).append(minutes("2026-01-07 09:00", b))


ovn_tiers = (PriceTier(0.0, 0.1, 0.05, 60.0), PriceTier(100.0, 0.5, 0.25, 100.0))


def test_us_ovn_sessions_and_book():
    """us_ovn: one session per window, quoted book at the tiered tick"""
    spec = synthetic_spec(session_model="us_ovn", price_tiers=ovn_tiers)
    stamps = us_ovn_stamps(40, 40)
    assert (build_masks(spec, stamps)[0] == np.repeat([0, 1], 40)).all()
    try:
        build_masks(spec, stamps.append(minutes("2026-01-07 22:30", 5)))
    except RuntimeError:
        pass
    else:
        raise AssertionError("a bar outside the window must be refused on us_ovn")
    try:
        build_masks(replace(spec, entry_sessions="ovn"), stamps)
    except RuntimeError:
        pass
    else:
        raise AssertionError("us_ovn has no session to choose")
    # Short on day one, reversion on day two; tw at 100 sits in the 0.5 tier.
    s = base_spread(80)
    s[35:40] = 3.0
    s[40:] = -3.0
    s[41::2] = -2.9
    frame = ovn_frame(s, stamps, half=0.02)
    disp, ref, tick = resolve_displacement(spec, frame)
    assert np.allclose(disp, 100 * (0.25 + 0.02)) and (ref == 1.0).all() and (tick == 0.5).all()
    result = run_backtest(frame, spec, Params(window=10, entry_z=2.0, exit_z=0.0))
    trades = result["trades"]
    assert len(trades) == 1, f"expected 1 trade, got {len(trades)}"
    t = trades.iloc[0]
    assert t["entry_session"] == "ovn" and t["exit_session"] == "ovn"
    assert t["entry_ts"] == stamps[36] and t["exit_ts"] == stamps[41]
    assert abs(t["exit_cost_crossing"] - 10 * 1000 * (0.25 + 0.02)) < 1e-6
    assert abs(t["tick_value_twd"] - 0.5 * 1000) < 1e-9
    audit_trades(frame, spec, trades)
    # Every bar of this frame is an overnight bar, so us_rth_ovn must
    # trade it identically: the new model adds a guard, not a rule.
    both = run_backtest(
        frame, synthetic_spec(session_model="us_rth_ovn", price_tiers=ovn_tiers),
        Params(window=10, entry_z=2.0, exit_z=0.0),
    )["trades"]
    pd.testing.assert_frame_equal(trades, both)


def test_session_flat():
    """session_flat closes at every session's last bar, at its close"""
    # A short opened late in the first session that a strict exit holds
    # to the end of the data. Flat closes it at the session's last bar,
    # at its close; the entry does not move.
    spec = synthetic_spec()
    stamps = minutes("2026-01-05 22:30", 60).append(minutes("2026-01-06 22:30", 40))
    s = base_spread(100)
    s[55:58] = 3.0
    frame = synthetic_frame(s, stamps)
    strict = Params(window=10, entry_z=2.0, exit_z=2.0)
    held_run = run_backtest(frame, spec, strict)
    held = held_run["trades"]
    assert len(held) == 1 and held["exit_reason"].iloc[0] == "end_of_data"
    assert "session_flat" not in held_run["summary"]["params"]
    flat_run = run_backtest(frame, spec, replace(strict, session_flat=True))
    flat = flat_run["trades"]
    assert len(flat) >= 1
    t = flat.iloc[0]
    assert t["entry_ts"] == held["entry_ts"].iloc[0], "the entry must not move"
    assert t["exit_reason"] == "session_end" and t["exit_ts"] == stamps[59]
    assert t["tw_exit_basis"] == "close"
    assert flat_run["summary"]["params"]["session_flat"] is True
    audit_trades(frame, spec, flat)
    assert (
        pd.DatetimeIndex(flat["exit_ts"]).normalize()
        == pd.DatetimeIndex(flat["entry_ts"]).normalize()
    ).all()


def test_session_flat_only_touches_what_is_carried():
    """session_flat changes nothing where nothing is carried"""
    # A tape whose only trade opens and closes inside one session, far
    # from its end: nothing is carried and nothing is due on a closing
    # bar, so flat has nothing to do -- trades and equity are the
    # default's to the last bit. (Comparing session_flat=False with the
    # default would compare the default with itself.)
    spec = synthetic_spec()
    stamps = minutes("2026-01-05 22:30", 60).append(minutes("2026-01-06 22:30", 40))
    s = base_spread(100)
    s[30:33] = 3.0
    s[33:36] = -3.0
    frame = synthetic_frame(s, stamps)
    params = Params(window=10, entry_z=2.0, exit_z=0.0)
    base = run_backtest(frame, spec, params)
    flat = run_backtest(frame, spec, replace(params, session_flat=True))
    assert len(base["trades"]) >= 1
    assert (base["trades"]["exit_reason"] == "signal").all()
    pd.testing.assert_frame_equal(base["trades"], flat["trades"])
    assert (base["equity"]["equity"].to_numpy() == flat["equity"]["equity"].to_numpy()).all()


def test_session_flat_takes_no_entry_on_the_closing_bar():
    """session_flat: the closing bar takes no entry"""
    # A signal on the bar before a session's last: the default fills it
    # at the last bar's open and carries it. Under flat that fill would
    # be closed one minute later at the same bar's close, paying two
    # books for nothing -- so the closing bar takes no entry at all.
    spec = synthetic_spec()
    stamps = minutes("2026-01-05 22:30", 60).append(minutes("2026-01-06 22:30", 40))
    s = base_spread(100)
    s[58] = 3.0
    frame = synthetic_frame(s, stamps)
    strict = Params(window=10, entry_z=2.0, exit_z=2.0)
    carried = run_backtest(frame, spec, strict)["trades"]
    assert len(carried) == 1 and carried["entry_ts"].iloc[0] == stamps[59]
    flat = run_backtest(frame, spec, replace(strict, session_flat=True))["trades"]
    assert not (flat["entry_ts"] == flat["exit_ts"]).any() if len(flat) else True
    assert not (pd.DatetimeIndex(flat["entry_ts"]) == stamps[59]).any() if len(flat) else True


def test_flat_and_halt_close_before_the_1345_row():
    """overnight window: flat and halt closes land on 13:44, not the 13:45 row"""
    # An overnight window ends on its 13:45 row, which takes no fill. A
    # session_end close and a halt close both land on 13:44.
    stamps = minutes("2026-01-06 13:06", 40).append(minutes("2026-01-07 13:06", 40))
    assert stamps[39].strftime("%H:%M") == "13:45" and stamps[38].strftime("%H:%M") == "13:44"
    spec = synthetic_spec(session_model="us_ovn")
    s = base_spread(80)
    s[30:34] = 3.0
    frame = ovn_frame(s, stamps, half=0.0001)
    strict = Params(window=10, entry_z=2.0, exit_z=2.0, session_flat=True)
    trades = run_backtest(frame, spec, strict)["trades"]
    assert len(trades) >= 1
    t = trades.iloc[0]
    assert t["exit_reason"] == "session_end" and t["exit_ts"] == stamps[38], t["exit_ts"]
    audit_trades(frame, spec, trades)
    # the halt rule: a gap longer than halt_gap_hours after day one
    gap = minutes("2026-01-06 13:06", 40).append(minutes("2026-01-12 13:06", 40))
    halted = synthetic_spec(session_model="us_ovn", weekend_force_close=True)
    _, entry_ok, _, force, is_halt = build_masks(halted, gap)
    assert force[38] and is_halt[38] and not force[39], "the halt close is the 13:44 bar's"
    assert not entry_ok[:40].any()
    # and on a model with no such row the halt bar is the session's last
    plain = synthetic_spec(weekend_force_close=True)
    rth_gap = minutes("2026-01-05 22:30", 40).append(minutes("2026-01-12 22:30", 40))
    _, _, _, force, is_halt = build_masks(plain, rth_gap)
    assert force[39] and is_halt[39] and not force[38]


def test_minute_of_day():
    """the clock's integer arithmetic equals pandas' own hour and minute, in every unit"""
    stamps = pd.date_range("2026-01-05 23:58:30", periods=3000, freq="97s", tz="Asia/Taipei")
    expected = stamps.hour * 60 + stamps.minute
    for index in (stamps.as_unit("s"), stamps.as_unit("us"), stamps.as_unit("ns")):
        assert (minute_of_day(index) == expected).all()
    elsewhere = stamps.tz_convert("America/New_York")
    assert (minute_of_day(elsewhere) == elsewhere.hour * 60 + elsewhere.minute).all()
    old = pd.date_range("1975-06-01", periods=10, freq="h", tz="Asia/Taipei")  # summer time
    assert (minute_of_day(old) == old.hour * 60).all()
