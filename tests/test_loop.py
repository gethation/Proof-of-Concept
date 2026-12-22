"""The bar loop's order of events, one rule per tape.

Every tape states its z-score outright: the frame carries mean 0 and sigma 1
(stats_source="frame"), so the number written at a bar IS that bar's z. Opens,
closes and FX all move and never coincide, so a fill or a mark taken from the
wrong column or the wrong bar shows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import backtest.engine as engine
from backtest.engine import Params, audit_fx_ledger, audit_trades, ovn_bars, run_backtest
from lib.pairs import PriceTier
from synthetic import assert_same_run, base_spread, minutes, synthetic_frame, synthetic_funding, synthetic_spec


def tape(z, stamps) -> pd.DataFrame:
    n = len(stamps)
    i = np.arange(n)
    tw, fx, os_close = 100 + 0.5 * (i % 4), 30 + 0.1 * i, 3.3 + 0.01 * i
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "tw_close": tw,
            "tw_close_filled": tw,
            "tw_was_filled": False,
            "tw_open": tw - 0.5,
            "overseas_open": os_close + 0.02,
            "overseas_close": os_close,
            "fx_open": fx - 0.05,
            "fx_close": fx,
            "fair": os_close * fx,
            "spread": np.asarray(z, dtype=float),
            "stat_mean": 0.0,
            "stat_std": 1.0,
            "overseas_half_spread": np.where(ovn_bars(stamps), 1e-4, np.nan),
        }
    )


def params(entry_z=2.0, exit_z=0.0, **kw) -> Params:
    return Params(window=2, entry_z=entry_z, exit_z=exit_z, stats_source="frame", **kw)


def run(z, stamps, p=None, **spec) -> tuple[list, dict, pd.DataFrame]:
    """(trades as records, the result, the frame): audited, and the same stepped bar by bar."""
    spec, p, frame = synthetic_spec(**spec), p or params(), tape(z, stamps)
    result = run_backtest(frame, spec, p)
    assert_same_run(result, run_backtest(frame, spec, p, every_bar=True), "bar by bar")
    audit_trades(frame, spec, result["trades"], displacement_scale=p.displacement_scale, book_cost=p.book_cost)
    audit_fx_ledger(result, spec)
    return list(result["trades"].itertuples()), result, frame


def zs(n: int, **at) -> np.ndarray:
    """n quiet bars (z = 1: no entry, no exit) with values set by bar: b5=3 or b5_9=3 for bars 5..9."""
    out = np.ones(n)
    for key, value in at.items():
        lo, _, hi = key[1:].partition("_")
        out[int(lo) : int(hi or lo) + 1] = value
    return out


# ---- entries ----


def test_entry_delay_boundary():
    """an entry fills 15 minutes after its signal, is cancelled at 16, and may signal again there"""
    for silent, fills_at in ((15, 6), (16, 7)):
        first = minutes("2026-01-05 22:30", 6)
        stamps = first.append(pd.date_range(first[-1] + pd.Timedelta(minutes=silent), periods=6, freq="min"))
        trades, result, _ = run(zs(12, b5_6=3), stamps)
        assert trades[0].entry_ts == stamps[fills_at]
        assert trades[0].entry_signal_ts == stamps[fills_at - 1]
        assert result["summary"]["cancelled_entries_delay"] == (fills_at == 7)


def test_entry_cancelled_for_size():
    """an order that rounds to no contract is cancelled, counted, and does not stay pending"""
    _, result, _ = run(zs(12, b5_7=3), minutes("2026-01-05 22:30", 12), leg_notional_twd=40_000.0)
    assert result["summary"]["n_trades"] == 0
    assert result["summary"]["cancelled_entries_size"] == 3
    assert result["summary"]["cancelled_entries_delay"] == 0


def test_ties_take_no_signal():
    """a z exactly on its threshold is no signal, entry or exit, either side; a hair past it is"""
    stamps = minutes("2026-01-05 22:30", 20)
    for side in (1, -1):
        # a half-width of 0.5 on both sides: |z| = 2.5 nets to exactly 2, -1.0 to -0.5
        z = side * zs(20, b3=2.5, b5=2.501, b6_9=2.5, b10=-1.0, b12=-1.001)
        frame, p = tape(z, stamps).assign(disp_sell=0.5, disp_buy=0.5), params(2.0, 0.5, book_cost="frame")
        result = run_backtest(frame, synthetic_spec(), p)
        assert_same_run(result, run_backtest(frame, synthetic_spec(), p, every_bar=True), "bar by bar")
        out = result["trades"]
        assert len(out) == 1
        assert out.entry_signal_ts[0] == stamps[5] and out.exit_signal_ts[0] == stamps[12]


def test_fill_on_the_last_bar():
    """an entry that fills on the data's last bar opens at its open and closes at its close"""
    stamps = minutes("2026-01-05 22:30", 10)
    (t,), _, frame = run(zs(10, b8=3), stamps)
    assert t.entry_ts == t.exit_ts == stamps[9] and t.exit_reason == "end_of_data"
    assert t.tw_entry == frame.tw_open[9] and t.tw_exit == frame.tw_close[9]


def test_session_label_is_the_signals():
    """the session and the exit threshold follow the signal bar, not the fill bar"""
    # one far-delayed fill each way: signalled in one session, filled in the next
    day, night = minutes("2026-01-06 08:45", 5), minutes("2026-01-06 17:25", 5)
    late = {"max_entry_delay_minutes": 1e4}
    p = params(night_entry_z=2.0, night_exit_z=0.5)
    (t,), _, _ = run(zs(10, b4=3), day.append(night), p, session_model="taifex_grid", **late)
    assert t.entry_ts == night[0] and t.entry_session == "day" and t.exit_z_used == 0.0
    window, rth = minutes("2026-01-06 13:40", 5), minutes("2026-01-06 22:30", 5)
    (t,), _, _ = run(zs(10, b4=3), window.append(rth), session_model="us_rth_ovn", **late)
    assert t.entry_ts == rth[0] and t.entry_session == "ovn" and t.exit_session == "rth"


# ---- exits ----


def test_exit_signal_on_the_entry_bar():
    """the bar an entry fills on can already signal the exit"""
    stamps = minutes("2026-01-05 22:30", 12)
    (t,), _, _ = run(zs(12, b5=3, b6=-1), stamps)
    assert (t.entry_ts, t.exit_signal_ts, t.exit_ts) == (stamps[6], stamps[6], stamps[7])


def test_entry_signal_on_the_exit_bar():
    """the bar an exit fills on can signal the next entry, which is its own trade"""
    stamps = minutes("2026-01-05 22:30", 16)
    trades, _, _ = run(zs(16, b3=3, b6=-1, b7=-3, b8_15=-1), stamps)
    assert [(t.side, t.entry_ts, t.exit_ts) for t in trades] == [
        ("short", stamps[4], stamps[7]),
        ("long", stamps[8], stamps[15]),
    ]


NIGHTS = {"session_model": "taifex_grid", "entry_sessions": "night", "exit_sessions": "night"}


def test_two_exit_thresholds_in_one_run():
    """day and night positions on the same side each exit on their own threshold"""
    stamps = minutes("2026-01-06 08:45", 15).append(minutes("2026-01-06 17:25", 15))
    z = zs(30, b2=3, b6=-0.4, b8=-0.6, b17=3, b20=-0.6, b22=-1.1)
    trades, _, _ = run(z, stamps, params(2.0, 0.5, night_entry_z=2.0, night_exit_z=1.0), session_model="taifex_grid")
    assert [t.exit_signal_ts for t in trades] == [stamps[8], stamps[22]]


def test_late_exit_is_dropped_and_fires_again():
    """an exit that meets a closed session is dropped past 15 minutes, counted, and re-fires"""
    stamps = minutes("2026-01-06 04:51", 10).append([minutes("2026-01-06 08:45", 5), minutes("2026-01-06 17:25", 10)])
    # signalled on the night's last bar; the day session may not close it, nor signal
    (t,), result, _ = run(zs(25, b2=3, b9_13=-1, b20=-1), stamps, **NIGHTS)
    assert (t.exit_signal_ts, t.exit_ts, t.exit_reason) == (stamps[20], stamps[21], "signal")
    assert result["summary"]["cancelled_exits_window"] == 1


def test_exit_delay_boundary():
    """an exit still pending at exactly 15 minutes waits for the next bar that can take it"""
    # 13:45 is the overnight window's last row and takes no fill
    for signal, cancelled in (("13:30", 0), ("13:29", 1)):
        window = pd.date_range(end=f"2026-01-06 {signal}", periods=10, freq="min", tz="Asia/Taipei")
        stamps = window.append([minutes("2026-01-06 13:45", 1), minutes("2026-01-06 22:30", 5)])
        (t,), result, _ = run(zs(16, b3=3, b9=-1), stamps, session_model="us_rth_ovn")
        assert result["summary"]["cancelled_exits_window"] == cancelled
        assert (t.exit_ts, t.exit_reason) == ((stamps[15], "end_of_data") if cancelled else (stamps[11], "signal"))


def test_dropped_overnight_exit_leaves_no_threshold():
    """an overnight exit that was dropped does not label the RTH exit that follows"""
    window = pd.date_range(end="2026-01-06 13:29", periods=10, freq="min", tz="Asia/Taipei")
    stamps = window.append([minutes("2026-01-06 13:45", 1), minutes("2026-01-06 22:30", 8)])
    z = zs(19, b0_8=1.5, b3=3, b9_12=0.5, b13=-1.5)
    (t,), result, _ = run(z, stamps, params(2.0, 1.0, ovn_exit_z=-1.0), session_model="us_rth_ovn")
    assert result["summary"]["cancelled_exits_window"] == 1
    assert (t.exit_signal_ts, t.exit_z_used) == (stamps[13], 1.0)


def test_rth_only_exits():
    """exit_sessions='rth' neither signals nor fills an exit in the overnight window"""
    rth, window, later = minutes("2026-01-05 22:30", 10), minutes("2026-01-06 09:00", 10), minutes("2026-01-06 22:30", 10)
    stamps = rth.append([window, later])
    only = {"session_model": "us_rth_ovn", "entry_sessions": "rth", "exit_sessions": "rth"}
    (t,), result, _ = run(zs(30, b3=3, b12_15=-1, b22=-1), stamps, **only)
    assert (t.exit_signal_ts, t.exit_ts) == (stamps[22], stamps[23])
    assert result["summary"]["cancelled_exits_window"] == 0


def test_exit_across_a_data_hole():
    """a window that spans a data hole blocks entries, not the exit of a position already held"""
    stamps = minutes("2026-01-05 08:45", 40).append(minutes("2026-01-12 08:45", 40))
    s = base_spread(80)
    s[30], s[41], s[60] = 3.0, -3.0, 3.0  # entry; exit just after the hole; an ordinary entry later
    s[43] = 3.0  # would be an entry, on a window that still reaches across the hole
    frame, spec = synthetic_frame(s, stamps), synthetic_spec(session_model="taifex_grid")
    out = run_backtest(frame, spec, Params(10, 2.0, 0.5))["trades"]
    assert list(out.entry_signal_ts) == [stamps[30], stamps[60]]
    assert out.exit_signal_ts[0] == stamps[41]


# ---- forced closes ----


def test_forced_close_labels():
    """one bar, two reasons to close: halt before roll, roll before session end"""
    fri, mon = minutes("2026-01-09 17:25", 10), minutes("2026-01-12 08:45", 10)
    stamps = fri.append(mon)
    grid = {"session_model": "taifex_grid", "roll_breaks": (str(mon[0]),), "max_window_gap_days": 9.0}
    # a halt session takes no entry, so the position comes from the session before it
    day = minutes("2026-01-09 08:45", 10)
    (t,), _, _ = run(zs(30, b3=3), day.append(stamps), weekend_force_close=True, **grid)
    assert (t.exit_ts, t.exit_reason) == (fri[-1], "halt")
    (t,), _, frame = run(zs(20, b3=3), stamps, params(session_flat=True), **grid)
    assert (t.exit_ts, t.exit_reason) == (fri[-1], "roll")
    assert t.tw_exit == frame.tw_close[9] and t.os_exit == frame.overseas_close[9], "a forced close fills at the close"
    (t,), _, _ = run(zs(20, b3=3), stamps, params(session_flat=True), session_model="taifex_grid")
    assert (t.exit_ts, t.exit_reason) == (fri[-1], "session_end")
    assert t.exit_signal_ts is pd.NaT, "no signal asked for it"
    # one signalled exit beside it: the column holds a stamp and a gap
    a, b = run(zs(20, b3=3, b5=-1, b7=3), stamps, params(session_flat=True), session_model="taifex_grid")[0]
    assert a.exit_signal_ts == stamps[5] and b.exit_signal_ts is pd.NaT


def test_forced_close_keeps_the_positions_threshold():
    """a bar that force-closes is not judged for an exit, so its threshold labels nothing"""
    window, later = minutes("2026-01-06 13:36", 10), minutes("2026-01-06 22:30", 5)
    p = params(2.0, 1.0, ovn_exit_z=-0.5, session_flat=True)
    (t,), _, _ = run(zs(15, b2=3, b8=-0.4), window.append(later), p, session_model="us_rth_ovn")
    assert (t.exit_ts, t.exit_reason, t.exit_z_used) == (window[8], "session_end", 1.0)


def test_pending_exit_dies_with_its_position():
    """an exit still pending when a forced close lands does not close the next position"""
    window, later = minutes("2026-01-06 13:36", 10), minutes("2026-01-07 09:00", 10)
    # 13:44 signals the exit, the 13:45 row cannot fill it, and the roll closes there
    trades, result, _ = run(
        zs(20, b2=3, b8=-1, b12=3), window.append(later), session_model="us_ovn", roll_breaks=(str(later[0]),)
    )
    assert [(t.exit_reason, t.exit_ts) for t in trades] == [("roll", window[9]), ("end_of_data", later[-1])]
    assert result["summary"]["cancelled_exits_window"] == 0


def test_signal_on_a_closing_bar():
    """a flat book may signal on a session's closing bar; the order then dies in the halt"""
    stamps = minutes("2026-01-06 08:45", 10).append(minutes("2026-01-06 17:25", 10))
    _, result, _ = run(zs(20, b9=3), stamps, params(session_flat=True), session_model="taifex_grid")
    assert result["summary"]["n_trades"] == 0 and result["summary"]["cancelled_entries_delay"] == 1
    # a book that was not flat when the bar opened takes no signal on it
    trades, result, _ = run(zs(20, b5=3, b9=3), stamps, params(session_flat=True), session_model="taifex_grid")
    assert len(trades) == 1 and result["summary"]["cancelled_entries_delay"] == 0


# ---- funding ----


def test_funding_bars():
    """funding: not on the entry fill's bar, yes on the exit fill's, two settlements on one bar are two"""
    stamps = minutes("2026-01-05 22:30", 20)
    second = pd.Timedelta(seconds=1)
    due = pd.DatetimeIndex([stamps[6], stamps[8] + 10 * second, stamps[8] + 40 * second, stamps[12], stamps[13]])
    funding = synthetic_funding(due, [0.01, 0.001, 0.002, 0.004, 0.01])
    (t,), _, f = run(zs(20, b5=3, b11=-1), stamps, params(funding=True), funding_bars=funding)
    assert (t.entry_ts, t.exit_ts) == (stamps[6], stamps[12])
    assert t.funding_settlements == 3
    perp = f.overseas_close * f.fx_close * t.qty  # marked at the close of the bar that books it
    assert abs(t.funding_twd - -(0.003 * perp[9] + 0.004 * perp[12])) < 1e-9


def test_infinite_z_is_no_signal():
    """a bar with an infinite z opens nothing and closes nothing, either side"""
    stamps = minutes("2026-01-06 09:00", 20)
    for side in (1, -1):
        flat, holding = side * zs(20), side * zs(20, b3=3)
        flat[5], holding[9] = side * np.inf, -side * np.inf
        assert run(flat, stamps, params())[0] == []
        (t,), _, _ = run(holding, stamps, params())
        assert t.exit_reason == "end_of_data"


# ---- the marks and the two cash accounts, by hand ----


def test_equity_by_hand():
    """equity bar by bar: capital, less entry costs from the fill on, plus both legs at the closes"""
    stamps = minutes("2026-01-05 22:30", 12)
    (t,), result, f = run(zs(12, b3=3, b7=-1), stamps)
    eq = result["equity"]["equity"]
    entry = t.entry_cost_crossing + t.entry_cost_taifex_fee + t.entry_cost_taifex_tax + t.entry_cost_overseas
    assert entry > 0 and (eq[:4] == 2e6).all()
    for i in range(4, 8):
        tw = (f.tw_close[i] - f.tw_open[4]) * 1000 * t.contracts
        overseas = -t.qty * (f.overseas_close[i] * f.fx_close[i] - f.overseas_open[4] * f.fx_open[4])
        assert abs(eq[i] - (2e6 - entry + tw + overseas)) < 1e-6
    assert (abs(eq[8:] - (2e6 + t.net_pnl)) < 1e-6).all()


def test_accounts_by_hand():
    """accounts mode by hand: fees and funding leave the USD cash, which is marked at each close"""
    stamps = minutes("2026-01-30 22:30", 6).append(minutes("2026-02-02 22:30", 8))  # month end at bar 5
    funding = synthetic_funding(pd.DatetimeIndex([stamps[4]]), [0.002])
    base = {"funding": True, "fx_accounting": "accounts", "usd_capital_twd": 6e5}
    z = zs(14, b1=3, b9=-1)
    (t,), result, f = run(z, stamps, params(**base), funding_bars=funding)
    fx, eq = f.fx_close, result["equity"]["equity"]
    principal = 6e5 / f.fx_open[0]
    fee_in, paid = t.entry_cost_overseas / f.fx_open[2], -0.002 * t.qty * f.overseas_close[4]
    twd = 2e6 - 6e5 - t.entry_cost_crossing - t.entry_cost_taifex_fee - t.entry_cost_taifex_tax
    for i in range(4, 10):
        usd = principal - fee_in - paid - t.qty * (f.overseas_close[i] - f.overseas_open[2])
        tw = (f.tw_close[i] - f.tw_open[2]) * 1000 * t.contracts
        assert abs(eq[i] - (twd + tw + usd * fx[i])) < 1e-6
    books = result["summary"]["fx_accounts"]
    assert books["conversions"] == 2  # out at the start, home at the end
    closing = t.os_pnl_usd - t.exit_cost_overseas / f.fx_open[10]  # what the exit moves
    held = [principal, principal - fee_in, principal - fee_in - paid, principal - fee_in - paid + closing]
    assert abs(books["usd_cash_min"] - min(held)) < 1e-9 and abs(books["usd_cash_max"] - max(held)) < 1e-9
    # Swept monthly, the balance goes back to the principal at bar 5 although the
    # position is open; the marks do not move, the cash that rides on FX does.
    (s,), swept, _ = run(z, stamps, params(**base, fx_sweep="monthly", fx_cost_bps=2.0), funding_bars=funding)
    moved = -fee_in - paid
    cost = 2e-4 * (6e5 + abs(moved * fx[5]))
    assert swept["summary"]["fx_accounts"]["conversions"] == 3
    assert abs(swept["equity"]["equity"][8] - (eq[8] - cost - moved * (fx[8] - fx[5]))) < 1e-6
    held[3] = principal + closing
    assert abs(swept["summary"]["fx_accounts"]["usd_cash_min"] - min(held)) < 1e-9


# ---- costs ----


def test_scaled_book_on_price_tiers():
    """displacement_scale reaches the fills of a price-tiered pair"""
    tiers = (PriceTier(0.0, 0.1, 0.05, 100.0), PriceTier(101.0, 0.5, 0.25, 100.0))
    stamps = minutes("2026-01-05 22:30", 12)
    (one,), _, _ = run(zs(12, b3=4, b7=-2), stamps, price_tiers=tiers)
    (two,), _, _ = run(zs(12, b3=4, b7=-2), stamps, params(displacement_scale=2.0), price_tiers=tiers)
    assert two.entry_ts == one.entry_ts and two.exit_ts == one.exit_ts
    assert abs(two.entry_cost_crossing - 2 * one.entry_cost_crossing) < 1e-9
    assert abs(two.exit_cost_crossing - 2 * one.exit_cost_crossing) < 1e-9


def test_audit_owns_its_cost_formulas():
    """the audit catches a run that charged no crossing, no tax, or no fee"""
    frame, spec = tape(zs(12, b3=3, b7=-1), minutes("2026-01-05 22:30", 12)), synthetic_spec()
    real = engine.leg_costs
    try:
        for item in ("crossing", "taifex_fee", "taifex_tax", "overseas_fee"):
            engine.leg_costs = lambda *a, item=item, **k: {**real(*a, **k), item: 0.0}
            trades = run_backtest(frame, spec, params())["trades"]
            try:
                audit_trades(frame, spec, trades)
            except RuntimeError as exc:
                assert "AUDIT" in str(exc)
            else:
                raise AssertionError(f"a run with no {item} passed the audit")
    finally:
        engine.leg_costs = real
