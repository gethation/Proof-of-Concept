"""backtest/scaled.py: the no-rung gate against engine.py, and what each rung rule does."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from backtest.engine import Params, ovn_bars
from backtest.scaled import (
    gate_against_engine,
    Ladder,
    largest_remainder,
    plan_tranches,
    run_scaled,
)
from synthetic import base_spread, minutes, synthetic_frame, synthetic_funding, synthetic_spec


def day_tape(extra_adverse: float = 0.5) -> tuple[np.ndarray, pd.DatetimeIndex]:
    # entry spike at bar 30 (fills at 31, where the tape still sits at
    # 0.3), a further adverse move from bar 34, then hard reversion
    stamps = minutes("2026-01-06 08:45", 200)
    s = base_spread(len(stamps))
    s[30:34] = 0.3
    s[34:40] = extra_adverse
    s[40:] = -3.0
    s[41::2] = -2.9
    return s, stamps


def test_gate_synthetic():
    """no-rung run is bit-identical to engine.py (plain and session thresholds)"""
    spec = synthetic_spec(session_model="taifex_grid")
    s, stamps = day_tape()
    frame = synthetic_frame(s, stamps)
    for params in (Params(10, 2.0, 0.0), Params(10, 2.0, 0.0, 2.5, 0.25)):
        gate = gate_against_engine(frame, spec, params)
        assert gate["passed"], gate["problems"]
        assert gate["n_trades"] >= 1


def test_gate_overnight_model():
    """no-rung run is bit-identical to engine.py on the overnight model"""
    # us_rth_ovn: an entry inside the overnight window, three RTH closes.
    # Label, quoted book, per-day Sharpe sampling and the untradable
    # 13:45 row all have to match engine.py for the gate to pass.
    stamps = (
        minutes("2026-01-05 22:30", 40)
        .append(minutes("2026-01-06 13:06", 40))  # 13:06 .. 13:45
        .append(minutes("2026-01-06 22:30", 40))
        .append(minutes("2026-01-07 09:00", 40))
        .append(minutes("2026-01-07 22:30", 40))
    )
    s = base_spread(200)
    s[50:56] = 3.0
    s[56:79] = 2.9
    s[78:130] = -3.0
    s[79:130:2] = -2.9
    s[130:136] = 3.0
    s[136:] = -3.0
    frame = synthetic_frame(s, stamps)
    frame["overseas_half_spread"] = np.where(ovn_bars(stamps), 0.0001, np.nan)
    spec = synthetic_spec(session_model="us_rth_ovn")
    params = Params(10, 2.0, 0.0)
    gate = gate_against_engine(frame, spec, params)
    assert gate["passed"], gate["problems"]
    assert gate["n_trades"] >= 2
    positions = run_scaled(frame, spec, params, Ladder())["positions"]
    assert (positions["entry_session"] == "ovn").any(), "an entry inside the window is labelled ovn"
    assert not (positions["exit_ts"] == stamps[79]).any(), "nothing fills on the 13:45 row"
    try:
        run_scaled(frame, spec, replace(params, ovn_exit_z=0.0), Ladder())
    except ValueError:
        pass
    else:
        raise AssertionError("ovn_exit_z must be refused, not silently ignored")
    for refused in (replace(params, session_flat=True), replace(params, book_cost="frame")):
        try:
            run_scaled(frame, spec, refused, Ladder())
        except ValueError:
            continue
        raise AssertionError("session_flat and a measured book must be refused, not ignored")
    try:
        run_scaled(frame, replace(spec, tw_lots=1), params, Ladder())
    except ValueError:
        pass
    else:
        raise AssertionError("fixed lots must be refused, not sized by notional anyway")


def test_allocation():
    """largest-remainder allocation and per-session tranche plans"""
    assert largest_remainder(5, np.array([1 / 3, 1 / 3, 1 / 3])) == [2, 2, 1]
    assert largest_remainder(4, np.array([0.75, 0.25])) == [3, 1]
    assert largest_remainder(1, np.array([0.5, 0.5])) == [1, 0]
    assert largest_remainder(2, np.array([0.2, 0.8])) == [1, 1], "first tranche keeps one"
    rungs, alloc = plan_tranches(Ladder((0.5, 0.5), (0.5,), (0.5,)), 1, night=False)
    assert rungs == () and alloc == [1], "one contract cannot be split"
    rungs, alloc = plan_tranches(Ladder((1.0, 0.5), (0.5,), (0.5,), mode="addon"), 10, night=False)
    assert alloc == [10, 5]
    rungs, alloc = plan_tranches(Ladder((1 / 3, 1 / 3, 1 / 3), (0.5, 1.0), (0.5,)), 6, night=True)
    assert rungs == (0.5,) and alloc == [3, 3], "night has two tranches, renormalised"


def test_rung_fires_and_beats_first():
    """rung fires on frozen delta, fills next bar, beats the first tranche"""
    spec = synthetic_spec(session_model="taifex_grid")
    s, stamps = day_tape()
    frame = synthetic_frame(s, stamps)
    ladder = Ladder((0.5, 0.5), (0.5,), (0.5,))
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
    p = out["positions"]
    assert len(p) >= 1 and p.iloc[0]["side"] == "short"
    assert p.iloc[0]["n_tranches"] == 2, p.iloc[0]["tranche_contracts"]
    assert p.iloc[0]["contracts_filled"] == p.iloc[0]["contracts_planned"] == 10
    assert p.iloc[0]["tranche_contracts"] == "5+5"
    f = out["fills"]
    assert f.iloc[1]["fill_ts"] == stamps[35], "rung signals at bar 34 close, fills at 35 open"
    assert f.iloc[1]["delta_at_signal"] >= 0.5
    assert p.iloc[0]["rungs_net_per_contract"] > p.iloc[0]["tranche1_net_per_contract"], (
        "for a common exit the rung must beat the first tranche per contract"
    )
    # rung fills are charged at fill: ledger identity
    assert abs(out["equity"]["equity"].iloc[-1] - spec.capital_twd - p["net_pnl"].sum()) < 1e-6


def test_no_rung_without_adverse_move():
    """no adverse move, no rung"""
    spec = synthetic_spec(session_model="taifex_grid")
    s, stamps = day_tape(extra_adverse=0.3)  # hovers at the entry level
    frame = synthetic_frame(s, stamps)
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
    assert out["positions"].iloc[0]["n_tranches"] == 1
    assert out["summary"]["rung_fill_share"] == 0.0


def test_session_rung_lists():
    """day and night positions use their own rung lists"""
    spec = synthetic_spec(session_model="taifex_grid")
    night = minutes("2026-01-05 17:25", 200)
    s, _ = day_tape()
    frame = synthetic_frame(s, night)
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), ()))
    p = out["positions"].iloc[0]
    assert p["entry_session"] == "night" and p["n_tranches"] == 1, "night has no rungs here"
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (), (0.5,)))
    assert out["positions"].iloc[0]["n_tranches"] == 2


def test_no_rung_in_close_only_session():
    """no rung in the close-only session before a halt"""
    spec = synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
    fri_day = minutes("2026-01-09 08:45", 100)
    fri_night = minutes("2026-01-09 17:25", 100)
    mon_day = minutes("2026-01-12 08:45", 60)
    stamps = fri_day.append([fri_night, mon_day])
    s = base_spread(len(stamps))
    s[50] = 0.3  # Friday-day entry
    s[51:100] = 0.3
    s[100:200] = 0.6  # adverse move only in the close-only Friday night
    frame = synthetic_frame(s, stamps)
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
    p = out["positions"].iloc[0]
    assert p["exit_reason"] == "halt"
    assert p["n_tranches"] == 1, "no add where the engine refuses entries"
    assert out["summary"]["cancelled_rungs_delay"] >= 1


def test_only_forced_exits():
    """a run whose only exit is a forced close still finishes"""
    # Two tranches, then the data ends and closes the only position of
    # the run: no exit signal anywhere, and the run still has to finish.
    spec = synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
    stamps = minutes("2026-01-09 08:45", 100).append([minutes("2026-01-09 17:25", 100)])
    s = base_spread(len(stamps))
    s[50:60] = 0.3
    s[60:] = 0.6  # the add fills in the Friday day session
    out = run_scaled(synthetic_frame(s, stamps), spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
    assert len(out["positions"]) == 1
    p = out["positions"].iloc[0]
    assert p["exit_reason"] == "end_of_data" and p["n_tranches"] == 2 and pd.isna(p["exit_signal_ts"])
    assert out["summary"]["rung_fills_after_exit_signal"] == 0


def test_funding_across_tranches():
    """funding charges only the tranches open at each settlement"""
    # A rung filled at the settlement bar was not on the book when the
    # settlement happened, so only the earlier tranche pays.
    s, stamps = day_tape()
    frame = synthetic_frame(s, stamps)
    # the rung signals at bar 34 and fills at 35; settle at 35 and at 38
    path = synthetic_funding(pd.DatetimeIndex([stamps[35], stamps[38]]), [0.001, 0.001])
    spec = synthetic_spec(session_model="taifex_grid", funding_bars=path)
    ladder = Ladder((0.5, 0.5), (0.5,), (0.5,))
    off = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
    on = run_scaled(frame, spec, Params(10, 2.0, 0.0, funding=True), ladder)
    p_off, p_on = off["positions"].iloc[0], on["positions"].iloc[0]
    assert p_off["funding_twd"] == 0.0, "funding off must charge nothing"
    assert p_on["n_tranches"] == 2 and p_on["funding_settlements"] == 2
    # This tape shorts the spread, so the perp leg is short and RECEIVES
    # a positive rate: the charge is negative.
    assert p_on["funding_twd"] < 0, p_on["funding_twd"]
    # Exactly: the bar-35 settlement sees only tranche 1 (tranche 2 fills
    # at bar 35 itself), the bar-38 one sees both.
    f1, f2 = off["fills"].iloc[0], off["fills"].iloc[1]
    os_close = frame["overseas_close"].to_numpy()
    fx_close = frame["fx_close"].to_numpy()
    expected = -0.001 * (
        f1["qty"] * os_close[35] * fx_close[35]
        + (f1["qty"] + f2["qty"]) * os_close[38] * fx_close[38]
    )
    assert abs(p_on["funding_twd"] - expected) < 1e-6, (
        f"funding must scale with the qty open at each settlement: "
        f"got {p_on['funding_twd']}, expected {expected}"
    )
    assert abs(p_on["net_pnl"] - (p_off["net_pnl"] - p_on["funding_twd"])) < 1e-6
    # ledger identity with funding on
    eq = on["equity"]["equity"]
    assert abs(eq.iloc[-1] - eq.iloc[0] - on["positions"]["net_pnl"].sum()) < 1e-6
    # and the no-rung run still matches engine.py with funding on
    gate_on = gate_against_engine(frame, spec, Params(10, 2.0, 0.0, funding=True))
    assert gate_on["passed"], gate_on["problems"]


def test_addon_sizing():
    """addon sizing and capital scaling"""
    spec = synthetic_spec(session_model="taifex_grid")
    s, stamps = day_tape()
    frame = synthetic_frame(s, stamps)
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((1.0, 0.5), (0.5,), (0.5,), mode="addon"))
    p = out["positions"].iloc[0]
    assert p["tranche_contracts"] == "10+5"
    assert out["summary"]["capital_twd_for_returns"] == spec.capital_twd * 1.5
    eq = out["equity"]["equity"]
    assert eq.iloc[0] == spec.capital_twd * 1.5, "addon equity starts at the funded peak"
    assert abs(eq.iloc[-1] - spec.capital_twd * 1.5 - out["positions"]["net_pnl"].sum()) < 1e-6


def test_time_fallback():
    """time fallback fires the next rung after T minutes"""
    spec = synthetic_spec(session_model="taifex_grid")
    s, stamps = day_tape(extra_adverse=0.3)  # never reaches the delta rung
    frame = synthetic_frame(s, stamps)
    ladder = Ladder((0.5, 0.5), (0.5,), (0.5,), time_fallback_minutes=5)
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
    p = out["positions"].iloc[0]
    assert p["n_tranches"] == 2 and p["n_time_rungs"] == 1
    f = out["fills"]
    assert f.iloc[1]["trigger"] == "time"
    # first fill at bar 31; 5 minutes later is bar 36 close -> fill bar 37
    assert f.iloc[1]["fill_ts"] == stamps[37], f.iloc[1]["fill_ts"]
    strict = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
    assert strict["positions"].iloc[0]["n_tranches"] == 1


def test_close_rung():
    """close rung: fires in the close window while the signal is on, silent otherwise"""
    # A position still dislocated inside the close window adds the next
    # tranche on the "close" trigger; nothing happens by default, and
    # nothing when the signal is off.
    spec = synthetic_spec()  # us_rth: one session per calendar day
    stamps = minutes("2026-01-05 09:00", 100).append(minutes("2026-01-06 09:00", 40))
    s = base_spread(len(stamps))
    s[30:100] = 3.0 + 0.02 * np.arange(70)  # a drift the mean never catches: z stays on
    s[100:] = -3.0
    s[101::2] = -2.9
    frame = synthetic_frame(s, stamps)
    ladder = Ladder((0.5, 0.5), (99.0,), (99.0,), close_rung_minutes=10, close_rung_z=1.0)
    out = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
    p = out["positions"].iloc[0]
    f = out["fills"]
    assert p["n_tranches"] == 2 and f.iloc[1]["trigger"] == "close", (p["n_tranches"], list(f["trigger"]))
    assert f.iloc[1]["signal_ts"] == stamps[90] and f.iloc[1]["fill_ts"] == stamps[91], f.iloc[1]["signal_ts"]
    assert out["summary"]["n_close_rung_fills"] == 1
    assert ladder.label().endswith("_c10z1")
    off = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (99.0,), (99.0,)))
    assert off["positions"].iloc[0]["n_tranches"] == 1 and "n_close_rung_fills" not in off["summary"]
    quiet = run_scaled(
        frame, spec, Params(10, 2.0, 0.0),
        Ladder((0.5, 0.5), (99.0,), (99.0,), close_rung_minutes=10, close_rung_z=5.0),
    )
    assert quiet["positions"].iloc[0]["n_tranches"] == 1, "a z of 5 must keep the close rung silent"
    try:
        Ladder((0.5, 0.5), (99.0,), (99.0,), close_rung_z=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("close_rung_z without close_rung_minutes must be refused")
