"""The two shortcuts run_backtest takes, each against the long way round.

It steps only on the bars that can matter, and a sweep shares one Prepared.
Neither may change a bit of any result. These hold whatever the engine's
rules become, because both sides are the engine as it is now.
"""
from __future__ import annotations

from dataclasses import fields, replace

import numpy as np

from backtest.engine import NOT_IN_SIGNALS, Params, Prepared, compute_signals, run_backtest
from synthetic import assert_same_run, base_spread, minutes, synthetic_frame, synthetic_spec
from tapes import random_case

TAPES = 40  # `tests/run.py --full` runs more


def test_skipping_changes_nothing():
    """stepping on the bars that can matter equals stepping on every bar, on random tapes"""
    traded = 0
    for seed in range(1000, 1000 + TAPES):  # parity.py's are 0-399
        frame, spec, params = random_case(seed)
        prepared = Prepared(frame, spec)
        fast = run_backtest(frame, spec, params, prepared)
        assert_same_run(fast, run_backtest(frame, spec, params, prepared, every_bar=True), f"tape {seed}")
        traded += len(fast["trades"])
    assert traded > 4 * TAPES, "the tapes barely trade: this proves nothing"


# One other value for every knob that keeps an RTH pair's run legal.
OTHER = {
    "window": 20, "entry_z": 1.0, "exit_z": 0.5, "mean_kind": "ewm", "sigma_kind": "dev_ewm", "sigma_window": 15,
    "displacement_scale": 3000.0, "fx_accounting": "accounts", "session_flat": True, "book_cost": "frame",
    "sigma_ddof": 0, "hole_guard": False, "stats_source": "frame", "ovn_exit_z": 1.0, "funding": False,
    "night_entry_z": 1.0, "night_exit_z": 1.0, "mean_sessions": 1, "open_minutes": 5.0, "open_entry_z": 9.0,
    "close_minutes": 5.0, "close_entry_z": 9.0, "usd_capital_twd": 1e5, "fx_sweep": "monthly", "fx_cost_bps": 5.0,
}
WITH = {
    "ovn_exit_z": {}, "mean_sessions": {"mean_kind": "session_mean"},
    "open_minutes": {"open_entry_z": 9.0}, "open_entry_z": {"open_minutes": 5.0},
    "close_minutes": {"close_entry_z": 9.0}, "close_entry_z": {"close_minutes": 5.0},
    "usd_capital_twd": {"fx_accounting": "accounts"}, "fx_sweep": {"fx_accounting": "accounts"},
    "fx_cost_bps": {"fx_accounting": "accounts"},
}


def _variants():
    names = {f.name for f in fields(Params)}
    assert set(OTHER) == names, f"every Params field needs another value here: {sorted(names ^ set(OTHER))}"
    base = Params(window=10, entry_z=2.0, exit_z=0.0)
    yield "base", base
    for name, value in OTHER.items():
        yield name, replace(base, **{name: value}, **WITH.get(name, {}))


def _frame():
    # a hole between two days, so hole_guard has something to decide
    stamps = minutes("2026-01-05 22:30", 60).append(minutes("2026-01-12 22:30", 60))
    s = base_spread(120) * np.linspace(1, 2, 120)
    s[[30, 45, 62, 80, 95]] = [2.5, -2.5, 2.5, -2.5, 2.5]
    return synthetic_frame(s, stamps).assign(stat_mean=0.05, stat_std=0.7, disp_sell=0.2, disp_buy=0.3)


def test_shared_prepared_changes_nothing():
    """a sweep over every knob through one Prepared equals a fresh run of each"""
    frame, spec = _frame(), synthetic_spec()
    shared = Prepared(frame, spec)
    taifex_only = {"night_entry_z", "night_exit_z", "ovn_exit_z"}  # refused on this pair's clock
    for name, params in [v for v in _variants() if v[0] not in taifex_only] * 2:
        assert_same_run(run_backtest(frame, spec, params, shared), run_backtest(frame, spec, params), name)


def test_signal_cache_key():
    """every knob either changes nothing in the signals or is part of their cache key"""
    frame, spec = _frame(), synthetic_spec()
    variants = dict(_variants())
    base = compute_signals(frame, spec, variants["base"])
    unseen = []
    for name, params in variants.items():
        # with the knob's companions but without the knob itself where it can be told apart
        got = compute_signals(frame, spec, params)
        moved = any(
            isinstance(v, np.ndarray) and not np.array_equal(v, got[k], equal_nan=True) for k, v in base.items() if v is not None
        )
        assert not (moved and name in NOT_IN_SIGNALS), f"{name} changes the signals but is not in their key"
        if name != "base" and name not in NOT_IN_SIGNALS and not moved:
            unseen.append(name)
    assert not unseen, f"this frame cannot tell whether {unseen} matters"


def test_prepared_belongs_to_its_frame():
    """a Prepared built for another frame or another pair is refused"""
    frame, spec, params = _frame(), synthetic_spec(), Params(10, 2.0, 0.0)
    prepared = Prepared(frame, spec)
    for other in ((frame.copy(), spec), (frame, replace(spec, multiplier=100))):
        try:
            run_backtest(*other, params, prepared)
        except ValueError as exc:
            assert "another" in str(exc)
        else:
            raise AssertionError("a foreign Prepared was accepted")
