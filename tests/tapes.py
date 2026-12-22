"""Random runs: a tape, a pair and a Params drawn together from one seed.

Nobody knows the right answer to these, so they are only for comparing two
engines, or one engine with itself: tests/test_events.py steps the same tape
bar by bar and event by event, tests/parity.py runs it on a pinned commit.
Each tape is a few days long and crowded on purpose -- weekends, a data hole,
minutes missing around the 15-minute limit, a month end, fills on
forward-filled prices, orders too small to trade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.engine import Params, asi8_ns, ovn_bars
from lib.pairs import PriceTier, Regime
from lib.timeutil import TAIPEI_TZ
from synthetic import minutes, synthetic_funding, synthetic_spec

MODELS = ("taifex_grid", "us_rth", "us_rth_ovn", "us_ovn")


def _stamps(model: str, night_start: int, rng) -> pd.DatetimeIndex:
    days = ["2026-01-29", "2026-01-30", "2026-02-02", "2026-02-03", "2026-02-04"]  # Thu Fri Mon Tue Wed
    if rng.random() < 0.25:
        days = days[:3] + ["2026-02-10", "2026-02-11"]  # a data hole
    parts = []
    for day in days[: int(rng.integers(3, 6))]:
        a, b = (int(x) for x in rng.integers(20, 70, 2))
        window = pd.date_range(end=f"{day} 13:45", periods=a, freq="min", tz=TAIPEI_TZ)
        if model == "taifex_grid":
            parts += [minutes(f"{day} 08:45", a), minutes(f"{day} {night_start // 60}:{night_start % 60:02d}", b)]
        elif model == "us_rth":
            parts += [minutes(f"{day} 22:30", a)]
        elif model == "us_rth_ovn":
            parts += [window, minutes(f"{day} 22:30", b)]
        else:
            parts += [window]
    index = parts[0].append(parts[1:])
    keep = np.ones(len(index), bool)
    for _ in range(int(rng.integers(0, 6))):
        at = int(rng.integers(0, len(index)))
        keep[at : at + int(rng.choice([1, 5, 13, 14, 15, 16, 20]))] = False
    return index[keep] if keep.sum() >= 45 else index


def random_case(seed: int):
    """(frame, spec, params) for one seed."""
    rng = np.random.default_rng(1000 + seed)

    def chance(p: float) -> bool:
        return bool(rng.random() < p)

    def one_of(*values):
        return values[int(rng.integers(len(values)))]

    model = MODELS[int(rng.choice(4, p=[0.45, 0.2, 0.25, 0.1]))]
    night_start = 15 * 60 if chance(0.2) else 17 * 60 + 25
    index = _stamps(model, night_start, rng)
    n = len(index)

    # the spread: a mean-reverting walk with bursts, some of them placed so an
    # entry lands late in a session and its exit signal on the last bar
    s, noise = np.zeros(n), rng.normal(0, 0.1, n)
    for i in range(1, n):
        s[i] = 0.8 * s[i - 1] + noise[i]
    for _ in range(int(rng.integers(3, 12))):
        a = int(rng.integers(10, n))
        s[a : a + int(rng.integers(1, 15))] += one_of(-1, 1) * rng.uniform(0.3, 1.5)
    for b in np.flatnonzero(np.diff(asi8_ns(index)) > 3600 * 10**9):
        if chance(0.5):
            sign = one_of(-1, 1)
            s[max(b - int(rng.integers(2, 9)), 0) : b] = 1.6 * sign
            s[b] = -1.6 * sign
    lattice = chance(0.25)  # z on a coarse grid, so many bars sit exactly on a threshold
    if lattice:
        s = np.round(s * 4) / 2

    level = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n))) * one_of(1.0, 1.0, 1.15)
    tw = np.round(level * 2) / 2
    fx = 30 + np.cumsum(rng.normal(0, 0.01, n))
    fair = tw * (200 + s) / (200 - s)
    filled = rng.random(n) < 0.12
    filled[0] = False
    frame = pd.DataFrame(
        {
            "timestamp": index,
            "tw_close": np.where(filled, np.nan, tw),
            "tw_close_filled": tw,
            "tw_was_filled": filled,
            "tw_open": np.where(filled, np.nan, np.round((tw + rng.normal(0, 0.3, n)) * 2) / 2),
            "overseas_open": fair / fx * (1 + rng.normal(0, 0.0005, n)),
            "overseas_close": fair / fx,
            "fx_open": fx + rng.normal(0, 0.01, n),
            "fx_close": fx,
            "fair": fair,
            "spread": s,
            "overseas_half_spread": np.where(ovn_bars(index), 0.002, np.nan),
        }
    )

    spec: dict = {"session_model": model, "weekend_force_close": chance(0.7), "night_start_minute": night_start}
    knob: dict = {}
    if model == "taifex_grid":
        spec["entry_sessions"] = one_of("all", "all", "day", "night")
        if spec["entry_sessions"] == "night" and chance(0.8):
            spec["exit_sessions"] = "night"
        if chance(0.5):
            knob["night_entry_z"] = one_of(1.0, 2.5)
        if chance(0.5):
            knob["night_exit_z"] = one_of(-0.5, 1.0)
        if chance(0.35):
            spec["roll_breaks"] = tuple(str(index[b]) for b in sorted(rng.integers(5, n, 2)))
    if model == "us_rth_ovn":
        spec["entry_sessions"] = one_of("all", "rth", "ovn")
        if spec["entry_sessions"] == "rth" and chance(0.5):
            spec["exit_sessions"] = "rth"
        elif chance(0.5):
            knob["ovn_exit_z"] = one_of(-1.0, 0.0, 1.0)
    if chance(0.15):
        spec["tw_lots"] = one_of(1, 2, 3)
    elif chance(0.3):
        spec["leg_notional_twd"] = 50_500.0  # some fills round to no contract
    if chance(0.3):
        spec["overseas_fee_model"] = "ibkr_adr"
    if chance(0.25):
        spec["price_tiers"] = (PriceTier(0.0, 0.1, 0.02, 90.0), PriceTier(100.0, 0.5, 0.08, 110.0))
    elif chance(0.25):
        spec["regimes"] = (
            Regime(effective="2000-01-01", tick_size_twd=0.5, displacement=0.03, displacement_ref_price=100.0),
            Regime(effective="2026-02-02", tick_size_twd=0.1, displacement=0.01, displacement_ref_price=120.0),
        )
    if chance(0.35):
        second = pd.Timedelta(seconds=1)
        due = set(index[rng.integers(0, n, 12)])
        due |= set(index[rng.integers(0, n, 6)] + 30 * second) | set(index[rng.integers(0, n, 6)] - 20 * second)
        due = pd.DatetimeIndex(sorted(due))
        spec["funding_bars"] = synthetic_funding(due, list(np.round(rng.normal(0, 0.0005, len(due)), 6)))
        knob["funding"] = True
    if chance(0.35):
        knob.update(fx_accounting="accounts", usd_capital_twd=5e5, fx_sweep=one_of("end", "monthly"), fx_cost_bps=one_of(0.0, 3.0))
    if chance(0.2):
        knob["session_flat"] = True
    if chance(0.2):
        knob["hole_guard"] = False
    if chance(0.15):
        knob.update(open_minutes=10.0, open_entry_z=2.5)
    if chance(0.15):
        knob.update(close_minutes=8.0, close_entry_z=1.0)
    if chance(0.2):
        knob["displacement_scale"] = one_of(0.5, 2.0)
    if lattice:
        frame = frame.assign(stat_mean=0.0, stat_std=1.0, disp_sell=0.5, disp_buy=0.5)
        knob.update(stats_source="frame", book_cost="frame", displacement_scale=1.0)
    else:
        if chance(0.2):
            frame = frame.assign(disp_sell=rng.uniform(0.01, 0.2, n), disp_buy=rng.uniform(0.01, 0.2, n))
            knob["book_cost"] = "frame"
        if chance(0.2):
            kind = one_of("dev_ewm", "dev_rms", "dev_expanding")
            knob.update(sigma_kind=kind, sigma_window=8)
        elif chance(0.2):
            knob["sigma_ddof"] = 0
        if chance(0.15):
            knob["mean_kind"] = "ewm"
    entry_z = one_of(0.5, 1.0) if lattice else one_of(1.0, 1.5, 2.0)
    params = Params(window=one_of(10, 20), entry_z=entry_z, exit_z=one_of(-0.5, 0.0, 0.5), **knob)
    return frame, synthetic_spec(**spec), params
