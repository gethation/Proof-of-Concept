"""The walk-forward's blocks cover the sample once, and a pick sees only the past."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from backtest.params import Params
from research.walk_forward import MIN_BLOCK_DAYS, MIN_TRAIN_TRADES, Run, blocks_of, label, pick, universe

P = Params(window=390, entry_z=1.5, exit_z=0.5)


def test_every_day_is_in_exactly_one_block() -> None:
    for start, end in (("2026-01-05", "2026-12-18"), ("2025-11-27", "2026-02-03"), ("2026-03-30", "2026-04-02")):
        days = pd.bdate_range(start, end, tz="Asia/Taipei")
        for months in (1, 2, 3):
            blocks = blocks_of(days, months)
            assert np.array_equal(np.concatenate([part for _, part in blocks]), np.arange(len(days)))
            assert len({name for name, _ in blocks}) == len(blocks)
            assert len(blocks) == 1 or min(len(part) for _, part in blocks) >= MIN_BLOCK_DAYS
    # two Januaries are two blocks, and a stub at either end joins its neighbour
    long = blocks_of(pd.bdate_range("2026-01-01", "2027-01-29"), 1)
    assert len(long) == 13
    assert [len(p) for _, p in blocks_of(pd.bdate_range("2026-01-29", "2026-03-03"), 1)] == [24]


def test_pick_reads_only_the_days_it_is_given() -> None:
    rng, days = np.random.default_rng(3), 60
    past, busy = np.arange(30), np.ones(days, dtype=int)
    good_then_bad = Run(P, np.where(np.arange(days) < 30, 0.01, -0.01) + rng.normal(0, 1e-3, days), busy)
    bad_then_good = Run(replace(P, window=780), -good_then_bad.returns, busy)
    idle = Run(replace(P, window=1170), np.abs(good_then_bad.returns) * 9, busy * 0)
    runs = [bad_then_good, idle, good_then_bad]
    assert pick(runs, past) is good_then_bad
    assert pick(runs, np.arange(30, days)) is bad_then_good
    assert pick(runs, past[: MIN_TRAIN_TRADES - 1]) is None  # nothing has traded enough yet


def test_label_with_one_night_threshold() -> None:
    assert label(P) == "w390 1.5/0.5"
    assert label(replace(P, night_entry_z=2.5)) == "w390 1.5/0.5 n2.5/0.5"


def test_universe_keeps_the_settings_that_are_not_searched() -> None:
    base = replace(P, night_entry_z=2.5, night_exit_z=0.25, sigma_kind="dev_ewm", sigma_window=995, funding=True)
    for nights, n in ((False, 96), (True, 360)):
        cells = universe(base, nights)
        assert len(cells) == len(set(cells)) == n
        assert {(p.sigma_kind, p.sigma_window, p.funding) for p in cells} == {("dev_ewm", 995, True)}
        assert any(p.session_specific for p in cells) == nights
