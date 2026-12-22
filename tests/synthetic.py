"""Synthetic pairs, frames and funding files the tests are built from."""
from __future__ import annotations

import itertools
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lib.pairs import PairSpec, Regime
from lib.timeutil import TAIPEI_TZ, format_taipei

_TMP = tempfile.TemporaryDirectory(prefix="poc-tests-")  # removed when Python exits
_FILE = itertools.count()


def synthetic_spec(**overrides) -> PairSpec:
    base = PairSpec(
        name="synthetic",
        session_model="us_rth",
        share_ratio=1.0,
        multiplier=1000,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.5,
                displacement=0.0001,
                displacement_ref_price=100.0,
            ),
        ),
        tw_bars=Path("synthetic"),
        overseas_bars=Path("synthetic"),
        fx_mode="bars",
        fx_bars=None,
        funding_bars=None,
        overseas_fee_model="bps",
        displacement_provenance="synthetic",
        weekend_force_close=False,
    )
    return replace(base, **overrides)


def synthetic_frame(
    spread_values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    *,
    tw_price: float = 100.0,
    fx: float = 1.0,
    ratio: float = 1.0,
    tw_open_missing: frozenset = frozenset(),
    missed: tuple[int, ...] = (),
) -> pd.DataFrame:
    s = np.asarray(spread_values, dtype=float)
    if len(s) != len(timestamps):
        raise ValueError("spread values and timestamps must be the same length")
    tw = np.full(len(s), tw_price)
    fair = tw * (200 + s) / (200 - s)
    overseas = fair * ratio / fx
    tw_open = tw.copy()
    for i in tw_open_missing:
        tw_open[i] = np.nan
    sessions_missed = np.zeros(len(s), dtype=np.int64)
    sessions_missed[list(missed)] = 1  # rows the data lacks a session before
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "tw_close": tw,
            "tw_close_filled": tw,
            "tw_was_filled": False,
            "tw_open": tw_open,
            "overseas_open": overseas,
            "overseas_close": overseas,
            "fx_open": fx,
            "fx_close": fx,
            "fair": fair,
            "spread": (fair - tw) / (fair + tw) * 200,
            "sessions_missed": sessions_missed,
            "tw_contract": 202601,
        }
    )


def contracts(n: int, *first_bars: int) -> np.ndarray:
    """tw_contract for n rows, the next month starting at each of first_bars."""
    return 202601 + np.searchsorted(first_bars, np.arange(n), side="right")


def minutes(start: str, count: int) -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=count, freq="min", tz=TAIPEI_TZ)


def synthetic_funding(stamps: pd.DatetimeIndex, rates: list[float]) -> Path:
    """Write a funding file the loader will accept."""
    path = Path(_TMP.name) / f"funding_{next(_FILE)}.csv"
    frame = pd.DataFrame(
        {
            "timestamp": format_taipei(pd.Series(stamps)),
            "symbol": "SYN/USDT:USDT",
            "funding_rate": rates,
        }
    )
    frame.to_csv(path, index=False)
    return path


def base_spread(n: int) -> np.ndarray:
    """Alternating +/-0.1: mean 0, std ~0.1, no accidental threshold crossing."""
    s = np.full(n, 0.1)
    s[1::2] = -0.1
    return s


def assert_same_run(a: dict, b: dict, what: str) -> None:
    """Two results equal to the last bit: trades with their dtypes, equity, summary."""
    assert a["trades"].equals(b["trades"]), f"{what}: trades differ"
    assert list(a["trades"].dtypes) == list(b["trades"].dtypes), f"{what}: trade dtypes differ"
    assert a["equity"]["equity"].to_numpy().tobytes() == b["equity"]["equity"].to_numpy().tobytes(), f"{what}: equity differs"
    assert repr(a["summary"]) == repr(b["summary"]), f"{what}: summaries differ"
