"""The chart pages: what a run's label says, which bars are drawn, which PnL is shown."""
from __future__ import annotations

import pandas as pd

from lib.timeutil import TAIPEI_TZ
from report.chart import Run, describe, downsample, runs_page


def record(**params) -> dict:
    """The part of a run's summary.json a chart cannot do without."""
    return {
        "pair": "qff_tsm", "n_trades": 1, "net_pnl_twd": 50_000.0, "period_return": 0.025,
        "max_drawdown": -0.01, "sharpe_daily": 1.0, "displacement_provenance": "",
        "params": {"window": 100, "entry_z": 1.5, "exit_z": 0.25, "night_entry_z": None,
                   "night_exit_z": None, "sigma_kind": "sma", "sigma_window": 100, **params},
    }


def curve(moves: dict[int, float]) -> pd.DataFrame:
    """90 one-minute bars at the starting capital, except where ``moves`` says."""
    bars = pd.date_range("2026-08-14 09:00", periods=90, freq="min", tz=TAIPEI_TZ)
    return pd.DataFrame({"timestamp": bars, "equity": [2e6 + moves.get(i, 0.0) for i in range(90)]})


def test_label():
    """a run's label names its night rule, one side unset included, its sigma, and whatever else is set"""
    assert describe(record()) == "w100 1.5/0.25"
    assert describe(record(night_entry_z=2.5)) == "w100 1.5/0.25 夜 2.5/0.25"
    assert describe(record(night_exit_z=0.0)) == "w100 1.5/0.25 夜 1.5/0"
    assert describe(record(sigma_kind="dev_ewm", sigma_window=995)) == "w100 1.5/0.25 · sigma dev_ewm 995"
    assert describe(record(funding=True, hole_guard=False)) == "w100 1.5/0.25 · funding True · hole_guard False"
    assert describe({**record(), "tw_lots": 2, "weekend_close": "off", "entry_sessions": "all"}) == "w100 1.5/0.25 · weekend-close off · tw-lots 2"


def test_downsample():
    """the last bar of every 30 minutes is drawn, and every curve's peak and trough"""
    runs = [Run("a", "", curve({10: -5.0, 40: 5.0}), {}), Run("b", "", curve({45: 9.0, 70: -9.0}), {})]
    kept = downsample(runs)
    assert [ts.hour * 60 + ts.minute - 540 for ts in kept.index] == [10, 29, 40, 45, 59, 70, 89]
    assert kept[1].max() == 2e6 + 9.0


def test_account_pnl():
    """an FX-accounts page shows the account's PnL, where its curve and return end, not the trades' net"""
    summary = {**record(), "account_pnl_twd": 70_000.0, "period_return": 0.035,
               "fx_accounts": {"usd_capital_twd": 764_000.0}}
    html = runs_page([Run("a", "", curve({89: 70_000.0}), summary)], None)
    assert "+70,000" in html and "+3.50%" in html and "+50,000" not in html
