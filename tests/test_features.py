"""What features/spread.py writes beside the prices: the contract, the sessions missing."""
from __future__ import annotations

import contextlib
import io
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from features.spread import contract_at, sessions_missed
from lib.timeutil import format_taipei
from synthetic import minutes, synthetic_spec


def bars(folder: Path, name: str, months: dict[str, float]) -> Path:
    """A bar file with ten minutes from each stamp, on the month given for it."""
    path = folder / f"{name}_1m.csv"
    parts = [pd.DataFrame({"timestamp": minutes(start, 10), "contract_month": month}) for start, month in months.items()]
    frame = pd.concat(parts, ignore_index=True)
    frame.assign(timestamp=format_taipei(frame["timestamp"])).to_csv(path, index=False)
    return path


def missed(spec, index) -> dict[str, int]:
    with contextlib.redirect_stdout(io.StringIO()):
        out = sessions_missed(spec, index)
    return {str(index[i])[:16]: int(out[i]) for i in np.flatnonzero(out)}


def test_missing_sessions():
    """a session one futures tape printed in and the frame lacks is missing; a holiday is not"""
    held = ["2026-09-23 22:00", "2026-09-24 09:00", "2026-09-24 22:00", "2026-09-29 09:00", "2026-09-29 22:00", "2026-09-30 22:00"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        bars(folder, "witness", dict.fromkeys(held, 1))
        own = bars(folder, "own", dict.fromkeys(held[:2] + held[3:], 1))
        grid = synthetic_spec(session_model="taifex_grid", tw_bars=own)
        rows = [minutes(held[k], 10) for k in (0, 1, 3, 4)]
        # 09-24's night was held and is lacking; 09-25 (a Friday) and 09-28 nobody traded
        assert missed(grid, rows[0].append(rows[1:])) == {"2026-09-29 09:00": 1}
        shut = replace(grid, halted_nights=("2026-09-24",))  # by the exchange, this product alone
        assert missed(shut, rows[0].append(rows[1:])) == {}
        whole = [minutes(start, 10) for start in held]
        assert missed(grid, whole[0].append(whole[1:])) == {}
        # on the NYSE clock: two of the witness' nights lacking, one row in each is enough
        nyse = replace(grid, session_model="us_rth")
        assert missed(nyse, whole[0].append(whole[5])) == {"2026-09-30 22:00": 2}
        assert missed(replace(nyse, halted_nights=("2026-09-29",)), whole[0].append(whole[5])) == {"2026-09-30 22:00": 1}
        assert missed(nyse, whole[0].append([whole[2][:1], whole[4], whole[5]])) == {}
        # an overnight row is no NYSE session, so it does not stand in for the night after it
        ovn = replace(grid, session_model="us_rth_ovn")
        assert missed(ovn, whole[0].append([whole[1], whole[3], whole[4]])) == {"2026-09-29 09:00": 1}
        # Thanksgiving: TAIFEX trades and New York does not, so there was no session to miss
        week = ["2026-11-25 22:30", "2026-11-26 22:30", "2026-11-27 22:30"]
        bars(folder, "witness", dict.fromkeys(week, 1))
        assert missed(nyse, minutes(week[0], 10).append(minutes(week[2], 10))) == {}
        assert missed(grid, minutes(week[0], 10).append(minutes(week[2], 10))) == {"2026-11-27 22:30": 1}


def test_contract_of_each_row():
    """a row's contract is the one its futures price belongs to, across blanks and before the first new print"""
    day, night, later = "2026-06-17 13:20", "2026-06-17 17:30", "2026-07-01 09:00"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = bars(folder, "own", {day: 202606, night: 202607, later: np.nan, "2026-07-08 09:00": 202607})
        index = minutes(day, 3).append(minutes("2026-06-17 17:25", 7)).append(minutes(later, 2))
        assert contract_at(path, index).tolist() == [202606] * 8 + [202607] * 4
        path = bars(folder, "own", {day: 202606, night: np.nan, later: 202607})
        try:
            contract_at(path, index)
        except RuntimeError as exc:
            assert "2026-06-17 17:30" in str(exc)
        else:
            raise AssertionError("a roll inside unlabelled bars has no date")
        assert contract_at(bars(folder, "own", {day: np.nan}), index) is None
