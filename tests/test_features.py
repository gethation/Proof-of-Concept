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
    held = ["2026-09-23 22:00", "2026-09-24 09:00", "2026-09-24 22:00", "2026-09-29 09:00", "2026-09-29 22:00", "2026-09-30 09:00"]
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
        # a night every file lost: its day says the date was held (the 30th's night, by its day)
        after = minutes("2026-10-01 09:00", 10)
        assert missed(grid, whole[0].append([*whole[1:], after])) == {"2026-10-01 09:00": 1}

        # on the NYSE clock a night is New York's session of that date, 21:30 to 04:00
        nights = [pd.date_range(f"2026-09-{day} 21:30", periods=390, freq="min", tz="Asia/Taipei") for day in (23, 24, 29, 30)]
        nyse = replace(grid, session_model="us_rth")
        assert missed(nyse, nights[0].append(nights[1:])) == {}
        assert missed(nyse, nights[0].append(nights[3])) == {"2026-09-30 21:30": 2}
        assert missed(replace(nyse, halted_nights=("2026-09-29",)), nights[0].append(nights[3])) == {"2026-09-30 21:30": 1}
        # the 24th stops at noon in New York: half a session is no session, wherever in the frame it is
        assert missed(nyse, nights[0].append([nights[1][:150], nights[2]])) == {"2026-09-29 21:30": 1}
        assert missed(nyse, nights[1][:150].append(nights[2])) == {"2026-09-29 21:30": 1}
        # with the overnight window: the lost night falls before the next morning's window, not after it
        ovn = replace(grid, session_model="us_rth_ovn")
        windows = [minutes(f"2026-09-{day} 08:46", 10) for day in (24, 25, 30)]
        assert missed(ovn, nights[0].append([windows[0], windows[1], nights[2]])) == {"2026-09-25 08:46": 1, "2026-09-29 21:30": 1}
        assert missed(ovn, nights[0].append([windows[0], nights[1], windows[2], nights[3]])) == {"2026-09-30 08:46": 2}
        # and a window lost between two whole nights is a session lost, unless New York was shut
        assert missed(ovn, nights[0].append([windows[0], nights[1], minutes("2026-09-29 08:46", 10), nights[2], nights[3]])) == {
            "2026-09-30 21:30": 1
        }
        # Thanksgiving: TAIFEX trades and New York does not, so there was no session to miss
        week = ["2026-11-25 22:30", "2026-11-26 09:00", "2026-11-26 22:30", "2026-11-27 09:00"]
        bars(folder, "witness", dict.fromkeys(week, 1))
        wednesday = pd.date_range(week[0], periods=390, freq="min", tz="Asia/Taipei")
        assert missed(nyse, wednesday.append(minutes("2026-11-27 22:30", 10))) == {}
        assert missed(grid, wednesday.append(minutes(week[3], 10))) == {"2026-11-27 09:00": 2}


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
        try:
            contract_at(bars(folder, "own", {day: np.nan}), index)
        except RuntimeError as exc:
            assert "names no contract month" in str(exc)
        else:
            raise AssertionError("without months the rolls cannot be seen")
