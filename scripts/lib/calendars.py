"""The NYSE's trading days and closing times, and the holes a bar series has in them.

Rules, not a list, so the calendar does not run out. What no rule gives -- a
closure decided for one day -- is named, and has to be added when it happens.
Checked against the UMC archive, 2025-08-28 to 2026-12-18.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

NEW_YORK_TZ = "America/New_York"


class NyseHolidays(AbstractHolidayCalendar):
    rules = [
        # Alone among the fixed dates, a New Year's Day that falls on a
        # Saturday is not made up on the Friday, the last day of the year.
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
        Holiday("Day of mourning for President Carter", year=2025, month=1, day=9),
    ]


def nyse_sessions(first_date: str | dt.date, last_date: str | dt.date) -> pd.DatetimeIndex:
    """The dates the NYSE trades from first_date to last_date, both included."""
    first, last = pd.Timestamp(first_date).date(), pd.Timestamp(last_date).date()
    days = pd.bdate_range(first, last)
    return days[~days.isin(NyseHolidays().holidays(first, last))]


def nyse_close_minute(date: str | dt.date) -> int:
    """When a session closes, in minutes past midnight New York: 13:00 on July
    3, Christmas Eve and the day after Thanksgiving, 16:00 on every other."""
    day = pd.Timestamp(date)
    after_thanksgiving = day.month == 11 and day.dayofweek == 4 and 23 <= day.day <= 29
    early = after_thanksgiving or (day.month, day.day) in {(7, 3), (12, 24)}
    return 13 * 60 if early else 16 * 60


def nyse_holes(stamps: pd.DatetimeIndex, now: pd.Timestamp) -> dict[pd.Timestamp, str]:
    """The sessions between a series' first and last bar that have no bars, or
    whose bars stop more than five minutes before the close: date -> what is wrong."""
    local = stamps.tz_convert(NEW_YORK_TZ)
    last_bars = pd.Series(local, index=local.date).groupby(level=0).max()
    holes = {}
    for day in nyse_sessions(local.min().date(), local.max().date()):
        close = day.tz_localize(NEW_YORK_TZ) + pd.Timedelta(minutes=nyse_close_minute(day))
        last = last_bars.get(day.date())
        if close > now:
            continue
        if last is None:
            holes[day] = f"{day:%Y-%m-%d} has no bars"
        elif last < close - pd.Timedelta(minutes=5):
            holes[day] = f"{day:%Y-%m-%d} stops at {last:%H:%M} New York"
    return holes
