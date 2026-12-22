"""Taipei-time parsing and the on-disk timestamp format.

Every CSV this project writes carries a Taipei-local timestamp with an explicit
offset and a colon in it (``2026-08-15 04:59:00+08:00``). Taiwan has kept no
summer time since 1979, so the offset is a constant and the wall clock is all
there is to read or write; pandas' own handling of the offset costs ten to
thirty times the rest of the work. Anything not in that form takes pandas' way.
"""
from __future__ import annotations

import pandas as pd

TAIPEI_TZ = "Asia/Taipei"
_OFFSET = "+08:00"
_FIXED_SINCE = 1980

_ON_DISK = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\+08:00"
_OFFSET_COLON = (r"(\+|-)(\d{2})(\d{2})$", r"\1\2:\3")


def parse_taipei(value: str) -> pd.Timestamp:
    """Parse a timestamp string as Taipei time; naive input is localized."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(TAIPEI_TZ)
    return timestamp.tz_convert(TAIPEI_TZ)


def format_taipei(timestamps: pd.Series) -> pd.Series:
    """Format a tz-aware Series into the project's on-disk timestamp string."""
    if str(timestamps.dt.tz) == TAIPEI_TZ and not (timestamps.dt.year < _FIXED_SINCE).any():
        return timestamps.dt.tz_localize(None).dt.strftime("%Y-%m-%d %H:%M:%S") + _OFFSET
    formatted = timestamps.dt.strftime("%Y-%m-%d %H:%M:%S%z")
    return formatted.str.replace(_OFFSET_COLON[0], _OFFSET_COLON[1], regex=True)


def read_taipei(strings: pd.Series, *, format: str | None = None) -> pd.Series:
    """Parse a CSV's timestamp column into Taipei time. ``format`` is for
    stamps not written by format_taipei; it goes to pd.to_datetime as it is."""
    if len(strings) and strings.str.fullmatch(_ON_DISK).all() and strings.min() >= str(_FIXED_SINCE):
        return pd.to_datetime(strings.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S").dt.tz_localize(TAIPEI_TZ)
    return pd.to_datetime(strings, utc=True, format=format).dt.tz_convert(TAIPEI_TZ)


def to_taipei_index(values) -> pd.DatetimeIndex:
    """Read arbitrary timestamp values into a Taipei-localized DatetimeIndex."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_convert(TAIPEI_TZ)
