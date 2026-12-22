"""The fast timestamp path against pandas' own, on what files hold and what they might."""
from __future__ import annotations

import pandas as pd

from lib.timeutil import TAIPEI_TZ, format_taipei, read_taipei


def test_read_timestamps():
    """read_taipei parses as pandas does: our own stamps, other offsets, summer time, gaps"""
    ours = ["2026-08-15 04:59:00+08:00", "2026-08-15 23:59:59+08:00", "2026-08-16 00:00:00+08:00"]
    for stamps in (
        ours,
        ["2026-08-15T04:59:00+08:00"],
        ["2026-08-15 04:59:00+00:00", "2026-08-15 13:00:00+08:00"],
        ["2026-08-15 04:59:00"],
        ["2026-08-15 04:59:00.250000+08:00"],
        ["1975-07-01 03:00:00+08:00"],
        [None, ours[0]],
        [],
    ):
        column = pd.Series(stamps, dtype="str")
        expected = pd.to_datetime(column, utc=True).dt.tz_convert(TAIPEI_TZ)
        pd.testing.assert_series_equal(read_taipei(column), expected)
    for bad in ("2026-13-01 00:00:00+08:00", "not a time"):
        try:
            read_taipei(pd.Series([ours[0], bad]))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad!r} was read as a time")


def test_write_timestamps():
    """format_taipei writes the offset with its colon, midnight in full, and gaps as gaps"""
    stamps = pd.Series([pd.Timestamp("2026-08-16", tz=TAIPEI_TZ), pd.NaT, pd.Timestamp("2026-08-16 04:59", tz=TAIPEI_TZ)])
    written = format_taipei(stamps)
    assert written[0] == "2026-08-16 00:00:00+08:00" and pd.isna(written[1]) and written[2] == "2026-08-16 04:59:00+08:00"
    pd.testing.assert_series_equal(read_taipei(written), stamps, check_dtype=False)
    assert format_taipei(pd.Series([pd.Timestamp("1975-07-01 03:00", tz=TAIPEI_TZ)]))[0].endswith("+09:00")
    assert format_taipei(pd.Series([pd.Timestamp("2026-07-01", tz="America/New_York")]))[0].endswith("-04:00")
