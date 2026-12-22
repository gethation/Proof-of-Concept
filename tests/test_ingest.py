"""The rules that keep history the sources no longer serve, on made-up files in a temp folder."""
from __future__ import annotations

import contextlib
import io
import tempfile
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import update_data
from ingest import ibkr_umc, taifex_1m, taifex_ticks
from lib import paths
from lib.barsio import merge_with_existing, write_csv
from lib.calendars import nyse_close_minute, nyse_holes, nyse_sessions
from lib.pairs import PAIRS

HEADER = (
    "Date,Product Code,Contract Month(Week),Time of Trades,Trade Price,Volume(Buy+Sell),"
    "Price for Nearer Delivery Month Contract,Price for Further Delivery Month Contract ,Opening Call Auction "
)


@contextlib.contextmanager
def temp_folder():
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder)


@contextlib.contextmanager
def swapped(owner, name: str, value):
    """``owner.name`` is ``value`` inside the block."""
    kept = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, kept)


def bars(closes: dict[str, float]) -> pd.DataFrame:
    """A cumulative TAIFEX frame as it sits on disk, from {'06-10 08:45': close}."""
    frame = pd.DataFrame({"timestamp": [f"2026-{stamp}:00+08:00" for stamp in closes]})
    for column in ("open", "high", "low", "close"):
        frame[column] = list(closes.values())
    return frame.assign(volume=1, contract_month=202606, trade_count=1)


def zip_bytes(rows: list[tuple[str, str, str]]) -> bytes:
    """A TAIFEX daily zip holding one 100 TWD print per (product, date, time)."""
    lines = [f"{day},{product}    ,202606     ,{time},100,2,-,-, " for product, day, time in rows]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("Daily.csv", "\r\n".join([HEADER, *lines, ""]))
    return out.getvalue()


def refuses(call, *args) -> bool:
    try:
        call(*args)
    except RuntimeError:
        return True
    return False


def test_merge_with_existing():
    """merge_with_existing keeps old rows, lets new ones win, sorts by time and refuses other columns"""
    with temp_folder() as folder:
        path = folder / "bars.csv"
        assert merge_with_existing(bars({"06-10 08:45": 1.0}), path)["close"].tolist() == [1.0]
        write_csv(bars({"06-10 08:45": 1.0, "06-10 08:47": 2.0}), path)
        merged = merge_with_existing(bars({"06-10 08:47": 3.0, "06-10 08:46": 4.0}), path)
        assert merged["timestamp"].str[11:16].tolist() == ["08:45", "08:46", "08:47"]
        assert merged["close"].tolist() == [1.0, 4.0, 3.0]
        assert refuses(merge_with_existing, bars({"06-10 08:47": 3.0}).drop(columns="volume"), path)


def test_write_is_all_or_nothing():
    """write_csv replaces the file whole, and a write that dies halfway leaves the old one"""

    class Dies:
        def __str__(self):
            raise OSError("disk full")

    with temp_folder() as folder:
        path = folder / "new" / "bars.csv"
        frame = bars({"06-10 08:45": 1.0})
        write_csv(frame, path)
        good = path.read_bytes()
        frame.to_csv(folder / "plain.csv", index=False)
        assert good == (folder / "plain.csv").read_bytes()
        try:
            write_csv(pd.DataFrame({"timestamp": ["2026-06-10", Dies()]}), path)
        except OSError:
            assert path.read_bytes() == good
        else:
            raise AssertionError("the write was meant to fail")
        write_csv(frame, path)
        assert [p.name for p in path.parent.iterdir()] == ["bars.csv"]


def test_session_day_replacement():
    """taifex_1m replaces a re-fetched session day whole, and a half-fetched one only where the fetch reaches"""
    stored = {
        "06-10 08:45": 1.0, "06-10 08:46": 1.0, "06-10 17:25": 1.0, "06-11 04:59": 1.0,  # one session day
        "06-11 08:45": 1.0, "06-11 13:44": 1.0, "06-11 17:25": 1.0, "06-12 00:30": 1.0,  # the next
    }
    # The first day in full but without 08:46; of the second only its day half.
    fetched = {"06-10 08:45": 2.0, "06-10 17:25": 2.0, "06-11 04:59": 2.0, "06-11 08:45": 2.0, "06-11 13:44": 2.0}

    def fetch(argv: list[str]) -> int:
        write_csv(bars(fetched), Path(argv[argv.index("--out") + 1]))
        return 0

    with temp_folder() as folder, swapped(taifex_1m.build_qff1_1m, "main", fetch):
        path = folder / "ccf1_1m.csv"
        write_csv(bars(stored), path)
        assert taifex_1m.main(["--out", str(path)]) == 0
        merged = pd.read_csv(path)
    kept = fetched | {"06-11 17:25": 1.0, "06-12 00:30": 1.0}
    pd.testing.assert_frame_equal(merged, bars(kept), check_dtype=False)


def test_tick_build_output():
    """taifex_ticks writes to its own product's file, not QFF's, and never over history"""
    with temp_folder() as folder, swapped(paths, "TAIFEX", folder), swapped(taifex_ticks, "build_http_session", dict):
        (folder / "Daily_2026_06_10.zip").write_bytes(zip_bytes([("CCF", "20260610", "084500")]))
        write_csv(bars({"06-10 08:45": 1.0}), folder / "qff1_1m.csv")
        before = (folder / "qff1_1m.csv").read_bytes()
        argv = ["--from-cache", "--raw-dir", str(folder), "--product"]
        assert taifex_ticks.main([*argv, "ccf"]) == 0
        assert pd.read_csv(folder / "ccf1_1m.csv")["close"].tolist() == [100]
        assert refuses(taifex_ticks.main, [*argv, "QFF"])
        assert (folder / "qff1_1m.csv").read_bytes() == before


def test_night_only_zip():
    """a zip cached before its day session is fetched again, a complete one is not"""
    night = [("CCF", "20260609", "172500"), ("CCF", "20260610", "045900")]
    full = zip_bytes([*night, ("CCF", "20260610", "084500")])
    asked = []

    def get(url: str, timeout: int) -> SimpleNamespace:
        asked.append(url)
        return SimpleNamespace(content=full, headers={"Content-Type": "application/zip"}, raise_for_status=lambda: None)

    with temp_folder() as folder:
        link = taifex_ticks.DailyZipLink(date(2026, 6, 10), "the zip")
        for cached, downloads in ((zip_bytes(night), 1), (full, 1)):
            (folder / link.filename).write_bytes(cached)
            path = taifex_ticks.download_zip(SimpleNamespace(get=get), link, folder, False, 60)
            assert path.read_bytes() == full and len(asked) == downloads


def test_missing_session_warning():
    """a session a product traded before and lacks in one zip is named, unless it never trades it"""

    def day(stamp: str) -> list[tuple[str, str, str]]:
        # XJF is a currency future: its day session runs on until 16:15.
        return [(p, stamp, "090000") for p in ("CCF", "OZF", "QFF")] + [("XJF", stamp, "161000")]

    zips = {
        "Daily_2026_06_10.zip": [("CCF", "20260609", "172500"), ("QFF", "20260609", "172500"), *day("20260610")],
        "Daily_2026_06_11.zip": [("QFF", "20260610", "172500"), *day("20260611")],
        "Daily_2026_06_12.zip": day("20260612"),
    }
    warning = "WARNING: Daily_2026_06_{}.zip has no After-Hours rows for {} ({} have them)"
    halt = f"  if {taifex_ticks.HALTS_URL} lists it, add 2026-06-10 to the pair's halted_nights in lib/pairs.py"
    expected = {
        "CCF": [warning.format(11, "CCF", "other products"), halt, warning.format(12, "CCF", "no products")],
        "QFF": [warning.format(12, "QFF", "no products")],
        "OZF": [],
    }
    with temp_folder() as folder, swapped(taifex_ticks, "build_http_session", dict):
        for name, rows in zips.items():
            (folder / name).write_bytes(zip_bytes(rows))
        for product, warnings in expected.items():
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                taifex_ticks.main(["--from-cache", "--raw-dir", str(folder), "--product", product, "--out", str(folder / "out.csv")])
            assert [line for line in said.getvalue().splitlines() if "WARNING" in line or "halted" in line] == warnings
        # a night the registry already names is not news
        known = {"ccf_umc": replace(PAIRS["ccf_umc"], halted_nights=("2026-06-10", "2026-06-11"))}
        said = io.StringIO()
        with swapped(taifex_ticks, "PAIRS", known), contextlib.redirect_stdout(said):
            taifex_ticks.main(["--from-cache", "--raw-dir", str(folder), "--product", "CCF", "--out", str(folder / "out.csv")])
        assert "WARNING" not in said.getvalue()


def test_ibkr_umc_output():
    """ibkr_umc refuses a file with other columns before it fetches, and merges into the canonical ones"""
    row = {"symbol": "NYSE:UMC", "open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0, "volume": 1.0}
    fetches = []

    def fetch(args) -> pd.DataFrame:
        fetches.append(args)
        return pd.DataFrame([{"timestamp": pd.Timestamp("2026-06-10 21:31", tz="Asia/Taipei"), **row}])

    with temp_folder() as folder, swapped(ibkr_umc, "fetch", fetch):
        path = folder / "umc_1m.csv"
        argv = ["--out", str(path), "--lux-store", str(folder / "none")]
        write_csv(bars({"06-10 21:30": 1.0}), path)
        assert refuses(ibkr_umc.main, argv) and not fetches
        write_csv(pd.DataFrame([{"timestamp": "2026-06-10 21:30:00+08:00", **row}]), path)
        assert ibkr_umc.main(argv) == 0
        assert pd.read_csv(path)["timestamp"].str[11:16].tolist() == ["21:30", "21:31"]


def test_nyse_calendar():
    """nyse_sessions and nyse_close_minute give the exchange's published holidays and half days"""
    closed = {
        # A Saturday New Year is not made up; the other fixed dates are.
        2021: "01-01 01-18 02-15 04-02 05-31 07-05 09-06 11-25 12-24",
        2022: "01-17 02-21 04-15 05-30 06-20 07-04 09-05 11-24 12-26",
        2025: "01-01 01-09 01-20 02-17 04-18 05-26 06-19 07-04 09-01 11-27 12-25",
        2026: "01-01 01-19 02-16 04-03 05-25 06-19 07-03 09-07 11-26 12-25",
    }
    early = {2021: "11-26", 2022: "11-25", 2025: "07-03 11-28 12-24", 2026: "11-27 12-24"}
    for year, days in closed.items():
        weekdays = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
        sessions = nyse_sessions(f"{year}-01-01", f"{year}-12-31")
        assert " ".join(weekdays.difference(sessions).strftime("%m-%d")) == days
        assert " ".join(d.strftime("%m-%d") for d in sessions if nyse_close_minute(d) == 780) == early[year]
    # A range is read the same whatever its ends.
    assert len(nyse_sessions("2026-07-03", "2026-07-03")) == 0
    assert len(nyse_sessions(date(2026, 7, 2), date(2026, 7, 6))) == 2


def test_nyse_holes():
    """nyse_holes names the sessions with no bars or an early end, not half days, holidays or one still trading"""

    def session(day: str, last: str) -> pd.DatetimeIndex:
        return pd.date_range(f"{day} 09:30", f"{day} {last}", freq="min", tz="America/New_York")

    # Thanksgiving week: Monday whole, Tuesday cut, Wednesday missing, Friday a half day, Monday in progress.
    stamps = session("2026-11-23", "15:59")
    for day, last in (("2026-11-24", "11:59"), ("2026-11-27", "12:59"), ("2026-11-30", "10:00")):
        stamps = stamps.append(session(day, last))
    stamps = stamps.tz_convert("Asia/Taipei")
    cut = ["2026-11-24 stops at 11:59 New York", "2026-11-25 has no bars"]
    assert list(nyse_holes(stamps, stamps[-1]).values()) == cut
    assert list(nyse_holes(stamps, stamps[-1] + pd.Timedelta(days=1)).values()) == [*cut, "2026-11-30 stops at 10:00 New York"]


def test_update_steps():
    """update_data rebuilds every registered pair, and names the bar files that have fallen behind"""
    assert {command[-1] for name, command in update_data.STEPS if name == "spread"} == set(PAIRS)
    said = io.StringIO()
    with temp_folder() as folder, swapped(paths, "BARS", folder), contextlib.redirect_stdout(said):
        write_csv(bars({"06-20 08:45": 1.0}), folder / "taifex" / "ccf1_1m.csv")
        write_csv(bars({"06-15 08:45": 1.0}), folder / "okx" / "fresh_enough.csv")
        write_csv(bars({"06-20 08:45": 1.0, "06-14 08:45": 1.0}), folder / "nyse" / "umc_1m.csv")
        update_data.report_stale_bars()
    assert said.getvalue() == "WARNING: nyse/umc_1m.csv ends 2026-06-14, 6 days behind the newest: run tv_bars.py\n"
