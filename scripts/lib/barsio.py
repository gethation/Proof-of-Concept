"""Reading and writing bar files.

The read side enforces the invariants every downstream stage assumes: Taipei
timestamps, unique, sorted, numeric OHLCV. The write side owns the append-merge
that keeps history alive: every feed behind the downloaders serves a bounded
window, so writing a fetch straight out would silently truncate the archive to
whatever the source still happens to carry.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from lib.timeutil import format_taipei, read_taipei

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def read_ohlcv(path: Path, label: str) -> pd.DataFrame:
    """Load an OHLCV CSV as a Taipei-timestamped frame of the standard columns.

    Extra columns (``symbol`` and friends) are dropped; nothing downstream
    reads them.
    """
    if not path.exists():
        raise FileNotFoundError(f"{label} CSV does not exist: {path}")
    frame = pd.read_csv(path)
    missing = set(OHLCV_COLUMNS).difference(frame.columns)
    if missing:
        raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["timestamp"] = read_taipei(frame["timestamp"])
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[["open", "close"]].isna().any().any():
        raise RuntimeError(f"{label} has invalid open/close values")
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    if timestamps.has_duplicates:
        raise RuntimeError(f"{label} has duplicate timestamps")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    return frame[OHLCV_COLUMNS]


def normalize_ohlcv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce a freshly fetched frame to sorted, de-duplicated standard columns."""
    output = frame.loc[:, OHLCV_COLUMNS].copy()
    output = output.drop_duplicates(subset=["timestamp"], keep="last")
    return output.sort_values("timestamp").reset_index(drop=True)


def merge_with_existing(output: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Fold a freshly fetched frame into whatever is already on disk.

    Rows outside the fetched span are kept; inside it the fresh rows win, so a
    re-fetch still repairs a partial capture. Timestamps are compared as the
    formatted strings both sides were written with, and sorted by parsed time
    rather than lexically so a tz-offset change cannot reorder the file.
    """
    if not output_path.exists():
        return output
    existing = pd.read_csv(output_path)
    if list(existing.columns) != list(output.columns):
        raise RuntimeError(
            f"{output_path} has columns {list(existing.columns)}, fetch produced "
            f"{list(output.columns)}; refusing to merge mismatched schemas"
        )
    combined = pd.concat([existing, output], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp"], keep="last")
    order = read_taipei(combined["timestamp"], format="mixed")
    combined = combined.iloc[order.argsort().to_numpy()].reset_index(drop=True)
    kept = len(combined) - len(output)
    print(
        f"  merged with {len(existing):,} existing rows: "
        f"{len(combined):,} total, {kept:,} kept from disk"
    )
    return combined


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a file whole or not at all: most of these are the only copy.

    A write that dies leaves the old file as it was, and what it had written in
    a .tmp beside it, which the next write replaces.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    frame.to_csv(partial, index=False)
    os.replace(partial, path)


def write_bars_csv(
    frame: pd.DataFrame, output_path: Path, symbol: str, *, merge: bool = True
) -> pd.DataFrame:
    """Write a bar file with a symbol column, returning what landed on disk.

    The return value is the merged frame, not the fetched one -- callers that
    summarise the result have to report the file's contents, or the log claims
    a row count the file does not have.
    """
    output = frame.copy()
    output.insert(1, "symbol", symbol)
    output["timestamp"] = format_taipei(output["timestamp"])
    if merge:
        output = merge_with_existing(output, output_path)
    write_csv(output, output_path)
    return output


def write_frame_csv(frame: pd.DataFrame, output_path: Path) -> None:
    """Write a frame with its timestamps formatted and no merge step."""
    output = frame.copy()
    output["timestamp"] = format_taipei(output["timestamp"])
    write_csv(output, output_path)
