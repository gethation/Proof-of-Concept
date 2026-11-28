"""TX and MTX day-session 1m bars per contract month, from cached TAIFEX tick zips.

Stage-0 builder for docs/tx_close_flow_plan.md. Unlike ingest/taifex_ticks.py it
keeps every monthly contract (front and deferred) instead of rolling to one
continuous series, because on a contract's last trading day the front month
stops at 13:30 and the close-window study needs the next month through 13:45.
Outright trades only: calendar-spread legs are derived prices and are dropped.

Usage:
    python scripts/research/tx_close_flow_bars.py --raw-dir <dir with Daily_*.zip>
"""

from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest.taifex_ticks import read_csv_from_zip  # noqa: E402
from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

PRODUCTS = ("TX", "MTX")
ZIP_RE = re.compile(r"Daily_(\d{4})_(\d{2})_(\d{2})\.zip$")
OUT = paths.TAIFEX / "tx_mtx_day_1m_bycontract.csv"
CHECK_OUT = paths.RUNS / "study_tx_close_flow" / "zip_check.csv"


def one_zip(path_text: str) -> tuple[pd.DataFrame, dict]:
    path = Path(path_text)
    y, m, d = ZIP_RE.search(path.name).groups()
    trade_date = f"{y}{m}{d}"
    frame = read_csv_from_zip(path)
    frame = frame[["Date", "Product Code", "Contract Month(Week)", "Time of Trades",
                   "Trade Price", "Volume(Buy+Sell)"]]
    product = frame["Product Code"].str.strip()
    date_text = frame["Date"].str.strip()
    check = {
        "trade_date": f"{y}-{m}-{d}",
        "rows": len(frame),
        "rows_on_trade_date": int(date_text.eq(trade_date).sum()),
    }
    month = frame["Contract Month(Week)"].str.strip()
    time_text = frame["Time of Trades"].str.strip().str.zfill(6)
    keep = (
        product.isin(PRODUCTS)
        & month.str.fullmatch(r"\d{6}")
        & date_text.eq(trade_date)
        & time_text.between("084500", "134500")
    )
    data = pd.DataFrame({
        "product": product[keep],
        "contract_month": month[keep],
        "timestamp": pd.to_datetime(trade_date + time_text[keep], format="%Y%m%d%H%M%S"),
        "price": pd.to_numeric(frame.loc[keep, "Trade Price"].str.strip(), errors="raise"),
        "volume": pd.to_numeric(frame.loc[keep, "Volume(Buy+Sell)"].str.strip(), errors="raise") / 2,
        "order": range(int(keep.sum())),
    })
    check["tx_day_trades"] = int(data["product"].eq("TX").sum())
    check["mtx_day_trades"] = int(data["product"].eq("MTX").sum())
    if data.empty:
        return pd.DataFrame(), check
    data = data.sort_values(["timestamp", "order"], kind="mergesort")
    data["minute"] = data["timestamp"].dt.floor("min")
    bars = (
        data.groupby(["product", "contract_month", "minute"], sort=True)
        .agg(open=("price", "first"), high=("price", "max"), low=("price", "min"),
             close=("price", "last"), volume=("volume", "sum"), trade_count=("price", "size"))
        .reset_index()
        .rename(columns={"minute": "timestamp"})
    )
    bars.insert(0, "trade_date", check["trade_date"])
    return bars, check


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=paths.TAIFEX_RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    zips = sorted(p for p in args.raw_dir.glob("Daily_*.zip") if ZIP_RE.search(p.name))
    if not zips:
        raise SystemExit(f"no Daily_*.zip under {args.raw_dir}")
    print(f"{len(zips)} zips {zips[0].name} .. {zips[-1].name}", flush=True)

    parts, checks = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (bars, check) in enumerate(pool.map(one_zip, [str(p) for p in zips]), 1):
            parts.append(bars)
            checks.append(check)
            if i % 25 == 0:
                print(f"  {i}/{len(zips)}", flush=True)

    bars = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    bars["timestamp"] = bars["timestamp"].dt.tz_localize(TAIPEI_TZ)
    if (bars["volume"] % 1 == 0).all():
        bars["volume"] = bars["volume"].astype("int64")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(args.out, index=False)

    check = pd.DataFrame(checks)
    CHECK_OUT.parent.mkdir(parents=True, exist_ok=True)
    check.to_csv(CHECK_OUT, index=False)
    partial = check[(check["rows_on_trade_date"] == 0) | (check["tx_day_trades"] < 1000)]
    print(f"wrote {len(bars):,} bars to {args.out}")
    print(f"zips with no day-session TX (partial-zip trap or holiday file): {len(partial)}")
    if not partial.empty:
        print(partial.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
