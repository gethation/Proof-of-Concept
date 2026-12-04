"""SRF/NYF/TX/QFF/CDF 1m bars per contract month, both sessions, from cached TAIFEX tick zips.

Stage-0 builder for docs/srf_basket_plan.md. Every monthly contract is kept
(the analysis picks the contract per trade date, so the expiry day can use
the next month for its whole trade date). Outright trades only: calendar-
spread legs are derived prices. Zip D holds D's night session (D-1 17:25 ..
D 05:00) and D's day session; both are labelled trade date D.

Usage:
    python scripts/research/srf_basket_bars.py --raw-dir <dir with Daily_*.zip>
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

PRODUCTS = ("TX", "SRF", "NYF", "QFF", "CDF")
ZIP_RE = re.compile(r"Daily_(\d{4})_(\d{2})_(\d{2})\.zip$")
OUT = paths.TAIFEX / "srf_basket_1m_bycontract.csv.gz"
CHECK_OUT = paths.RUNS / "study_srf_basket" / "zip_check.csv"


def one_zip(path_text: str) -> tuple[pd.DataFrame, dict]:
    path = Path(path_text)
    y, m, d = ZIP_RE.search(path.name).groups()
    trade_date = f"{y}{m}{d}"
    frame = read_csv_from_zip(path)
    product = frame["Product Code"].str.strip()
    month = frame["Contract Month(Week)"].str.strip()
    date_text = frame["Date"].str.strip()
    time_text = frame["Time of Trades"].str.strip().str.zfill(6)
    check = {"trade_date": f"{y}-{m}-{d}", "rows": len(frame),
             "rows_on_trade_date": int(date_text.eq(trade_date).sum())}
    keep = product.isin(PRODUCTS) & month.str.fullmatch(r"\d{6}")
    day = date_text.eq(trade_date) & time_text.between("084500", "134500")
    data = pd.DataFrame({
        "product": product[keep],
        "contract_month": month[keep],
        "session": day[keep].map({True: "day", False: "night"}),
        "timestamp": pd.to_datetime(date_text[keep] + time_text[keep], format="%Y%m%d%H%M%S"),
        "price": pd.to_numeric(frame.loc[keep, "Trade Price"].str.strip(), errors="raise"),
        "volume": pd.to_numeric(frame.loc[keep, "Volume(Buy+Sell)"].str.strip(), errors="raise") / 2,
        "order": range(int(keep.sum())),
    })
    for p in PRODUCTS:
        for s in ("day", "night"):
            check[f"{p}_{s}"] = int(((data["product"] == p) & (data["session"] == s)).sum())
    if data.empty:
        return pd.DataFrame(), check
    data = data.sort_values(["timestamp", "order"], kind="mergesort")
    data["minute"] = data["timestamp"].dt.floor("min")
    bars = (
        data.groupby(["product", "contract_month", "session", "minute"], sort=True)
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
            if i % 50 == 0:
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
    thin = check[(check["rows_on_trade_date"] == 0) | (check["TX_day"] < 1000) | (check["TX_night"] < 1000)]
    print(f"wrote {len(bars):,} bars to {args.out}")
    print(f"zips with a missing or thin TX session (partial-zip trap, holiday): {len(thin)}")
    if not thin.empty:
        print(thin[["trade_date", "rows_on_trade_date", "TX_day", "TX_night", "SRF_night"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
