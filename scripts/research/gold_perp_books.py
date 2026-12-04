"""Sample PAXG/XAUT perp order books to measure what a taker fill really costs.

    python scripts/research/gold_perp_books.py --hours 24 --every 30

Bars say where the last trade printed; they say nothing about the book a taker
crosses. Fees are only part of a fill's cost: the other part is half the
bid-ask spread plus the walk through the levels for the leg's size. This
samples both legs on every venue at a fixed interval and records, per
snapshot and side, the VWAP slippage from mid for several notionals. The
backtest's per-side crossing charge (``displacement``) is read from this file,
never assumed.

One row per venue/leg/snapshot to data/raw/gold_perp/books.csv (append):
    ts_utc, venue, leg, bid, ask, mid, spread_bps,
    buy_<N>k_bps, sell_<N>k_bps  (VWAP vs mid, positive = cost; NaN = book
    too thin within the levels fetched)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402

LEGS = {"paxg": "PAXG/USDT:USDT", "xaut": "XAUT/USDT:USDT"}
VENUES = {"binance": 100, "bybit": 200, "bitget": 100, "mexc": 100}  # depth levels
SIZES_K = (10, 50, 100, 250)
OUT = paths.RAW / "gold_perp" / "books.csv"
FIELDS = ["ts_utc", "venue", "leg", "bid", "ask", "mid", "spread_bps"] + [
    f"{side}_{k}k_bps" for k in SIZES_K for side in ("buy", "sell")
]


def walk(levels: list, notional: float, contract_size: float, mid: float) -> float:
    """VWAP slippage (bps vs mid) to fill ``notional`` USD, NaN if too thin."""
    left, cost_qty, cost_usd = notional, 0.0, 0.0
    for price, amount, *_ in levels:
        usd = price * amount * contract_size
        take = min(usd, left)
        cost_usd += take
        cost_qty += take / price
        left -= take
        if left <= 1e-9:
            vwap = cost_usd / cost_qty
            return abs(vwap / mid - 1) * 1e4
    return float("nan")


def snapshot(ex: ccxt.Exchange, venue: str) -> list[dict]:
    rows = []
    for leg, symbol in LEGS.items():
        try:
            book = ex.fetch_order_book(symbol, VENUES[venue])
        except Exception as exc:  # noqa: BLE001 - sampler keeps going
            print(f"{venue} {leg}: {type(exc).__name__} {str(exc)[:80]}", flush=True)
            continue
        if not book["bids"] or not book["asks"]:
            continue
        bid, ask = book["bids"][0][0], book["asks"][0][0]
        mid = (bid + ask) / 2
        cs = ex.markets[symbol].get("contractSize") or 1.0
        row = {
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "venue": venue,
            "leg": leg,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread_bps": round((ask - bid) / mid * 1e4, 4),
        }
        for k in SIZES_K:
            row[f"buy_{k}k_bps"] = round(walk(book["asks"], k * 1e3, cs, mid), 4)
            row[f"sell_{k}k_bps"] = round(walk(book["bids"], k * 1e3, cs, mid), 4)
        rows.append(row)
    return rows


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--every", type=float, default=30.0, help="seconds between snapshots")
    args = parser.parse_args(argv)

    exchanges = {}
    for venue in VENUES:
        ex = getattr(ccxt, venue)({"enableRateLimit": True, "timeout": 15_000})
        ex.load_markets()
        exchanges[venue] = ex
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    deadline = time.time() + args.hours * 3600
    n = 0
    with OUT.open("a", newline="") as fh, cf.ThreadPoolExecutor(len(VENUES)) as pool:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        while time.time() < deadline:
            t0 = time.time()
            for rows in pool.map(lambda v: snapshot(exchanges[v], v), VENUES):
                writer.writerows(rows)
            fh.flush()
            n += 1
            if n % 60 == 0:
                print(f"{datetime.now(timezone.utc):%H:%M:%S}Z {n} snapshots", flush=True)
            time.sleep(max(0.0, args.every - (time.time() - t0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
