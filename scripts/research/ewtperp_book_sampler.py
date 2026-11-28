"""Sample the EWT ETF perpetual's books on every venue an automated strategy could use.

    python scripts/research/ewtperp_book_sampler.py [--interval 30] [--hours 0]

Every --interval seconds, all books are fetched in parallel and one row per
book is appended to data/raw/ewtperp_books/<Taipei date>.csv:

  binance      depth (price reference; the user cannot short there)
  mexc         contract depth (API depth, qty x 0.01 contract size)
  okx_api      books: what an API order without rpiTakerAccess can reach
  okx_rpi      books-rpi: ordinary + RPI levels, reachable by an API order
               with rpiTakerAccess=true
  bitget       merge-depth (API depth; Bitget's RPI is not reachable by API)
  bybit_api    orderbook: API-reachable
  bybit_rpi    rpi_orderbook: ordinary + RPI, reachable only from the app

Per row: best bid/ask, mid, buy/sell cost to mid for 135 and 270 EWT (one and
two TMF), depth within 10 / 25 bps (smaller side, USD), and the mid's offset
from Binance's mid fetched in the same round. --hours 0 runs until stopped.
Public endpoints only; no account, key or order is involved.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

OUT = paths.DATA / "raw" / "ewtperp_books"
SIZES = (135.0, 270.0)
FIELDS = ["ts", "venue", "fetch_ms", "error", "bid", "ask", "mid", "spread_bps", "vs_binance_bps",
          "buy135_bps", "sell135_bps", "buy270_bps", "sell270_bps", "depth10_usd", "depth25_usd", "levels"]


def get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def pairs(levels, qty_index: int = 1, scale: float = 1.0, extra_index: int | None = None):
    out = []
    for lv in levels:
        q = float(lv[qty_index]) + (float(lv[extra_index]) if extra_index is not None and len(lv) > extra_index else 0.0)
        if q > 0:
            out.append((float(lv[0]), q * scale))
    return out


def book_binance():
    d = get("https://fapi.binance.com/fapi/v1/depth?symbol=EWTUSDT&limit=100")
    return pairs(d["asks"]), pairs(d["bids"])


def book_mexc():
    d = get("https://contract.mexc.com/api/v1/contract/depth/EWT_USDT")["data"]
    return pairs(d["asks"], scale=0.01), pairs(d["bids"], scale=0.01)


def book_okx(path: str):
    d = get(f"https://www.okx.com/api/v5/market/{path}?instId=EWT-USDT-SWAP&sz=400")["data"][0]
    return pairs(d["asks"]), pairs(d["bids"])


def book_bitget():
    d = get("https://api.bitget.com/api/v2/mix/market/merge-depth?productType=USDT-FUTURES&symbol=EWTUSDT&limit=max")["data"]
    return pairs(d["asks"]), pairs(d["bids"])


def book_bybit_api():
    d = get("https://api.bybit.com/v5/market/orderbook?category=linear&symbol=EWTUSDT&limit=200")["result"]
    return pairs(d["a"]), pairs(d["b"])


def book_bybit_rpi():
    d = get("https://api.bybit.com/v5/market/rpi_orderbook?category=linear&symbol=EWTUSDT&limit=50")["result"]
    return pairs(d["a"], extra_index=2), pairs(d["b"], extra_index=2)


BOOKS = {
    "binance": book_binance, "mexc": book_mexc,
    "okx_api": lambda: book_okx("books"), "okx_rpi": lambda: book_okx("books-rpi"),
    "bitget": book_bitget, "bybit_api": book_bybit_api, "bybit_rpi": book_bybit_rpi,
}


def cost(book, mid: float, qty: float, sign: int) -> float | None:
    left, notional = qty, 0.0
    for p, q in book:
        take = min(left, q)
        notional += take * p
        left -= take
        if left <= 1e-9:
            return sign * (notional / qty / mid - 1) * 1e4
    return None


def depth(asks, bids, mid: float, bps: float) -> float:
    a = sum(p * q for p, q in asks if p <= mid * (1 + bps / 1e4))
    b = sum(p * q for p, q in bids if p >= mid * (1 - bps / 1e4))
    return min(a, b)


def measure(name: str) -> dict:
    t0 = time.time()
    row = {"venue": name}
    try:
        asks, bids = BOOKS[name]()
        asks, bids = sorted(asks), sorted(bids, reverse=True)
        if not asks or not bids:
            raise RuntimeError("empty side")
        bid, ask = bids[0][0], asks[0][0]
        mid = (bid + ask) / 2
        row.update(bid=bid, ask=ask, mid=mid, spread_bps=(ask - bid) / mid * 1e4,
                   depth10_usd=depth(asks, bids, mid, 10), depth25_usd=depth(asks, bids, mid, 25),
                   levels=min(len(asks), len(bids)))
        for q in SIZES:
            row[f"buy{q:.0f}_bps"] = cost(asks, mid, q, 1)
            row[f"sell{q:.0f}_bps"] = cost(bids, mid, q, -1)
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {str(e)[:80]}"
    row["fetch_ms"] = round((time.time() - t0) * 1000)
    return row


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--hours", type=float, default=0.0, help="0 = until stopped")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    stop_at = time.time() + args.hours * 3600 if args.hours else float("inf")
    rounds, last_note = 0, 0.0
    with cf.ThreadPoolExecutor(len(BOOKS)) as pool:
        while time.time() < stop_at:
            start = time.time()
            ts = pd.Timestamp.now(tz=TAIPEI_TZ)
            rows = list(pool.map(measure, BOOKS))
            ref = next((r.get("mid") for r in rows if r["venue"] == "binance"), None)
            path = OUT / f"{ts.strftime('%Y-%m-%d')}.csv"
            new = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                for r in rows:
                    r["ts"] = ts.strftime("%Y-%m-%d %H:%M:%S%z")
                    if ref and r.get("mid"):
                        r["vs_binance_bps"] = (r["mid"] / ref - 1) * 1e4
                    w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in FIELDS})
            rounds += 1
            if time.time() - last_note > 3600 or rounds == 1:
                last_note = time.time()
                brief = ", ".join(f"{r['venue']} {r.get('buy135_bps') or float('nan'):.1f}/{r.get('sell135_bps') or float('nan'):.1f}"
                                  if not r.get("error") else f"{r['venue']} ERR" for r in rows)
                print(f"{ts.strftime('%m-%d %H:%M:%S')} round {rounds}: 135 EWT buy/sell bps {brief}", flush=True)
            time.sleep(max(0.0, args.interval - (time.time() - start)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
