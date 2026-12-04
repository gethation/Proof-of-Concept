"""Gate.io TWUMC_USDT (the UMC perp linked to 2303.TW) rebuilt from its trades.

    python scripts/research/gate_twumc_bars.py

Gate lists a second UMC perp next to its ADR-linked UMC_USDT: TWUMC_USDT,
1 contract = 1 Taiwan share, listed 2026-11-05 06:00 Taipei. Gate serves only
the latest 10,000 one-minute candles (~7 days), which would cut the sample to
one week. Its public trade list (``/futures/usdt/trades`` with from/to) still
reaches back to trade id 1, so the 1-minute bars are rebuilt from trades:
open = the minute's first trade, close = its last, volume = shares.

Writes, with the conventions of umc_perp_bars.py (traded minutes in the raw
file; the engine bar file carries the last price flat at zero volume):

    data/raw/umc_perp/trades_gate_tw.csv.gz     every trade (id, time, size, price)
    data/raw/umc_perp/ohlcv_gate_tw_1m.csv      traded minutes
    data/raw/umc_perp/funding_gate_tw.csv
    data/bars/umc_perp/gate_twumc_1m.csv
    data/funding/gate_twumc.csv

A rerun merges into the stored trade file by id, so nothing already fetched
is lost.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import ccxt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import umc_perp_bars as B  # noqa: E402
from lib import paths  # noqa: E402

CONTRACT = "TWUMC_USDT"
SYMBOL = "TWUMC/USDT:USDT"
LISTED = pd.Timestamp("2026-11-04 21:00", tz="UTC")  # just before launch, 11-05 06:00 Taipei
RAW = B.T.RAW
TRADES = RAW / "trades_gate_tw.csv.gz"
STEP = 6 * 3600  # seconds per request window


def fetch_trades(ex: ccxt.gate, start: int, end: int) -> pd.DataFrame:
    """Every trade in [start, end), walking each window back when it is full."""
    rows: list[dict] = []
    lo = start
    while lo < end:
        hi = min(lo + STEP, end)
        to = hi
        while True:
            batch = ex.publicFuturesGetSettleTrades(
                {"settle": "usdt", "contract": CONTRACT, "from": lo, "to": to, "limit": 1000})
            rows.extend(batch)
            if len(batch) < 1000:
                break
            oldest = min(float(r["create_time"]) for r in batch)
            if int(oldest) <= lo:
                break
            to = int(oldest)  # the oldest second may be split; ids dedupe it
            time.sleep(0.2)
        lo = hi
        time.sleep(0.1)
    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame(columns=["id", "create_time", "size", "price"])
    d = d[["id", "create_time", "size", "price"]].astype({"id": "int64", "create_time": float,
                                                          "size": float, "price": float})
    return d.drop_duplicates("id")


def bars_from_trades(t: pd.DataFrame) -> pd.DataFrame:
    t = t.sort_values(["create_time", "id"])
    minute = (t["create_time"] // 60 * 60).astype("int64")
    g = t.assign(minute=minute, shares=t["size"].abs()).groupby("minute")
    out = pd.DataFrame({"open": g["price"].first(), "high": g["price"].max(), "low": g["price"].min(),
                        "close": g["price"].last(), "volume": g["shares"].sum()})
    out["volume_base"] = out["volume"]  # quanto_multiplier is 1: one contract is one share
    out.index = out.index * 1000
    out.index.name = "ts"
    out = out.reset_index()
    out["time_utc"] = pd.to_datetime(out["ts"], unit="ms", utc=True)
    return out


def main() -> None:
    ex = ccxt.gate({"timeout": 20000, "enableRateLimit": True})
    ex.load_markets()
    m = ex.market(SYMBOL)["info"]
    print(f"{CONTRACT}: quanto {m['quanto_multiplier']}, tick {m['order_price_round']}, "
          f"taker {float(m['taker_fee_rate']) * 1e4:.2f} bps, maker {float(m['maker_fee_rate']) * 1e4:.2f} bps, "
          f"launch {pd.Timestamp(int(m['launch_time']), unit='s', tz='UTC').tz_convert('Asia/Taipei')}")
    old = pd.read_csv(TRADES) if TRADES.exists() else None
    start = int(LISTED.timestamp()) if old is None else int(old["create_time"].max()) - 3600
    new = fetch_trades(ex, start, int(time.time()) + 60)
    t = new if old is None else pd.concat([old, new]).drop_duplicates("id")
    t = t.sort_values("id").reset_index(drop=True)
    t.to_csv(TRADES, index=False)
    ids = t["id"]
    print(f"{TRADES.name}: {len(t):,} trades, ids {ids.min()}..{ids.max()} "
          f"({ids.max() - ids.min() + 1 - len(t)} ids missing), "
          f"{pd.Timestamp(t['create_time'].min(), unit='s', tz='UTC')} -> "
          f"{pd.Timestamp(t['create_time'].max(), unit='s', tz='UTC')}")

    raw = bars_from_trades(t)
    raw.to_csv(RAW / "ohlcv_gate_tw_1m.csv", index=False)
    B.write_bars(B.composite(("gate_tw",)), B.OUT_BARS / "gate_twumc_1m.csv", CONTRACT)

    fh = ex.fetch_funding_rate_history(SYMBOL, since=int(LISTED.timestamp() * 1000), limit=1000)
    f = pd.DataFrame([{"ts": r["timestamp"], "rate": r["fundingRate"]} for r in fh])
    f.to_csv(RAW / "funding_gate_tw.csv", index=False)
    out = pd.DataFrame({"timestamp": pd.to_datetime(f["ts"], unit="ms", utc=True), "funding_rate": f["rate"]})
    path = paths.FUNDING / "gate_twumc.csv"
    out.to_csv(path, index=False)
    r = out["funding_rate"] * 1e4
    print(f"{path.name}: {len(out)} settlements {out['timestamp'].iloc[0]} -> {out['timestamp'].iloc[-1]}, "
          f"mean {r.mean():+.2f} bps, {int((r != 0).sum())} non-zero, min {r.min():+.2f}, max {r.max():+.2f}")


if __name__ == "__main__":
    main()
