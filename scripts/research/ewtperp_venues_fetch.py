"""Download every venue's EWT (iShares MSCI Taiwan) perpetual: 1m klines and funding.

    python scripts/research/ewtperp_venues_fetch.py [--only okx,bybit]

Venues are the ones a ccxt scan found listing an EWT swap priced like the ETF
(~86 USD on 2026-11-28, not Energy Web Token), plus Hyperliquid's HIP-3
market xyz:EWT. Each venue's history reaches as far back as its API serves;
the coverage actually obtained is printed and lands in the files. Volume is
written as the venue reports it plus `contract_size`, so notional is
volume x contract_size x price.

Out: data/bars/ewtperp/<venue>_1m.csv, data/funding/ewtperp/<venue>.csv.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
import urllib.request
from pathlib import Path

import ccxt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

BARS = paths.BARS / "ewtperp"
FUND = paths.FUNDING / "ewtperp"
SINCE_MS = 1780243200000  # 2026-06-01 00:00 Taipei; Binance listed 06-01 21:50
VENUES = {
    "binanceusdm": "EWT/USDT:USDT", "bybit": "EWT/USDT:USDT", "okx": "EWT/USDT:USDT",
    "bitget": "EWT/USDT:USDT", "mexc": "EWT/USDT:USDT", "gate": "EWT/USDT:USDT",
    "htx": "EWT/USDT:USDT", "phemex": "EWT/USDT:USDT", "lbank": "EWT/USDT:USDT",
    "xt": "EWT/USDT:USDT", "woo": "EWT/USDT:USDT", "toobit": "EWT/USDT:USDT",
    "deepcoin": "EWT/USDT:USDT", "bitrue": "EWT/USDT:USDT", "cryptocom": "EWT/USD:USD",
    "weex": "EWT/USDT:USDT",
}


def to_frame(rows: list, contract_size: float) -> pd.DataFrame:
    f = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close", "volume"]).drop_duplicates("ms")
    f = f.sort_values("ms")
    f["timestamp"] = pd.to_datetime(f["ms"], unit="ms", utc=True).dt.tz_convert(TAIPEI_TZ)
    f = f[f["timestamp"] < pd.Timestamp.now(tz=TAIPEI_TZ).floor("min")]
    f["contract_size"] = contract_size
    return f[["timestamp", "open", "high", "low", "close", "volume", "contract_size"]]


def fetch_ccxt(name: str, symbol: str) -> str:
    ex = getattr(ccxt, name)({"timeout": 30000, "enableRateLimit": True})
    ex.load_markets()
    m = ex.market(symbol)
    cs = float(m.get("contractSize") or 1.0)
    rows, since, stalls = [], SINCE_MS, 0
    now = ex.milliseconds()
    while since < now - 60_000:
        try:
            batch = ex.fetch_ohlcv(symbol, "1m", since=since, limit=1000)
        except Exception as e:  # noqa: BLE001
            stalls += 1
            if stalls > 5:
                print(f"  {name}: giving up at {pd.Timestamp(since, unit='ms', tz='UTC')} ({type(e).__name__}: {str(e)[:80]})", flush=True)
                break
            time.sleep(2)
            continue
        batch = [b for b in batch if b[0] >= since]
        if not batch:
            # some venues serve nothing before their listing: jump a day forward
            since += 86_400_000
            stalls += 1
            if stalls > 200:
                break
            continue
        stalls = 0
        rows += batch
        since = batch[-1][0] + 60_000
    f = to_frame(rows, cs)
    BARS.mkdir(parents=True, exist_ok=True)
    f.assign(timestamp=f["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S+08:00")).to_csv(BARS / f"{name}_1m.csv", index=False)
    fund_note = funding_ccxt(ex, name, symbol)
    span = f"{f['timestamp'].iloc[0]} .. {f['timestamp'].iloc[-1]}" if len(f) else "none"
    return f"{name}: {len(f):,} bars {span}; contract size {cs:g}; funding {fund_note}"


def funding_ccxt(ex, name: str, symbol: str) -> str:
    if not ex.has.get("fetchFundingRateHistory"):
        return "not offered"
    rows, since = [], SINCE_MS
    for _ in range(200):
        try:
            batch = ex.fetch_funding_rate_history(symbol, since=since, limit=100)
        except Exception as e:  # noqa: BLE001
            if rows:
                break
            return f"error {type(e).__name__}"
        batch = [b for b in batch if b["timestamp"] and b["timestamp"] >= since]
        if not batch:
            break
        rows += batch
        since = batch[-1]["timestamp"] + 1
    if not rows:
        return "none served"
    f = pd.DataFrame({"ms": [r["timestamp"] for r in rows], "funding_rate": [r["fundingRate"] for r in rows]})
    f = f.drop_duplicates("ms").sort_values("ms")
    f["timestamp"] = pd.to_datetime(f["ms"], unit="ms", utc=True).dt.tz_convert(TAIPEI_TZ).dt.strftime("%Y-%m-%d %H:%M:%S+08:00")
    FUND.mkdir(parents=True, exist_ok=True)
    f[["timestamp", "funding_rate"]].to_csv(FUND / f"{name}.csv", index=False)
    return f"{len(f)} settlements from {f['timestamp'].iloc[0]}, sum {f['funding_rate'].sum() * 1e4:.1f} bps"


def hl_post(body: dict):
    req = urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fetch_hyperliquid() -> str:
    now = int(time.time() * 1000)
    rows, start = [], SINCE_MS
    while start < now - 60_000:
        c = hl_post({"type": "candleSnapshot", "req": {"coin": "xyz:EWT", "interval": "1m", "startTime": start, "endTime": now}})
        if not c:
            break
        rows += [[x["t"], float(x["o"]), float(x["h"]), float(x["l"]), float(x["c"]), float(x["v"])] for x in c]
        nxt = c[-1]["t"] + 60_000
        if nxt <= start:
            break
        start = nxt
        time.sleep(0.3)
    f = to_frame(rows, 1.0)
    f.assign(timestamp=f["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S+08:00")).to_csv(BARS / "hyperliquid_1m.csv", index=False)
    fr, start = [], SINCE_MS
    while True:
        d = hl_post({"type": "fundingHistory", "coin": "xyz:EWT", "startTime": start})
        if not d:
            break
        fr += d
        start = d[-1]["time"] + 1
        if len(d) < 500:
            break
    if fr:
        g = pd.DataFrame({"ms": [x["time"] for x in fr], "funding_rate": [float(x["fundingRate"]) for x in fr]}).drop_duplicates("ms")
        g["timestamp"] = pd.to_datetime(g["ms"], unit="ms", utc=True).dt.tz_convert(TAIPEI_TZ).dt.strftime("%Y-%m-%d %H:%M:%S+08:00")
        g[["timestamp", "funding_rate"]].to_csv(FUND / "hyperliquid.csv", index=False)
    span = f"{f['timestamp'].iloc[0]} .. {f['timestamp'].iloc[-1]}" if len(f) else "none"
    return f"hyperliquid: {len(f):,} bars {span}; funding {len(fr)} settlements (hourly), sum {sum(float(x['fundingRate']) for x in fr) * 1e4:.1f} bps"


def main(argv: list[str]) -> int:
    only = None
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1].split(","))
    BARS.mkdir(parents=True, exist_ok=True)
    FUND.mkdir(parents=True, exist_ok=True)
    jobs = {n: s for n, s in VENUES.items() if not only or n in only}
    with cf.ThreadPoolExecutor(len(jobs) + 1) as pool:
        futs = {pool.submit(fetch_ccxt, n, s): n for n, s in jobs.items()}
        if not only or "hyperliquid" in only:
            futs[pool.submit(fetch_hyperliquid)] = "hyperliquid"
        for fu in cf.as_completed(futs):
            try:
                print(fu.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{futs[fu]}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
