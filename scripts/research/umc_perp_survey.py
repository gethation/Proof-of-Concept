"""Collect market-quality data for every UMC perpetual we can reach.

    python scripts/research/umc_perp_survey.py snapshot              # one pass
    python scripts/research/umc_perp_survey.py snapshot --every 300 --hours 30
    python scripts/research/umc_perp_survey.py history                # 1m bars + funding

The question is feasibility, not a backtest: can a UMC perp stand in for the
NYSE ADR as ccf_umc's overseas leg? That turns on fees, book width, depth at
our size and how much actually trades -- all of which a few days of public
data answers, and none of which the contracts' short histories (listed
2026-09-24 .. 2026-10-14) could answer from bars alone.

Two families were found on 2026-10-26, and they are different instruments:

* ADR-linked (~18.7 USDT, one unit = one NYSE ADR = 5 shares): bybit, gate,
  htx, bingx, hyperliquid xyz. Zoomex returns bybit's ticker to the digit
  (same last, OI and turnover), so it is snapshotted to confirm it shares the
  book rather than counted as a venue.
* Taiwan-share-linked (~3.8 USDT, one unit = one 2303.TW share): mexc, weex,
  bitget TWUMC. These carry no ADR premium at all.

Added 2026-10-29 for the futures-vs-perp basis study (docs/tw_perp_basis.md):
the two ASE perps linked to the Taiwan share 3711 (~21.5 USDT, one unit = one
share), bitget TWASX and weex ASE. Every other ASE perp found (bingx, bitget
ASX, mexc ASXSTOCK, htx, weex ASX, gate; ~43 USDT) tracks the ASX ADR.

Snapshots append to ``data/raw/umc_perp/<prefix>_<UTC date>.jsonl.gz`` (prefix
``snapshots`` by default), one JSON object per venue per pass. Order-book sizes are stored in BASE units
(contracts times contract size), so the analysis never needs the venue's
contract conventions.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import ccxt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "data" / "raw" / "umc_perp"
UA = {"User-Agent": "Mozilla/5.0"}


@dataclass(frozen=True)
class Venue:
    key: str
    exchange: str  # ccxt id, or "zoomex" (fetched directly)
    symbol: str
    underlying: str  # "adr" (1 unit = 1 ADR) | "tw" (1 unit = 1 Taiwan share)
    book_limit: int | None  # levels per side to request; None = venue default


VENUES: tuple[Venue, ...] = (
    Venue("bybit", "bybit", "UMC/USDT:USDT", "adr", 500),
    Venue("zoomex", "zoomex", "UMCUSDT", "adr", 200),
    Venue("gate", "gate", "UMC/USDT:USDT", "adr", 100),
    Venue("htx", "htx", "UMC/USDT:USDT", "adr", 150),
    Venue("bingx", "bingx", "NCSKUMC2USD/USDT:USDT", "adr", 1000),
    Venue("hyperliquid", "hyperliquid", "XYZ-UMC/USDC:USDC", "adr", None),
    # found 2026-11-22 (not listed at the 10-26 survey): okx listed 11-02
    Venue("okx", "okx", "UMC/USDT:USDT", "adr", 400),
    Venue("xt", "xt", "UMC/USDT:USDT", "adr", 200),
    Venue("lbank", "lbank", "UMC/USDT:USDT", "adr", 100),
    Venue("gate_tw", "gate", "TWUMC/USDT:USDT", "tw", 100),
    Venue("mexc", "mexc", "UMCSTOCK/USDT:USDT", "tw", 1000),
    Venue("weex", "weex", "UMC/USDT:USDT", "tw", 200),
    Venue("bitget", "bitget", "TWUMC/USDT:USDT", "tw", 100),
    # ASE Technology, linked to 3711 (not the ASX ADR)
    Venue("bitget_ase", "bitget", "TWASX/USDT:USDT", "tw", 100),
    Venue("weex_ase", "weex", "ASE/USDT:USDT", "tw", 200),
    # TSMC, linked to 2330 (bitget's TSMUSDT is the ADR); listed 2026-10-18
    Venue("bitget_tsm", "bitget", "TWTSM/USDT:USDT", "tw", 100),
)


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    return json.loads(urllib.request.urlopen(req, timeout=25).read())


_EXCHANGES: dict[str, ccxt.Exchange] = {}


def exchange(eid: str) -> ccxt.Exchange:
    if eid not in _EXCHANGES:
        ex = getattr(ccxt, eid)({"timeout": 20000, "enableRateLimit": True})
        if eid == "hyperliquid":
            # HIP-3 builder markets (trade.xyz's "xyz" dex) are not loaded by default
            ex.options["fetchMarkets"] = {"types": ["swap", "hip3"]}
        ex.load_markets()
        _EXCHANGES[eid] = ex
    return _EXCHANGES[eid]


def _zoomex_snapshot(v: Venue) -> dict:
    base = "https://openapi.zoomex.com/cloud/trade/v3/market"
    t = _get_json(f"{base}/tickers?category=linear&symbol={v.symbol}")["result"]["list"][0]
    b = _get_json(f"{base}/orderbook?category=linear&symbol={v.symbol}&limit={v.book_limit}")["result"]
    return {
        "last": float(t["lastPrice"]), "mark": float(t["markPrice"]),
        "index": float(t["indexPrice"]), "funding_rate": float(t["fundingRate"]),
        "open_interest_base": float(t["openInterest"]),
        "turnover_24h_quote": float(t["turnover24h"]),
        "bids": [[float(p), float(q)] for p, q in b["b"]],
        "asks": [[float(p), float(q)] for p, q in b["a"]],
        "book_ts": int(b["ts"]),
        "trades": [],
    }


def _ccxt_snapshot(v: Venue) -> dict:
    ex = exchange(v.exchange)
    m = ex.market(v.symbol)
    cs = float(m.get("contractSize") or 1.0)
    # ccxt reports swap book sizes in contracts on some venues (gate, htx,
    # mexc) and in base units on others; multiplying by contractSize is right
    # for both because contractSize is 1 wherever sizes are already base.
    ob = ex.fetch_order_book(v.symbol, v.book_limit) if v.book_limit else ex.fetch_order_book(v.symbol)
    t = ex.fetch_ticker(v.symbol)
    rec = {
        "last": t.get("last"), "mark": t.get("markPrice"), "index": t.get("indexPrice"),
        "ticker_info": t.get("info"),
        "bids": [[float(p), float(q) * cs] for p, q, *_ in ob["bids"]],
        "asks": [[float(p), float(q) * cs] for p, q, *_ in ob["asks"]],
        "book_ts": ob.get("timestamp"),
        "contract_size": cs,
    }
    try:
        fr = ex.fetch_funding_rate(v.symbol)
        rec["funding_rate"] = fr.get("fundingRate")
        rec["mark"] = rec["mark"] or fr.get("markPrice")
        rec["index"] = rec["index"] or fr.get("indexPrice")
    except Exception as exc:  # noqa: BLE001
        rec["funding_rate_err"] = str(exc)[:120]
    try:
        trades = ex.fetch_trades(v.symbol, limit=100)
        rec["trades"] = [[tr["timestamp"], tr["side"], float(tr["price"]), float(tr["amount"]) * cs]
                         for tr in trades]
    except Exception as exc:  # noqa: BLE001
        rec["trades_err"] = str(exc)[:120]
    return rec


def snapshot_once(only: list[str] | None = None) -> list[dict]:
    out = []
    for v in VENUES:
        if only and v.key not in only:
            continue
        t0 = time.time()
        rec = {"venue": v.key, "symbol": v.symbol, "underlying": v.underlying,
               "ts": int(t0 * 1000)}
        try:
            rec.update(_zoomex_snapshot(v) if v.exchange == "zoomex" else _ccxt_snapshot(v))
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        rec["latency_ms"] = int((time.time() - t0) * 1000)
        out.append(rec)
    return out


def write(records: list[dict], prefix: str = "snapshots") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    day = pd.Timestamp.utcnow().strftime("%Y%m%d")
    path = OUT_DIR / f"{prefix}_{day}.jsonl.gz"
    with gzip.open(path, "at", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, default=str) + "\n")
    return path


def cmd_snapshot(args: argparse.Namespace) -> None:
    end = time.time() + args.hours * 3600
    while True:
        start = time.time()
        recs = snapshot_once(args.only)
        path = write(recs, args.prefix)
        ok = sum("error" not in r for r in recs)
        print(f"{pd.Timestamp.utcnow():%Y-%m-%d %H:%M:%S}Z {ok}/{len(recs)} venues -> {path.name}",
              flush=True)
        for r in recs:
            if "error" in r:
                print(f"   {r['venue']}: {r['error']}", flush=True)
        if not args.every or time.time() >= end:
            break
        time.sleep(max(1.0, args.every - (time.time() - start)))


# --- history -----------------------------------------------------------------

# Venues whose own cursor ignores ``since`` or caps history; ccxt's built-in
# pagination walks them. gate, weex and bitget serve only ~7 days of 1m bars
# (gate refuses a ``since`` older than 10,000 minutes outright).
PAGINATE = {"weex", "bitget", "gate"}
RECENT_ONLY_MINUTES = {"gate": 9_990}


def fetch_ohlcv_all(v: Venue, since_ms: int) -> pd.DataFrame:
    ex = exchange(v.exchange)
    cs = float(ex.market(v.symbol).get("contractSize") or 1.0)
    rows: list[list] = []
    cursor = since_ms
    now = ex.milliseconds()
    if v.exchange in RECENT_ONLY_MINUTES:
        cursor = max(cursor, now - RECENT_ONLY_MINUTES[v.exchange] * 60_000)
    if v.exchange in PAGINATE:
        rows = ex.fetch_ohlcv(v.symbol, "1m", since=cursor,
                              params={"paginate": True, "paginationCalls": 300})
        cursor = now
    while cursor < now:
        batch = ex.fetch_ohlcv(v.symbol, "1m", since=cursor, limit=1000)
        if not batch:
            # some venues return nothing for a window before listing; step forward
            cursor += 1000 * 60_000
            continue
        rows.extend(batch)
        nxt = batch[-1][0] + 60_000
        if nxt <= cursor:
            break
        cursor = nxt
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts")
    df["volume_base"] = df["volume"] * cs
    df["time_utc"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df


def _zoomex_ohlcv(v: Venue, since_ms: int) -> pd.DataFrame:
    base = "https://openapi.zoomex.com/cloud/trade/v3/market/kline"
    rows: list[list] = []
    end = int(time.time() * 1000)
    while end > since_ms:
        res = _get_json(f"{base}?category=linear&symbol={v.symbol}&interval=1&end={end}&limit=1000")
        lst = res["result"]["list"]
        if not lst:
            break
        rows.extend(lst)
        oldest = int(lst[-1][0])
        if oldest >= end:
            break
        end = oldest - 60_000
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    df = df.astype(float).astype({"ts": "int64"}).drop_duplicates("ts").sort_values("ts")
    df["volume_base"] = df["volume"]
    df["time_utc"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df


def _htx_ohlcv(v: Venue, since_ms: int) -> pd.DataFrame:
    # ccxt's htx cursor ignores ``since`` and returns the latest 1,000 bars;
    # the venue's own endpoint takes from/to (seconds) and up to 2,000 rows.
    base = "https://api.hbdm.com/linear-swap-ex/market/history/kline"
    rows: list[dict] = []
    frm = since_ms // 1000
    now = int(time.time())
    while frm < now:
        to = min(frm + 1990 * 60, now)
        res = _get_json(f"{base}?contract_code=UMC-USDT&period=1min&from={frm}&to={to}")
        rows.extend(res.get("data") or [])
        frm = to + 60
        time.sleep(0.2)
    df = pd.DataFrame(rows).rename(columns={"id": "ts", "vol": "volume"})
    df["ts"] = df["ts"].astype("int64") * 1000
    df = df.drop_duplicates("ts").sort_values("ts")
    df["volume_base"] = df["amount"]  # HTX ``amount`` is in base units, ``vol`` in contracts
    df["time_utc"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df[["ts", "open", "high", "low", "close", "volume", "volume_base", "trade_turnover",
               "count", "time_utc"]]


def _merge(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    """Write ``new`` over ``path`` keeping every older row: most venues serve
    only days of history, so a rerun must never drop what an earlier one got."""
    if path.exists() and len(new):
        old = pd.read_csv(path)
        new = pd.concat([old[~old["ts"].isin(new["ts"])], new], ignore_index=True)
    elif path.exists():
        new = pd.read_csv(path)
    new = new.sort_values("ts").reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def cmd_history(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    since = int(pd.Timestamp(args.since, tz="UTC").timestamp() * 1000)
    fetchers = {"zoomex": _zoomex_ohlcv, "htx": _htx_ohlcv}
    for v in VENUES:
        if args.only and v.key not in args.only:
            continue
        try:
            df = fetchers.get(v.exchange, fetch_ohlcv_all)(v, since)
            df = _merge(OUT_DIR / f"ohlcv_{v.key}_1m.csv", df)
            first = df["time_utc"].iloc[0] if len(df) else None
            print(f"{v.key:12s} {len(df):6d} bars from {first}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{v.key:12s} OHLCV ERR {type(exc).__name__}: {str(exc)[:150]}", flush=True)
        if v.exchange == "zoomex":
            continue
        try:
            ex = exchange(v.exchange)
            try:
                fh = ex.fetch_funding_rate_history(v.symbol, since=since, limit=1000)
            except ccxt.BadRequest:
                # weex: "Time range cannot exceed 7 days" -- take its default window
                fh = ex.fetch_funding_rate_history(v.symbol, limit=1000)
            _merge(OUT_DIR / f"funding_{v.key}.csv",
                   pd.DataFrame([{"ts": r["timestamp"], "rate": r["fundingRate"]} for r in fh]))
            print(f"{'':12s} {len(fh)} funding settlements", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{'':12s} funding ERR {type(exc).__name__}: {str(exc)[:150]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--every", type=float, default=0.0, help="seconds between passes; 0 = once")
    s.add_argument("--hours", type=float, default=0.0)
    s.add_argument("--only", nargs="*", help="venue keys to snapshot (default: all)")
    s.add_argument("--prefix", default="snapshots", help="output file prefix")
    h = sub.add_parser("history")
    h.add_argument("--since", default="2026-09-20")
    h.add_argument("--only", nargs="*", help="venue keys to fetch (default: all)")
    args = ap.parse_args()
    {"snapshot": cmd_snapshot, "history": cmd_history}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
