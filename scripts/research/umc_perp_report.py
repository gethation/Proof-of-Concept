"""Feasibility tables for trading UMC through a USDT perpetual.

    python scripts/research/umc_perp_report.py

Reads what ``umc_perp_survey.py`` collected under ``data/raw/umc_perp/`` plus
the canonical NYSE, TAIFEX and BitoPro bars, and prints five tables to stdout
and ``data/runs/study_umc_perp/report.txt``:

1. fees (base tier) next to the ADR leg's IBKR cost
2. traded notional per venue and when it trades, with a bot-flow screen
3. tracking: does the perp follow its underlying, by session
4. funding
5. order books by session -- spread, depth near mid, and the cost of taking
   one CCF lot's worth (400 ADR, ~$7.5k) and one backtest leg (1M TWD, ~$31k)

Sessions are on the Taipei clock and use US daylight time (RTH 21:30-04:00);
US clocks change on 2026-11-01, after which RTH is 22:30-05:00 -- the
``us_rth`` helper handles both.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.ibkr_fees import ibkr_adr_fee_usd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw" / "umc_perp"
OUT = REPO / "data" / "runs" / "study_umc_perp"
TZ = "Asia/Taipei"
STUDY_START = pd.Timestamp("2026-10-12", tz=TZ)  # every ADR-linked venue but gate is live by here
VOLUME_WINDOW = (pd.Timestamp("2026-10-19 08:00", tz=TZ), pd.Timestamp("2026-10-26 08:00", tz=TZ))

UNDERLYING = {"bybit": "adr", "zoomex": "adr", "gate": "adr", "htx": "adr", "bingx": "adr",
              "hyperliquid": "adr", "mexc": "tw", "weex": "tw", "bitget": "tw"}

# Base-tier (non-VIP) fees in bps, with where each number came from. "api" =
# the venue's own per-contract endpoint, read 2026-10-26; anything else is a
# schedule that was NOT confirmed for this contract and is flagged as such.
FEES_BPS = {
    #              taker  maker  source
    "bybit":       (5.5,  2.0,  "Bybit non-VIP derivatives schedule; listing notice gives no stock-perp rate (ccxt: 6.0/1.0)"),
    "gate":        (7.5, -1.0,  "api: contracts/UMC_USDT taker_fee_rate/maker_fee_rate (maker is a rebate)"),
    "htx":         (5.0,  2.0,  "ccxt default, unconfirmed"),
    "bingx":       (5.0,  2.0,  "api: swap/v2/quote/contracts takerFeeRate/makerFeeRate"),
    "hyperliquid": (0.9,  0.3,  "approx: HIP-3 = 2x base 4.5/1.5 at deployerFeeScale 1.0, growth mode -90%; unconfirmed"),
    "mexc":        (2.0,  0.0,  "api: contract/detail takerFeeRate/makerFeeRate"),
    "weex":        (8.0,  2.0,  "ccxt market metadata, unconfirmed"),
    "bitget":      (6.0,  2.0,  "api: mix/market/contracts takerFeeRate/makerFeeRate"),
}

SIZES_USD = (7_500, 31_000)  # one CCF lot = 2,000 shares = 400 ADR; 1M TWD leg


def us_rth(ix: pd.DatetimeIndex) -> np.ndarray:
    ny = ix.tz_convert("America/New_York")
    hm = ny.hour * 60 + ny.minute
    return (ny.dayofweek <= 4) & (hm >= 9 * 60 + 30) & (hm < 16 * 60)


def session(ix: pd.DatetimeIndex) -> np.ndarray:
    tp = ix.tz_convert(TZ)
    hm = tp.hour * 60 + tp.minute
    wd = tp.dayofweek
    ccf_day = (wd <= 4) & (hm >= 8 * 60 + 45) & (hm < 13 * 60 + 45)
    rth = us_rth(ix)
    # Taipei Saturday 05:00 -> Monday 08:45: neither market can open
    weekend = ((wd == 5) & (hm >= 5 * 60)) | (wd == 6) | ((wd == 0) & (hm < 8 * 60 + 45))
    return np.select([rth, ccf_day, weekend], ["US RTH", "CCF day", "weekend"], "other")


def read_bars(path: Path) -> pd.Series:
    d = pd.read_csv(path, usecols=["timestamp", "close"])
    s = d.set_index(pd.to_datetime(d["timestamp"]))["close"]
    s.index = s.index.tz_convert(TZ)
    return s


def read_perp(key: str) -> pd.DataFrame:
    d = pd.read_csv(RAW / f"ohlcv_{key}_1m.csv")
    d.index = pd.DatetimeIndex(pd.to_datetime(d["ts"], unit="ms", utc=True)).tz_convert(TZ)
    d["notional"] = d["close"] * d["volume_base"]
    return d


def adr_cost_bps(price: float, usd: float) -> float:
    """IBKR fee plus half a one-cent spread, per side, averaged over buy and sell."""
    shares = usd / price
    fee = (ibkr_adr_fee_usd(shares, price, is_sell=False) + ibkr_adr_fee_usd(shares, price, is_sell=True)) / 2
    return fee / usd * 1e4 + 0.005 / price * 1e4


# --- tables -------------------------------------------------------------------

def table_volume() -> pd.DataFrame:
    rows = []
    lo, hi = VOLUME_WINDOW
    days = (hi - lo) / pd.Timedelta("1D")
    for key in UNDERLYING:
        d = read_perp(key)
        d = d[(d.index >= lo) & (d.index < hi)]
        s = pd.Series(session(d.index), index=d.index)
        tot = d["notional"].sum()
        traded = d["volume_base"] > 0
        hours = pd.Series(1 / 60, index=d.index).groupby(s).sum()
        row = {"venue": key, "und": UNDERLYING[key], "usd_per_day": tot / days,
               "pct_minutes_traded": traded.mean() * 100,
               "median_usd_per_traded_min": d.loc[traded, "notional"].median()}
        for name in ("US RTH", "CCF day", "weekend", "other"):
            n = d.loc[s == name, "notional"].sum()
            row[f"{name} %usd"] = n / tot * 100 if tot else np.nan
            row[f"{name} %time"] = hours.get(name, 0) / (days * 24) * 100
        # bot screen: share of weekend volume close to share of weekend clock time
        # means the flow ignores the underlying's hours entirely
        row["weekend_usd/time"] = row["weekend %usd"] / row["weekend %time"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("venue")


def table_tracking() -> pd.DataFrame:
    adr = read_bars(paths.UMC_1M)
    ccf = read_bars(paths.CCF1_1M)
    fx = read_bars(paths.USDTTWD_1M).resample("1min").last().ffill()
    ccf_usdt = ccf / fx.reindex(ccf.index).ffill()  # USDT per TW share
    rows = []
    for key, und in UNDERLYING.items():
        if key == "zoomex":
            continue
        p = read_perp(key)["close"]
        refs = [("CCF/fx" + (" x5" if und == "adr" else ""), ccf_usdt * (5 if und == "adr" else 1))]
        if und == "adr":
            refs.insert(0, ("ADR", adr))
        for ref_name, ref in refs:
            j = pd.concat([p.rename("p"), ref.rename("r")], axis=1, join="inner").dropna()
            j = j[j.index >= STUDY_START]
            g = j.resample("60min").last().dropna()
            rr = np.log(g).diff()
            rr = rr[g.index.to_series().diff() == pd.Timedelta("60min")].dropna()
            rr["s"] = session(rr.index)
            basis = (j["p"] / j["r"] - 1) * 1e4
            bs = pd.Series(session(j.index), index=j.index)
            for name in ("US RTH", "CCF day"):
                q = rr[rr["s"] == name]
                b = basis[bs == name]
                if len(q) < 10:
                    continue
                rows.append({"venue": key, "ref": ref_name, "session": name, "hours": len(q),
                             "corr_60m": q["p"].corr(q["r"]), "beta_60m": q["p"].cov(q["r"]) / q["r"].var(),
                             "basis_med_bps": b.median(), "basis_sd_bps": b.std()})
    return pd.DataFrame(rows).set_index(["venue", "ref", "session"])


def table_funding() -> pd.DataFrame:
    rows = []
    for key in UNDERLYING:
        f = RAW / f"funding_{key}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f).dropna()
        d["t"] = pd.to_datetime(d["ts"], unit="ms", utc=True)
        d = d[d["t"] >= STUDY_START.tz_convert("UTC")].sort_values("t")
        if d.empty:
            continue
        per_day = pd.Timedelta("1D") / d["t"].diff().median()
        rows.append({"venue": key, "settlements": len(d), "per_day": per_day,
                     "mean_bps_day": d["rate"].mean() * per_day * 1e4,
                     "mean_abs_bps_day": d["rate"].abs().mean() * per_day * 1e4,
                     "max_abs_bps": d["rate"].abs().max() * 1e4,
                     "pct_zero": (d["rate"] == 0).mean() * 100})
    return pd.DataFrame(rows).set_index("venue")


def _vwap(levels: list[list[float]], usd: float) -> float | None:
    rem, qty = usd, 0.0
    for p, q in levels:
        n = min(p * q, rem)
        qty += n / p
        rem -= n
        if rem <= 1e-9:
            return usd / qty
    return None


def book_rows() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(RAW / "snapshots_*.jsonl.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if "error" in r or not r.get("bids") or not r.get("asks"):
                    continue
                b = sorted(r["bids"], key=lambda x: -x[0])
                a = sorted(r["asks"], key=lambda x: x[0])
                if b[0][0] >= a[0][0]:
                    continue  # crossed snapshot (two requests, two moments)
                mid = (b[0][0] + a[0][0]) / 2
                row = {"venue": r["venue"], "ts": r["ts"], "spread_bps": (a[0][0] - b[0][0]) / mid * 1e4}
                for k in (25, 50, 100):
                    row[f"depth_{k}bp_usd"] = (sum(p * q for p, q in b if p >= mid * (1 - k / 1e4))
                                               + sum(p * q for p, q in a if p <= mid * (1 + k / 1e4)))
                for usd in SIZES_USD:
                    vb, va = _vwap(b, usd), _vwap(a, usd)
                    # half the round-trip crossing, i.e. per side, vs mid; NaN = book too thin
                    row[f"take_{usd // 1000}k_bps"] = (np.nan if vb is None or va is None
                                                       else ((va - vb) / mid / 2) * 1e4)
                rows.append(row)
    d = pd.DataFrame(rows)
    d.index = pd.to_datetime(d["ts"], unit="ms", utc=True)
    d["session"] = session(d.index)
    return d


def table_books(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["spread_bps", "depth_25bp_usd", "depth_50bp_usd", "depth_100bp_usd"] + \
        [f"take_{u // 1000}k_bps" for u in SIZES_USD]
    g = d.groupby(["venue", "session"])
    out = g[cols].median()
    out.insert(0, "snapshots", g.size())
    for u in SIZES_USD:
        out[f"pct_unfillable_{u // 1000}k"] = g[f"take_{u // 1000}k_bps"].apply(lambda s: s.isna().mean() * 100)
    return out


def table_roundtrip(books: pd.DataFrame) -> pd.DataFrame:
    """Taker round trip per leg, in bps of leg notional: 2 x (fee + crossing)."""
    price = 18.7
    rows = []
    for (venue, sess), r in books.iterrows():
        if venue == "zoomex":
            continue
        taker = FEES_BPS[venue][0]
        row = {"venue": venue, "session": sess}
        for u in SIZES_USD:
            cross = r[f"take_{u // 1000}k_bps"]
            row[f"rt_{u // 1000}k_bps"] = 2 * (taker + cross) if pd.notna(cross) else np.nan
            row[f"rt_{u // 1000}k_vs_adr_bps"] = row[f"rt_{u // 1000}k_bps"] - 2 * adr_cost_bps(price, u)
        rows.append(row)
    return pd.DataFrame(rows).set_index(["venue", "session"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    buf = StringIO()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    def emit(title: str, df: pd.DataFrame | str) -> None:
        text = df if isinstance(df, str) else df.round(2).to_string()
        buf.write(f"\n=== {title} ===\n{text}\n")

    fees = pd.DataFrame(FEES_BPS, index=["taker_bps", "maker_bps", "source"]).T
    adr = {f"ADR leg (IBKR + half 1c spread) per side @ ${u:,}": round(adr_cost_bps(18.7, u), 2)
           for u in SIZES_USD}
    emit("1. fees, base tier (bps per side)", fees.to_string() + "\n" + json.dumps(adr, indent=1))
    emit(f"2. traded notional {VOLUME_WINDOW[0]:%m-%d} .. {VOLUME_WINDOW[1]:%m-%d} (USDT)", table_volume())
    emit("3. tracking at 60 minutes, since 10-12", table_tracking())
    emit("4. funding since 10-12", table_funding())
    d = book_rows()
    books = table_books(d)
    emit(f"5. order books, median per session; {len(d)} venue-snapshots "
         f"{d.index.min():%m-%d %H:%M} .. {d.index.max():%m-%d %H:%M} UTC", books)
    emit("6. taker round trip per leg (bps of notional) and its excess over the ADR leg",
         table_roundtrip(books))
    text = buf.getvalue()
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    books.to_csv(OUT / "books_by_session.csv")
    print(text)


if __name__ == "__main__":
    main()
