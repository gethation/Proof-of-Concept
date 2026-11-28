"""First look at Binance's EWTUSDT perpetual (iShares MSCI Taiwan, TradFi perp)
as a third Taiwan price next to TX and EWT. Descriptive only, no trade rule:

1. when it trades: traded-minute share and USDT volume by Taipei-clock block
   (US RTH, TAIFEX day session, TAIFEX night before the US open, weekend);
2. how it tracks: 5-minute return correlation and lead/lag against TX in the
   TAIFEX day session and the pre-US night, and against EWT in US RTH;
3. its RTH basis to EWT (bps) and how fast that basis decays.

    python scripts/research/tx_ewt_perp_look.py [--no-fetch]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tx_ewt_stage0 as st  # noqa: E402
from lib import paths  # noqa: E402
from lib.barsio import write_bars_csv  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

PERP_BARS = paths.BARS / "binance" / "ewtusdtp_1m.csv"
URL = "https://fapi.binance.com/fapi/v1/klines?symbol=EWTUSDT&interval=1m&limit=1500&startTime={}"
LISTED_MS = 1780321800000  # exchangeInfo onboardDate


def fetch() -> pd.DataFrame:
    rows, start = [], LISTED_MS
    now = int(time.time() * 1000)
    while start < now:
        with urllib.request.urlopen(URL.format(start), timeout=30) as r:
            batch = json.load(r)
        if not batch:
            break
        rows += batch
        start = batch[-1][0] + 60_000
        time.sleep(0.3)
    f = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume", "ct", "quote_volume",
                                    "trade_count", "tb", "tq", "ig"])
    f["timestamp"] = pd.to_datetime(f["t"], unit="ms", utc=True).dt.tz_convert(TAIPEI_TZ)
    f = f.set_index("timestamp")[["open", "high", "low", "close", "volume", "quote_volume", "trade_count"]].astype(float)
    f = f[f.index < pd.Timestamp.now(tz=TAIPEI_TZ).floor("min")]  # drop the bar still forming
    return f.reset_index()


def block(ts: pd.DatetimeIndex, ewt_minutes: pd.DatetimeIndex) -> np.ndarray:
    """Taipei-clock block of each minute: rth (an EWT minute), tw_day
    (08:45-13:45 weekdays), tw_night_pre (15:00 to the US open, weekdays),
    weekend (Sat 05:00 to Mon 08:45), other."""
    out = np.full(len(ts), "other", dtype=object)
    hm = ts.hour * 60 + ts.minute
    wd = ts.dayofweek
    out[(wd < 5) & (hm >= 8 * 60 + 45) & (hm < 13 * 60 + 45)] = "tw_day"
    out[(wd < 5) & (hm >= 15 * 60)] = "tw_night_pre"
    out[((wd == 5) & (hm >= 5 * 60)) | (wd == 6) | ((wd == 0) & (hm < 8 * 60 + 45))] = "weekend"
    out[ts.isin(ewt_minutes)] = "rth"
    return out


def lead_lag(a: pd.Series, b: pd.Series, lags=(-2, -1, 0, 1, 2)) -> dict:
    """corr(a_t, b_{t+k}) on 5-minute returns; k > 0 means a leads b."""
    return {k: round(a.corr(b.shift(-k)), 3) for k in lags}


def main(no_fetch: bool) -> int:
    if not no_fetch:
        f = fetch()
        PERP_BARS.parent.mkdir(parents=True, exist_ok=True)
        write_bars_csv(f, PERP_BARS, "BINANCE:EWTUSDT.P")
    perp = pd.read_csv(PERP_BARS)
    perp["timestamp"] = pd.to_datetime(perp["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    perp = perp.set_index("timestamp")
    print(f"perp bars {len(perp):,}: {perp.index.min()} .. {perp.index.max()}")

    ewt = st.read_bars(st.EWT_BARS)
    ewt = ewt[ewt["volume"] > 0]
    tx = st.read_bars(st.TX_BARS, "trade_count")
    perp = perp[perp.index <= ewt.index.max()]
    perp["block"] = block(perp.index, ewt.index)
    traded = perp["volume"] > 0
    perp["usd"] = perp["volume"] * perp["close"]
    days = (perp.index.max() - perp.index.min()).days / 7
    summ = perp.assign(traded=traded).groupby("block").agg(
        minutes=("close", "size"), traded_share=("traded", "mean"),
        usd_per_week=("usd", lambda s: s.sum() / days), trades_per_traded_min=("trade_count", lambda s: s[s > 0].mean()))
    print("\nwhen it trades (Taipei clock)")
    print(summ.round(2).to_string())
    weekly = perp.resample("W-FRI")["usd"].sum()
    print("\nweekly USDT volume (k):", (weekly / 1e3).round(0).astype(int).to_dict())

    # 5-minute last-price returns, traded bars only, within a block
    def r5(s: pd.Series) -> pd.Series:
        """Only returns between adjacent 5-minute buckets: a bucket after a
        halt (EWT overnight, TX between sessions) is not a 5-minute move."""
        b = s.resample("5min").last().dropna()
        r = np.log(b).diff()
        adjacent = b.index.to_series().diff() == pd.Timedelta("5min")
        return r[adjacent.to_numpy()]

    p5 = r5(perp.loc[traded, "close"])
    t5 = r5(tx["close"])
    e5 = r5(ewt["close"])
    blk5 = pd.Series(block(p5.index, ewt.index.floor("5min").unique()), index=p5.index)
    print("\n5-minute return tracking (corr; lead/lag k>0 = perp leads)")
    for name, ref in (("tw_day", t5), ("tw_night_pre", t5), ("rth", e5)):
        idx = p5.index[blk5 == name].intersection(ref.index)
        a, b = p5.reindex(idx), ref.reindex(idx)
        ok = a.notna() & b.notna() & (a != 0)
        a, b = a[ok], b[ok]
        beta = float((a * b).sum() / (b * b).sum()) if len(b) else np.nan
        print(f"  {name:13s} vs {'EWT' if name == 'rth' else 'TX ':3s}: n {len(a):,}, corr {a.corr(b):.3f}, beta {beta:.2f}, "
              f"sd perp {a.std() * 1e4:.1f} bps, ref {b.std() * 1e4:.1f}; lead/lag {lead_lag(a, b)}")

    j = perp[["close"]].join(ewt[["close"]].rename(columns={"close": "ewt"}), how="inner")
    j = j[perp.loc[j.index, "volume"] > 0]
    basis = np.log(j["close"] / j["ewt"]) * 1e4
    print(f"\nRTH basis perp vs EWT (bps, traded perp minutes {len(j):,}): median {basis.median():.1f}, "
          f"p05 {basis.quantile(.05):.1f}, p95 {basis.quantile(.95):.1f}, |basis| p90 {basis.abs().quantile(.9):.1f}")
    dev = basis - basis.rolling(390, min_periods=100).median()
    for k in (1, 5, 30):
        nxt = dev.shift(-k)
        big = dev.abs() > 10
        print(f"  deviation > 10 bps from its rolling median: n {int(big.sum()):,}; median share left after {k} min "
              f"{(nxt[big] / dev[big]).median():.2f}")
    by_month = basis.groupby(basis.index.strftime("%Y-%m")).agg(["median", lambda s: s.abs().quantile(.9)])
    print("\nRTH basis by month (median, |basis| p90):")
    print(by_month.round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--no-fetch" in sys.argv))
