"""Questions 1-2 of docs/ewtperp_venues_plan.md: is each venue's EWT perp volume
real, and does its price follow Binance and TX?

    python scripts/research/ewtperp_venues_compare.py

Reads data/bars/ewtperp/<venue>_1m.csv, data/funding/ewtperp/<venue>.csv and
the book snapshot; writes data/runs/study_ewtperp_venues/compare.csv/.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tx_ewt_stage0 as st  # noqa: E402
from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

BARS = paths.BARS / "ewtperp"
FUND = paths.FUNDING / "ewtperp"
OUT = paths.RUNS / "study_ewtperp_venues"


def load(path: Path) -> pd.DataFrame:
    f = pd.read_csv(path)
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    f = f.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    f["usd"] = f["volume"] * f.get("contract_size", 1.0) * f["close"]
    return f


def r5(close: pd.Series) -> pd.Series:
    b = close.resample("5min").last().dropna()
    r = np.log(b).diff()
    return r[(b.index.to_series().diff() == pd.Timedelta("5min")).to_numpy()]


def tw_day(idx: pd.DatetimeIndex) -> np.ndarray:
    m = idx.hour * 60 + idx.minute
    return (idx.dayofweek < 5) & (m >= 525) & (m < 825)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ref = load(BARS / "binanceusdm_1m.csv")
    ref_t = ref[ref["volume"] > 0]
    tx = st.read_bars(st.TX_BARS, "trade_count")
    tx5 = r5(tx["close"])
    ref5 = r5(ref_t["close"])
    books = pd.read_csv(OUT / "book_snapshots_20261128.csv").groupby("venue").median(numeric_only=True)
    rows = []
    for path in sorted(BARS.glob("*_1m.csv")):
        venue = path.stem.replace("_1m", "")
        f = load(path)
        if len(f) < 100:
            rows.append({"venue": venue, "bars": len(f)})
            continue
        span_min = (f.index[-1] - f.index[0]).total_seconds() / 60 + 1
        tr = f["volume"] > 0
        ft = f[tr]
        prev_close = f["close"].shift()
        consec = tr & tr.shift(fill_value=False)
        weeks = max(span_min / 10080, 1e-9)
        last4 = f[f.index >= f.index[-1] - pd.Timedelta(days=28)]
        flat = (ft["high"] == ft["low"])
        v5 = r5(ft["close"])
        both = v5.index.intersection(ref5.index)
        a, b = v5.reindex(both), ref5.reindex(both)
        ok = a.notna() & b.notna()
        lag_ref = a[ok].corr(b.shift(1).reindex(a[ok].index))  # venue vs Binance one bucket earlier
        idx_tx = v5.index.intersection(tx5.index)
        idx_tx = idx_tx[tw_day(idx_tx)]
        at, bt = v5.reindex(idx_tx), tx5.reindex(idx_tx)
        okt = at.notna() & bt.notna()
        j = ft[["close"]].join(ref_t[["close"]].rename(columns={"close": "ref"}), how="inner")
        basis = np.log(j["close"] / j["ref"]) * 1e4
        mv = f["usd"].reindex(ref.index.intersection(f.index))
        vol_corr = np.log1p(mv).corr(np.log1p(ref["usd"].reindex(mv.index)))
        fund = FUND / f"{venue}.csv"
        fr = pd.read_csv(fund) if fund.exists() else pd.DataFrame(columns=["funding_rate"])
        rows.append({
            "venue": venue, "first": f.index[0].strftime("%m-%d %H:%M"), "last": f.index[-1].strftime("%m-%d %H:%M"),
            "bars": len(f), "missing_share": 1 - len(f) / span_min, "traded_share": tr.mean(),
            "tw_day_traded_share": tr[tw_day(f.index)].mean(),
            "usd_per_week_k": f["usd"].sum() / weeks / 1e3, "usd_per_week_last4_k": last4["usd"].sum() / 4 / 1e3,
            "open_eq_prev_close": (f.loc[consec, "open"] == prev_close[consec]).mean(),
            "flat_bar_usd_share": ft.loc[flat, "usd"].sum() / max(ft["usd"].sum(), 1e-9),
            "vol_corr_binance": vol_corr,
            "r5_corr_binance": a[ok].corr(b[ok]), "r5_corr_binance_lag1": lag_ref,
            "r5_corr_tx_twday": at[okt].corr(bt[okt]), "n_twday": int(okt.sum()),
            "basis_med_bps": basis.median(), "basis_p05": basis.quantile(.05), "basis_p95": basis.quantile(.95),
            "funding_n": len(fr), "funding_sum_bps": fr["funding_rate"].astype(float).sum() * 1e4 if len(fr) else np.nan,
            "slip14k_bps": books["slip14k_bps"].get(venue, np.nan), "depth10_usd": books["depth10_usd"].get(venue, np.nan),
        })
    res = pd.DataFrame(rows).set_index("venue").sort_values("slip14k_bps")
    res.to_csv(OUT / "compare.csv")
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        text = res.to_string()
    (OUT / "compare.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
