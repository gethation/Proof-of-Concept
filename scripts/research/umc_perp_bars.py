"""Canonical 1m bars and funding for the Taiwan-linked UMC perps, for the engine.

    python scripts/research/umc_perp_bars.py

The survey keeps each venue's raw klines in data/raw/umc_perp/. The engine
wants one OHLCV file per overseas leg, covering every minute (the
taifex_grid builder refuses a continuously traded leg with holes), and a
funding file of (timestamp, funding_rate). This writes:

    data/bars/umc_perp/mexc_umcstock_1m.csv   mexc UMCSTOCK alone
    data/bars/umc_perp/bitget_twumc_1m.csv    bitget TWUMC alone (from 10-19)
    data/bars/umc_perp/tw_umc_composite_1m.csv  mexc and bitget TWUMC as one leg
    data/funding/mexc_umcstock.csv
    data/funding/bitget_twumc.csv

and, for the TSMC and ASE perps linked to 2330.TW and 3711.TW (bitget
TWTSMUSDT and TWASXUSDT, both from 10-19):

    data/bars/umc_perp/bitget_twtsm_1m.csv
    data/bars/umc_perp/bitget_twasx_1m.csv
    data/funding/bitget_twtsm.csv
    data/funding/bitget_twasx.csv

Both venues quote one 2303.TW share in USDT. A minute's composite bar is the
volume-weighted open and close of the venues that traded in it, the high and
low across them, and their summed volume; bitget joins on 10-19 (its first
bar). A minute in which nobody traded carries the last price forward with
zero volume -- the venues' own zero-volume klines are not used, since what
price they carry is not documented. Bars past the last traded minute are
dropped (mexc serves zero-volume bars stamped hours ahead).

It also prints the perp's half book-crossing at one leg's notional by TAIFEX
session, from the 3-minute book snapshots, which is what the pair registry's
displacement is set from.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tw_perp_basis as T  # noqa: E402
import tw_perp_night_grid as G  # noqa: E402
from lib import paths  # noqa: E402

OUT_BARS = paths.BARS / "umc_perp"
FUNDING = {"mexc": paths.FUNDING / "mexc_umcstock.csv", "bitget": paths.FUNDING / "bitget_twumc.csv",
           "bitget_tsm": paths.FUNDING / "bitget_twtsm.csv", "bitget_ase": paths.FUNDING / "bitget_twasx.csv"}
BOOKS = {"mexc": ("mexc",), "bitget": ("bitget",), "mexc+bitget": ("mexc", "bitget")}
LEG_TWD = 1_000_000.0  # PairSpec.leg_notional_twd


def traded(key: str) -> pd.DataFrame:
    d = T.R.read_perp(key)
    d = d[d["volume_base"] > 0]
    return d[["open", "high", "low", "close", "volume_base"]]


def composite(keys: tuple[str, ...]) -> pd.DataFrame:
    legs = {k: traded(k) for k in keys}
    start = min(d.index[0] for d in legs.values())
    end = max(d.index[-1] for d in legs.values())
    ix = pd.date_range(start, end, freq="min")
    vol = sum(d["volume_base"].reindex(ix, fill_value=0.0) for d in legs.values())
    out = pd.DataFrame(index=ix)
    for col in ("open", "close"):
        w = sum((d[col] * d["volume_base"]).reindex(ix, fill_value=0.0) for d in legs.values())
        out[col] = (w / vol).where(vol > 0)
    out["high"] = pd.concat([d["high"].reindex(ix) for d in legs.values()], axis=1).max(axis=1)
    out["low"] = pd.concat([d["low"].reindex(ix) for d in legs.values()], axis=1).min(axis=1)
    out["volume"] = vol
    # no trade: the last price, flat, zero volume
    last = out["close"].ffill()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].fillna(last)
    return out


def write_bars(frame: pd.DataFrame, path: Path, symbol: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    out.insert(0, "symbol", symbol)
    out.index.name = "timestamp"
    out.reset_index()[["timestamp", "symbol", "open", "high", "low", "close", "volume"]].to_csv(path, index=False)
    print(f"{path.name}: {len(out):,} bars {out.index[0]} -> {out.index[-1]}, "
          f"{(out['volume'] > 0).mean():.0%} of minutes traded")


def write_funding(venue: str) -> None:
    d = pd.read_csv(T.RAW / f"funding_{venue}.csv").dropna().sort_values("ts").drop_duplicates("ts")
    out = pd.DataFrame({"timestamp": pd.to_datetime(d["ts"], unit="ms", utc=True), "funding_rate": d["rate"]})
    path = FUNDING[venue]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"{path.name}: {len(out)} settlements {out['timestamp'].iloc[0]} -> {out['timestamp'].iloc[-1]}")


def half_crossing(usd: float) -> pd.DataFrame:
    """Perp half book-crossing (no fee) at ``usd``, by TAIFEX session, per book."""
    snaps = T.book_snapshots()
    s = snaps[snaps["venue"].isin(["mexc", "bitget"])].sort_index()
    tp = s.index.tz_convert(T.TZ)
    m = tp.hour * 60 + tp.minute
    day = (tp.dayofweek <= 4) & (m >= 525) & (m < 825)
    night = ((tp.dayofweek <= 4) & (m >= 17 * 60 + 25)) | ((tp.dayofweek >= 1) & (tp.dayofweek <= 5) & (m < 300))
    s = s.assign(tsession=np.select([day, night], ["day", "night"], ""))
    s = s[s["tsession"] != ""]
    rnd = s.index.to_series().diff().gt(pd.Timedelta("60s")).cumsum().to_numpy()
    rows = []
    for _, g in s.groupby(rnd):
        have = {r["venue"]: (r["bids"], r["asks"]) for _, r in g.iterrows()}
        for book, venues in BOOKS.items():
            if all(v in have for v in venues):
                sub = {v: have[v] for v in venues}
                # side_cost includes each venue's taker fee; take the first venue's back out
                # (mexc's 2 bps for the merged book) so the number is book width only (the
                # engine charges the fee separately)
                c = (G.side_cost(sub, usd, "buy") + G.side_cost(sub, usd, "sell")) / 2 - T.PERP_FEES[venues[0]][0]
                rows.append({"session": g["tsession"].iloc[0], "book": book, "cost": c,
                             "date": g.index[0].tz_convert(T.TZ).date()})
    d = pd.DataFrame(rows)
    return d.groupby(["session", "book"]).agg(half_crossing_bps=("cost", "median"), rounds=("cost", "size"),
                                              days=("date", "nunique"))


def main() -> None:
    write_bars(composite(("mexc",)), OUT_BARS / "mexc_umcstock_1m.csv", "UMCSTOCK/USDT:USDT")
    write_bars(composite(("bitget",)), OUT_BARS / "bitget_twumc_1m.csv", "TWUMCUSDT")
    write_bars(composite(("mexc", "bitget")), OUT_BARS / "tw_umc_composite_1m.csv", "MEXC+BITGET UMC")
    write_bars(composite(("bitget_tsm",)), OUT_BARS / "bitget_twtsm_1m.csv", "TWTSMUSDT")
    write_bars(composite(("bitget_ase",)), OUT_BARS / "bitget_twasx_1m.csv", "TWASXUSDT")
    write_funding("mexc")
    write_funding("bitget")
    write_funding("bitget_tsm")
    write_funding("bitget_ase")
    fx = T.fx().iloc[-1]
    hc = half_crossing(LEG_TWD / fx)
    print(f"\nperp half book-crossing at one leg (1M TWD = ${LEG_TWD / fx:,.0f}), bps, "
          "median of 3-minute rounds; TAIFEX clock weights day 300 / night 695 minutes")
    print(hc.round(1).to_string())
    for book in BOOKS:
        w = (300 * hc.at[("day", book), "half_crossing_bps"] + 695 * hc.at[("night", book), "half_crossing_bps"]) / 995
        print(f"{book}: clock-weighted {w:.1f} bps")


if __name__ == "__main__":
    main()
