"""The TMF / EWT-perp grid priced against the book the dry-run actually meets.

    python scripts/research/tmf_ewtperp_realistic.py [--until "2026-12-02 13:45"]

--until cuts the S0 samples (Taipei time): the sampler keeps writing, so a run
without it is not reproducible; the report names the cut it used.

docs/tmf_ewtperp_realism.md. The registered study (tmf_ewtperp_grid.py) charges
one Saturday's walk -- 12.0 bps a side plus half a TMF tick -- at every minute and
on both sides, and Binance's VIP0 taker fee of 5 bps. The Lux dry-run (from
2026-11-30) decides on Binance's book walked for 135 EWT at each minute and on
TMF's own bid and ask; the S0 sampler (ewtperp_book_sampler.py) has walked the
same book every 5 seconds since 2026-11-28. Measured that way the width moves
with the clock (about 7 bps a side in US hours, 12-14 in the Taipei day, 15-25
in the Taipei evening) and differs by side (selling dearer than buying in the
evening).

This builds a cost table from S0 -- half hour by half hour, per side -- adds
TMF's measured half spread, and runs the grid through the engine's
measured-book mode (Params.book_cost="frame"), so the same per-bar width moves
the entry gate and the charge. The table is keyed on the clock the book
follows:

  day session    Taipei half hours (08:30 .. 13:30)
  night session  New York half hours. The book thickens when the US market
                 opens, at 22:30 Taipei in winter and 21:30 in summer (June to
                 October, most of the sample); keyed on Taipei time the summer
                 open would sit an hour off.

New York half hours that S0 has not seen (16:00-17:00, which only falls inside
a TAIFEX night in summer) take the night's outside-US-hours level, the dearer
of the two night levels -- a stated assumption, counted in the report.

Variants, at the engine's fills and 1 and 5 minutes later, funding charged:
  registered   the registered run, reproduced (book_cost="regime", fee 5)
  book         measured book (median), fee 5 -- the book alone
  realistic    measured book (median), the account's 4 bps fee
  book_p75     measured book (75th percentile), fee 4 -- a dearer book
  realistic_tpe  as realistic, the night keyed on Taipei time instead (the
               clock sensitivity above)
The registered numbers are unchanged; this writes
data/runs/study_tmf_ewtperp_realistic/ and data/features/tmf_ewtperp/book_cost_profile.csv.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tmf_ewtperp_grid import DELAYS, ENTRIES, EXITS, WINDOWS, delayed  # noqa: E402

S0 = paths.RAW / "ewtperp_books"
OUT = paths.RUNS / "study_tmf_ewtperp_realistic"
PROFILE = paths.feature("tmf_ewtperp", "book_cost_profile")
NEW_YORK = ZoneInfo("America/New_York")
TAIPEI = ZoneInfo(TAIPEI_TZ)
WALK = "135"  # EWT walked per side: one TMF's hedge, the dry-run's us_leg_book_walk_units
# TMF's half spread in points: mean (ask - bid) / 2 over the Lux dry-run's 90,366
# Fubon book polls, 2026-11-30 23:14 .. 2026-12-02 12:47 (day 1.92; night
# 1.43 before the US open, 1.63 after). The registered run charges 0.5.
TMF_HALF_POINTS = {"day": 1.92, "night": 1.55}
ACCOUNT_FEE_BPS = 4.0  # the operator's Binance taker rate on EWTUSDT, read 2026-11-30
CELL = (2000, 2.0, 0.5)


def session_keys(stamps: pd.Series, night_clock: str = "new_york") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(is_day, key, session_date) for each timestamp of the TAIFEX clock.

    key is "D HH:MM" (Taipei half hour) on the day session and "N HH:MM" on the
    night -- a New York half hour, or a Taipei one when night_clock="taipei"
    (the sensitivity: S0 has only seen winter, so it cannot tell which clock
    the evening's thin book follows); session_date is the date the session
    opened on (a night's early hours belong to the evening before).
    """
    taipei = pd.DatetimeIndex(stamps).tz_convert(TAIPEI)
    minute = taipei.hour * 60 + taipei.minute
    is_day = (minute >= 525) & (minute < 825)
    def half(idx: pd.DatetimeIndex) -> np.ndarray:
        # wall-clock half hour, built from fields: floor() on a zone with DST
        # raises on the ambiguous hour of the November change
        return np.array([f"{h:02d}:{m // 30 * 30:02d}" for h, m in zip(idx.hour, idx.minute)])

    night = taipei if night_clock == "taipei" else taipei.tz_convert(NEW_YORK)
    key = np.where(is_day, np.char.add("D ", half(taipei)), np.char.add("N ", half(night)))
    opened = np.where(taipei.hour < 5, (taipei - pd.Timedelta(days=1)).date, taipei.date)
    return is_day, key, opened


UNTIL: pd.Timestamp | None = None


def build_profile(night_clock: str = "new_york") -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    files = sorted(S0.glob("*.csv"))
    if not files:
        raise SystemExit(f"no S0 samples under {S0}")
    raw = pd.concat([pd.read_csv(p, low_memory=False) for p in files], ignore_index=True)
    raw = raw[(raw["venue"] == "binance") & raw["error"].isna()].copy()
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    if UNTIL is not None:
        raw = raw[raw["ts"] < UNTIL]
    taipei = raw["ts"].dt.tz_convert(TAIPEI)
    minute = taipei.dt.hour * 60 + taipei.dt.minute
    on_clock = ((minute >= 525) & (minute < 825)) | (minute >= 1045) | (minute < 300)
    raw = raw[on_clock].copy()
    is_day, key, opened = session_keys(raw["ts"], night_clock)
    raw["key"], raw["opened"] = key, opened
    weekday = pd.to_datetime(raw["opened"]).dt.dayofweek < 5  # a Sunday evening is no session
    samples = raw[weekday & raw[f"buy{WALK}_bps"].notna() & raw[f"sell{WALK}_bps"].notna()]
    buy, sell = samples[f"buy{WALK}_bps"], samples[f"sell{WALK}_bps"]
    profile = (
        samples.assign(buy=buy, sell=sell)
        .groupby("key")
        .agg(
            buy_med=("buy", "median"),
            sell_med=("sell", "median"),
            buy_p75=("buy", lambda s: s.quantile(0.75)),
            sell_p75=("sell", lambda s: s.quantile(0.75)),
            samples=("buy", "size"),
            sessions=("opened", "nunique"),
        )
        .reset_index()
    )
    night = samples[samples["key"].str.startswith("N ")]
    ny = night["ts"].dt.tz_convert(NEW_YORK)
    ny_minute = ny.dt.hour * 60 + ny.dt.minute
    outside = night[(ny_minute < 570) | (ny_minute >= 960)]
    fallback = {
        "buy_med": outside[f"buy{WALK}_bps"].median(),
        "sell_med": outside[f"sell{WALK}_bps"].median(),
        "buy_p75": outside[f"buy{WALK}_bps"].quantile(0.75),
        "sell_p75": outside[f"sell{WALK}_bps"].quantile(0.75),
    }
    coverage = samples.groupby("opened").agg(first=("ts", "min"), last=("ts", "max"), samples=("ts", "size"))
    return profile, fallback, coverage


def attach_book(
    frame: pd.DataFrame, profile: pd.DataFrame, fallback: dict, stat: str, night_clock: str = "new_york"
) -> tuple[pd.DataFrame, dict]:
    """frame + disp_sell / disp_buy (spread units) from the profile's ``stat``."""
    is_day, key, _ = session_keys(frame["timestamp"], night_clock)
    table = profile.set_index("key")
    sell = pd.Series(key).map(table[f"sell_{stat}"]).to_numpy(dtype=float, copy=True)
    buy = pd.Series(key).map(table[f"buy_{stat}"]).to_numpy(dtype=float, copy=True)
    missing = np.isnan(sell) | np.isnan(buy)
    if (missing & is_day).any():
        raise RuntimeError("the day session's half hours must all be measured")
    sell[missing] = fallback[f"sell_{stat}"]
    buy[missing] = fallback[f"buy_{stat}"]
    tw = frame["tw_close_filled"].to_numpy(dtype=float)
    tmf_bps = np.where(is_day, TMF_HALF_POINTS["day"], TMF_HALF_POINTS["night"]) / tw * 1e4
    out = frame.copy()
    out["disp_sell"] = (sell + tmf_bps) / 100
    out["disp_buy"] = (buy + tmf_bps) / 100
    info = {
        "bars": len(frame),
        "bars_on_fallback": int(missing.sum()),
        "mean_bps_sell": float(np.mean(sell + tmf_bps)),
        "mean_bps_buy": float(np.mean(buy + tmf_bps)),
    }
    return out, info


def entry_segment(ts: pd.Series) -> np.ndarray:
    """day / evening (TAIFEX night before the US open) / US (after it), by New York time."""
    taipei = pd.DatetimeIndex(ts).tz_convert(TAIPEI)
    minute = taipei.hour * 60 + taipei.minute
    ny = taipei.tz_convert(NEW_YORK)
    us = (ny.hour * 60 + ny.minute >= 570) & (ny.hour * 60 + ny.minute < 960)
    return np.where((minute >= 525) & (minute < 825), "day", np.where(us, "US", "evening"))


def summarise(result: dict) -> dict:
    s, t = result["summary"], result["trades"]
    out = {k: s.get(k) for k in ("n_trades", "net_pnl_twd", "period_return", "max_drawdown", "sharpe_session", "win_rate")}
    if len(t):
        seg = entry_segment(t["entry_ts"])
        for name in ("day", "evening", "US"):
            out[f"n_{name}"] = int((seg == name).sum())
            out[f"net_{name}"] = float(t["net_pnl"][seg == name].sum())
    return out


def main(argv: list[str] | None = None) -> int:
    global UNTIL
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until", default=None, help="last S0 sample (exclusive), Taipei time")
    args = parser.parse_args(argv)
    UNTIL = pd.Timestamp(args.until, tz=TAIPEI_TZ) if args.until else None
    OUT.mkdir(parents=True, exist_ok=True)
    spec = get_pair("tmf_ewtperp")
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    profile, fallback, coverage = build_profile()
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    profile.to_csv(PROFILE, index=False)
    profile.to_csv(OUT / "book_cost_profile.csv", index=False)
    frames = {stat: attach_book(frame, profile, fallback, stat) for stat in ("med", "p75")}
    profile_tpe, fallback_tpe, _ = build_profile("taipei")
    profile_tpe.to_csv(OUT / "book_cost_profile_taipei_clock.csv", index=False)
    frames["med_taipei"] = attach_book(frame, profile_tpe, fallback_tpe, "med", "taipei")
    spec4 = replace(spec, overseas_fee_bps=ACCOUNT_FEE_BPS)
    variants = {
        "registered": (frame, spec, "regime"),
        "book": (frames["med"][0], spec, "frame"),
        "realistic": (frames["med"][0], spec4, "frame"),
        "book_p75": (frames["p75"][0], spec4, "frame"),
        "realistic_tpe": (frames["med_taipei"][0], spec4, "frame"),
    }
    rows, trades_by = [], {}
    w, e, x = CELL
    for name, (f, s, book) in variants.items():
        for k in DELAYS:
            r = run_backtest(delayed(f, k), s, Params(w, e, x, funding=True, book_cost=book))
            rows.append({"variant": name, "fill": f"+{k}m" if k else "engine", **summarise(r)})
            if k == 5:
                trades_by[name] = r["trades"]
            print(f"  {name:10s} +{k}m {rows[-1]['n_trades']:4d} trades  net {rows[-1]['net_pnl_twd']:>10,.0f}", flush=True)
    cell = pd.DataFrame(rows)
    cell.to_csv(OUT / "cell.csv", index=False)

    grid_rows = []
    for name in ("registered", "realistic"):
        f, s, book = variants[name]
        for wi in WINDOWS:
            for ei in ENTRIES:
                for xi in EXITS:
                    for k in (0, 5):
                        r = run_backtest(delayed(f, k), s, Params(wi, ei, xi, funding=True, book_cost=book))
                        grid_rows.append({"variant": name, "cell": f"w{wi}_e{ei:g}_x{xi:g}", "fill": f"+{k}m" if k else "engine",
                                          **{kk: r["summary"].get(kk) for kk in ("n_trades", "net_pnl_twd", "period_return", "max_drawdown")}})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUT / "grid.csv", index=False)

    reg, real = trades_by["registered"], trades_by["realistic"]
    kept = reg["entry_signal_ts"].isin(real["entry_signal_ts"]).sum()
    lines = [
        "TMF / EWT perp, the registered cell priced against the measured book",
        f"S0 weekday sessions in the table: {len(coverage)} ({', '.join(str(d) for d in coverage.index)}), "
        f"samples up to {coverage['last'].max().tz_convert(TAIPEI_TZ):%Y-%m-%d %H:%M:%S} Taipei"
        + (f" (cut at --until {UNTIL:%Y-%m-%d %H:%M})" if UNTIL is not None else " (no --until: not reproducible)"),
        f"night half hours not yet measured take the outside-US-hours level: "
        f"{frames['med'][1]['bars_on_fallback']:,} of {frames['med'][1]['bars']:,} bars",
        f"mean width charged per side incl. TMF (bps): sell {frames['med'][1]['mean_bps_sell']:.2f}, buy {frames['med'][1]['mean_bps_buy']:.2f} "
        f"(registered: 12.0 + 0.13 on both); keyed on Taipei time instead: sell {frames['med_taipei'][1]['mean_bps_sell']:.2f}, "
        f"buy {frames['med_taipei'][1]['mean_bps_buy']:.2f}",
        "",
        "cell w2000 e2.0 x0.5, funding charged (TWD; return on 900k capital, 179 days, not annualised)",
        cell.to_string(index=False, float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"),
        "",
        f"+5m trades: registered {len(reg)}, realistic {len(real)}; registered entries still taken: {kept}",
        "",
        "grid, net TWD",
        grid.pivot_table(index="cell", columns=["variant", "fill"], values="net_pnl_twd").round(0).to_string(),
        "",
        "the cost table (bps to mid for 135 EWT, before fees)",
        profile.round(2).to_string(index=False),
        f"fallback (night, outside US hours): {({k: round(v, 2) for k, v in fallback.items()})}",
    ]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
