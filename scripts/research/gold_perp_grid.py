"""PAXG vs XAUT perpetuals on one venue: spread z-score grid, cost first.

    python scripts/research/gold_perp_grid.py --venue binance
    python scripts/research/gold_perp_grid.py --venue all --self-test

Both legs are USDT perps on the same venue, so there is no FX, no session
calendar and no tick screen worth having (a tick is 0.03 bps of a ~$3,700
contract). What decides this pair is cost, and the script is organised so
that no part of the cost is assumed:

* **Fees**: taker on all four fills, at the venue's VIP0 rate (user decision
  2026-11-20). Binance 5.0 bps, Bybit 5.5, Bitget 6.0, MEXC 4.0 (PAXG) / 2.0
  (XAUT, both from MEXC's contract API on 2026-11-20 -- the January zero-fee
  promotion is no longer what the API reports).
* **Crossing**: half the bid-ask plus the walk through the book for the leg's
  notional, both legs, per side -- measured by ``gold_perp_books.py``, not
  guessed. The median snapshot is the base case; the 90th percentile is the
  stress case.
* **Funding**: each leg's own settlements from the same venue, charged on the
  position open across the stamp.
* **Latency**: fills at the next bar's open, and again one and five minutes
  later.

The signal rule is the engine's (scripts/backtest/engine.py), restated so it
can run 24/7 in USD: spread = 1e4 * ln(PAXG / XAUT) in bps; z over a rolling
``window`` of 1m bars (mean and ddof=1 std); the per-side crossing shifts the
z-score (``z_short = z - d/std``, ``z_long = z + d/std``); short the spread on
``z_short > entry``, long on ``z_long < -entry``; a short exits on
``z_long < -exit``, a long on ``z_short > exit``; signal at a bar's close,
fill at the next tradable bar's open, an entry not filled within 15 minutes is
cancelled. ``--gate fees`` additionally counts the taker fees in that shift
(a fee-aware entry rule); ``--gate book`` is the engine's rule.

Position: equal USD notional per leg (default $100k each); capital for
returns is the gross notional of both legs. A bar is tradable only where both
legs printed a native 1m bar; a rolling window spanning a hole longer than
``MAX_HOLE_MIN`` minutes takes no entries.

Screen (replaces the tick screen -- a tick is meaningless here):
    1. at least 15 trades
    2. net > 0 with taker fees, median crossing and funding
    3. median trade net > 0 (the typical trade clears cost, not a few outliers)
    4. still net > 0 with p90 crossing AND fills one minute late
    5. neighbouring cells' mean Sharpe >= the grid median
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

FEES_BPS = {  # taker VIP0, per fill, per leg
    "binance": {"paxg": 5.0, "xaut": 5.0},
    "bybit": {"paxg": 5.5, "xaut": 5.5},
    "bitget": {"paxg": 6.0, "xaut": 6.0},
    "mexc": {"paxg": 4.0, "xaut": 2.0},
}
VENUES = list(FEES_BPS)
WINDOWS = [60, 240, 720, 1440, 2880, 5760, 10080, 20160]
ENTRY_Z = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
EXIT_Z = [0.0, 0.25, 0.5, 1.0]
MAX_ENTRY_DELAY = 15  # minutes
MAX_HOLE_MIN = 60
DAYS_PER_YEAR = 365
PAIR_TOL_S = 10  # pair the two legs of one book snapshot (sampler runs every 30 s)
OUT_DIR = paths.RUNS / "gold_perp"


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def read_leg(venue: str, leg: str) -> pd.DataFrame:
    path = paths.BARS / venue / f"{leg}usdtp_1m.csv"
    frame = pd.read_csv(path, usecols=["timestamp", "open", "close"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    return frame.drop_duplicates("timestamp").set_index("timestamp").sort_index()


def build_frame(venue: str) -> pd.DataFrame:
    """One row per minute from the later leg's first bar to the earlier's last."""
    p, x = read_leg(venue, "paxg"), read_leg(venue, "xaut")
    start, end = max(p.index[0], x.index[0]), min(p.index[-1], x.index[-1])
    grid = pd.date_range(start, end, freq="1min", tz="UTC")
    p, x = p.reindex(grid), x.reindex(grid)
    frame = pd.DataFrame(index=grid)
    frame["p_native"] = p["close"].notna().to_numpy()
    frame["x_native"] = x["close"].notna().to_numpy()
    frame["p_close"] = p["close"].ffill()
    frame["x_close"] = x["close"].ffill()
    frame["p_open"] = p["open"].fillna(frame["p_close"])
    frame["x_open"] = x["open"].fillna(frame["x_close"])
    frame = frame.dropna(subset=["p_close", "x_close"])
    frame["tradable"] = frame["p_native"] & frame["x_native"]
    frame["spread"] = 1e4 * np.log(frame["p_close"] / frame["x_close"])
    return frame


def read_funding(venue: str, leg: str, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Settlement bar positions (the bar whose minute contains the stamp) and rates."""
    path = paths.FUNDING / f"{venue}_{leg}usdtp.csv"
    if not path.exists():
        return np.array([], dtype=int), np.array([])
    f = pd.read_csv(path)
    ts = pd.to_datetime(f["timestamp"], utc=True, format="mixed")
    keep = (ts >= index[0]) & (ts <= index[-1])
    pos = index.searchsorted(ts[keep].dt.floor("min"), side="left")
    return pos.astype(int), f.loc[keep, "funding_rate"].to_numpy(dtype=float)


def crossing_bps(venue: str, size_k: int) -> dict:
    """Per-side crossing for the pair (both legs), from the book samples.

    One side of the spread trade buys one leg and sells the other, so a side
    costs buy(leg A) + sell(leg B); averaged over the two directions. Returns
    the median and 90th percentile over snapshots, plus the sample size.

    The sampler stamps each leg at its own fetch second, so the legs of one
    snapshot are paired by nearest stamp within ``PAIR_TOL_S`` (pairing on the
    identical second dropped about a quarter of the snapshots). A NaN
    slippage means the levels fetched did not reach the size: ``thin_share``
    reports how often, and where it is large the percentiles are a lower
    bound (they come only from the snapshots deep enough to fill).
    """
    path = paths.RAW / "gold_perp" / "books.csv"
    books = pd.read_csv(path, parse_dates=["ts_utc"])
    books = books[books["venue"] == venue]
    b, s = f"buy_{size_k}k_bps", f"sell_{size_k}k_bps"
    p = books[books["leg"] == "paxg"][["ts_utc", b, s]].sort_values("ts_utc")
    x = books[books["leg"] == "xaut"][["ts_utc", b, s]].sort_values("ts_utc")
    pair = pd.merge_asof(
        p, x, on="ts_utc", direction="nearest", suffixes=("_p", "_x"),
        tolerance=pd.Timedelta(seconds=PAIR_TOL_S),
    ).dropna(subset=[b + "_x", s + "_x"], how="all")
    long_side = pair[b + "_p"] + pair[s + "_x"]  # buy PAXG, sell XAUT
    short_side = pair[s + "_p"] + pair[b + "_x"]
    per_side = ((long_side + short_side) / 2).dropna()
    return {
        "p50": float(per_side.median()),
        "p90": float(per_side.quantile(0.9)),
        "snapshots": int(len(per_side)),
        "thin_share": float(1 - len(per_side) / max(len(pair), 1)),
        "first": str(pair["ts_utc"].min()),
        "last": str(pair["ts_utc"].max()),
    }


# --------------------------------------------------------------------------
# backtest
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Cost:
    fee_p: float  # bps per fill, PAXG leg
    fee_x: float  # bps per fill, XAUT leg
    cross: float  # bps per side, both legs together, on one leg's notional


def signals(frame: pd.DataFrame, window: int, gap_bps: float) -> dict:
    s = frame["spread"]
    mean = s.rolling(window, min_periods=window).mean().to_numpy()
    std = s.rolling(window, min_periods=window).std(ddof=1).to_numpy()
    spread = s.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (spread - mean) / std
        gap = gap_bps / std
    # a window that straddles a long hole in the native data is not a window
    missing = ~frame["tradable"].to_numpy()
    run = pd.Series(missing).groupby((~missing).cumsum()).cumsum().to_numpy()
    long_hole = (run >= MAX_HOLE_MIN).astype(int)
    holes_in_window = pd.Series(long_hole).rolling(window, min_periods=1).sum().to_numpy()
    valid = np.isfinite(z) & (std > 0) & (holes_in_window == 0)
    return {"z_short": z - gap, "z_long": z + gap, "valid": valid}


def next_true(idx: np.ndarray, start: int) -> int:
    k = np.searchsorted(idx, start, side="left")
    return int(idx[k]) if k < len(idx) else -1


def run_cell(
    frame: pd.DataFrame,
    arrays: dict,
    funding: dict,
    window: int,
    entry_z: float,
    exit_z: float,
    cost: Cost,
    gate: str,
    leg_usd: float,
    delay: int = 0,
    sig: dict | None = None,
) -> pd.DataFrame:
    """Trades for one cell. ``delay`` minutes are added between signal and fill."""
    if sig is None:
        gap = cost.cross + (cost.fee_p + cost.fee_x if gate == "fees" else 0.0)
        sig = signals(frame, window, gap)
    zs, zl, valid = sig["z_short"], sig["z_long"], sig["valid"]
    n = len(frame)
    with np.errstate(invalid="ignore"):
        short_in = np.flatnonzero(valid & (zs > entry_z))
        long_in = np.flatnonzero(valid & (zl < -entry_z))
        short_out = np.flatnonzero(np.isfinite(zl) & (zl < -exit_z))
        long_out = np.flatnonzero(np.isfinite(zs) & (zs > exit_z))
    tradable_idx = arrays["tradable_idx"]
    p_open, x_open = arrays["p_open"], arrays["x_open"]
    p_close, x_close = arrays["p_close"], arrays["x_close"]

    def fill_bar(signal_i: int, limit: int | None) -> int:
        k = next_true(tradable_idx, signal_i + 1 + delay)
        if k < 0:
            return -1
        if limit is not None and k - signal_i > limit:
            return -2
        return k

    rows = []
    t = 0
    while t < n:
        a, b = next_true(short_in, t), next_true(long_in, t)
        cands = [c for c in (a, b) if c >= 0]
        if not cands:
            break
        sig_i = min(cands)
        side = -1 if sig_i == a else 1
        entry_i = fill_bar(sig_i, MAX_ENTRY_DELAY + delay)
        if entry_i == -1:
            break
        if entry_i == -2:  # cancelled: look again from the bar after the signal
            t = sig_i + 1
            continue
        out_idx = short_out if side < 0 else long_out
        exit_sig = next_true(out_idx, entry_i)
        forced = False
        if exit_sig < 0:
            exit_i, forced = n - 1, True
        else:
            exit_i = fill_bar(exit_sig, None)
            if exit_i < 0:
                exit_i, forced = n - 1, True
        pe, xe = p_open[entry_i], x_open[entry_i]
        if forced:
            px, xx = p_close[exit_i], x_close[exit_i]
        else:
            px, xx = p_open[exit_i], x_open[exit_i]
        qp, qx = leg_usd / pe, leg_usd / xe
        gross = side * (qp * (px - pe) - qx * (xx - xe))
        fees = (cost.fee_p * (qp * pe + qp * px) + cost.fee_x * (qx * xe + qx * xx)) / 1e4
        cross = cost.cross * leg_usd * 2 / 1e4  # one charge per side, two sides
        fund = 0.0
        for leg, q, d in (("p", qp, side), ("x", qx, -side)):
            pos, rate = funding[leg]
            lo = np.searchsorted(pos, entry_i, side="right")
            hi = np.searchsorted(pos, exit_i, side="right")
            if hi > lo:
                px_at = arrays["p_close" if leg == "p" else "x_close"][pos[lo:hi]]
                fund += float(np.sum(d * rate[lo:hi] * q * px_at))
        net = gross - fees - cross - fund
        rows.append(
            (sig_i, entry_i, exit_i, side, gross, fees, cross, fund, net, forced)
        )
        t = exit_i if not forced else n
    cols = ["signal_i", "entry_i", "exit_i", "side", "gross", "fees", "cross", "funding", "net", "forced"]
    return pd.DataFrame(rows, columns=cols)


def daily_equity(trades: pd.DataFrame, arrays: dict, day_end: np.ndarray, leg_usd: float) -> np.ndarray:
    """Cumulative PnL marked at each day's last bar (costs booked at entry)."""
    realized = np.zeros(len(day_end))
    unreal = np.zeros(len(day_end))
    if trades.empty:
        return realized
    pc, xc, po, xo = arrays["p_close"], arrays["x_close"], arrays["p_open"], arrays["x_open"]
    for tr in trades.itertuples(index=False):
        # closed before or at this day end -> net; open across it -> mark
        k_exit = np.searchsorted(day_end, tr.exit_i, side="left")
        realized[k_exit:] += tr.net
        k_in = np.searchsorted(day_end, tr.entry_i, side="left")
        if k_exit > k_in:
            ends = day_end[k_in:k_exit]
            pe, xe = po[tr.entry_i], xo[tr.entry_i]
            qp, qx = leg_usd / pe, leg_usd / xe
            mark = tr.side * (qp * (pc[ends] - pe) - qx * (xc[ends] - xe))
            unreal[k_in:k_exit] += mark - tr.fees / 2 - tr.cross / 2
    return realized + unreal


def summarise(trades: pd.DataFrame, eq: np.ndarray, leg_usd: float, minutes: np.ndarray) -> dict:
    capital = 2 * leg_usd
    n = len(trades)
    out = {"trades": n}
    if n == 0:
        out.update(net=0.0, ret_pct=0.0, sharpe=np.nan, mdd_pct=0.0, med_net_bps=np.nan,
                   win=np.nan, med_hold_h=np.nan, gross=0.0, fees=0.0, cross=0.0, funding=0.0,
                   be_fee_bps=np.nan)
        return out
    per_trade_bps = trades["net"] / leg_usd * 1e4
    rets = np.diff(np.concatenate([[0.0], eq])) / capital
    sharpe = rets.mean() / rets.std(ddof=1) * np.sqrt(DAYS_PER_YEAR) if rets.std(ddof=1) > 0 else np.nan
    curve = capital + eq
    mdd = float(((curve - np.maximum.accumulate(curve)) / np.maximum.accumulate(curve)).min())
    hold_h = (minutes[trades["exit_i"]] - minutes[trades["entry_i"]]) / 60
    # fee per fill per leg (bps) at which this cell nets zero: 4 fills per trade
    before_fees = trades["gross"].sum() - trades["cross"].sum() - trades["funding"].sum()
    out.update(
        net=float(trades["net"].sum()),
        ret_pct=float(trades["net"].sum() / capital * 100),
        sharpe=float(sharpe),
        mdd_pct=mdd * 100,
        med_net_bps=float(per_trade_bps.median()),
        win=float((trades["net"] > 0).mean()),
        med_hold_h=float(np.median(hold_h)),
        gross=float(trades["gross"].sum()),
        fees=float(trades["fees"].sum()),
        cross=float(trades["cross"].sum()),
        funding=float(trades["funding"].sum()),
        be_fee_bps=float(before_fees / (n * 4 * leg_usd) * 1e4),
    )
    return out


# --------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------
def neighbour_ok(table: pd.DataFrame) -> pd.Series:
    med = table["sharpe"].median()
    axes = {"window": WINDOWS, "entry_z": ENTRY_Z, "exit_z": EXIT_Z}
    lookup = table.set_index(["window", "entry_z", "exit_z"])["sharpe"]
    ok = []
    for row in table.itertuples(index=False):
        vals = []
        for ax in axes:
            pos = axes[ax].index(getattr(row, ax))
            for d in (-1, 1):
                if 0 <= pos + d < len(axes[ax]):
                    key = {"window": row.window, "entry_z": row.entry_z, "exit_z": row.exit_z}
                    key[ax] = axes[ax][pos + d]
                    v = lookup.get((key["window"], key["entry_z"], key["exit_z"]))
                    if v is not None and np.isfinite(v):
                        vals.append(v)
        ok.append(bool(vals) and np.mean(vals) >= med)
    return pd.Series(ok, index=table.index)


def run_venue(venue: str, gate: str, leg_usd: float, size_k: int, since: str | None = None) -> pd.DataFrame:
    frame = build_frame(venue)
    tag = ""
    if since:
        frame = frame[frame.index >= pd.Timestamp(since, tz=TAIPEI_TZ)]
        tag = "_since" + since[:10].replace("-", "")
    idx = frame.index
    arrays = {
        "p_open": frame["p_open"].to_numpy(float),
        "x_open": frame["x_open"].to_numpy(float),
        "p_close": frame["p_close"].to_numpy(float),
        "x_close": frame["x_close"].to_numpy(float),
        "tradable_idx": np.flatnonzero(frame["tradable"].to_numpy()),
    }
    funding = {
        "p": read_funding(venue, "paxg", idx),
        "x": read_funding(venue, "xaut", idx),
    }
    minutes = ((idx - idx[0]) / pd.Timedelta(minutes=1)).to_numpy().astype(np.int64)
    local = idx.tz_convert(TAIPEI_TZ)
    day = local.normalize()
    day_end = np.flatnonzero(np.r_[day[1:] != day[:-1], True])
    xb = crossing_bps(venue, size_k)
    fees = FEES_BPS[venue]
    base = Cost(fees["paxg"], fees["xaut"], xb["p50"])
    stress = Cost(fees["paxg"], fees["xaut"], xb["p90"])
    print(
        f"{venue}: {local[0]:%Y-%m-%d %H:%M} .. {local[-1]:%Y-%m-%d %H:%M} "
        f"({len(frame):,} min, tradable {frame['tradable'].mean():.1%}); "
        f"fees {fees['paxg']}/{fees['xaut']} bps/fill, crossing p50 {xb['p50']:.2f} "
        f"p90 {xb['p90']:.2f} bps/side ({xb['snapshots']} snapshots @ ${size_k}k)"
    )
    half = len(frame) // 2
    rows = []
    for window in WINDOWS:
        if window * 3 > len(frame):
            continue
        gap_base = base.cross + (base.fee_p + base.fee_x if gate == "fees" else 0.0)
        sig = signals(frame, window, gap_base)
        gap_st = stress.cross + (stress.fee_p + stress.fee_x if gate == "fees" else 0.0)
        sig_st = signals(frame, window, gap_st)
        for entry_z, exit_z in itertools.product(ENTRY_Z, EXIT_Z):
            tr = run_cell(frame, arrays, funding, window, entry_z, exit_z, base, gate, leg_usd, 0, sig)
            eq = daily_equity(tr, arrays, day_end, leg_usd)
            row = {"venue": venue, "gate": gate, "window": window, "entry_z": entry_z, "exit_z": exit_z}
            row.update(summarise(tr, eq, leg_usd, minutes))
            row["net_h1"] = float(tr.loc[tr["entry_i"] < half, "net"].sum()) if len(tr) else 0.0
            row["net_h2"] = float(tr.loc[tr["entry_i"] >= half, "net"].sum()) if len(tr) else 0.0
            for d in (1, 5):
                t2 = run_cell(frame, arrays, funding, window, entry_z, exit_z, base, gate, leg_usd, d, sig)
                row[f"net_d{d}"] = float(t2["net"].sum()) if len(t2) else 0.0
            t3 = run_cell(frame, arrays, funding, window, entry_z, exit_z, stress, gate, leg_usd, 1, sig_st)
            row["net_stress"] = float(t3["net"].sum()) if len(t3) else 0.0
            rows.append(row)
    table = pd.DataFrame(rows)
    table["neigh_ok"] = neighbour_ok(table)
    table["pass"] = (
        (table["trades"] >= 15)
        & (table["net"] > 0)
        & (table["med_net_bps"] > 0)
        & (table["net_stress"] > 0)
        & table["neigh_ok"]
    )
    meta = {
        "venue": venue,
        "gate": gate,
        "leg_usd": leg_usd,
        "start": str(local[0]),
        "end": str(local[-1]),
        "minutes": len(frame),
        "tradable_share": float(frame["tradable"].mean()),
        "fees_bps": fees,
        "crossing": xb,
        "spread_bps": {
            "mean": float(frame["spread"].mean()),
            "sd": float(frame["spread"].std()),
            "p01": float(frame["spread"].quantile(0.01)),
            "p99": float(frame["spread"].quantile(0.99)),
        },
        "funding_settlements": {k: int(len(v[0])) for k, v in funding.items()},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / f"grid_{venue}_{gate}_{size_k}k{tag}.csv", index=False)
    (OUT_DIR / f"meta_{venue}_{gate}_{size_k}k{tag}.json").write_text(json.dumps(meta, indent=2))
    return table


# --------------------------------------------------------------------------
# self-test: hand-built frames with known answers
# --------------------------------------------------------------------------
def self_test() -> None:
    n = 400
    idx = pd.date_range("2026-01-05", periods=n, freq="1min", tz="UTC")
    rng = np.random.default_rng(0)
    x = 3000 + np.cumsum(rng.normal(0, 0.2, n))
    noise = rng.normal(0, 1.0, n)  # bps
    spread = noise.copy()
    spread[200] = 30.0  # one spike: short the spread, then revert
    p = x * np.exp(spread / 1e4)
    frame = pd.DataFrame(
        {"p_open": p, "x_open": x, "p_close": p, "x_close": x, "tradable": True}, index=idx
    )
    frame["spread"] = 1e4 * np.log(frame["p_close"] / frame["x_close"])
    arrays = {k: frame[k].to_numpy(float) for k in ["p_open", "x_open", "p_close", "x_close"]}
    arrays["tradable_idx"] = np.arange(n)
    nofund = {"p": (np.array([], int), np.array([])), "x": (np.array([], int), np.array([]))}
    zero = Cost(0.0, 0.0, 1e-9)
    tr = run_cell(frame, arrays, nofund, 100, 4.0, 0.0, zero, "book", 100_000)
    assert len(tr) == 1 and tr.loc[0, "signal_i"] == 200, tr
    assert tr.loc[0, "entry_i"] == 201, "fill must be the bar after the signal"
    assert tr.loc[0, "side"] == -1
    # the spike is at the signal bar's close; the fill is the next open, so a
    # 1m-late signal earns nothing from the spike itself: that is the point
    assert abs(tr.loc[0, "gross"]) < 100_000 * 6 / 1e4, tr

    # fill at the spike: make the spike two bars long so the fill sees it
    spread2 = noise.copy()
    spread2[200:202] = 30.0
    p2 = x * np.exp(spread2 / 1e4)
    f2 = frame.copy()
    f2["p_open"] = p2
    f2["p_close"] = p2
    f2["spread"] = 1e4 * np.log(p2 / x)
    a2 = {k: f2[k].to_numpy(float) for k in ["p_open", "x_open", "p_close", "x_close"]}
    a2["tradable_idx"] = np.arange(n)
    tr2 = run_cell(f2, a2, nofund, 100, 4.0, 0.0, zero, "book", 100_000)
    expect = 100_000 * (30 - spread2[tr2.loc[0, "exit_i"]]) / 1e4
    assert abs(tr2.loc[0, "gross"] - expect) < 5, (tr2, expect)

    # fees: four fills at 5 bps on $100k legs = $200 (prices barely move)
    fee = Cost(5.0, 5.0, 1e-9)
    tr3 = run_cell(f2, a2, nofund, 100, 4.0, 0.0, fee, "book", 100_000)
    assert abs(tr3.loc[0, "fees"] - 200) < 1, tr3.loc[0, "fees"]
    # crossing: 1 bps per side on one leg's notional, two sides = $20
    cr = Cost(0.0, 0.0, 1.0)
    tr4 = run_cell(f2, a2, nofund, 100, 4.0, 0.0, cr, "book", 100_000)
    assert abs(tr4.loc[0, "cross"] - 20) < 1e-6

    # fee-aware gate: 30 bps spike vs sd~1: z ~ 30, gap = 10/1 -> still enters;
    # a gap bigger than the spike blocks it
    huge = Cost(20.0, 20.0, 1e-9)
    tr5 = run_cell(f2, a2, nofund, 100, 4.0, 0.0, huge, "fees", 100_000)
    assert tr5.empty, "a fee gate wider than the spike must block the entry"

    # funding: short spread = short PAXG (receives positive rate), long XAUT
    # (pays positive rate); equal rates net to ~zero, PAXG-only rate is income
    entry_i = int(tr2.loc[0, "entry_i"])
    exit_i = int(tr2.loc[0, "exit_i"])
    if exit_i > entry_i + 1:
        stamp = np.array([entry_i + 1])
        f_p = {"p": (stamp, np.array([0.001])), "x": (np.array([], int), np.array([]))}
        tr6 = run_cell(f2, a2, f_p, 100, 4.0, 0.0, zero, "book", 100_000)
        assert tr6.loc[0, "funding"] < 0, "short PAXG receives a positive rate"
        at_fill = {"p": (np.array([entry_i]), np.array([0.001])), "x": (np.array([], int), np.array([]))}
        tr7 = run_cell(f2, a2, at_fill, 100, 4.0, 0.0, zero, "book", 100_000)
        assert tr7.loc[0, "funding"] == 0, "a settlement at the fill bar belongs to the previous holder"

    # delay: fills shift by exactly the delay
    tr8 = run_cell(f2, a2, nofund, 100, 4.0, 0.0, zero, "book", 100_000, delay=1)
    assert tr8.loc[0, "entry_i"] == 202

    # untradable fill bar: the fill moves to the next tradable bar
    a9 = dict(a2)
    a9["tradable_idx"] = np.setdiff1d(np.arange(n), [201])
    tr9 = run_cell(f2, a9, nofund, 100, 4.0, 0.0, zero, "book", 100_000)
    assert tr9.loc[0, "entry_i"] == 202
    print("self-test: all checks passed")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--venue", choices=[*VENUES, "all"], default="all")
    parser.add_argument("--gate", choices=["book", "fees", "both"], default="both")
    parser.add_argument("--leg-usd", type=float, default=100_000)
    parser.add_argument("--since", default=None, help="Taipei start, e.g. 2026-03-26 22:00")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
    size_k = int(round(args.leg_usd / 1e3))
    gates = ["book", "fees"] if args.gate == "both" else [args.gate]
    for venue in VENUES if args.venue == "all" else [args.venue]:
        for gate in gates:
            t = run_venue(venue, gate, args.leg_usd, size_k, args.since)
            top = t.sort_values("net", ascending=False).head(5)
            print(
                f"  [{gate}] {len(t)} cells, {int(t['pass'].sum())} pass, "
                f"{int((t['net'] > 0).sum())} net>0, {int((t['net_d1'] > 0).sum())} net>0 @+1m"
            )
            cols = ["window", "entry_z", "exit_z", "trades", "net", "ret_pct", "sharpe",
                    "med_net_bps", "net_d1", "net_d5", "net_stress", "be_fee_bps", "funding"]
            print(top[cols].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
