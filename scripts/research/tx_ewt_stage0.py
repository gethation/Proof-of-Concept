"""Stage 0 of the TX-vs-EWT study: the kill numbers of docs/tx_ewt_plan.md.

Builds the overlap frame (US RTH minutes where every leg printed), the two
preregistered spreads S1 (naive) and S2 (TSMC-neutral, betas from the previous
5 sessions' 5-minute returns), the positive control ccf_umc on the same
dates, and for each: M1 entry-deviation size vs round-trip cost, M2
persistence at 1/5/30/390 bars, M3 the toy z-score trade at +1/+5 bar fills
and 1/1.5/2x cost. The toy follows the engine's conventions (plan amendment
2): every overseas RTH minute with the TW legs forward-filled within the
session, entries on z -/+ d/sd beyond e, exits through the mean to the far
side, d = the crossing half-width in spread units. It does not touch the
engine; a pass sends the idea to stage 1, a fail ends it.

    python scripts/research/tx_ewt_stage0.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.fx import asof_fx, build_fx_series  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

OUT = paths.RUNS / "study_tx_ewt"
NY = "America/New_York"

TX_BARS = paths.TAIFEX / "tx1_1m_ticks2026.csv"
QFF_BARS = paths.TAIFEX / "qff1_1m_ticks2026.csv"
CCF_BARS = paths.TAIFEX / "ccf1_1m.csv"
EWT_BARS = paths.BARS / "ibkr" / "ewt_1m.csv"
EWT_QUOTES = paths.BARS / "ibkr" / "ewt_1m_bidask.csv"
EWT_TV = paths.BARS / "tv" / "ewt_1m.csv"
UMC_BARS = paths.NYSE / "umc_1m.csv"

START = pd.Timestamp("2026-01-02", tz=TAIPEI_TZ)
END = pd.Timestamp("2026-11-28", tz=TAIPEI_TZ)

TAIFEX_FEE_TWD = 88.0
TAIFEX_TAX = 2e-5
MTX_MULT = 50
QFF_MULT = 100
CCF_MULT = 2000
IBKR_PER_SHARE = 0.005
SELL_SEC = 0.0000278
SELL_TAF_PER_SHARE = 0.000166
MAX_WINDOW_GAP_DAYS = 3.3
EWT_ASSUMED_HALF_SPREAD = 0.005

WINDOWS = (390, 780)
ENTRIES = (1.5, 2.0)
EXIT_Z = 0.5
DELAYS = (0, 1, 5)
MAX_ENTRY_DELAY_MIN = 15.0
COST_MULTS = (1.0, 1.5, 2.0)
PERSIST_K = (1, 5, 30, 390)
BETA_SESSIONS = 5


def stock_futures_tick(price: np.ndarray) -> np.ndarray:
    """TWSE tick table, which TAIFEX stock futures follow."""
    return np.select(
        [price < 10, price < 50, price < 100, price < 500, price < 1000],
        [0.01, 0.05, 0.1, 0.5, 1.0],
        default=5.0,
    )


def read_bars(path: Path, *extra: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed").dt.tz_convert(TAIPEI_TZ)
    keep = ["timestamp", "close", "volume", *extra]
    frame = frame[[c for c in keep if c in frame.columns]]
    frame = frame[(frame["timestamp"] >= START) & (frame["timestamp"] < END)]
    return frame.drop_duplicates("timestamp").set_index("timestamp").sort_index()


def fx_close(index: pd.DatetimeIndex) -> np.ndarray:
    fx = build_fx_series([
        (5, paths.FXIDC / "usdtwd_5m.csv"),
        (15, paths.FXIDC / "usdtwd_15m.csv"),
        (60, paths.FXIDC / "usdtwd_1h.csv"),
    ])
    return asof_fx(fx, index, 1)["close"].to_numpy()


def ibkr_fee_frac(price: np.ndarray) -> np.ndarray:
    """IBKR per-share fee (+ half the sell-only fees, one side in two sells), as a fraction."""
    return IBKR_PER_SHARE / price + 0.5 * (SELL_SEC + SELL_TAF_PER_SHARE / price)


def taifex_fee_frac(price: np.ndarray, mult: int) -> np.ndarray:
    return TAIFEX_TAX + TAIFEX_FEE_TWD / (price * mult)


def segment_ids(index: pd.DatetimeIndex) -> np.ndarray:
    gaps = np.diff(index.as_unit("ns").asi8) / 86_400e9
    return np.concatenate([[0], np.cumsum(gaps > MAX_WINDOW_GAP_DAYS)])


def attach_tw(grid: pd.DataFrame, tw: pd.DataFrame, name: str) -> pd.DataFrame:
    """Join a TW leg onto the overseas grid, forward-filled within the US session
    (the engine's frame), keeping whether the minute printed natively."""
    out = grid.join(tw[["close"]].rename(columns={"close": name}), how="left")
    out[f"{name}_native"] = out[name].notna()
    out[name] = out.groupby("session")[name].ffill()
    return out


def build_ctrl() -> pd.DataFrame:
    """The positive control ccf_umc on the engine's frame rule."""
    umc = read_bars(UMC_BARS)
    ccf = read_bars(CCF_BARS)
    ctrl = umc[umc["volume"] > 0][["close"]].rename(columns={"close": "umc"})
    ctrl["session"] = ctrl.index.tz_convert(NY).date
    ctrl = attach_tw(ctrl, ccf, "ccf").dropna(subset=["ccf"])
    ctrl["fx"] = fx_close(ctrl.index)
    ctrl["s"] = np.log(ctrl["ccf"]) - np.log(ctrl["umc"] * ctrl["fx"])
    c, u = ctrl["ccf"].to_numpy(), ctrl["umc"].to_numpy()
    ctrl["cross"] = 0.5 * stock_futures_tick(c) / c + 0.005 / u
    ctrl["fee"] = taifex_fee_frac(c, CCF_MULT) + ibkr_fee_frac(u)
    return ctrl


def build_frames() -> dict[str, pd.DataFrame]:
    tx = read_bars(TX_BARS, "trade_count")
    qff = read_bars(QFF_BARS, "trade_count")
    ewt = read_bars(EWT_BARS)
    if EWT_QUOTES.exists():
        quotes = pd.read_csv(EWT_QUOTES)
        quotes["timestamp"] = pd.to_datetime(quotes["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
        quotes = quotes.set_index("timestamp")
        ewt = ewt[ewt["volume"] > 0].join(quotes[["avg_bid", "avg_ask"]], how="inner")
        ewt = ewt[(ewt["avg_ask"] > ewt["avg_bid"]) & (ewt["avg_bid"] > 0)]
    else:
        # IBKR refused Arca quotes (plan, note to amendment 1): a 1-cent spread.
        ewt = ewt[ewt["volume"] > 0].copy()
        ewt["avg_bid"] = ewt["close"] - EWT_ASSUMED_HALF_SPREAD
        ewt["avg_ask"] = ewt["close"] + EWT_ASSUMED_HALF_SPREAD
    ewt = ewt[(ewt.index >= tx.index.min())]

    base = ewt.copy()
    base["session"] = base.index.tz_convert(NY).date
    base = attach_tw(base, tx, "tx")
    base = attach_tw(base, qff, "qff")
    base = base.dropna(subset=["tx"])
    base["fx"] = fx_close(base.index)
    px = base["close"].to_numpy()
    hs = ((base["avg_ask"] - base["avg_bid"]) / 2).to_numpy()
    q = base["qff"].to_numpy()
    base["ewt_cross"] = hs / px
    base["ewt_fee"] = ibkr_fee_frac(px)
    base["mtx_cross"] = 0.5 / base["tx"].to_numpy()
    base["mtx_fee"] = taifex_fee_frac(base["tx"].to_numpy(), MTX_MULT)
    base["qff_cross"] = 0.5 * stock_futures_tick(np.nan_to_num(q)) / q
    base["qff_fee"] = taifex_fee_frac(q, QFF_MULT)
    base["l_ewt"] = np.log(base["close"] * base["fx"])
    base["l_tx"] = np.log(base["tx"])
    base["l_qff"] = np.log(base["qff"])

    s1 = base.copy()
    s1["s"] = s1["l_tx"] - s1["l_ewt"]
    s1["cross"] = s1["mtx_cross"] + s1["ewt_cross"]
    s1["fee"] = s1["mtx_fee"] + s1["ewt_fee"]

    s2 = base.dropna(subset=["qff"]).copy()

    ctrl = build_ctrl()
    return {"S1": s1, "S2": s2, "ctrl_ccf_umc": ctrl, "_base": base, "_ewt": ewt}


def session_betas(frame: pd.DataFrame) -> dict:
    """OLS of 5-minute EWT*FX returns on TX and QFF returns, per session."""
    five = frame[["session", "l_ewt", "l_tx", "l_qff"]].copy()
    five["bucket"] = five.index.floor("5min")
    five = five.groupby(["session", "bucket"]).last()
    rets = five.groupby(level="session")[["l_ewt", "l_tx", "l_qff"]].diff().dropna()
    by_session = {s: g for s, g in rets.groupby(level="session")}
    sessions = sorted(frame["session"].unique())
    betas = {}
    for i, s in enumerate(sessions):
        if i < BETA_SESSIONS:
            continue
        hist = pd.concat([by_session[p] for p in sessions[i - BETA_SESSIONS:i] if p in by_session])
        if len(hist) < 100:
            continue
        x = hist[["l_tx", "l_qff"]].to_numpy()
        y = hist["l_ewt"].to_numpy()
        b, *_ = np.linalg.lstsq(x, y, rcond=None)
        betas[s] = (float(b[0]), float(b[1]))
    return betas


def rolling_z(frame: pd.DataFrame, w: int, betas: dict | None) -> pd.DataFrame:
    """Rolling mean/sd of the spread; for S2 each session uses its own betas
    over the whole trailing window, which only looks backwards. S2's per-side
    crossing and fee columns are weighted by that session's betas."""
    seg = segment_ids(frame.index)
    out = frame.copy()
    out["seg"] = seg
    n = len(out)
    first = np.arange(n) - w + 1
    if betas is None:
        s = out["s"]
        out["mu"] = s.rolling(w, min_periods=w).mean()
        out["sd"] = s.rolling(w, min_periods=w).std()
        ok = first >= 0
        valid = np.zeros(n, dtype=bool)
        valid[ok] = seg[first[ok]] == seg[ok]
        out["valid"] = valid
        out["b1"], out["b2"] = 1.0, 0.0
        return out
    sess_arr = out["session"].to_numpy()
    mu = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    sv = np.full(n, np.nan)
    b1a = np.full(n, np.nan)
    b2a = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    le, lt, lq = (out[c].to_numpy() for c in ("l_ewt", "l_tx", "l_qff"))
    for sess in pd.unique(sess_arr):
        if sess not in betas:
            continue
        idx = np.flatnonzero(sess_arr == sess)
        b1, b2 = betas[sess]
        lo = idx[0] - w + 1
        if lo < 0:
            continue
        rng = np.arange(lo, idx[-1] + 1)
        sp = le[rng] - b1 * lt[rng] - b2 * lq[rng]
        roll = pd.Series(sp)
        m = roll.rolling(w, min_periods=w).mean().to_numpy()
        d = roll.rolling(w, min_periods=w).std().to_numpy()
        take = rng >= idx[0]
        rows = rng[take]
        mu[rows], sd[rows], sv[rows] = m[take], d[take], sp[take]
        b1a[rows], b2a[rows] = b1, b2
        valid[rows] = seg[rows - w + 1] == seg[rows]
    out["s"] = sv
    out["mu"], out["sd"], out["valid"] = mu, sd, valid & ~np.isnan(sv)
    out["b1"], out["b2"] = b1a, b2a
    out["cross"] = out["ewt_cross"] + np.abs(b1a) * out["mtx_cross"] + np.abs(b2a) * out["qff_cross"]
    out["fee"] = out["ewt_fee"] + np.abs(b1a) * out["mtx_fee"] + np.abs(b2a) * out["qff_fee"]
    return out


def spread_with(frame: pd.DataFrame, row: int, b1: float, b2: float, kind: str) -> float:
    if kind == "S2":
        return frame["l_ewt"].iat[row] - b1 * frame["l_tx"].iat[row] - b2 * frame["l_qff"].iat[row]
    return frame["s"].iat[row]


def side_cost(frame: pd.DataFrame, row: int, b1: float, b2: float, kind: str) -> float:
    """One side (both legs) in bps at a fill row, at the position's own betas."""
    if kind == "S2":
        c = (frame["ewt_cross"].iat[row] + frame["ewt_fee"].iat[row]
             + abs(b1) * (frame["mtx_cross"].iat[row] + frame["mtx_fee"].iat[row])
             + abs(b2) * (frame["qff_cross"].iat[row] + frame["qff_fee"].iat[row]))
    else:
        c = frame["cross"].iat[row] + frame["fee"].iat[row]
    return c * 1e4


def crossings(z: np.ndarray, valid: np.ndarray, level: float) -> np.ndarray:
    a = np.abs(z)
    prev = np.concatenate([[np.inf], a[:-1]])
    prev_valid = np.concatenate([[False], valid[:-1]])
    hit = valid & (a >= level) & ((prev < level) | ~prev_valid)
    return np.flatnonzero(hit)


def m1_m2(frame: pd.DataFrame, kind: str) -> dict:
    z = ((frame["s"] - frame["mu"]) / frame["sd"]).to_numpy()
    valid = frame["valid"].to_numpy() & np.isfinite(z)
    rows = crossings(z, valid, 1.5)
    seg = frame["seg"].to_numpy()
    dev = []
    persist = {k: [] for k in PERSIST_K}
    for r in rows:
        d = frame["s"].iat[r] - frame["mu"].iat[r]
        dev.append(abs(d) * 1e4)
        for k in PERSIST_K:
            j = r + k
            if j >= len(frame) or seg[j] != seg[r]:
                continue
            sj = spread_with(frame, j, frame["b1"].iat[r], frame["b2"].iat[r], kind)
            persist[k].append((sj - frame["mu"].iat[r]) / d)
    rt = 2 * (frame["cross"].to_numpy() + frame["fee"].to_numpy())[valid] * 1e4
    cost_rt = float(np.nanmedian(rt))
    return {
        "crossings": len(rows),
        "dev_median_bps": float(np.median(dev)) if dev else np.nan,
        "rt_cost_median_bps": cost_rt,
        "dev_over_cost": float(np.median(dev) / cost_rt) if dev else np.nan,
        **{f"persist_{k}": float(np.median(v)) if v else np.nan for k, v in persist.items()},
        "sd_median_bps": float(np.nanmedian(frame["sd"].to_numpy()[valid]) * 1e4),
        "cross_side_median_bps": float(np.nanmedian(frame["cross"].to_numpy()[valid]) * 1e4),
    }


def toy_trades(frame: pd.DataFrame, kind: str, entry: float, delay: int) -> pd.DataFrame:
    """The engine's rule on the toy frame: short when z - d/sd > e, cover when
    z + d/sd < -x (and mirrored), fill at the close k bars after the signal."""
    sdv = frame["sd"].to_numpy()
    z = ((frame["s"] - frame["mu"]) / frame["sd"]).to_numpy()
    shift = frame["cross"].to_numpy() / sdv
    z_short, z_long = z - shift, z + shift
    valid = frame["valid"].to_numpy() & np.isfinite(z) & np.isfinite(shift)
    seg = frame["seg"].to_numpy()
    ts = frame.index.as_unit("ns").asi8
    n = len(frame)
    max_ns = (MAX_ENTRY_DELAY_MIN + delay) * 60e9
    trades = []
    cancelled = 0
    t = 0
    while t < n:
        if not valid[t]:
            t += 1
            continue
        if z_short[t] > entry:
            side = 1  # short the spread
        elif z_long[t] < -entry:
            side = -1
        else:
            t += 1
            continue
        fi = t + delay
        if fi >= n or seg[fi] != seg[t] or ts[fi] - ts[t] > max_ns:
            cancelled += 1
            t += 1
            continue
        b1, b2 = frame["b1"].iat[t], frame["b2"].iat[t]
        s_in = spread_with(frame, fi, b1, b2, kind)
        u = fi
        while u < n and not (valid[u] and ((side > 0 and z_long[u] < -EXIT_Z) or (side < 0 and z_short[u] > EXIT_Z))):
            u += 1
        fo = min(u + delay, n - 1)
        s_out = spread_with(frame, fo, b1, b2, kind)
        trades.append({
            "signal_ts": frame.index[t], "entry_ts": frame.index[fi], "exit_ts": frame.index[fo],
            "side": side, "z_signal": z[t], "gross_bps": side * (s_in - s_out) * 1e4,
            "rt_cost_bps": side_cost(frame, fi, b1, b2, kind) + side_cost(frame, fo, b1, b2, kind),
            "bars_held": fo - fi,
            "hours_held": (ts[fo] - ts[fi]) / 3.6e12,
            "crossed_gap": bool(seg[fo] != seg[fi]), "open_at_end": u >= n,
        })
        if u >= n:
            break  # still open at the end of the sample: nothing after it
        t = max(fo, t + 1)
    out = pd.DataFrame(trades)
    out.attrs["cancelled"] = cancelled
    return out


def summarize(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {"trades": 0}
    row = {"trades": len(tr), "cancelled": tr.attrs.get("cancelled", 0),
           "gross_mean_bps": tr["gross_bps"].mean(),
           "rt_cost_mean_bps": tr["rt_cost_bps"].mean(),
           "sub_cost_share": float((tr["gross_bps"] < tr["rt_cost_bps"]).mean()),
           "hours_held_median": float(tr["hours_held"].median())}
    for m in COST_MULTS:
        net = tr["gross_bps"] - m * tr["rt_cost_bps"]
        row[f"net_mean_bps_x{m}"] = net.mean()
        row[f"net_sum_bps_x{m}"] = net.sum()
    return row


def main(calibrate_only: bool = False) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {"ctrl_ccf_umc": build_ctrl()} if calibrate_only else build_frames()
    lines = []
    p = lines.append

    p("Positive control first (plan amendment 2): toy ccf_umc w1560 e1.5 x0.5 at k=0")
    p("  engine ccf_umc_best: 80 trades, gross 134.5 bps, cost 52.1, net 82.4, held 46.9 h median")
    fr = rolling_z(frames["ctrl_ccf_umc"], 1560, None)
    cal = summarize(toy_trades(fr, "ctrl", 1.5, 0))
    p(f"  toy: {cal['trades']} trades, gross {cal['gross_mean_bps']:.1f} bps, cost {cal['rt_cost_mean_bps']:.1f}, "
      f"net {cal['net_mean_bps_x1.0']:.1f}, held {cal['hours_held_median']:.1f} h median")
    ok = abs(cal["trades"] / 80 - 1) <= 0.2 and abs(cal["gross_mean_bps"] / 134.5 - 1) <= 0.25
    p(f"  calibration {'PASSES' if ok else 'FAILS'} (trades within 20%, gross within 25%)")
    if calibrate_only or not ok:
        print("\n".join(lines))
        return 0 if ok else 3

    base, ewt = frames["_base"], frames["_ewt"]
    p("\nTX vs EWT, stage 0 (docs/tx_ewt_plan.md)")
    p(f"bars: {base.index.min()} .. {base.index.max()}; sessions {base['session'].nunique()}")
    p(f"EWT RTH minutes with trades{' and quotes' if EWT_QUOTES.exists() else ' (1-cent spread assumed, no quotes)'}: {len(ewt):,}; with a TX price in the session: {len(base):,}; "
      f"TX printed natively in {base['tx_native'].mean():.1%} of them, QFF in {base['qff_native'].mean():.1%}")
    hs = (base["avg_ask"] - base["avg_bid"]) / 2
    p(f"EWT price median {base['close'].median():.2f}; quoted half-spread median {hs.median()*100:.2f} c "
      f"({base['ewt_cross'].median()*1e4:.2f} bps); per side bps (cross + fee): "
      f"EWT {base['ewt_cross'].median()*1e4:.2f} + {base['ewt_fee'].median()*1e4:.2f}, "
      f"MTX {base['mtx_cross'].median()*1e4:.2f} + {base['mtx_fee'].median()*1e4:.2f}, "
      f"QFF {base['qff_cross'].median()*1e4:.2f} + {base['qff_fee'].median()*1e4:.2f}")
    p(f"TX median {base['tx'].median():.0f}, QFF median {base['qff'].median():.0f}, FX median {base['fx'].median():.3f}")

    if EWT_TV.exists():
        tv = read_bars(EWT_TV)
        ov = ewt[["close"]].join(tv[["close"]].rename(columns={"close": "tv"}), how="inner")
        diff = (ov["close"] - ov["tv"]).abs()
        p(f"cross-check IBKR vs tvdatafeed EWT closes: {len(ov):,} common minutes, "
          f"median |diff| {diff.median():.4f}, p99 {diff.quantile(0.99):.4f}, corr of 1m returns "
          f"{ov['close'].pct_change().corr(ov['tv'].pct_change()):.4f}")

    betas = session_betas(frames["S2"])
    b = pd.DataFrame(betas, index=["b_tx", "b_qff"]).T
    p(f"S2 betas over {len(b)} sessions: b_tx median {b['b_tx'].median():.3f} "
      f"(p10 {b['b_tx'].quantile(.1):.3f}, p90 {b['b_tx'].quantile(.9):.3f}); "
      f"b_qff median {b['b_qff'].median():.3f} (p10 {b['b_qff'].quantile(.1):.3f}, p90 {b['b_qff'].quantile(.9):.3f})")
    b.to_csv(OUT / "stage0_betas.csv")

    metric_rows, cell_rows, all_trades = [], [], []
    for name in ("S1", "S2", "ctrl_ccf_umc"):
        windows = WINDOWS + ((1560,) if name == "ctrl_ccf_umc" else ())
        for w in windows:
            fr = rolling_z(frames[name], w, betas if name == "S2" else None)
            metric_rows.append({"spread": name, "w": w, **m1_m2(fr, name)})
            for e in ENTRIES:
                for k in DELAYS:
                    tr = toy_trades(fr, name, e, k)
                    cell_rows.append({"spread": name, "w": w, "entry": e, "delay": k, **summarize(tr)})
                    if not tr.empty:
                        tr.insert(0, "cell", f"{name}_w{w}_e{e}_d{k}")
                        all_trades.append(tr)

    metrics = pd.DataFrame(metric_rows)
    cells = pd.DataFrame(cell_rows)
    trades = pd.concat(all_trades, ignore_index=True)
    metrics.to_csv(OUT / "stage0_metrics.csv", index=False)
    cells.to_csv(OUT / "stage0_cells.csv", index=False)
    trades.to_csv(OUT / "stage0_trades.csv", index=False)

    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.float_format", "{:.2f}".format):
        p("\nM1/M2 (crossings of |z| = 1.5)")
        p(metrics.to_string(index=False))
        p("\nM3 toy trade")
        p(cells.to_string(index=False))
        trades["month"] = pd.to_datetime(trades["entry_ts"]).dt.tz_convert(TAIPEI_TZ).dt.strftime("%m")
        trades["net_x1"] = trades["gross_bps"] - trades["rt_cost_bps"]
        for k in (0, 5):
            p(f"\nmonthly net bps (x1 cost), delay {k}")
            dk = trades[trades["cell"].str.endswith(f"_d{k}")]
            p(dk.pivot_table(index="cell", columns="month", values="net_x1", aggfunc="sum").round(0).to_string())

    p("\nkill rules (an idea dies only if S1 and S2 both fail the same rule)")
    for name in ("S1", "S2"):
        mm = metrics[metrics["spread"] == name]
        cc = cells[(cells["spread"] == name) & (cells["delay"] == 5)]
        k1 = bool((mm["dev_over_cost"] < 2.0).all())
        k2 = bool((cc["net_mean_bps_x1.0"].fillna(-1) <= 0).all())
        k3 = bool((mm["persist_5"] < 0.5).all())
        p(f"  {name}: K1 dev<2x cost {k1}; K2 no positive net at +5 {k2}; K3 persist_5<0.5 {k3}")

    text = "\n".join(lines)
    (OUT / "stage0_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(calibrate_only="--calibrate" in sys.argv))
