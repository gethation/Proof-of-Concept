"""Stage 0 of docs/srf_basket_plan.md: 0050 ETF futures (SRF/NYF) vs a TX + QFF hedge.

The toy trade is the one tx-ewt calibrated against the engine (branch tx-ewt,
scripts/research/tx_ewt_stage0.py, plan amendment 2): enter when
z - d/sd > e, cover through the mean to z + d/sd < -x, fill k bars after the
signal. It is re-run on ccf_umc first and must reproduce ccf_umc_best before
any SRF number is printed. Additions here: betas per trade date, dividend
forward-adjustment, segment breaks at monthly expiries with positions closed
at a segment's last bar, sub-tick share, native-print share at fills.

Writes data/runs/study_srf_basket/stage0_{report.txt,metrics.csv,cells.csv,trades.csv,betas.csv}.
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

BARS = paths.TAIFEX / "srf_basket_1m_bycontract.csv.gz"
OUT = paths.RUNS / "study_srf_basket"
MAIN = Path(r"C:\Users\huang\workplace\Proof of Concept")  # refreshed bars live in the main checkout
NY = "America/New_York"

TAIFEX_FEE_TWD = 88.0
ALT_FEE_TWD = 30.0
TAIFEX_TAX = 2e-5
MULT = {"SRF": 1000, "NYF": 10000, "TX": 50, "QFF": 100, "CDF": 2000}  # TX costed as MTX
IBKR_PER_SHARE = 0.005
SELL_SEC = 0.0000278
SELL_TAF_PER_SHARE = 0.000166
MAX_WINDOW_GAP_DAYS = 3.3
MAX_ENTRY_DELAY_MIN = 15.0
EXIT_Z = 0.5
WINDOWS = (995, 1990)
ENTRIES = (1.5, 2.0)
DELAYS = (0, 1, 5)
COST_MULTS = (1.0, 1.5, 2.0)
PERSIST_K = (1, 5, 30, 995)
BETA_DAYS = 5

# cumulative cash dividends added from the ex-date's trade date on (plan, Data)
DIVIDENDS = {
    "SRF": [("2026-01-22", 1.0), ("2026-07-21", 0.6)],
    "NYF": [("2026-01-22", 1.0), ("2026-07-21", 0.6)],
    "QFF": [("2026-03-17", 6.0), ("2026-06-11", 6.0), ("2026-09-16", 7.0)],
    "CDF": [("2026-03-17", 6.0), ("2026-06-11", 6.0), ("2026-09-16", 7.0)],
}

SPREADS = {  # name -> (thin leg, hedge legs); betas None = fixed 1-for-1
    "S1": ("SRF", ("TX",)),
    "S2": ("SRF", ("TX", "QFF")),
    "N2": ("NYF", ("TX", "QFF")),
    "D1": ("SRF", ("NYF",)),
    "D2": ("QFF", ("CDF",)),
}
FIXED = {"D1", "D2"}
JUDGED = ("S1", "S2", "N2")


# ---------------------------------------------------------------- ticks and fees
def stock_futures_tick(price: np.ndarray) -> np.ndarray:
    return np.select([price < 10, price < 50, price < 100, price < 500, price < 1000],
                     [0.01, 0.05, 0.1, 0.5, 1.0], default=5.0)


def etf_tick(price: np.ndarray) -> np.ndarray:
    return np.where(price < 50, 0.01, 0.05)


def tick_of(product: str, price: np.ndarray) -> np.ndarray:
    if product in ("SRF", "NYF"):
        return etf_tick(price)
    if product == "TX":
        return np.ones_like(price)
    return stock_futures_tick(price)


def cross_frac(product: str, price: np.ndarray) -> np.ndarray:
    return 0.5 * tick_of(product, price) / price


def fee_frac(product: str, price: np.ndarray, fee_twd: float = TAIFEX_FEE_TWD) -> np.ndarray:
    return TAIFEX_TAX + fee_twd / (price * MULT[product])


# ---------------------------------------------------------------- data
def contract_choice(bars: pd.DataFrame, product: str) -> tuple[pd.DataFrame, list[str]]:
    """Rows of the traded contract per trade date: front month, next month on its last day."""
    b = bars[bars["product"] == product]
    end = b["trade_date"].max()
    last_day = b.groupby("contract_month")["trade_date"].max().to_dict()
    months_on = b.groupby("trade_date")["contract_month"].unique().to_dict()
    # A month expired only if it was the front month on its last trading day: a
    # thin deferred month that merely stops printing near the sample end is not.
    expired = {m for m, d in last_day.items() if d < end and m == min(months_on[d])}
    expiries = sorted(last_day[m] for m in expired)
    use = {}
    for d, months in months_on.items():
        live = sorted(months)
        use[d] = live[1] if live[0] in expired and last_day[live[0]] == d else live[0]
    pick = b[b["contract_month"].eq(b["trade_date"].map(use))].copy()
    adj = np.zeros(len(pick))
    for ex, amount in DIVIDENDS.get(product, []):
        adj += np.where(pick["trade_date"].to_numpy() >= ex, amount, 0.0)
    pick["close"] = pick["close"] + adj
    pick["raw_close"] = pick["close"] - adj
    return pick.set_index("timestamp").sort_index(), expiries


def build_frame() -> tuple[pd.DataFrame, dict]:
    bars = pd.read_csv(BARS, dtype={"contract_month": str})
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    legs, expiries = {}, {}
    for p in MULT:
        legs[p], expiries[p] = contract_choice(bars, p)
    tx = legs["TX"]
    hhmm = tx.index.strftime("%H:%M")
    common = ((tx["session"] == "night") & ((hhmm >= "17:25") | (hhmm <= "04:59"))) | \
             ((tx["session"] == "day") & (hhmm >= "08:45") & (hhmm <= "13:44"))
    base = tx.loc[common, ["trade_date", "session", "close", "raw_close"]].rename(
        columns={"close": "TX", "raw_close": "TX_raw"})
    base["skey"] = base["trade_date"] + "_" + base["session"]
    for p in ("SRF", "NYF", "QFF", "CDF"):
        leg = legs[p][["close", "raw_close"]].rename(columns={"close": p, "raw_close": f"{p}_raw"})
        leg = leg[~leg.index.duplicated()]
        base = base.join(leg, how="left")
        base[f"{p}_native"] = base[p].notna()
        base[[p, f"{p}_raw"]] = base.groupby("skey")[[p, f"{p}_raw"]].ffill()
    exp_days = set(expiries["TX"])
    td = base["trade_date"].to_numpy()
    gap_days = np.diff(base.index.as_unit("ns").asi8) / 86_400e9
    new_seg = np.concatenate([[True], (gap_days > MAX_WINDOW_GAP_DAYS) |
                              ((td[1:] != td[:-1]) & np.isin(td[1:], list(exp_days)))])
    base["seg"] = np.cumsum(new_seg) - 1
    for p in MULT:
        base[f"l_{p}"] = np.log(base[p])
    return base, expiries


# ---------------------------------------------------------------- betas and z
def date_betas(base: pd.DataFrame, thin: str, hedges: tuple[str, ...]) -> dict:
    cols = [f"l_{thin}"] + [f"l_{h}" for h in hedges]
    five = base[["skey", "trade_date", *cols]].dropna().copy()
    five["bucket"] = five.index.floor("5min")
    five = five.groupby(["skey", "bucket"]).last()
    rets = five.groupby(level="skey")[cols].diff().dropna()
    rets["trade_date"] = five.loc[rets.index, "trade_date"].to_numpy()
    by_date = {d: g for d, g in rets.groupby("trade_date")}
    dates = sorted(base["trade_date"].unique())
    betas = {}
    for i, d in enumerate(dates):
        if i < BETA_DAYS:
            continue
        hist = pd.concat([by_date[p] for p in dates[i - BETA_DAYS:i] if p in by_date])
        if len(hist) < 100:
            continue
        b, *_ = np.linalg.lstsq(hist[cols[1:]].to_numpy(), hist[cols[0]].to_numpy(), rcond=None)
        betas[d] = tuple(float(v) for v in b)
    return betas


def cost_columns(fr: pd.DataFrame, thin: str, hedges: tuple[str, ...], beta: np.ndarray) -> None:
    """Per-side crossing and fee fractions of the thin leg's notional at each row."""
    px = fr[thin].to_numpy()
    fr["cross"] = cross_frac(thin, px)
    fr["fee"] = fee_frac(thin, px)
    fr["thin_fee"] = fee_frac(thin, px) - TAIFEX_TAX
    for j, h in enumerate(hedges):
        hp = fr[h].to_numpy()
        fr["cross"] += np.abs(beta[:, j]) * cross_frac(h, hp)
        fr["fee"] += np.abs(beta[:, j]) * fee_frac(h, hp)
    fr["thin_tick_bps"] = tick_of(thin, px) / px * 1e4


def spread_frame(base: pd.DataFrame, name: str, w: int, betas: dict | None) -> pd.DataFrame:
    thin, hedges = SPREADS[name]
    need = [thin, *hedges]
    fr = base.dropna(subset=need).copy()
    lt = fr[f"l_{thin}"].to_numpy()
    lh = np.column_stack([fr[f"l_{h}"].to_numpy() for h in hedges])
    n = len(fr)
    seg = fr["seg"].to_numpy()
    s = np.full(n, np.nan)
    mu = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    beta = np.full((n, len(hedges)), np.nan)
    valid = np.zeros(n, dtype=bool)
    if betas is None:
        beta[:] = 1.0
        s = lt - lh.sum(axis=1)
        roll = pd.Series(s)
        mu = roll.rolling(w, min_periods=w).mean().to_numpy()
        sd = roll.rolling(w, min_periods=w).std().to_numpy()
        first = np.arange(n) - w + 1
        ok = first >= 0
        valid[ok] = seg[first[ok]] == seg[ok]
    else:
        td = fr["trade_date"].to_numpy()
        for d in pd.unique(td):
            if d not in betas:
                continue
            idx = np.flatnonzero(td == d)
            lo = idx[0] - w + 1
            if lo < 0:
                continue
            b = np.array(betas[d])
            rng = np.arange(lo, idx[-1] + 1)
            sp = lt[rng] - lh[rng] @ b
            roll = pd.Series(sp)
            m = roll.rolling(w, min_periods=w).mean().to_numpy()
            dv = roll.rolling(w, min_periods=w).std().to_numpy()
            take = rng >= idx[0]
            rows = rng[take]
            s[rows], mu[rows], sd[rows] = sp[take], m[take], dv[take]
            beta[rows] = b
            valid[rows] = seg[rows - w + 1] == seg[rows]
    fr["s"], fr["mu"], fr["sd"] = s, mu, sd
    fr["valid"] = valid & np.isfinite(s) & np.isfinite(sd) & (sd > 0)
    for j in range(len(hedges)):
        fr[f"b{j + 1}"] = beta[:, j]
    cost_columns(fr, thin, hedges, beta)
    fr.attrs["thin"], fr.attrs["hedges"] = thin, hedges
    return fr


def spread_at(fr: pd.DataFrame, row: int, b: np.ndarray) -> float:
    thin, hedges = fr.attrs["thin"], fr.attrs["hedges"]
    return fr[f"l_{thin}"].iat[row] - sum(b[j] * fr[f"l_{h}"].iat[row] for j, h in enumerate(hedges))


def side_cost_at(fr: pd.DataFrame, row: int, b: np.ndarray) -> tuple[float, float]:
    """One side, all legs, in bps at a fill row at the position's own betas; and the thin fee part."""
    thin, hedges = fr.attrs["thin"], fr.attrs["hedges"]
    px = np.array([fr[thin].iat[row]])
    c = cross_frac(thin, px)[0] + fee_frac(thin, px)[0]
    for j, h in enumerate(hedges):
        hp = np.array([fr[h].iat[row]])
        c += abs(b[j]) * (cross_frac(h, hp)[0] + fee_frac(h, hp)[0])
    return c * 1e4, (fee_frac(thin, px)[0] - TAIFEX_TAX) * 1e4


# ---------------------------------------------------------------- metrics and toy
def crossings(z: np.ndarray, valid: np.ndarray, level: float) -> np.ndarray:
    a = np.abs(z)
    prev = np.concatenate([[np.inf], a[:-1]])
    prev_valid = np.concatenate([[False], valid[:-1]])
    return np.flatnonzero(valid & (a >= level) & ((prev < level) | ~prev_valid))


def metrics(fr: pd.DataFrame) -> dict:
    z = ((fr["s"] - fr["mu"]) / fr["sd"]).to_numpy()
    valid = fr["valid"].to_numpy() & np.isfinite(z)
    rows = crossings(z, valid, 1.5)
    seg = fr["seg"].to_numpy()
    nb = len(fr.attrs["hedges"])
    dev, persist = [], {k: [] for k in PERSIST_K}
    for r in rows:
        d = fr["s"].iat[r] - fr["mu"].iat[r]
        dev.append(abs(d) * 1e4)
        b = np.array([fr[f"b{j + 1}"].iat[r] for j in range(nb)])
        for k in PERSIST_K:
            j = r + k
            if j < len(fr) and seg[j] == seg[r]:
                persist[k].append((spread_at(fr, j, b) - fr["mu"].iat[r]) / d)
    rt = 2 * (fr["cross"].to_numpy() + fr["fee"].to_numpy())[valid] * 1e4
    cost = float(np.nanmedian(rt))
    sdm = float(np.nanmedian(fr["sd"].to_numpy()[valid]) * 1e4)
    return {"bars": int(valid.sum()), "crossings": len(rows),
            "sd_median_bps": sdm, "rt_cost_median_bps": cost, "M0_sd_over_cost": sdm / cost,
            "dev_median_bps": float(np.median(dev)) if dev else np.nan,
            "M1_dev_over_cost": float(np.median(dev) / cost) if dev else np.nan,
            **{f"M2_persist_{k}": float(np.median(v)) if v else np.nan for k, v in persist.items()},
            "thin_tick_bps_median": float(np.nanmedian(fr["thin_tick_bps"].to_numpy()[valid]))}


def toy_trades(fr: pd.DataFrame, entry: float, delay: int, force_seg_exit: bool) -> pd.DataFrame:
    sdv = fr["sd"].to_numpy()
    z = ((fr["s"] - fr["mu"]) / fr["sd"]).to_numpy()
    shift = fr["cross"].to_numpy() / sdv
    z_short, z_long = z - shift, z + shift
    valid = fr["valid"].to_numpy() & np.isfinite(z) & np.isfinite(shift)
    seg = fr["seg"].to_numpy()
    ts = fr.index.as_unit("ns").asi8
    n = len(fr)
    nb = len(fr.attrs["hedges"])
    thin = fr.attrs["thin"]
    native = fr[f"{thin}_native"].to_numpy() if f"{thin}_native" in fr else np.ones(n, bool)
    sess = fr["session"].to_numpy() if "session" in fr else np.array(["?"] * n)
    seg_last = np.concatenate([seg[1:] != seg[:-1], [True]])
    max_ns = (MAX_ENTRY_DELAY_MIN + delay) * 60e9
    trades, cancelled, t = [], 0, 0
    while t < n:
        if not valid[t]:
            t += 1
            continue
        if z_short[t] > entry:
            side = 1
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
        b = np.array([fr[f"b{j + 1}"].iat[t] for j in range(nb)])
        s_in = spread_at(fr, fi, b)
        u, forced = fi, False
        while u < n and not (valid[u] and ((side > 0 and z_long[u] < -EXIT_Z) or (side < 0 and z_short[u] > EXIT_Z))):
            if force_seg_exit and seg_last[u]:
                forced = True
                break
            u += 1
        open_at_end = u >= n  # still open when the sample ends: marked to the last bar, as tx-ewt's toy does
        u = min(u, n - 1)
        fo = u if forced else min(u + delay, n - 1)
        if force_seg_exit and seg[fo] != seg[u]:
            fo = u + int(np.flatnonzero(seg_last[u:])[0])
        s_out = spread_at(fr, fo, b)
        c_in, f_in = side_cost_at(fr, fi, b)
        c_out, f_out = side_cost_at(fr, fo, b)
        trades.append({
            "signal_ts": fr.index[t], "entry_ts": fr.index[fi], "exit_ts": fr.index[fo],
            "side": side, "z_signal": z[t], "gross_bps": side * (s_in - s_out) * 1e4,
            "rt_cost_bps": c_in + c_out, "thin_fee_rt_bps": f_in + f_out,
            "thin_tick_bps": fr["thin_tick_bps"].iat[fi] if "thin_tick_bps" in fr else np.nan,
            "entry_session": sess[fi], "entry_native": bool(native[fi]), "exit_native": bool(native[fo]),
            "forced_exit": forced, "open_at_end": open_at_end,
            "bars_held": fo - fi, "hours_held": (ts[fo] - ts[fi]) / 3.6e12,
        })
        if open_at_end:
            break
        t = max(fo, t + 1)
    out = pd.DataFrame(trades)
    out.attrs["cancelled"] = cancelled
    return out


def summarize(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {"trades": 0}
    row = {"trades": len(tr), "cancelled": tr.attrs.get("cancelled", 0),
           "gross_mean_bps": tr["gross_bps"].mean(), "rt_cost_mean_bps": tr["rt_cost_bps"].mean(),
           "sub_tick_share": float((tr["gross_bps"] < tr["thin_tick_bps"]).mean()),
           "sub_cost_share": float((tr["gross_bps"] < tr["rt_cost_bps"]).mean()),
           "native_entry_share": float(tr["entry_native"].mean()),
           "night_entry_share": float((tr["entry_session"] == "night").mean()),
           "forced_exit_share": float(tr["forced_exit"].mean()),
           "hours_held_median": float(tr["hours_held"].median())}
    for m in COST_MULTS:
        net = tr["gross_bps"] - m * tr["rt_cost_bps"]
        row[f"net_mean_bps_x{m}"] = net.mean()
        row[f"net_t_x{m}"] = net.mean() / (net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 2 else np.nan
    alt = tr["gross_bps"] - (tr["rt_cost_bps"] - tr["thin_fee_rt_bps"] * (1 - ALT_FEE_TWD / TAIFEX_FEE_TWD))
    row["net_mean_bps_fee30"] = alt.mean()
    return row


# ---------------------------------------------------------------- positive control
def read_main_bars(rel: str) -> pd.DataFrame:
    f = pd.read_csv(MAIN / rel)
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True, format="mixed").dt.tz_convert(TAIPEI_TZ)
    f = f[(f["timestamp"] >= pd.Timestamp("2026-01-02", tz=TAIPEI_TZ)) &
          (f["timestamp"] < pd.Timestamp("2026-11-28", tz=TAIPEI_TZ))]
    return f.drop_duplicates("timestamp").set_index("timestamp").sort_index()


def build_ctrl() -> pd.DataFrame:
    umc = read_main_bars("data/bars/nyse/umc_1m.csv")
    ccf = read_main_bars("data/bars/taifex/ccf1_1m.csv")
    ctrl = umc[umc["volume"] > 0][["close"]].rename(columns={"close": "umc"})
    ctrl["session"] = ctrl.index.tz_convert(NY).date
    ctrl = ctrl.join(ccf[["close"]].rename(columns={"close": "ccf"}), how="left")
    ctrl["ccf"] = ctrl.groupby("session")["ccf"].ffill()
    ctrl = ctrl.dropna(subset=["ccf"])
    fx = build_fx_series([(5, MAIN / "data/bars/fxidc/usdtwd_5m.csv"),
                          (15, MAIN / "data/bars/fxidc/usdtwd_15m.csv"),
                          (60, MAIN / "data/bars/fxidc/usdtwd_1h.csv")])
    ctrl["fx"] = asof_fx(fx, ctrl.index, 1)["close"].to_numpy()
    c, u = ctrl["ccf"].to_numpy(), ctrl["umc"].to_numpy()
    ctrl["s"] = np.log(c) - np.log(u * ctrl["fx"].to_numpy())
    ctrl["cross"] = 0.5 * stock_futures_tick(c) / c + 0.005 / u
    ctrl["fee"] = (TAIFEX_TAX + TAIFEX_FEE_TWD / (c * 2000)
                   + IBKR_PER_SHARE / u + 0.5 * (SELL_SEC + SELL_TAF_PER_SHARE / u))
    gaps = np.diff(ctrl.index.as_unit("ns").asi8) / 86_400e9
    ctrl["seg"] = np.concatenate([[0], np.cumsum(gaps > MAX_WINDOW_GAP_DAYS)])
    w = 1560
    ctrl["mu"] = ctrl["s"].rolling(w, min_periods=w).mean()
    ctrl["sd"] = ctrl["s"].rolling(w, min_periods=w).std()
    seg = ctrl["seg"].to_numpy()
    first = np.arange(len(ctrl)) - w + 1
    valid = np.zeros(len(ctrl), bool)
    valid[first >= 0] = seg[first[first >= 0]] == seg[first >= 0]
    ctrl["valid"] = valid
    ctrl["b1"] = 1.0
    ctrl["l_CCF"], ctrl["l_UMCFX"] = np.log(c), np.log(u * ctrl["fx"].to_numpy())
    ctrl["thin_tick_bps"] = stock_futures_tick(c) / c * 1e4
    ctrl.attrs["thin"], ctrl.attrs["hedges"] = "CCF", ("UMCFX",)
    return ctrl


def ctrl_side_cost(fr, row, b):  # the control's own cost model
    return (fr["cross"].iat[row] + fr["fee"].iat[row]) * 1e4, 0.0


def engine_reference() -> dict:
    tr = pd.read_csv(MAIN / "data/runs/ccf_umc_best/trades.csv")
    cost_cols = [c for c in tr.columns if c.startswith(("entry_cost_", "exit_cost_"))]
    gross = tr["gross_pnl"] / tr["entry_notional"] * 1e4
    cost = tr[cost_cols].sum(axis=1) / tr["entry_notional"] * 1e4
    held = (pd.to_datetime(tr["exit_ts"], utc=True) - pd.to_datetime(tr["entry_ts"], utc=True)).dt.total_seconds() / 3600
    return {"trades": len(tr), "gross": gross.mean(), "cost": cost.mean(), "held": held.median()}


# ---------------------------------------------------------------- main
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    p = lines.append

    p("Positive control first (plan): toy ccf_umc w1560 e1.5 x0.5 at k=0 vs the engine's ccf_umc_best")
    ref = engine_reference()
    p(f"  engine: {ref['trades']} trades, gross {ref['gross']:.1f} bps, cost {ref['cost']:.1f}, "
      f"net {ref['gross'] - ref['cost']:.1f}, held {ref['held']:.1f} h median")
    ctrl = build_ctrl()
    global side_cost_at
    real_side_cost = side_cost_at
    side_cost_at = ctrl_side_cost
    cal = summarize(toy_trades(ctrl, 1.5, 0, force_seg_exit=False))
    side_cost_at = real_side_cost
    p(f"  toy: {cal['trades']} trades, gross {cal['gross_mean_bps']:.1f} bps, cost {cal['rt_cost_mean_bps']:.1f}, "
      f"net {cal['net_mean_bps_x1.0']:.1f}, held {cal['hours_held_median']:.1f} h median")
    ok = abs(cal["trades"] / ref["trades"] - 1) <= 0.2 and abs(cal["gross_mean_bps"] / ref["gross"] - 1) <= 0.25
    p(f"  calibration {'PASSES' if ok else 'FAILS'} (trades within 20%, gross within 25%)")
    if not ok:
        print("\n".join(lines))
        return 3

    base, expiries = build_frame()
    p("\nSRF basket, stage 0 (docs/srf_basket_plan.md)")
    p(f"frame: {base.index.min()} .. {base.index.max()}, {len(base):,} TX minutes, "
      f"{base['trade_date'].nunique()} trade dates, {base['seg'].nunique()} segments")
    p(f"expiry trade dates TX {expiries['TX']}")
    for q in ("SRF", "NYF", "QFF", "CDF"):
        if expiries[q] != expiries["TX"]:
            p(f"  WARNING {q} expiries differ: {expiries[q]}")
    for sess in ("night", "day"):
        m = base["session"] == sess
        p(f"{sess}: {m.sum():,} minutes; printed in the minute: " + ", ".join(
            f"{q} {base.loc[m, f'{q}_native'].mean():.1%}" for q in ("SRF", "NYF", "QFF", "CDF")))
    for half, m in (("01..06", base["trade_date"] < "2026-07-01"), ("07..11", base["trade_date"] >= "2026-07-01")):
        nm = m & (base["session"] == "night")
        p(f"  {half} night: SRF printed {base.loc[nm, 'SRF_native'].mean():.1%}, NYF {base.loc[nm, 'NYF_native'].mean():.1%}")
    px = base["SRF_raw"].dropna()
    p(f"SRF price median {px.median():.2f} (min {px.min():.2f}, max {px.max():.2f}); tick 0.05 = "
      f"{(0.05 / px).median() * 1e4:.2f} bps median; NT$88 fee = {(88 / (px * 1000)).median() * 1e4:.2f} bps of SRF, "
      f"{(88 / (px * 10000)).median() * 1e4:.2f} of NYF")

    metric_rows, cell_rows, all_trades, beta_rows = [], [], [], []
    for name in SPREADS:
        thin, hedges = SPREADS[name]
        betas = None if name in FIXED else date_betas(base, thin, hedges)
        if betas:
            bdf = pd.DataFrame(betas, index=[f"b_{h}" for h in hedges]).T
            bdf.insert(0, "spread", name)
            beta_rows.append(bdf)
            p(f"{name} betas over {len(bdf)} dates: " + "; ".join(
                f"{c} median {bdf[c].median():.3f} (p10 {bdf[c].quantile(.1):.3f}, p90 {bdf[c].quantile(.9):.3f})"
                for c in bdf.columns[1:]))
        for w in WINDOWS:
            fr = spread_frame(base, name, w, betas)
            metric_rows.append({"spread": name, "w": w, **metrics(fr)})
            if name in FIXED:
                continue
            for e in ENTRIES:
                for k in DELAYS:
                    tr = toy_trades(fr, e, k, force_seg_exit=True)
                    cell_rows.append({"spread": name, "w": w, "entry": e, "delay": k, **summarize(tr)})
                    if not tr.empty:
                        tr.insert(0, "cell", f"{name}_w{w}_e{e}_d{k}")
                        all_trades.append(tr)

    mets = pd.DataFrame(metric_rows)
    cells = pd.DataFrame(cell_rows)
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    mets.to_csv(OUT / "stage0_metrics.csv", index=False)
    cells.to_csv(OUT / "stage0_cells.csv", index=False)
    trades.to_csv(OUT / "stage0_trades.csv", index=False)
    if beta_rows:
        pd.concat(beta_rows).to_csv(OUT / "stage0_betas.csv")

    show = ["spread", "w", "entry", "delay", "trades", "gross_mean_bps", "rt_cost_mean_bps",
            "net_mean_bps_x1.0", "net_t_x1.0", "net_mean_bps_x1.5", "net_mean_bps_x2.0", "net_mean_bps_fee30",
            "sub_tick_share", "native_entry_share", "night_entry_share", "forced_exit_share", "hours_held_median"]
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.2f}".format):
        p("\nM0-M2 (crossings of |z| = 1.5)")
        p(mets.to_string(index=False))
        p("\nM3 toy trade")
        p(cells[[c for c in show if c in cells.columns]].to_string(index=False))
        if not trades.empty:
            trades["month"] = pd.to_datetime(trades["entry_ts"], utc=True).dt.tz_convert(TAIPEI_TZ).dt.strftime("%m")
            trades["net_x1"] = trades["gross_bps"] - trades["rt_cost_bps"]
            p("\nmonthly net bps sum (x1 cost), delay 5")
            d5 = trades[trades["cell"].str.endswith("_d5")]
            p(d5.pivot_table(index="cell", columns="month", values="net_x1", aggfunc="sum").round(0).to_string())

    p("\nkill rules (the idea dies only if S1, S2 and N2 all fail the same rule)")
    verdict = {}
    for rule in ("K0", "K1", "K2", "K3", "K4"):
        fails = {}
        for name in JUDGED:
            mm = mets[mets["spread"] == name]
            cc = cells[(cells["spread"] == name) & (cells["delay"] == 5)]
            if rule == "K0":
                f = bool((mm["M0_sd_over_cost"] < 1.5).all())
            elif rule == "K1":
                f = bool((mm["M1_dev_over_cost"] < 2.0).all())
            elif rule == "K2":
                f = bool((cc["net_mean_bps_x1.0"].fillna(-1) <= 0).all())
            elif rule == "K3":
                f = bool((mm["M2_persist_5"] < 0.5).all())
            else:
                passing = cc[cc["net_mean_bps_x1.0"].fillna(-1) > 0]
                f = bool(passing.empty or (passing["sub_tick_share"] > 0.15).all())
            fails[name] = f
        verdict[rule] = all(fails.values())
        p(f"  {rule}: " + ", ".join(f"{n} {'fails' if v else 'passes'}" for n, v in fails.items())
          + f" -> {'KILL' if verdict[rule] else 'survives'}")
    p(f"VERDICT: {'KILL' if any(verdict.values()) else 'stage 0 survives'}")

    text = "\n".join(lines)
    (OUT / "stage0_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
