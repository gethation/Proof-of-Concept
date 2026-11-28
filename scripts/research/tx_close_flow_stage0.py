"""Stage 0 of docs/tx_close_flow_plan.md: TX close-window flow and settlement reversal.

Reads the per-contract day-session bars from tx_close_flow_bars.py and writes
data/runs/study_tx_close_flow/stage0_{report.txt,cells.csv,days.csv}.
Everything here follows the plan's clock, windows, costs and kill rules; cells
the plan calls descriptive are labelled so in the report.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

BARS = paths.TAIFEX / "tx_mtx_day_1m_bycontract.csv"
OUT = paths.RUNS / "study_tx_close_flow"

TAIFEX_FEE_TWD = 88.0
TAIFEX_TAX = 2e-5
MTX_MULT = 50
HALF_TICK = 0.5
COST_MULTS = (1.0, 2.0)
DELAYS = (0, 1, 5)
KS = (0.0, 0.005, 0.01)
PRIMARY_K = 0.005

# 00631L AUM anchors, NT$bn (plan, Data). 2026-01-02 is an assumption.
AUM_ANCHORS = {
    "2026-01-02": 40.0, "2026-04-16": 101.6, "2026-05-31": 150.0, "2026-06-12": 200.0,
    "2026-07-03": 254.0, "2026-08-05": 272.7, "2026-11-11": 318.5,
}

# window name -> (signal minute, entry minute at +0, exit minute); entry +n = signal bar + n
WINDOWS = {
    "A_1329_1344": ("13:29", "13:29", "13:44"),
    "B_1324_1329": ("13:24", "13:24", "13:29"),
    "C_1259_1329": ("12:59", "12:59", "13:29"),
    "P_1229_1244": ("12:29", "12:29", "12:44"),  # placebo: same rule at an arbitrary time
}
DESCRIPTIVE = {"B_1324_1329", "C_1259_1329", "P_1229_1244"}


def minute_add(hhmm: str, n: int) -> str:
    t = pd.Timestamp(f"2000-01-01 {hhmm}") + pd.Timedelta(minutes=n)
    return t.strftime("%H:%M")


def load() -> pd.DataFrame:
    bars = pd.read_csv(BARS, dtype={"contract_month": str})
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    bars["hhmm"] = bars["timestamp"].dt.strftime("%H:%M")
    return bars


def contract_calendar(tx: pd.DataFrame) -> tuple[dict, set, str]:
    """Traded contract per day and the set of monthly last trading days."""
    days = sorted(tx["trade_date"].unique())
    last_day = tx.groupby("contract_month")["trade_date"].max().to_dict()
    end = days[-1]
    expired = {m: d for m, d in last_day.items() if d < end}
    month_days = set(expired.values())
    use = {}
    for d in days:
        live = sorted(m for m in tx.loc[tx["trade_date"] == d, "contract_month"].unique()
                      if last_day[m] >= d)
        front = live[0]
        use[d] = live[1] if expired.get(front) == d else front
    return use, month_days, end


def price_table(tx: pd.DataFrame, use: dict, minutes: list[str]) -> pd.DataFrame:
    """Per day: last close at or before each minute, for today's contract and
    (for the cross-day return) the same contract on the previous day."""
    days = sorted(use)
    closes = tx.set_index(["trade_date", "contract_month", "hhmm"])["close"].sort_index()
    by_dc = {k: g.droplevel([0, 1]) for k, g in closes.groupby(level=[0, 1])}
    rows = []
    for i, d in enumerate(days):
        c = use[d]
        s = by_dc.get((d, c))
        row = {"trade_date": d, "contract": c}
        for mnt in minutes:
            hit = s[s.index <= mnt] if s is not None else None
            row[mnt] = float(hit.iloc[-1]) if hit is not None and len(hit) else np.nan
            row[f"{mnt}_native"] = bool(s is not None and mnt in s.index)
        prev = by_dc.get((days[i - 1], c)) if i else None
        for mnt in ("13:29", "13:24", "12:59", "12:29"):
            hit = prev[prev.index <= "13:29"] if prev is not None else None
            row[f"prev_1329_for_{mnt}"] = float(hit.iloc[-1]) if hit is not None and len(hit) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def aum_series(days: pd.Series) -> np.ndarray:
    anchors = pd.Series(AUM_ANCHORS)
    anchors.index = pd.DatetimeIndex(pd.to_datetime(anchors.index)).as_unit("ns")
    t = pd.DatetimeIndex(pd.to_datetime(days)).as_unit("ns")
    x = anchors.index.asi8.astype(float)
    return np.exp(np.interp(t.asi8.astype(float), x, np.log(anchors.to_numpy())))


def side_cost_frac(price: np.ndarray) -> np.ndarray:
    return HALF_TICK / price + TAIFEX_TAX + TAIFEX_FEE_TWD / (price * MTX_MULT)


def ols(x: np.ndarray, y: np.ndarray) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 10:
        return {"n": n, "slope": np.nan, "t": np.nan, "t_hc": np.nan, "corr": np.nan}
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(xtx_inv) * (e @ e) / (n - 2))
    hc = xtx_inv @ (X.T * e**2) @ X @ xtx_inv * n / (n - 2)
    return {"n": n, "slope": beta[1], "t": beta[1] / se[1], "t_hc": beta[1] / np.sqrt(hc[1, 1]),
            "corr": float(np.corrcoef(x, y)[0, 1])}


def tstat(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 2 else np.nan


def window_frame(pt: pd.DataFrame, name: str, delay: int) -> pd.DataFrame:
    sig_m, entry_m, exit_m = WINDOWS[name]
    entry = minute_add(entry_m, delay)
    out = pd.DataFrame({"trade_date": pt["trade_date"]})
    out["signal"] = np.log(pt[sig_m] / pt[f"prev_1329_for_{sig_m}"])
    out["entry_px"] = pt[entry]
    out["exit_px"] = pt[exit_m]
    out["y_bps"] = np.log(out["exit_px"] / out["entry_px"]) * 1e4
    out["cost_rt_bps"] = 2 * side_cost_frac(out["entry_px"].to_numpy()) * 1e4
    out["valid"] = entry < exit_m
    return out


def rule_stats(w: pd.DataFrame, k: float, cost_mult: float, sign: int = 1) -> dict:
    sig = w["signal"].to_numpy()
    pos = np.where(sig >= k, 1, np.where(sig <= -k, -1, 0)) * sign
    if k == 0:
        pos = np.sign(np.nan_to_num(sig)) * sign
    m = (pos != 0) & np.isfinite(sig) & np.isfinite(w["y_bps"].to_numpy()) & w["valid"].to_numpy()
    net = pos[m] * w["y_bps"].to_numpy()[m] - cost_mult * w["cost_rt_bps"].to_numpy()[m]
    px = w["entry_px"].to_numpy()[m]
    return {"trades": int(m.sum()), "mean_net_bps": float(net.mean()) if m.any() else np.nan,
            "t_net": tstat(net), "hit": float((net > 0).mean()) if m.any() else np.nan,
            "sum_net_bps": float(net.sum()),
            "twd_per_mtx": float((net / 1e4 * px * MTX_MULT).sum())}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bars = load()
    tx = bars[bars["product"] == "TX"]
    use, month_days, end = contract_calendar(tx)
    minutes = sorted({minute_add(v[1], d) for v in WINDOWS.values() for d in DELAYS}
                     | {v[0] for v in WINDOWS.values()} | {v[2] for v in WINDOWS.values()})
    pt = price_table(tx, use, minutes)
    pt["weekday"] = pd.to_datetime(pt["trade_date"]).dt.weekday
    pt["set"] = np.where(pt["trade_date"].isin(month_days), "M",
                         np.where(pt["weekday"].isin([2, 4]), "W", "N"))
    pt["aum_bn"] = aum_series(pt["trade_date"])

    lines: list[str] = []
    p = lines.append
    days = pt["trade_date"]
    p(f"TX day sessions {days.min()} .. {days.max()}: {len(pt)} days; "
      f"monthly last trading days in sample: {sorted(month_days)}")
    gaps = pd.to_datetime(days).diff().dt.days
    p(f"calendar gaps > 4 days: {[(days[i], int(g)) for i, g in gaps.items() if g > 4]}")
    stale = {m: 1 - pt[f"{m}_native"].mean() for m in ("13:29", "13:30", "13:34", "13:44", "12:59")}
    p("share of days with no TX print in the minute (price carried from earlier): "
      + ", ".join(f"{m} {v:.1%}" for m, v in stale.items()))
    mtx = bars[(bars["product"] == "MTX") & bars["hhmm"].between("13:30", "13:44")]
    mtx_front = mtx[mtx.apply(lambda r: use.get(r["trade_date"]) == r["contract_month"], axis=1)]
    p(f"MTX trades 13:30-13:44 in the traded contract, median per day: "
      f"{mtx_front.groupby('trade_date')['trade_count'].sum().median():.0f}; "
      f"TX: {tx[tx['hhmm'].between('13:30', '13:44') & tx.apply(lambda r: use.get(r['trade_date']) == r['contract_month'], axis=1)].groupby('trade_date')['trade_count'].sum().median():.0f}")
    p(f"cost per round trip at 1x (MTX sizing), median: "
      f"{np.nanmedian(2 * side_cost_frac(pt['13:29'].to_numpy()) * 1e4):.2f} bps")
    p("")

    cells = []
    for name in WINDOWS:
        for delay in DELAYS:
            w = window_frame(pt, name, delay)
            if not w["valid"].any():
                continue
            reg = ols(w["signal"].to_numpy() * 100, w["y_bps"].to_numpy())  # bps per 1% signal
            for k in KS:
                for cm in COST_MULTS:
                    cells.append({"hyp": "H1", "window": name, "delay": delay, "k": k,
                                  "cost_mult": cm, "descriptive": name in DESCRIPTIVE,
                                  **{f"reg_{a}": b for a, b in reg.items()},
                                  **rule_stats(w, k, cm)})
    cells = pd.DataFrame(cells)

    # --- H1 primary
    p("== H1 rebalancing momentum, window A (13:29 -> 13:44), slope in bps of y per 1% of r")
    for delay in DELAYS:
        w = window_frame(pt, "A_1329_1344", delay)
        reg = ols(w["signal"].to_numpy() * 100, w["y_bps"].to_numpy())
        p(f"  +{delay}: n {reg['n']}, slope {reg['slope']:.2f} bps/%, t {reg['t']:.2f} "
          f"(HC {reg['t_hc']:.2f}), corr {reg['corr']:.3f}")
    p("  rule cells (window A):")
    sub = cells[(cells["window"] == "A_1329_1344")]
    p(sub.assign(k_pct=sub["k"] * 100)[["delay", "k_pct", "cost_mult", "trades", "mean_net_bps", "t_net", "hit", "twd_per_mtx"]]
      .to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    w1 = window_frame(pt, "A_1329_1344", 1)
    reg1 = ols(w1["signal"].to_numpy() * 100, w1["y_bps"].to_numpy())
    k1 = reg1["t"] >= 2
    prim = rule_stats(w1, PRIMARY_K, 2.0)
    k2 = prim["mean_net_bps"] > 0
    big = w1["signal"].abs().nlargest(5).index
    w_drop = w1.drop(index=big)
    reg_drop = ols(w_drop["signal"].to_numpy() * 100, w_drop["y_bps"].to_numpy())
    h1_mask = pd.to_datetime(w1["trade_date"]) < pd.Timestamp("2026-07-01")
    half1 = rule_stats(w1[h1_mask], PRIMARY_K, 1.0)
    half2 = rule_stats(w1[~h1_mask], PRIMARY_K, 1.0)
    k3 = (np.sign(reg_drop["slope"]) == np.sign(reg1["slope"]) and reg_drop["t"] >= 1.5
          and np.sign(half1["mean_net_bps"]) == np.sign(half2["mean_net_bps"]))
    p(f"  K1 slope t at +1 = {reg1['t']:.2f} (need >= 2): {'PASS' if k1 else 'FAIL'}")
    p(f"  K2 rule k=0.5% +1 2x cost mean net = {prim['mean_net_bps']:.2f} bps over "
      f"{prim['trades']} trades (need > 0): {'PASS' if k2 else 'FAIL'}")
    p(f"  K3 drop top-5 |r| days: slope {reg_drop['slope']:.2f}, t {reg_drop['t']:.2f}; "
      f"halves mean net (1x) {half1['mean_net_bps']:.2f} ({half1['trades']}) / "
      f"{half2['mean_net_bps']:.2f} ({half2['trades']}): {'PASS' if k3 else 'FAIL'}")
    p(f"  top-5 |r| days: " + ", ".join(
        f"{w1.loc[i, 'trade_date']} r {w1.loc[i, 'signal']*100:+.2f}% y {w1.loc[i, 'y_bps']:+.1f}bps"
        for i in big))

    # --- M1 mechanism
    flow = 2 * pt["aum_bn"].to_numpy() * w1["signal"].to_numpy()  # NT$bn traded
    reg_f = ols(flow, w1["y_bps"].to_numpy())
    reg_h1 = ols(w1.loc[h1_mask, "signal"].to_numpy() * 100, w1.loc[h1_mask, "y_bps"].to_numpy())
    reg_h2 = ols(w1.loc[~h1_mask, "signal"].to_numpy() * 100, w1.loc[~h1_mask, "y_bps"].to_numpy())
    p(f"  M1 slope on AUM-scaled flow: {reg_f['slope']:.3f} bps per NT$bn, t {reg_f['t']:.2f} "
      f"(vs t {reg1['t']:.2f} on r); slope on r 01..06 {reg_h1['slope']:.2f} (t {reg_h1['t']:.2f}, "
      f"AUM ~{pt.loc[h1_mask, 'aum_bn'].median():.0f}bn) vs 07..11 {reg_h2['slope']:.2f} "
      f"(t {reg_h2['t']:.2f}, AUM ~{pt.loc[~h1_mask, 'aum_bn'].median():.0f}bn)")
    p("")

    p("== H1 descriptive windows (slope bps per 1% of signal; rule k=0.5%, 1x and 2x cost)")
    for name in ("B_1324_1329", "C_1259_1329", "P_1229_1244"):
        for delay in DELAYS:
            w = window_frame(pt, name, delay)
            if not w["valid"].any():
                continue
            reg = ols(w["signal"].to_numpy() * 100, w["y_bps"].to_numpy())
            a, b = rule_stats(w, PRIMARY_K, 1.0), rule_stats(w, PRIMARY_K, 2.0)
            p(f"  {name} +{delay}: slope {reg['slope']:.2f} t {reg['t']:.2f}; "
              f"rule {a['trades']} trades, net {a['mean_net_bps']:.2f} / {b['mean_net_bps']:.2f} bps "
              f"(t {a['t_net']:.2f})")
    p("")

    # --- H2 settlement reversal
    p("== H2 settlement reversal: y1 = 12:59 -> 13:29, R2 = fade y1 from 13:29(+d) to 13:44")
    y1 = np.log(pt["13:29"] / pt["12:59"]) * 1e4
    for s in ("M", "W", "N"):
        m = pt["set"] == s
        p(f"  set {s}: {m.sum()} days, mean |y1| {y1[m].abs().mean():.1f} bps, sd y1 {y1[m].std():.1f}")
    h2_rows = []
    for delay in DELAYS:
        w = window_frame(pt, "A_1329_1344", delay)
        w["signal"] = y1 / 1e4
        for cm in COST_MULTS:
            for grp, mask in (("M+W", pt["set"].isin(["M", "W"])), ("M", pt["set"] == "M"),
                              ("N", pt["set"] == "N"), ("all", pt["set"].notna())):
                st = rule_stats(w[mask.to_numpy()], 0.0, cm, sign=-1)
                h2_rows.append({"hyp": "H2", "window": "R2_fade", "delay": delay, "group": grp,
                                "cost_mult": cm, **st})
    h2 = pd.DataFrame(h2_rows)
    p(h2[["delay", "group", "cost_mult", "trades", "mean_net_bps", "t_net", "hit"]]
      .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    w = window_frame(pt, "A_1329_1344", 1)
    gross = -np.sign(y1) * w["y_bps"]
    sw, sn = gross[pt["set"].isin(["M", "W"])].dropna(), gross[pt["set"] == "N"].dropna()
    diff_t = (sw.mean() - sn.mean()) / np.sqrt(sw.var() / len(sw) + sn.var() / len(sn))
    r2 = h2[(h2["delay"] == 1) & (h2["group"] == "M+W") & (h2["cost_mult"] == 2.0)].iloc[0]
    k4 = r2["mean_net_bps"] > 0 and r2["t_net"] >= 2 and diff_t >= 2
    p(f"  K4 R2 on M+W +1 2x: mean net {r2['mean_net_bps']:.2f} bps t {r2['t_net']:.2f}; "
      f"gross M+W minus N {sw.mean() - sn.mean():.2f} bps, t {diff_t:.2f}: {'PASS' if k4 else 'FAIL'}")
    S = pt["set"].isin(["M", "W"]).astype(float).to_numpy()
    X = np.column_stack([np.ones(len(pt)), w1["signal"].to_numpy() * 100, y1.to_numpy(), S * y1.to_numpy()])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(w["y_bps"].to_numpy())
    beta, *_ = np.linalg.lstsq(X[ok], w["y_bps"].to_numpy()[ok], rcond=None)
    e = w["y_bps"].to_numpy()[ok] - X[ok] @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X[ok].T @ X[ok])) * (e @ e) / (ok.sum() - 4))
    p("  joint y2(+1) = a + b*r[%] + c*y1[bps] + d*S*y1: " + ", ".join(
        f"{n} {v:.3f} (t {v / s:.2f})" for n, v, s in zip("abcd", beta, se)))
    p("")
    p(f"VERDICT H1: {'PASS' if (k1 and k2 and k3) else 'KILL'} (K1 {k1}, K2 {k2}, K3 {k3}); "
      f"H2: {'PASS' if k4 else 'KILL'}")

    report = "\n".join(lines)
    print(report)
    (OUT / "stage0_report.txt").write_text(report + "\n", encoding="utf-8")
    pd.concat([cells, h2], ignore_index=True).to_csv(OUT / "stage0_cells.csv", index=False)
    days_out = pt[["trade_date", "contract", "set", "aum_bn", "12:29", "12:30", "12:44", "12:59", "13:00", "13:24", "13:25", "13:29", "13:30",
                   "13:34", "13:44", "prev_1329_for_13:29"]].copy()
    days_out["r_pct"] = w1["signal"] * 100
    days_out["yA1_bps"] = w1["y_bps"]
    days_out["y1_bps"] = y1
    days_out.to_csv(OUT / "stage0_days.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
