"""Why does ccf_umc not earn while CCF trades below 100 TWD? Stage one: the diagnosis.

    python scripts/research/ccf_low_price.py

The hypotheses and their falsification conditions are in
docs/ccf_low_price_plan.md, committed before this ran. In one paragraph:
100 TWD is a TAIFEX tick boundary (0.1 TWD below it, 0.5 above), the
registry carries the 0.5-tier book for every bar, and the whole low region
of this sample -- 2026-01-06 to 05-08, 74 of 156 sessions -- was scored
under a half-width about three times the market's. So the first question
is whether the low region failed or the cost model did (H1, H2, H3, H5),
and the second is whether, at matched cost, January-April is a different
regime rather than a different price (H4), with the thin book at the
strategy's size (H6) as the bound on any answer.

Sections, in the order they print:

  S0  the sample, the tier boundary, and gap_z by region under both schedules
  S1  the CCF book and its liquidity from front-month time & sales, per month
      and per tier, inside the RTH minutes the frame trades   (H1 premise, H6)
  S2  the baseline's trades decomposed by region and month, as recorded (H2, H3)
  S3  the baseline's own low-region fills re-priced at the tier-correct cost,
      nothing else moved                                                (H2, H3)
  S4  B1 re-run on the tiered schedule: four low blocks against the registry,
      the entry cohorts it shares/adds/removes, an 18-cell grid, and a
      two-tick-book sensitivity                                         (H1, H5)
  S5  the displacement-scale sweep on the tiered schedule, each region scored
      on its own sessions -- the two regions at matched cost           (H4a)
  S6  the deviation's life cycle by region                              (H4b)
  S7  the high region degraded to 64 TWD, and the low region raised to 140,
      prices rounded to the tick grid they land on                     (H4c)

Every backtest runs on all bars and is scored on sessions, off one equity
curve, the way walk_forward.py does it. Nothing is re-fitted for the region.
Machine output goes to data/runs/study_ccf_low_price/; report.txt there is
the console record.
"""
from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import (  # noqa: E402
    Params,
    audit_trades,
    compute_signals,
    leg_costs,
    load_spread_frame,
    resolve_regimes,
    run_backtest,
)
from ingest.taifex_ticks import (  # noqa: E402
    normalize_time_sales,
    read_csv_from_zip,
    select_front_month_ticks,
)
from lib import paths  # noqa: E402
from lib.pairs import PairSpec, PriceTier, get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402
from research.walk_forward import net_on, session_frame, sharpe_on, to_run, trades_on  # noqa: E402

B1 = Params(1560, 1.5, 0.5)
GRID_WINDOWS = [780, 1560, 2500]
GRID_ENTRY = [1.0, 1.5, 2.0]
GRID_EXIT = [0.25, 0.5]
SCALES = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
DEGRADE_K = 2.2  # 140 -> 64 TWD; the low region's median was 60-77
TIER_LINE = 100.0
OUT = paths.run_dir("study_ccf_low_price")
TICKS_CACHE = paths.FEATURES / "ccf_umc" / "ccf_front_ticks.csv"


class Tee:
    def __init__(self, path: Path):
        self.f = path.open("w", encoding="utf-8")

    def __call__(self, *args) -> None:
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
        self.f.flush()


def tick_for(price: np.ndarray) -> np.ndarray:
    """TAIFEX's stock-futures tick by price."""
    p = np.asarray(price, dtype=float)
    return np.where(p < 10, 0.01, np.where(p < 50, 0.05, np.where(p < 100, 0.1, np.where(p < 500, 0.5, 1.0))))


def fmt(x: float, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "   nan"
    return f"{x:,.{nd}f}"


# --------------------------------------------------------------------------
# the study frame: sessions, regions, blocks, cached runs
# --------------------------------------------------------------------------


class Study:
    def __init__(self, frame: pd.DataFrame, spec: PairSpec):
        self.frame = frame
        self.spec = spec
        self.index = pd.DatetimeIndex(frame["timestamp"])
        self.session_id, self.end_pos, self.starts = session_frame(spec, frame)
        self.n_sessions = len(self.end_pos)
        first_pos = np.concatenate([[0], self.end_pos[:-1] + 1])
        first_px = frame["tw_close_filled"].to_numpy()[first_pos]
        # a session is in the low region when it OPENS below the tier line
        self.low = first_px < TIER_LINE
        self.high = ~self.low
        month = self.starts.month.to_numpy()
        low_block = np.where(month <= 3, month - 1, 3)  # Jan, Feb, Mar, Apr-May8
        high_block = np.where(month <= 6, 4, month - 2)  # May9-Jun, Jul, Aug, Sep
        self.block = np.where(self.low, low_block, high_block)
        self.block_names = ["Jan", "Feb", "Mar", "Apr-May8", "May9-Jun", "Jul", "Aug", "Sep"]
        self.cache: dict = {}

    def days(self, mask: np.ndarray) -> float:
        s = self.starts[mask]
        return float((s[-1] - s[0]).total_seconds() / 86400) + 1.0

    def run(self, spec: PairSpec, params: Params, frame: pd.DataFrame | None = None, key: str = "") -> dict:
        k = (spec.name, params, key)
        if k not in self.cache:
            f = self.frame if frame is None else frame
            r = run_backtest(f, spec, params)
            audit_trades(f, spec, r["trades"], displacement_scale=params.displacement_scale)
            r["run"] = to_run(
                params, "single", r["equity"]["equity"].to_numpy(),
                r["trades"]["exit_ts"] if len(r["trades"]) else [],
                self.index, self.session_id, self.end_pos, spec.capital_twd,
            )
            self.cache[k] = r
        return self.cache[k]

    def score(self, r: dict, mask: np.ndarray) -> dict:
        return {
            "sharpe": sharpe_on(r["run"], mask),
            "net": net_on(r["run"], mask),
            # trades_on wants session indices, not a mask over sessions
            "trades": trades_on(r["run"], np.flatnonzero(mask)),
        }

    def region_row(self, r: dict, mask: np.ndarray) -> dict:
        s = self.score(r, mask)
        s["ann_return"] = s["net"] / self.spec.capital_twd * 365.0 / self.days(mask)
        return s


def trade_table(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    cost_cols = [c for c in t.columns if c.startswith(("entry_cost_", "exit_cost_"))]
    t["cost"] = t[cost_cols].sum(axis=1)
    t["crossing"] = t["entry_cost_crossing"] + t["exit_cost_crossing"]
    t["taifex_fee"] = t["entry_cost_taifex_fee"] + t["exit_cost_taifex_fee"]
    t["taifex_tax"] = t["entry_cost_taifex_tax"] + t["exit_cost_taifex_tax"]
    t["overseas_fee"] = t["entry_cost_overseas"] + t["exit_cost_overseas"]
    t["gross_bps"] = t["gross_pnl"] / t["entry_notional"] * 1e4
    t["cost_bps"] = t["cost"] / t["entry_notional"] * 1e4
    t["net_bps"] = t["net_pnl"] / t["entry_notional"] * 1e4
    t["per_contract"] = t["net_pnl"] / t["contracts"]
    t["region"] = np.where(t["tw_entry"] < TIER_LINE, "low", "high")
    ets = pd.DatetimeIndex(t["entry_ts"])
    t["month"] = ets.strftime("%Y-%m")
    return t


def cohort(t: pd.DataFrame, label: str) -> str:
    if len(t) == 0:
        return f"{label:8s} n   0"
    return (
        f"{label:8s} n {len(t):3d}  net {fmt(t['net_pnl'].sum()):>9}  win {(t['net_pnl'] > 0).mean():4.0%}  "
        f"median/contract {fmt(t['per_contract'].median()):>6}  median net bps {t['net_bps'].median():6.1f}"
    )


# --------------------------------------------------------------------------
# S1: time & sales
# --------------------------------------------------------------------------


def load_front_ticks() -> pd.DataFrame:
    if TICKS_CACHE.exists():
        t = pd.read_csv(TICKS_CACHE)
    else:
        frames = []
        for p in sorted(paths.TAIFEX_RAW.glob("Daily_*.zip")):
            m = re.search(r"Daily_(\d{4})_(\d{2})_(\d{2})", p.name)
            day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            n = normalize_time_sales(read_csv_from_zip(p), p, day, "CCF")
            if not n.empty:
                frames.append(n)
        t = select_front_month_ticks(pd.concat(frames, ignore_index=True))
        t = t.sort_values(["timestamp", "_row_order", "leg_order"], kind="mergesort")
        t = t[["source_trade_date", "timestamp", "session", "contract_month", "price", "volume", "leg_order"]]
        TICKS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(TICKS_CACHE, index=False)
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    return t[t["leg_order"] == 0].copy()  # outright trades: the book, not calendar spreads


def book_stats(g: pd.DataFrame, rth_minutes: int) -> dict:
    p = g["price"].to_numpy()
    tk = tick_for(p)
    d = np.diff(p)
    tick = tk[1:]
    nz = d != 0
    steps = np.abs(d[nz]) / tick[nz]
    cov = np.cov(d[1:], d[:-1])[0, 1] if len(d) > 2 else np.nan
    roll_half = float(np.sqrt(-cov)) if cov < 0 else 0.0
    per_min = g.groupby(g["timestamp"].dt.floor("min"))["volume"].sum()
    return {
        "trades": int(len(g)),
        "median_price": float(np.median(p)),
        "tick": float(np.median(tk)),
        "same_price": float((~nz).mean()) if len(d) else np.nan,
        "one_tick": float(np.isclose(steps, 1.0).mean()) if nz.any() else np.nan,
        "two_tick": float(np.isclose(steps, 2.0).mean()) if nz.any() else np.nan,
        "three_plus": float((steps > 2.5).mean()) if nz.any() else np.nan,
        "roll_half_ticks": roll_half / float(np.median(tk)),
        "roll_half_twd": roll_half,
        "rth_minutes": int(rth_minutes),
        "minutes_traded": float(len(per_min) / rth_minutes) if rth_minutes else np.nan,
        "vol_per_rth_minute": float(per_min.sum() / rth_minutes) if rth_minutes else np.nan,
        "vol_per_traded_minute": float(per_min.median()),
        "vol_p90_minute": float(per_min.quantile(0.9)),
    }


# --------------------------------------------------------------------------
# S6: the deviation's life cycle
# --------------------------------------------------------------------------


def life_cycle(dev: np.ndarray, sigma: np.ndarray, sid: np.ndarray, sessions: np.ndarray) -> dict:
    ok = np.isfinite(dev) & np.isin(sid, np.flatnonzero(sessions))
    # AR(1) on consecutive bars of the same session
    a = ok[:-1] & ok[1:] & (sid[:-1] == sid[1:])
    x, y = dev[:-1][a], dev[1:][a]
    phi = float(np.polyfit(x, y, 1)[0]) if a.sum() > 10 else np.nan
    hl = -np.log(2) / np.log(phi) if 0 < phi < 1 else np.nan
    opens, closes, sig_open = [], [], []
    for s in np.flatnonzero(sessions):
        idx = np.flatnonzero((sid == s) & ok)
        if len(idx) < 30:
            continue
        opens.append((s, dev[idx[0]], sigma[idx[0]]))
        closes.append((s, dev[idx[-1]]))
    o = {s: (d, g) for s, d, g in opens}
    c = {s: d for s, d in closes}
    # overnight: change from one session's close to the next session's open
    ov_x, ov_y, step = [], [], []
    for s in c:
        if s + 1 in o:
            ov_x.append(c[s])
            ov_y.append(o[s + 1][0] - c[s])
            step.append(abs(o[s + 1][0] - c[s]))
    ov_x, ov_y = np.array(ov_x), np.array(ov_y)
    ov_slope = float(np.polyfit(ov_x, ov_y, 1)[0]) if len(ov_x) > 10 else np.nan
    ov_corr = float(np.corrcoef(ov_x, ov_y)[0, 1]) if len(ov_x) > 10 else np.nan
    # intra-session: close minus open regressed on open
    in_x = np.array([o[s][0] for s in o if s in c])
    in_y = np.array([c[s] - o[s][0] for s in o if s in c])
    in_slope = float(np.polyfit(in_x, in_y, 1)[0]) if len(in_x) > 10 else np.nan
    big = [(o[s][0], c[s]) for s in o if s in c and abs(o[s][0]) > 1.5 * o[s][1]]
    reverted = [1 - cc / oo for oo, cc in big]
    big_close = [(c[s], o[s + 1][0]) for s in c if s + 1 in o and abs(c[s]) > 1.5 * o[s + 1][1]]
    reverted_gap = [1 - nn / cc for cc, nn in big_close]
    return {
        "sessions": int(len(o)),
        "ar1_phi": phi,
        "half_life_bars": hl,
        "median_abs_dev": float(np.nanmedian(np.abs(dev[ok]))),
        "median_sigma": float(np.nanmedian(sigma[ok])),
        "median_abs_dev_over_sigma": float(np.nanmedian(np.abs(dev[ok]) / sigma[ok])),
        "open_step_median": float(np.median(step)) if step else np.nan,
        "overnight_slope": ov_slope,
        "overnight_corr": ov_corr,
        "intraday_slope": in_slope,
        "n_open_gt_1.5sig": len(big),
        "reverted_by_close_median": float(np.median(reverted)) if reverted else np.nan,
        "n_close_gt_1.5sig": len(big_close),
        "reverted_over_gap_median": float(np.median(reverted_gap)) if reverted_gap else np.nan,
    }


# --------------------------------------------------------------------------
# S7: a frame at another price
# --------------------------------------------------------------------------


def reprice_frame(frame: pd.DataFrame, factor: float, spec: PairSpec) -> pd.DataFrame:
    """The same market with every price divided by ``factor``, each leg then
    rounded to the tick it would print on there: CCF to TAIFEX's tier grid,
    the ADR to the cent. The spread is rebuilt from the rounded legs, so the
    quantisation, the contract count, the flat fees and (through the tier
    schedule) the book all move together, and the calendar does not."""
    f = frame.copy()
    for col in ("tw_close", "tw_close_filled", "tw_open"):
        p = f[col].to_numpy(dtype=float) / factor
        tk = tick_for(p)
        f[col] = np.where(np.isfinite(p), np.round(p / tk) * tk, np.nan)
    for col in ("overseas_open", "overseas_close"):
        f[col] = np.round(f[col].to_numpy(dtype=float) / factor, 2)
    fair = f["overseas_close"] * f["fx_close"] / spec.share_ratio
    f["fair"] = fair
    f["spread"] = (fair - f["tw_close_filled"]) / (fair + f["tw_close_filled"]) * 200
    return f


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    say = Tee(OUT / "report.txt")
    reg = get_pair("ccf_umc")
    tiered = get_pair("ccf_umc_tiered")
    frame = load_spread_frame(paths.feature("ccf_umc", "spread_1m"), reg)
    st = Study(frame, reg)
    low, high = st.low, st.high
    px = frame["tw_close_filled"].to_numpy()

    say("=" * 78)
    say("S0  sample and the tier line")
    say("=" * 78)
    say(f"bars {len(frame):,}  sessions {st.n_sessions}  {st.starts[0]:%Y-%m-%d} -> {st.starts[-1]:%Y-%m-%d}")
    last_low = st.starts[low][-1]
    say(f"low region (session opens below {TIER_LINE:g}): {int(low.sum())} sessions, last {last_low:%Y-%m-%d}; "
        f"high: {int(high.sum())} sessions from {st.starts[high][0]:%Y-%m-%d}")
    for name, m in (("low", low), ("high", high)):
        bars = np.isin(st.session_id, np.flatnonzero(m))
        say(f"  {name:4s} CCF price median {np.median(px[bars]):6.1f}  min {px[bars].min():6.1f}  max {px[bars].max():6.1f}  "
            f"spread std {frame['spread'].to_numpy()[bars].std():.3f}  tw forward-filled {frame['tw_was_filled'].to_numpy()[bars].mean():.0%}")
    say(f"blocks: {st.block_names}  sessions per block: {[int((st.block == b).sum()) for b in range(8)]}")
    # the tick grid the frame's own closes sit on, by tier
    native = frame["tw_close"].to_numpy()
    nat = np.isfinite(native)
    for lo_, hi_ in ((50, 100), (100, 500)):
        m = nat & (native >= lo_) & (native < hi_)
        on = {g: float(np.isclose(native[m], np.round(native[m] / g) * g).mean()) for g in (0.1, 0.5)}
        say(f"  native closes in [{lo_},{hi_}): n {int(m.sum()):,}  on 0.1 grid {on[0.1]:.1%}  on 0.5 grid {on[0.5]:.1%}")
    # gap_z by region under both schedules (H5, first half)
    gaps = {}
    for spec in (reg, tiered):
        sig = compute_signals(frame, spec, B1)
        gap = sig["displacement"] / sig["std"]
        gaps[spec.name] = gap
        bars_low = np.isin(st.session_id, np.flatnonzero(low)) & np.isfinite(gap)
        bars_high = np.isin(st.session_id, np.flatnonzero(high)) & np.isfinite(gap)
        say(f"  {spec.name:15s} median displacement (spread units) low {np.median(sig['displacement'][bars_low]):.3f} "
            f"high {np.median(sig['displacement'][bars_high]):.3f} | median gap_z low {np.median(gap[bars_low]):.3f} "
            f"high {np.median(gap[bars_high]):.3f} | effective entry z low {B1.entry_z + np.median(gap[bars_low]):.2f} "
            f"high {B1.entry_z + np.median(gap[bars_high]):.2f}")

    say()
    say("=" * 78)
    say("S1  the CCF book and its liquidity, front-month time & sales, RTH minutes only")
    say("=" * 78)
    ticks = load_front_ticks()
    ticks["minute"] = ticks["timestamp"].dt.floor("min")
    ticks = ticks[ticks["minute"].isin(st.index)].copy()
    ticks["month"] = ticks["timestamp"].dt.strftime("%Y-%m")
    ticks["tier"] = np.where(ticks["price"] < TIER_LINE, "lt100", "ge100")
    frame_month = st.index.strftime("%Y-%m")
    rows = []
    for m, g in ticks.groupby("month"):
        rows.append({"month": m, **book_stats(g, int((frame_month == m).sum()))})
    book_month = pd.DataFrame(rows)
    book_month.to_csv(OUT / "book_by_month.csv", index=False)
    say(book_month.round(3).to_string(index=False))
    rows = []
    frame_tier = np.where(px < TIER_LINE, "lt100", "ge100")
    for tier, g in ticks.groupby("tier"):
        rows.append({"tier": tier, **book_stats(g, int((frame_tier == tier).sum()))})
    book_tier = pd.DataFrame(rows).set_index("tier")
    book_tier.to_csv(OUT / "book_by_tier.csv")
    say()
    say(book_tier.round(3).T.to_string())
    lt = book_tier.loc["lt100"]
    rule_half = max(lt["tick"] / 2, lt["roll_half_twd"])
    say(f"\nH1 premise: below 100 the one-tick share is {lt['one_tick']:.1%} (bar >= 95%), two-tick {lt['two_tick']:.1%}, "
        f"Roll half-spread {lt['roll_half_ticks']:.2f} ticks (bar <= 1). Plan rule max(tick/2, Roll half) = {rule_half:.3f} TWD "
        f"-> {'the half-tick' if rule_half == lt['tick'] / 2 else 'the Roll half-spread'}; the registry charges "
        f"{reg.regimes[0].displacement * reg.regimes[0].displacement_ref_price / 100:.3f} TWD per share there.")

    say()
    say("=" * 78)
    say("S2  the baseline's trades as recorded (registry), by region and month")
    say("=" * 78)
    r_reg = st.run(reg, B1)
    t_reg = trade_table(r_reg["trades"])
    agg = dict(n=("net_pnl", "size"), net=("net_pnl", "sum"), win=("net_pnl", lambda s: (s > 0).mean()),
               price=("tw_entry", "median"), contracts=("contracts", "median"), gross_bps=("gross_bps", "median"),
               cost_bps=("cost_bps", "median"), net_bps=("net_bps", "median"), per_contract=("per_contract", "median"),
               ticks=("ticks", "median"))
    by_region = t_reg.groupby("region").agg(**agg)
    by_month = t_reg.groupby("month").agg(**agg)
    by_region.to_csv(OUT / "baseline_by_region.csv")
    by_month.to_csv(OUT / "baseline_by_month.csv")
    say(by_region.round(2).to_string())
    say()
    say(by_month.round(2).to_string())
    for name in ("low", "high"):
        g = t_reg[t_reg["region"] == name]
        tot = g["cost"].sum()
        say(f"  {name:4s} cost shares: crossing {g['crossing'].sum() / tot:.0%}  taifex fee {g['taifex_fee'].sum() / tot:.0%}  "
            f"tax {g['taifex_tax'].sum() / tot:.0%}  ibkr {g['overseas_fee'].sum() / tot:.0%}   median round trip {g['cost_bps'].median():.0f} bps")

    say()
    say("=" * 78)
    say("S3  the same low-region fills, re-priced at the tier-correct cost (H2, H3)")
    say("=" * 78)
    disp_t, ref_t, tick_t = resolve_regimes(tiered, st.index, px)
    rows = []
    for _, tr in t_reg[t_reg["region"] == "low"].iterrows():
        ei = st.index.get_loc(tr["entry_ts"])
        xi = st.index.get_loc(tr["exit_ts"])
        os_dir = -1 if tr["side"] == "short" else 1
        ec = leg_costs(tiered, tw_price=tr["tw_entry"], overseas_price=tr["os_entry"], fx=tr["fx_entry"],
                       contracts=int(tr["contracts"]), qty=tr["qty"], disp_base=float(disp_t[ei]),
                       disp_ref=float(ref_t[ei]), overseas_is_sell=os_dir < 0)
        xc = leg_costs(tiered, tw_price=tr["tw_exit"], overseas_price=tr["os_exit"], fx=tr["fx_exit"],
                       contracts=int(tr["contracts"]), qty=tr["qty"], disp_base=float(disp_t[xi]),
                       disp_ref=float(ref_t[xi]), overseas_is_sell=os_dir > 0)
        cost = sum(ec.values()) + sum(xc.values())
        rows.append({
            "entry_ts": tr["entry_ts"], "side": tr["side"], "price": tr["tw_entry"], "contracts": tr["contracts"],
            "gross": tr["gross_pnl"], "cost_registry": tr["cost"], "net_registry": tr["net_pnl"],
            "cost_tiered": cost, "net_tiered": tr["gross_pnl"] - cost,
            "crossing_tiered": ec["crossing"] + xc["crossing"],
            "taifex_fee": ec["taifex_fee"] + xc["taifex_fee"], "taifex_tax": ec["taifex_tax"] + xc["taifex_tax"],
            "ibkr": ec["overseas_fee"] + xc["overseas_fee"],
            "per_contract_tiered": (tr["gross_pnl"] - cost) / tr["contracts"],
            "ticks_0.1": (tr["gross_pnl"] - cost) / tr["contracts"] / (float(tick_t[ei]) * tiered.multiplier),
            "cost_bps_tiered": cost / tr["entry_notional"] * 1e4,
        })
    rp = pd.DataFrame(rows)
    rp.to_csv(OUT / "repriced_low_trades.csv", index=False)
    say(rp.drop(columns=["entry_ts"]).round(1).to_string(index=False))
    say(f"\nlow-region cohort, same {len(rp)} fills: net as recorded {fmt(rp['net_registry'].sum()):>8}  ->  re-priced {fmt(rp['net_tiered'].sum()):>8}; "
        f"win {(rp['net_registry'] > 0).mean():.0%} -> {(rp['net_tiered'] > 0).mean():.0%}; median per contract {fmt(rp['per_contract_tiered'].median())} TWD "
        f"= {rp['ticks_0.1'].median():.2f} ticks of 0.1 (bar: net > 0 and median > 1 tick = 200 TWD)")
    tot = rp["cost_tiered"].sum()
    say(f"H3: tier-correct low-region cost shares: crossing {rp['crossing_tiered'].sum() / tot:.0%}  taifex fee {rp['taifex_fee'].sum() / tot:.0%}  "
        f"tax {rp['taifex_tax'].sum() / tot:.0%}  ibkr {rp['ibkr'].sum() / tot:.0%}  -> flat fees {(rp['taifex_fee'].sum() + rp['ibkr'].sum()) / tot:.0%} (bar < 25%); "
        f"median round trip {rp['cost_bps_tiered'].median():.0f} bps against {t_reg[t_reg['region'] == 'high']['cost_bps'].median():.0f} bps in the high region as recorded")

    say()
    say("=" * 78)
    say("S4  B1 on the tiered schedule (H1 consequence, H5 added cohort)")
    say("=" * 78)
    r_tier = st.run(tiered, B1)
    t_tier = trade_table(r_tier["trades"])
    # a two-tick-book sensitivity: the 0.1 tier charged a whole tick per side
    two_tick = replace(
        tiered, name="ccf_umc_tiered_2tick",
        price_tiers=tuple(
            PriceTier(t.price_floor, t.tick_size_twd,
                      (t.tick_size_twd + (0.2317 * 121.5 / 100 - 0.25)) / t.displacement_ref_price * 100
                      if t.price_floor < TIER_LINE else t.displacement, t.displacement_ref_price)
            for t in tiered.price_tiers),
    )
    r_2t = st.run(two_tick, B1)
    for label, r in (("registry", r_reg), ("tiered", r_tier), ("tiered, 2-tick book", r_2t)):
        s = r["summary"]
        say(f"  {label:22s} trades {s['n_trades']:3d}  net {fmt(s['net_pnl_twd']):>9}  Sharpe {s['sharpe_session']:.2f}  "
            f"maxDD {s['max_drawdown']:.2%}  median ticks {s['median_ticks']:.2f}  under 1 tick {s['pct_trades_under_1_tick']:.0%}")
    rows = []
    for b in range(8):
        m = st.block == b
        a, c, d = st.score(r_reg, m), st.score(r_tier, m), st.score(r_2t, m)
        rows.append({"block": st.block_names[b], "region": "low" if b < 4 else "high", "sessions": int(m.sum()),
                     "registry_sharpe": a["sharpe"], "registry_net": a["net"], "registry_trades": a["trades"],
                     "tiered_sharpe": c["sharpe"], "tiered_net": c["net"], "tiered_trades": c["trades"],
                     "twotick_sharpe": d["sharpe"], "twotick_net": d["net"]})
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT / "blocks_b1.csv", index=False)
    say()
    say(blocks.round(2).to_string(index=False))
    ahead = int(((blocks["tiered_sharpe"] > blocks["registry_sharpe"]) & (blocks["region"] == "low")).sum())
    ahead2 = int(((blocks["twotick_sharpe"] > blocks["registry_sharpe"]) & (blocks["region"] == "low")).sum())
    for name, m in (("low", low), ("high", high)):
        a, c, d = st.region_row(r_reg, m), st.region_row(r_tier, m), st.region_row(r_2t, m)
        say(f"  {name:4s} region: registry Sharpe {a['sharpe']:5.2f} net {fmt(a['net']):>8} ann {a['ann_return']:6.1%} {a['trades']:2d} trades | "
            f"tiered {c['sharpe']:5.2f} {fmt(c['net']):>8} {c['ann_return']:6.1%} {c['trades']:2d} | 2-tick {d['sharpe']:5.2f} {fmt(d['net']):>8} {d['ann_return']:6.1%} {d['trades']:2d}")
    say(f"H1: tiered ahead in {ahead} of 4 low blocks (bar >= 3); 2-tick book ahead in {ahead2} of 4. "
        f"High region identical: {bool(np.allclose(np.sort(t_reg[t_reg.region == 'high']['net_pnl']), np.sort(t_tier[t_tier.region == 'high']['net_pnl'])) and (t_reg.region == 'high').sum() == (t_tier.region == 'high').sum())}")
    shared = set(t_reg["entry_signal_ts"]) & set(t_tier["entry_signal_ts"])
    lo_reg, lo_tier = t_reg[t_reg.region == "low"], t_tier[t_tier.region == "low"]
    say("low-region entry cohorts (tiered against registry):")
    say("  " + cohort(lo_tier[lo_tier["entry_signal_ts"].isin(shared)], "shared"))
    say("  " + cohort(lo_tier[~lo_tier["entry_signal_ts"].isin(shared)], "added"))
    say("  " + cohort(lo_reg[~lo_reg["entry_signal_ts"].isin(shared)], "removed"))
    added = lo_tier[~lo_tier["entry_signal_ts"].isin(shared)]
    say(f"H5: added cohort net {fmt(added['net_pnl'].sum())}, win {(added['net_pnl'] > 0).mean():.0%} (bar: net > 0, win >= 60%)")
    pd.concat([t_reg.assign(schedule="registry"), t_tier.assign(schedule="tiered")]).to_csv(OUT / "trades_b1_both.csv", index=False)
    # the grid
    rows = []
    for w in GRID_WINDOWS:
        for e in GRID_ENTRY:
            for x in GRID_EXIT:
                p = Params(w, e, x)
                a, c = st.run(reg, p), st.run(tiered, p)
                ra, rc = st.region_row(a, low), st.region_row(c, low)
                ha = st.region_row(a, high)
                rows.append({"window": w, "entry": e, "exit": x, "low_registry_sharpe": ra["sharpe"], "low_registry_net": ra["net"],
                             "low_registry_trades": ra["trades"], "low_tiered_sharpe": rc["sharpe"], "low_tiered_net": rc["net"],
                             "low_tiered_trades": rc["trades"], "high_sharpe": ha["sharpe"], "high_net": ha["net"], "high_trades": ha["trades"],
                             "low_blocks_ahead": int(sum(st.score(c, st.block == b)["sharpe"] > st.score(a, st.block == b)["sharpe"] for b in range(4)))})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "grid_low_region.csv", index=False)
    say()
    say(grid.round(2).to_string(index=False))
    say(f"grid: tiered low-region Sharpe ahead of registry in {int((grid.low_tiered_sharpe > grid.low_registry_sharpe).sum())} of {len(grid)} cells; "
        f"low-region Sharpe > 0 in {int((grid.low_tiered_sharpe > 0).sum())} tiered cells vs {int((grid.low_registry_sharpe > 0).sum())} registry; "
        f"median low-region Sharpe tiered {grid.low_tiered_sharpe.median():.2f} vs registry {grid.low_registry_sharpe.median():.2f} vs high region {grid.high_sharpe.median():.2f}")

    say()
    say("=" * 78)
    say("S5  the scale sweep on the tiered schedule: both regions at matched cost (H4a)")
    say("=" * 78)
    rows = []
    for k in SCALES:
        p = replace(B1, displacement_scale=k)
        r = st.run(tiered, p)
        t = trade_table(r["trades"])
        for name, m in (("low", low), ("high", high)):
            s = st.region_row(r, m)
            g = t[t.region == name]
            rows.append({"scale": k, "region": name, **s, "median_round_trip_bps": g["cost_bps"].median() if len(g) else np.nan,
                         "median_gross_bps": g["gross_bps"].median() if len(g) else np.nan, "win": (g.net_pnl > 0).mean() if len(g) else np.nan})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "scale_sweep.csv", index=False)
    say(sweep.round(3).to_string(index=False))
    gap_rows = []
    for k in SCALES:
        lo_ = sweep[(sweep.scale == k) & (sweep.region == "low")].iloc[0]
        hi_ = sweep[(sweep.scale == k) & (sweep.region == "high")].iloc[0]
        gap_rows.append(float(hi_["sharpe"] - lo_["sharpe"]))
    say(f"H4a: high minus low Sharpe at each scale: {[round(g, 2) for g in gap_rows]} (H4 predicts > 1.0 everywhere; "
        f"falsified if within +-1.0 or the ordering flips)")

    say()
    say("=" * 78)
    say("S6  the deviation's life cycle by region, against B1's own mean and sigma (H4b)")
    say("=" * 78)
    sig = compute_signals(frame, reg, B1)
    dev = sig["spread"] - sig["mean"]
    lc = pd.DataFrame({name: life_cycle(dev, sig["std"], st.session_id, m) for name, m in (("low", low), ("high", high))})
    lc.to_csv(OUT / "lifecycle_by_region.csv")
    say(lc.round(3).to_string())

    say()
    say("=" * 78)
    say(f"S7  the high region degraded to 1/{DEGRADE_K:g} of its price, the low region raised {DEGRADE_K:g}x (H4c)")
    say("=" * 78)
    down = reprice_frame(frame, DEGRADE_K, tiered)
    up = reprice_frame(frame, 1 / DEGRADE_K, tiered)
    r_down = st.run(tiered, B1, frame=down, key=f"down{DEGRADE_K}")
    r_up = st.run(tiered, B1, frame=up, key=f"up{DEGRADE_K}")
    rows = []
    for label, r, m, f in (("high actual", r_tier, high, frame), ("high at 1/2.2 price", r_down, high, down),
                           ("low actual", r_tier, low, frame), ("low at 2.2x price", r_up, low, up)):
        s = st.region_row(r, m)
        t = trade_table(r["trades"])
        bars = np.isin(st.session_id, np.flatnonzero(m))
        # trades whose exit falls in the region
        ex = st.session_id[st.index.get_indexer(pd.DatetimeIndex(t["exit_ts"]))] if len(t) else np.array([], dtype=int)
        g = t[np.isin(ex, np.flatnonzero(m))] if len(t) else t
        blocks_s = [round(st.score(r, st.block == b)["sharpe"], 2) for b in (range(4, 8) if m is high else range(4))]
        rows.append({"case": label, **s, "median_entry_price": g["tw_entry"].median() if len(g) else np.nan,
                     "median_contracts": g["contracts"].median() if len(g) else np.nan,
                     "median_round_trip_bps": g["cost_bps"].median() if len(g) else np.nan,
                     "median_gross_bps": g["gross_bps"].median() if len(g) else np.nan,
                     "win": (g["net_pnl"] > 0).mean() if len(g) else np.nan, "blocks_sharpe": blocks_s,
                     "region_price_median": float(np.median(f["tw_close_filled"].to_numpy()[bars]))})
    cf = pd.DataFrame(rows)
    cf.to_csv(OUT / "counterfactual_price.csv", index=False)
    say(cf.round(3).to_string(index=False))
    d_hi = cf.iloc[1]["sharpe"] - cf.iloc[0]["sharpe"]
    d_lo = cf.iloc[3]["sharpe"] - cf.iloc[2]["sharpe"]
    say(f"H4c: high region at 1/{DEGRADE_K:g} price: Sharpe {d_hi:+.2f} against itself (H4 predicts within +-0.5); "
        f"low region at {DEGRADE_K:g}x price: {d_lo:+.2f} (the raise cannot un-quantise: it removes cost and contracts only)")

    say()
    say("=" * 78)
    say("verdicts against the preregistered bars")
    say("=" * 78)
    say(f"H1 premise  one-tick share {lt['one_tick']:.1%} vs 95%, Roll half {lt['roll_half_ticks']:.2f} ticks vs <= 1, book >= 5 ticks? no")
    say(f"H1 outcome  tiered ahead {ahead}/4 low blocks (>= 3), low net {fmt(st.region_row(r_reg, low)['net'])} -> {fmt(st.region_row(r_tier, low)['net'])}")
    say(f"H2          re-priced cohort net {fmt(rp['net_tiered'].sum())} (> 0), median {rp['ticks_0.1'].median():.2f} ticks of 0.1 (> 1)")
    say(f"H3          flat fees {(rp['taifex_fee'].sum() + rp['ibkr'].sum()) / tot:.0%} of tier-correct low-region cost (< 25%)")
    say(f"H4a         high - low Sharpe at matched cost: {[round(g, 2) for g in gap_rows]} (> 1.0 everywhere for H4)")
    say(f"H4b         half-life bars low {lc.loc['half_life_bars', 'low']:.0f} vs high {lc.loc['half_life_bars', 'high']:.0f}; "
        f"overnight slope low {lc.loc['overnight_slope', 'low']:+.2f} vs high {lc.loc['overnight_slope', 'high']:+.2f}")
    say(f"H4c         degraded high region Sharpe {d_hi:+.2f} vs itself (within +-0.5 for H4)")
    say(f"H5          gap_z median registry low {np.median(gaps['ccf_umc'][np.isin(st.session_id, np.flatnonzero(low)) & np.isfinite(gaps['ccf_umc'])]):.2f} "
        f"vs high {np.median(gaps['ccf_umc'][np.isin(st.session_id, np.flatnonzero(high)) & np.isfinite(gaps['ccf_umc'])]):.2f} (>= 1.5x); "
        f"added cohort net {fmt(added['net_pnl'].sum())}, win {(added['net_pnl'] > 0).mean():.0%}")
    part = []
    for name, m in (("low", low), ("high", high)):
        g = t_tier[t_tier.region == name]
        months = book_month.set_index("month")
        v = np.median([months.loc[mo, "vol_per_rth_minute"] for mo in g["month"]]) if len(g) else np.nan
        part.append(f"{name} contracts/trade {g['contracts'].median():.0f} vs volume/RTH-minute {v:.1f} -> participation {g['contracts'].median() / v:.0%}")
    say("H6          " + "; ".join(part) + " (liquidity fine if < 30%)")
    say(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
