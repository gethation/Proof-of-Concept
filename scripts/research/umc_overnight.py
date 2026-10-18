"""UMC's overnight session as a second trading window for ccf_umc.

    python scripts/research/umc_overnight.py feasibility
    python scripts/research/umc_overnight.py backtests

The question (2026-10-18): can ccf_umc trade the hours its ADR leg used to be
closed -- TAIFEX's day session, 08:45-13:45 Taipei, against UMC on IBKR's
OVERNIGHT venue -- and does that make money? ``docs/umc_overnight_plan.md``
holds the hypotheses, written after ``feasibility`` and before
``backtests``. Outputs go to ``data/runs/study_umc_overnight/``.

The two frames:

    ccf_umc      NYSE RTH only -- the configuration's own frame
    ccf_umc_ovn  the same RTH rows plus the overnight window, its ADR price
                 the quote mid and its ADR cost each bar's quoted half-spread

Every comparison uses one day key for both: a bar belongs to the Taipei date
on which its window opened, ``(ts - 5h).normalize()``, so the overnight window
of date D and the RTH session that starts that evening share key D. The
engine's own ``sharpe_session`` is NOT comparable across the two frames --
the overnight frame has two sessions a day -- so every Sharpe here is daily.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import (  # noqa: E402
    TRADING_DAYS_PER_YEAR,
    Params,
    audit_trades,
    load_spread_frame,
    ovn_bars,
    run_backtest,
)
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

OUT = paths.run_dir("study_umc_overnight")
BASE = Params(window=1560, entry_z=1.5, exit_z=0.5)


def day_key(ts: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(ts - pd.Timedelta(hours=5)).normalize()


def daily_equity(equity: pd.DataFrame) -> pd.Series:
    keys = day_key(equity["timestamp"])
    return pd.Series(equity["equity"].to_numpy(), index=keys).groupby(level=0).last()


def daily_sharpe(daily: pd.Series) -> float:
    r = daily.pct_change().dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def load_frames() -> dict[str, pd.DataFrame]:
    return {
        name: load_spread_frame(paths.feature(name, "spread_1m"), get_pair(name))
        for name in ("ccf_umc", "ccf_umc_ovn")
    }


# --------------------------------------------------------------------------
# feasibility
# --------------------------------------------------------------------------


def feasibility() -> dict:
    out: dict = {}
    frames = load_frames()
    rth, both = frames["ccf_umc"], frames["ccf_umc_ovn"]
    ts = pd.DatetimeIndex(both["timestamp"])
    ovn = ovn_bars(ts)
    ov = both[ovn].copy()
    ov_ts = pd.DatetimeIndex(ov["timestamp"])

    # 0. the RTH rows of the overnight frame must be ccf_umc's, value for value
    rth_part = both[~ovn].drop(columns=["overseas_half_spread"]).reset_index(drop=True)
    same = rth_part.equals(rth.reset_index(drop=True))
    if not same:
        raise RuntimeError("ccf_umc_ovn's RTH rows are not ccf_umc's frame")
    out["rth_rows_identical"] = True

    # 1. coverage
    days = ov_ts.normalize()
    per_day = pd.Series(1, index=days).groupby(level=0).sum()
    rth_days = day_key(rth["timestamp"]).unique()
    out["coverage"] = {
        "rth_bars": int(len(rth)),
        "rth_sessions": int(len(rth_days)),
        "ovn_bars": int(len(ov)),
        "ovn_days": int(len(per_day)),
        "ovn_bars_per_day_median": float(per_day.median()),
        "ovn_first": str(ov_ts[0]),
        "ovn_last": str(ov_ts[-1]),
        "rth_bars_per_session_median": float(
            pd.Series(1, index=day_key(rth["timestamp"])).groupby(level=0).sum().median()
        ),
    }
    et_open = ov_ts.tz_convert("America/New_York")
    first_by_day = pd.Series(ov_ts, index=days).groupby(level=0).min()
    out["coverage"]["first_bar_minute_counts"] = (
        first_by_day.dt.strftime("%H:%M").value_counts().head(6).to_dict()
    )
    del et_open

    # 2. the ADR book: quoted half-spread on the window, in cents and in bps
    mid = ov["overseas_close"]
    half = ov["overseas_half_spread"]
    half_bps = half / mid * 1e4
    by_month = pd.DataFrame(
        {"half_c": half * 100, "half_bps": half_bps, "month": ov_ts.strftime("%Y-%m")}
    ).groupby("month")
    out["adr_book"] = {
        "half_spread_cents_median": float((half * 100).median()),
        "half_spread_cents_p25": float((half * 100).quantile(0.25)),
        "half_spread_cents_p75": float((half * 100).quantile(0.75)),
        "half_spread_cents_p90": float((half * 100).quantile(0.90)),
        "half_spread_bps_median": float(half_bps.median()),
        "by_month_median_cents": by_month["half_c"].median().round(2).to_dict(),
        "by_month_median_bps": by_month["half_bps"].median().round(1).to_dict(),
    }
    minute = np.asarray(ov_ts.hour) * 60 + np.asarray(ov_ts.minute)
    phase = pd.cut(
        minute,
        bins=[0, 9 * 60, 9 * 60 + 30, 11 * 60, 12 * 60 + 30, 24 * 60],
        labels=["08:45-09:00", "09:00-09:30", "09:30-11:00", "11:00-12:30", "12:30-13:45"],
        right=False,
    )
    out["adr_book"]["by_phase_median_cents"] = (
        pd.Series((half * 100).to_numpy(), index=phase).groupby(level=0, observed=True).median().round(2).to_dict()
    )

    # 3. cost per round trip, both legs, in spread units (~% of notional)
    tw = ov["tw_close_filled"]
    ovn_disp = (0.25 + half * ov["fx_open"] / 5.0) / tw * 100
    rth_disp = 0.2317 * 121.5 / rth["tw_close_filled"]
    out["round_trip_crossing_pct"] = {
        "rth_median": float(2 * rth_disp.median()),
        "ovn_median": float(2 * ovn_disp.median()),
        "ovn_ccf_half_tick_share_median": float((0.25 / tw * 100 / ovn_disp).median()),
        "ovn_by_month_median": (
            pd.Series((2 * ovn_disp).to_numpy(), index=ov_ts.strftime("%Y-%m"))
            .groupby(level=0).median().round(3).to_dict()
        ),
    }

    # 4. ADR liquidity: prints and volume on the window vs the position size
    trades = pd.read_csv(paths.UMC_OVN_TRADES_1M)
    trades["timestamp"] = pd.to_datetime(trades["timestamp"], utc=True, format="mixed").dt.tz_convert(TAIPEI_TZ)
    tr_ts = pd.DatetimeIndex(trades["timestamp"])
    in_window = tr_ts.isin(ov_ts)
    tw_ = trades[in_window]
    vol_day = tw_.groupby(pd.DatetimeIndex(tw_["timestamp"]).normalize())["volume"].sum()
    printed = (tw_["trade_count"] > 0)
    adr_position = 1_000_000 / (mid * ov["fx_close"])
    out["adr_liquidity"] = {
        "window_minutes_with_a_print": float(printed.mean()),
        "window_volume_per_day_median": float(vol_day.median()),
        "window_volume_per_day_by_month_median": (
            vol_day.groupby(vol_day.index.strftime("%Y-%m")).median().round(0).to_dict()
        ),
        "adr_per_leg_median": float(adr_position.median()),
        "position_over_daily_window_volume_median": float(adr_position.median() / vol_day.median()),
    }
    # whole overnight session, not just the CCF window
    sess_vol = trades.groupby(day_key(trades["timestamp"]) + pd.Timedelta(hours=0))["volume"].sum()
    out["adr_liquidity"]["whole_session_volume_per_day_median"] = float(sess_vol.median())

    # 5. level continuity: is the overnight window at the same ADR premium as
    # the RTH sessions either side of it?
    sp = both[["timestamp", "spread"]].copy()
    sp["key"] = day_key(sp["timestamp"])
    sp["ovn"] = ovn
    lvl = sp.groupby(["key", "ovn"])["spread"].mean().unstack()
    lvl.columns = ["rth", "ovn"]
    prev_rth = lvl["rth"].shift(1)  # RTH of the evening before
    d_prev = (lvl["ovn"] - prev_rth).dropna()
    d_next = (lvl["ovn"] - lvl["rth"]).dropna()  # RTH of the same evening
    rth_sd = rth["spread"].rolling(1560).std().median()
    out["level"] = {
        "ovn_minus_prev_rth_mean": float(d_prev.mean()),
        "ovn_minus_prev_rth_median": float(d_prev.median()),
        "ovn_minus_next_rth_mean": float(d_next.mean()),
        "ovn_minus_next_rth_median": float(d_next.median()),
        "abs_step_ovn_vs_prev_rth_median": float(d_prev.abs().median()),
        "abs_step_rth_vs_prev_rth_median": float((lvl["rth"] - lvl["rth"].shift(1)).abs().median()),
        "rolling1560_sd_median": float(rth_sd),
        "ovn_within_window_sd_median": float(sp[sp["ovn"]].groupby("key")["spread"].std().median()),
        "rth_within_session_sd_median": float(sp[~sp["ovn"]].groupby("key")["spread"].std().median()),
    }

    # 6. what the window sees of the RTH close's deviation: the deviation at
    # each RTH close (vs the 1560-bar RTH mean), and the same deviation
    # measured at the overnight window's open, middle and close and at the
    # next RTH open -- the "untradable gap" the earlier studies measured.
    r = rth.copy()
    r["mean"] = r["spread"].rolling(1560, min_periods=1560).mean()
    r["key"] = day_key(r["timestamp"])
    close = r.groupby("key").tail(1).set_index("key")
    nxt_open = r.groupby("key").head(1).set_index("key")
    o = both[ovn].copy()
    o["key"] = day_key(o["timestamp"])
    o_first = o.groupby("key").head(1).set_index("key")["spread"]
    o_mid = o.groupby("key")["spread"].apply(lambda s: s.iloc[len(s) // 2])
    o_last = o.groupby("key").tail(1).set_index("key")["spread"]
    rows = []
    keys = list(close.index)
    for k_prev, k in zip(keys[:-1], keys[1:]):
        if k not in o_first.index:
            continue
        m = close.loc[k_prev, "mean"]
        if not np.isfinite(m):
            continue
        rows.append(
            {
                "key": k,
                "dev_close": close.loc[k_prev, "spread"] - m,
                "dev_ovn_open": o_first[k] - m,
                "dev_ovn_mid": o_mid[k] - m,
                "dev_ovn_close": o_last[k] - m,
                "dev_next_open": nxt_open.loc[k, "spread"] - m,
            }
        )
    gap = pd.DataFrame(rows)
    out["gap_path"] = {"days": int(len(gap))}
    for col in ("dev_ovn_open", "dev_ovn_mid", "dev_ovn_close", "dev_next_open"):
        x, y = gap["dev_close"], gap[col]
        out["gap_path"][f"slope_{col}_on_close"] = float(np.polyfit(x, y, 1)[0])
    big = gap[gap["dev_close"].abs() > 1.5 * rth_sd]
    out["gap_path"]["big_days"] = int(len(big))
    for col in ("dev_ovn_open", "dev_ovn_mid", "dev_ovn_close", "dev_next_open"):
        out["gap_path"][f"big_share_remaining_{col}_median"] = float(
            (big[col] / big["dev_close"]).median()
        )
    gap.to_csv(OUT / "gap_path.csv", index=False)

    (OUT / "feasibility.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))
    return out


# --------------------------------------------------------------------------
# backtests
# --------------------------------------------------------------------------


def run_variant(frame: pd.DataFrame, pair: str, params: Params, **spec_over) -> dict:
    spec = get_pair(pair)
    if spec_over:
        spec = replace(spec, **spec_over)
    result = run_backtest(frame, spec, params)
    audit_trades(frame, spec, result["trades"], displacement_scale=params.displacement_scale)
    return result


def scaled_ovn_book(frame: pd.DataFrame, k: float) -> pd.DataFrame:
    """The overnight frame with every quoted ADR half-spread multiplied by k."""
    out = frame.copy()
    out["overseas_half_spread"] = out["overseas_half_spread"] * k
    return out


def describe(name: str, result: dict) -> dict:
    trades = result["trades"]
    daily = daily_equity(result["equity"])
    row = {
        "variant": name,
        "trades": int(len(trades)),
        "net": float(trades["net_pnl"].sum()) if len(trades) else 0.0,
        "gross": float(trades["gross_pnl"].sum()) if len(trades) else 0.0,
        "sharpe_daily": daily_sharpe(daily),
        "max_dd": result["summary"]["max_drawdown"],
        "win_rate": float((trades["net_pnl"] > 0).mean()) if len(trades) else float("nan"),
        "median_ticks": float(trades["ticks"].median()) if len(trades) else float("nan"),
        "under_1_tick": float((trades["ticks"] < 1).mean()) if len(trades) else float("nan"),
        "crossing_share": result["summary"].get("crossing_cost_share"),
    }
    if len(trades) and "exit_session" in trades.columns:
        for a in ("rth", "ovn"):
            for b in ("rth", "ovn"):
                sel = (trades["entry_session"] == a) & (trades["exit_session"] == b)
                row[f"n_{a}_{b}"] = int(sel.sum())
                row[f"net_{a}_{b}"] = float(trades.loc[sel, "net_pnl"].sum())
    hold = (
        pd.DatetimeIndex(trades["exit_ts"]) - pd.DatetimeIndex(trades["entry_ts"])
    ).total_seconds() / 3600 if len(trades) else pd.Index([])
    row["median_hold_hours"] = float(np.median(hold)) if len(hold) else float("nan")
    return row


_WINDOW_VOLUME: pd.Series | None = None


def window_volume() -> pd.Series:
    """ADR volume printed per day inside the CCF day-session window (H5)."""
    global _WINDOW_VOLUME
    if _WINDOW_VOLUME is None:
        t = pd.read_csv(paths.UMC_OVN_TRADES_1M)
        ts = pd.DatetimeIndex(pd.to_datetime(t["timestamp"], utc=True, format="mixed")).tz_convert(TAIPEI_TZ)
        et = ts.tz_convert("America/New_York")
        em = np.asarray(et.hour) * 60 + np.asarray(et.minute)
        keep = ovn_bars(ts) & ((em >= 20 * 60) | (em < 3 * 60 + 50))
        _WINDOW_VOLUME = pd.Series(t["volume"].to_numpy()[keep], index=ts[keep].normalize()).groupby(level=0).sum()
    return _WINDOW_VOLUME


def liquidity(trades: pd.DataFrame) -> dict:
    """Overnight fills against the volume their day's window printed (H5)."""
    if trades.empty or "exit_session" not in trades.columns:
        return {"ovn_fills": 0}
    fills = []
    for _, t in trades.iterrows():
        for ts_col, sess_col in (("entry_ts", "entry_session"), ("exit_ts", "exit_session")):
            ts = pd.Timestamp(t[ts_col])
            if bool(ovn_bars(pd.DatetimeIndex([ts]))[0]):
                fills.append({"ts": ts, "qty": float(t["qty"])})
    if not fills:
        return {"ovn_fills": 0}
    f = pd.DataFrame(fills)
    vol = window_volume().reindex(pd.DatetimeIndex(f["ts"]).normalize()).to_numpy()
    ratio = f["qty"].to_numpy() / np.where(vol > 0, vol, np.nan)
    minute = pd.DatetimeIndex(f["ts"]).hour * 60 + pd.DatetimeIndex(f["ts"]).minute
    return {
        "ovn_fills": int(len(f)),
        "ovn_fill_qty_over_day_window_volume_median": float(np.nanmedian(ratio)),
        "ovn_fills_on_zero_volume_days": int(np.sum(~(vol > 0))),
        "ovn_fills_0845_0930_share": float(np.mean(np.asarray(minute) < 9 * 60 + 30)),
    }


def monthly_blocks(daily: pd.Series) -> pd.Series:
    month = daily.index.strftime("%Y-%m")
    out = {}
    for m in sorted(set(month)):
        d = daily[month == m]
        # each block's returns start from the previous block's last equity
        prev = daily[daily.index < d.index[0]]
        seq = pd.concat([prev.tail(1), d]) if len(prev) else d
        out[m] = daily_sharpe(seq)
    return pd.Series(out)


def backtests() -> None:
    frames = load_frames()
    rth, both = frames["ccf_umc"], frames["ccf_umc_ovn"]
    rth_bars = len(rth) / day_key(rth["timestamp"]).nunique()
    both_bars = len(both) / day_key(both["timestamp"]).nunique()
    w_time = int(round(1560 * both_bars / rth_bars / 10) * 10)
    print(f"bars per day: RTH {rth_bars:.0f}, with overnight {both_bars:.0f} -> time-equal window {w_time}")

    # The preregistered set (docs/umc_overnight_plan.md), nothing else.
    rth_only = {"entry_sessions": "rth", "exit_sessions": "rth"}
    rth_in = {"entry_sessions": "rth"}
    variants: dict[str, tuple[pd.DataFrame, str, Params, dict]] = {
        "B0": (rth, "ccf_umc", BASE, {}),
    }
    books = {1.0: both, 1.5: scaled_ovn_book(both, 1.5), 2.0: scaled_ovn_book(both, 2.0)}
    for w in (1560, w_time):
        p = replace(BASE, window=w)
        variants[f"B0p_w{w}"] = (both, "ccf_umc_ovn", p, rth_only)
        for k, frame_k in books.items():
            sfx = "" if k == 1.0 else f"_book{k:g}"
            variants[f"H1_rthin_w{w}{sfx}"] = (frame_k, "ccf_umc_ovn", p, rth_in)
            for ox in (0.0, -0.5, -1.0):
                variants[f"H2_rthin_w{w}_ox{ox:g}{sfx}"] = (
                    frame_k, "ccf_umc_ovn", replace(p, ovn_exit_z=ox), rth_in
                )
            variants[f"H3_all_w{w}{sfx}"] = (frame_k, "ccf_umc_ovn", p, {})

    rows, dailies, trade_sets = [], {}, {}
    for name, (frame, pair, params, over) in variants.items():
        result = run_variant(frame, pair, params, **over)
        dailies[name] = daily_equity(result["equity"])
        trade_sets[name] = result["trades"]
        row = describe(name, result)
        row.update(liquidity(result["trades"]))
        rows.append(row)
        result["trades"].to_csv(OUT / f"trades_{name}.csv", index=False)
        print(
            f"  {name}: {row['trades']} trades, net {row['net']:,.0f}, "
            f"Sharpe {row['sharpe_daily']:.2f}", flush=True
        )
    table = pd.DataFrame(rows)

    # One day index for every variant: a day a frame has no bar on is a day
    # its equity did not move.
    days = sorted(set().union(*[set(d.index) for d in dailies.values()]))
    common = pd.DatetimeIndex(days)
    dailies = {
        name: d.reindex(common).ffill().fillna(get_pair("ccf_umc").capital_twd)
        for name, d in dailies.items()
    }
    table["sharpe_daily"] = table["variant"].map({n: daily_sharpe(d) for n, d in dailies.items()})
    blocks = pd.DataFrame({name: monthly_blocks(d) for name, d in dailies.items()})
    blocks.to_csv(OUT / "monthly_sharpe.csv")
    month = common.strftime("%Y-%m")
    monthly_net = pd.DataFrame(
        {name: d.groupby(month).last().diff().fillna(d.groupby(month).last().iloc[0] - d.iloc[0]) for name, d in dailies.items()}
    )
    monthly_net.to_csv(OUT / "monthly_net_change.csv")
    months = sorted(set(month))

    def lomo_wins(name: str, ref: str) -> int:
        wins = 0
        for m in months:
            keep = month != m
            if daily_sharpe(dailies[name][keep]) > daily_sharpe(dailies[ref][keep]):
                wins += 1
        return wins

    table["blocks"] = len(blocks)
    table["blocks_ahead_of_B0"] = table["variant"].map(
        {n: int((blocks[n] > blocks["B0"]).sum()) for n in blocks.columns}
    )
    table["lomo_wins_vs_B0"] = table["variant"].map({n: lomo_wins(n, "B0") for n in dailies})
    # H1 is judged against B0p at its own window: the statistics are the same,
    # only the exits differ
    ref_p = {n: f"B0p_w{n.split('_w')[1].split('_')[0]}" for n in dailies if "_w" in n}
    table["delta_sharpe_vs_B0p"] = table["variant"].map(
        {n: daily_sharpe(dailies[n]) - daily_sharpe(dailies[r]) for n, r in ref_p.items()}
    )
    table.to_csv(OUT / "variants.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table.to_string())
        print(blocks.round(2).to_string())

    # cohorts against B0: shared / added / removed entries by signal time
    b = trade_sets["B0"].set_index("entry_signal_ts")
    cohort_rows = []
    for name, t in trade_sets.items():
        t = t.set_index("entry_signal_ts")
        shared = b.index.intersection(t.index)
        added = t.index.difference(b.index)
        removed = b.index.difference(t.index)
        hold = lambda x: float(  # noqa: E731
            np.median((pd.DatetimeIndex(x["exit_ts"]) - pd.DatetimeIndex(x["entry_ts"])).total_seconds() / 3600)
        ) if len(x) else float("nan")
        cohort_rows.append(
            {
                "variant": name,
                "shared": len(shared),
                "shared_net_base": float(b.loc[shared, "net_pnl"].sum()),
                "shared_net_variant": float(t.loc[shared, "net_pnl"].sum()),
                "shared_hold_h_base": hold(b.loc[shared]),
                "shared_hold_h_variant": hold(t.loc[shared]),
                "added": len(added),
                "added_net": float(t.loc[added, "net_pnl"].sum()),
                "added_median_ticks": float(t.loc[added, "ticks"].median()) if len(added) else float("nan"),
                "removed": len(removed),
                "removed_net": float(b.loc[removed, "net_pnl"].sum()),
            }
        )
    cohorts = pd.DataFrame(cohort_rows)
    cohorts.to_csv(OUT / "cohorts.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(cohorts.to_string())


def posthoc() -> None:
    """Two checks NOT in the plan, asked by what the backtests showed.

    1. The window opening at 09:30: two thirds of H1's overnight exits fill in
       08:45-09:30, where the quoted book is widest and the 1-minute
       time-averaged quote is least trustworthy. Drop those rows and rerun.
    2. Is B0p's gain the overnight information or just a shorter clock? The
       mixed w1560 spans ~2.3 days; an RTH-only window of the same span is
       ~890 bars. Sweep the RTH-only window around it.
    """
    frames = load_frames()
    rth, both = frames["ccf_umc"], frames["ccf_umc_ovn"]
    ts = pd.DatetimeIndex(both["timestamp"])
    minute = np.asarray(ts.hour) * 60 + np.asarray(ts.minute)
    trimmed = both[~(ovn_bars(ts) & (minute < 9 * 60 + 30))].reset_index(drop=True)
    runs = {"B0": run_variant(rth, "ccf_umc", BASE)}
    for w in (1560, 2730):
        p = replace(BASE, window=w)
        for label, frame in (("full", both), ("from0930", trimmed)):
            for v, over in (
                ("B0p", {"entry_sessions": "rth", "exit_sessions": "rth"}),
                ("H1", {"entry_sessions": "rth"}),
                ("H3", {}),
            ):
                runs[f"{v}_w{w}_{label}"] = run_variant(frame, "ccf_umc_ovn", p, **over)
    for w in (780, 890, 1170, 1950):
        runs[f"B0_rthframe_w{w}"] = run_variant(rth, "ccf_umc", replace(BASE, window=w))

    dailies = {k: daily_equity(r["equity"]) for k, r in runs.items()}
    common = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in dailies.values()])))
    dailies = {k: d.reindex(common).ffill().fillna(get_pair("ccf_umc").capital_twd) for k, d in dailies.items()}
    blocks = pd.DataFrame({k: monthly_blocks(d) for k, d in dailies.items()})
    month = common.strftime("%Y-%m")
    rows = []
    for k, r in runs.items():
        t = r["trades"]
        eq = r["equity"].set_index("timestamp")["equity"]
        on_rth = eq[~ovn_bars(pd.DatetimeIndex(eq.index))]
        rows.append(
            {
                "variant": k,
                "trades": len(t),
                "net": float(t["net_pnl"].sum()),
                "sharpe_daily": daily_sharpe(dailies[k]),
                "blocks_ahead_of_B0": int((blocks[k] > blocks["B0"]).sum()),
                "lomo_wins_vs_B0": sum(
                    daily_sharpe(dailies[k][month != m]) > daily_sharpe(dailies["B0"][month != m])
                    for m in sorted(set(month))
                ),
                "max_dd_rth_bars": float(((on_rth - on_rth.cummax()) / on_rth.cummax()).min()),
                "ovn_entries": int((t["entry_session"] == "ovn").sum()),
                "ovn_exits": int((t["exit_session"] == "ovn").sum()) if "exit_session" in t else 0,
                "median_ticks": float(t["ticks"].median()),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "posthoc.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string())


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["feasibility", "backtests", "posthoc"])
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "feasibility":
        feasibility()
    elif args.stage == "backtests":
        backtests()
    else:
        posthoc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
