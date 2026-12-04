"""Live parity: Project Lux's own record, replayed through this engine.

    python scripts/report/live_parity.py --pair ccf_umc
    python scripts/report/live_parity.py --pair qff_tsm
    python scripts/report/live_parity.py --self-test

The live system keeps a store per pair: every minute bar it decided on (its
spread, the mean and sigma it used, the two executable spreads), every trade
and every fill. This script opens that store READ-ONLY and asks, one layer at
a time, how far this engine is from it. A backtest that claims to stand for
live results has to survive each of them separately; a total that happens to
agree proves nothing about which parts do.

  A. statistics  live's mean and sigma, recomputed here from live's own bar
                 series with the profile's estimator. Says whether
                 ``--sigma-ddof 0`` is the live estimator, and how much of
                 the remainder is restarts and contract switches re-seeding
                 a window the bars alone cannot rebuild.
  B. decisions   on live's bars, live's statistics and live's quotes, does
                 this engine's rule act where live acted? First bar by bar
                 against live's own position, so one disagreement cannot
                 drift into the next; then as a replay through run_backtest
                 (stats_source and book_cost both "frame", one lot).
  C. fills, fees each live fill against the quote it was decided on, against
                 the width this repo's book charges at that price, and the
                 live bill against this engine's fee model.
  D. history     the same weeks on this repo's own history under the live
                 settings -- the backtest as it would actually be run.

Every difference is listed with what the store says happened at that minute
(a pause, a failed order, a short-sale restriction, a manual close); what the
store cannot explain is printed as unexplained, never netted away.

The report goes to reports/live_parity_<pair>.md and its tables to
data/runs/live_parity_<pair>/. Both hold live account results and are not
tracked.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest import engine  # noqa: E402
from backtest.engine import Params, audit_trades, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import PairSpec, get_pair  # noqa: E402
from lib.profiles import PROFILES  # noqa: E402

TAIPEI = "Asia/Taipei"

# Where each live pair's record is, and which registry entry it trades.
# ``ovn_pair`` is the entry that carries the overnight window, for the weeks
# live fed it into the statistics.
LIVE = {
    "ccf_umc": {
        "store": "live_ccf_umc_execute.sqlite3",
        "pair": "ccf_umc",
        "ovn_pair": "ccf_umc_ovn",
        "us_source": "ibkr_umc",
        "fx_source": "twelvedata",
    },
    "qff_tsm": {
        "store": "live_qff_tsm_execute.sqlite3",
        "pair": "qff_tsm_binance",
        "ovn_pair": None,
        "us_source": "binanceusdm",
        "fx_source": "bitopro",
    },
}

# Events that say nothing about why a decision was or was not taken.
NOISE_EVENTS = (
    "non_trading_session",
    "hedge_check_ok",
    "loop_slow_iteration",
    "leg_timestamp_skew",
    "post_trade_reconciliation_matched",
    "resume_reconciliation_matched",
    "overnight_window_open",
    "overnight_window_close",
    "overnight_fetch_failed",
    "overnight_minute_skipped",
    "warmup_overnight",
)
NEAR_MINUTES = 30  # a replayed entry this close to a live one is the same trade


# --------------------------------------------------------------------------
# the store, read-only
# --------------------------------------------------------------------------


def to_taipei(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, format="ISO8601").dt.tz_convert(TAIPEI)


def ns(stamps) -> np.ndarray:
    """Timestamps as int64 nanoseconds: the one form numpy can search in
    whatever unit and timezone pandas happens to be holding them."""
    return engine.asi8_ns(pd.DatetimeIndex(stamps))


def read_store(path: Path, us_source: str, fx_source: str) -> dict:
    """Everything this report reads, and nothing else. mode=ro: the live
    process may be writing to the same file."""
    if not path.exists():
        raise SystemExit(f"live store not found: {path}")
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        tables = {row[0] for row in con.execute("select name from sqlite_master where type='table'")}

        def q(sql: str, params: tuple = ()) -> pd.DataFrame:
            return pd.read_sql_query(sql, con, params=params)

        bars = q(
            "select row_index, timestamp, spread, spread_mean, spread_std, ccf_close_filled, "
            "umc_twd_fair, ccf_was_filled, ccf_symbol, short_spread, long_spread, short_zscore, "
            "long_zscore, decision_entry_z, decision_exit_z, state, position, ccf_expiry "
            "from bars order by timestamp, row_index"
        )
        trades = q(
            "select trade_id, entry_signal_idx, entry_signal_time, exit_signal_idx, exit_signal_time, "
            "direction, exit_reason, ccf_contracts, umc_units, net_pnl_twd, executed_net_pnl_twd, "
            "real_umc_fee_usd, real_ccf_fee_twd, real_fx, real_net_pnl_twd, real_pnl_status "
            "from trades order by trade_id"
        )
        fills = q("select order_id, row_index, timestamp, broker, side, quantity, price, fee_twd from fills order by timestamp")
        marks = ",".join("?" * len(NOISE_EVENTS))
        events = q(
            f"select timestamp, event_type, message, payload_json from events "
            f"where event_type not in ({marks}) order by timestamp",
            NOISE_EVENTS,
        )
        runs = q("select started_at from live_runs order by run_id") if "live_runs" in tables else pd.DataFrame({"started_at": []})

        def minute_last(source: str) -> pd.Series:
            # sqlite returns the bare column of the row that holds max(tick_id)
            frame = q(
                "select minute, price from (select substr(observed_at, 1, 16) as minute, price, "
                "max(tick_id) from market_ticks where source = ? group by minute)",
                (source,),
            )
            return pd.Series(frame["price"].to_numpy(dtype=float), index=frame["minute"].to_numpy())

        legs = {"us": minute_last(us_source), "fx": minute_last(fx_source)}
        ovn = (
            q("select timestamp, spread, fed_statistics from overnight_bars order by timestamp")
            if "overnight_bars" in tables
            else pd.DataFrame({"timestamp": [], "spread": [], "fed_statistics": []})
        )
    finally:
        con.close()

    duplicated = int(bars["timestamp"].duplicated(keep="last").sum())
    bars = bars[~bars["timestamp"].duplicated(keep="last")].reset_index(drop=True)
    bars["minute"] = bars["timestamp"].str.slice(0, 16)
    bars["ts"] = to_taipei(bars["timestamp"])
    trades["entry_ts"] = to_taipei(trades["entry_signal_time"])
    trades["exit_ts"] = to_taipei(trades["exit_signal_time"])
    # long the TW leg is short the spread (fair - tw): side -1, as the engine's
    trades["side"] = np.where(trades["ccf_contracts"] > 0, -1, 1)
    # A position live still holds is not in `trades`: a trade is written when
    # it closes. The bars say so -- their position column is the state after
    # the bar was acted on -- so the first bar of a non-flat run that reaches
    # the last bar is the open trade's entry bar.
    held = (bars["position"].notna() & (bars["position"] != "flat")).to_numpy()
    if len(bars) and held[-1]:
        first = len(held) - 1
        while first > 0 and held[first - 1]:
            first -= 1
        bar = bars.iloc[first]
        side = -1 if str(bar["position"]).startswith("short_") else 1
        trades = pd.concat(
            [
                trades,
                pd.DataFrame(
                    [{"trade_id": (int(trades["trade_id"].max()) + 1) if len(trades) else 1,
                      "entry_signal_idx": bar["row_index"], "entry_signal_time": bar["timestamp"],
                      "direction": bar["position"], "exit_reason": "STILL OPEN", "ccf_contracts": -side,
                      "entry_ts": bar["ts"], "exit_ts": pd.NaT, "side": side}]
                ),
            ],
            ignore_index=True,
        )
        trades["exit_ts"] = pd.to_datetime(trades["exit_ts"], utc=True).dt.tz_convert(TAIPEI)
    events["ts"] = to_taipei(events["timestamp"])
    ovn["ts"] = to_taipei(ovn["timestamp"]) if len(ovn) else pd.Series([], dtype="datetime64[ns, Asia/Taipei]")
    restarts = to_taipei(runs["started_at"]) if len(runs) else pd.Series([], dtype="datetime64[ns, Asia/Taipei]")
    return {
        "bars": bars,
        "trades": trades,
        "fills": fills,
        "events": events,
        "legs": legs,
        "ovn": ovn,
        "restarts": restarts,
        "duplicated_bars": duplicated,
    }


# --------------------------------------------------------------------------
# regimes: the stretches live ran on one set of thresholds
# --------------------------------------------------------------------------


def find_regimes(bars: pd.DataFrame, spec: PairSpec) -> list[dict]:
    """Stretches of bars decided on one set of thresholds.

    On a pair with one threshold per bar-time (us_rth) a regime ends where the
    recorded threshold changes. On taifex_grid the threshold alternates with
    the session by design, so the day and night values are read through this
    engine's own night mask -- and how often live's clock and this one
    disagree is part of the result.
    """
    entry = bars["decision_entry_z"].to_numpy(dtype=float)
    exit_ = bars["decision_exit_z"].to_numpy(dtype=float)
    index = pd.DatetimeIndex(bars["ts"])
    if spec.session_model == "taifex_grid":
        night = engine.taifex_night_bars(index, spec.night_start_minute)

        def mode(values: np.ndarray) -> float:
            uniq, counts = np.unique(values[np.isfinite(values)], return_counts=True)
            return float(uniq[np.argmax(counts)])

        regime = {
            "first": 0,
            "last": len(bars) - 1,
            "entry_z": mode(entry[~night]),
            "exit_z": mode(exit_[~night]),
            "night_entry_z": mode(entry[night]),
            "night_exit_z": mode(exit_[night]),
        }
        expected = np.where(night, regime["night_entry_z"], regime["entry_z"])
        regime["clock_disagreements"] = int((entry != expected).sum())
        return [regime]
    change = np.flatnonzero((entry[1:] != entry[:-1]) | (exit_[1:] != exit_[:-1])) + 1
    starts = [0, *change.tolist()]
    ends = [*(change - 1).tolist(), len(bars) - 1]
    return [
        {"first": a, "last": b, "entry_z": float(entry[a]), "exit_z": float(exit_[a]),
         "night_entry_z": None, "night_exit_z": None}
        for a, b in zip(starts, ends)
    ]


def windows_from_events(events: pd.DataFrame) -> list[tuple[pd.Timestamp, dict]]:
    """(time, estimator) wherever a warmup event states the window in force."""
    out = []
    for ts, payload in zip(events["ts"], events["payload_json"]):
        if not payload:
            continue
        try:
            data = json.loads(payload)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("mean_window"):
            out.append((ts, {"window": int(data["mean_window"]), "sigma_model": data.get("sigma_model"),
                             "sigma_span": data.get("sigma_span")}))
    return out


def estimator_for(regime: dict, bars: pd.DataFrame, stated: list, pair: str) -> dict:
    """The window live ran in this regime: the last one a warmup event stated
    before the regime's last bar; the profile's when the store states none."""
    last = bars["ts"].iloc[regime["last"]]
    found = [est for ts, est in stated if ts <= last]
    if found:
        return {**found[-1], "source": "the store's warmup events"}
    flags = list(PROFILES["live"][pair].flags)

    def flag(name: str, default=None):
        return flags[flags.index(name) + 1] if name in flags else default

    kind = flag("--sigma-kind", "sma")
    return {
        "window": int(flag("--window")),
        "sigma_model": "level" if kind == "sma" else kind,
        "sigma_span": int(flag("--sigma-window")) if flag("--sigma-window") else None,
        "source": "lib/profiles.py (the store states no window)",
    }


# --------------------------------------------------------------------------
# B1. the rule, bar by bar, against live's own position
# --------------------------------------------------------------------------


def position_before(bars: pd.DataFrame, trades: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(side, trade row) live held going INTO each bar; 0 / -1 when flat.

    A trade holds the bars after its entry signal up to and including its
    exit signal: live fills in the minute it decides, so the entry bar itself
    was decided flat and the exit bar was decided in position.
    """
    stamps = ns(bars["ts"])
    side = np.zeros(len(bars), dtype=int)
    row = np.full(len(bars), -1, dtype=int)
    entries, exits = ns(trades["entry_ts"]), ns(trades["exit_ts"])
    still_open = trades["exit_ts"].isna().to_numpy()
    for k in range(len(trades)):
        a = np.searchsorted(stamps, entries[k], side="right")
        b = len(stamps) if still_open[k] else np.searchsorted(stamps, exits[k], side="right")
        side[a:b] = trades["side"].iloc[k]
        row[a:b] = k
    return side, row


def rule_actions(bars: pd.DataFrame, trades: pd.DataFrame, passive: pd.DataFrame | None = None) -> pd.DataFrame:
    """What this engine's rule says on each live bar, beside what live did.

    ``passive`` is the store's passive_entry_signal events: a pair run
    passive sends no orders and logs each entry it would have taken, and
    those are its decisions.

    The rule is engine.run_backtest's, on live's own numbers: flat, enter
    short where the short side's z is above the entry threshold and long
    where the long side's is below minus it; in a position, leave where the
    other side's z has crossed the exit threshold that was in force at entry.
    """
    side, row = position_before(bars, trades)
    zs = bars["short_zscore"].to_numpy(dtype=float)
    zl = bars["long_zscore"].to_numpy(dtype=float)
    entry = bars["decision_entry_z"].to_numpy(dtype=float)
    exit_now = bars["decision_exit_z"].to_numpy(dtype=float)
    entry_index = {ts: i for i, ts in enumerate(bars["ts"])}
    exit_at_entry = np.array(
        [exit_now[entry_index[ts]] if ts in entry_index else np.nan for ts in trades["entry_ts"]]
    )
    held_exit = np.where(row >= 0, exit_at_entry[np.maximum(row, 0)] if len(trades) else np.nan, np.nan)
    with np.errstate(invalid="ignore"):
        rule = np.where(
            side == 0,
            np.where(zs > entry, "enter_short", np.where(zl < -entry, "enter_long", "")),
            np.where(
                ((side < 0) & (zl < -held_exit)) | ((side > 0) & (zs > held_exit)), "exit", ""
            ),
        )
    live = np.full(len(bars), "", dtype=object)
    for _, trade in trades.iterrows():
        i = entry_index.get(trade["entry_ts"])
        if i is not None:
            live[i] = "enter_short" if trade["side"] < 0 else "enter_long"
        j = entry_index.get(trade["exit_ts"])
        if j is not None:
            live[j] = "exit"
    if passive is not None:
        for ts, message in zip(passive["ts"], passive["message"]):
            i = entry_index.get(ts.floor("min"))
            if i is not None and live[i] == "":
                live[i] = "enter_short" if str(message).lower().startswith("short") else "enter_long"
    return pd.DataFrame(
        {"ts": bars["ts"], "side_before": side, "rule": rule, "live": live, "z_short": zs, "z_long": zl,
         "state": bars["state"]}
    )


def explain(start: pd.Timestamp, end: pd.Timestamp, states: set, events: pd.DataFrame) -> str:
    """What the store says about a stretch of minutes, in its own words."""
    notes = sorted(s for s in states if s not in ("flat", "open", None))
    window = events[(events["ts"] >= start - pd.Timedelta(minutes=2)) & (events["ts"] <= end + pd.Timedelta(minutes=2))]
    for kind, group in window.groupby("event_type"):
        message = str(group["message"].iloc[0])[:70]
        notes.append(f"{kind} x{len(group)} ({message})" if len(group) > 1 else f"{kind} ({message})")
    # a short-sale restriction is announced once and holds for the session
    ssr = events[(events["event_type"] == "short_sale_restriction") & (events["ts"] <= end)
                 & (events["ts"] >= start - pd.Timedelta(hours=20))]
    if len(ssr) and not any("short_sale_restriction" in note for note in notes):
        notes.append(f"short_sale_restriction since {ssr['ts'].iloc[-1]:%m-%d %H:%M}")
    return "; ".join(notes) if notes else "UNEXPLAINED by the store"


def disagreements(actions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Runs of consecutive bars where the rule and live differ, each with the
    store's account of those minutes."""
    differ = (actions["rule"] != actions["live"]).to_numpy()
    rows = []
    i, n = 0, len(actions)
    while i < n:
        if not differ[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and differ[j + 1] and actions["rule"].iloc[j + 1] == actions["rule"].iloc[i] \
                and actions["live"].iloc[j + 1] == actions["live"].iloc[i]:
            j += 1
        block = actions.iloc[i : j + 1]
        rows.append(
            {
                "from": block["ts"].iloc[0],
                "to": block["ts"].iloc[-1],
                "bars": len(block),
                "rule": block["rule"].iloc[0] or "(nothing)",
                "live": block["live"].iloc[0] or "(nothing)",
                "z_short": float(block["z_short"].iloc[0]),
                "z_long": float(block["z_long"].iloc[0]),
                "store_says": explain(block["ts"].iloc[0], block["ts"].iloc[-1], set(block["state"]), events),
            }
        )
        i = j + 1
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# B2. the replay: live's bars through run_backtest
# --------------------------------------------------------------------------


def replay_frame(bars: pd.DataFrame, legs: dict, spec: PairSpec) -> pd.DataFrame:
    """Live's bars as a spread frame this engine can run.

    Live decides on the two executable spreads, so the frame is built on
    their middle: the futures price is the one the two-sided quote implies
    beside the recorded fair value, the book's half-width is half the
    distance between the sides, and the statistics are live's own. The
    engine's z on each side is then live's, to the last digit. The overseas
    price and FX are the last ticks of the bar's own minute (fair value x
    ratio / FX reproduces the recorded last price exactly). A bar live had no
    two-sided quote for carries no statistic and so takes no signal -- which
    is what live did with it.

    The open of each bar is the close of the one before it: live fills one
    to three seconds after the minute it decides on closes.
    """
    short = bars["short_spread"].to_numpy(dtype=float)
    long_ = bars["long_spread"].to_numpy(dtype=float)
    fair = bars["umc_twd_fair"].to_numpy(dtype=float)
    half = (long_ - short) / 2.0
    quoted = np.isfinite(short) & np.isfinite(long_) & (half > 0)
    typical = float(np.median(half[quoted]))
    mid = np.where(quoted, (short + long_) / 2.0, bars["spread"].to_numpy(dtype=float))
    half = np.where(quoted, half, typical)
    tw = fair * (200.0 - mid) / (200.0 + mid)
    fx = legs["fx"].reindex(bars["minute"]).to_numpy(dtype=float)
    if not np.isfinite(fx).all():
        raise RuntimeError(f"{int((~np.isfinite(fx)).sum())} live bars have no FX tick in their minute")
    overseas = fair * spec.share_ratio / fx
    stamps = pd.DatetimeIndex(bars["ts"])
    contiguous = np.zeros(len(bars), dtype=bool)
    contiguous[1:] = (stamps[1:] - stamps[:-1]) == pd.Timedelta(minutes=1)

    def opened(close: np.ndarray) -> np.ndarray:
        return np.where(contiguous, np.concatenate(([close[0]], close[:-1])), close)

    frame = pd.DataFrame(
        {
            "timestamp": stamps,
            "tw_close": tw,
            "tw_close_filled": tw,
            "tw_was_filled": bars["ccf_was_filled"].to_numpy().astype(bool),
            "tw_open": opened(tw),
            "overseas_open": opened(overseas),
            "overseas_close": overseas,
            "fx_open": opened(fx),
            "fx_close": fx,
            "fair": fair,
            "disp_sell": half,
            "disp_buy": half,
            "stat_mean": np.where(quoted, bars["spread_mean"].to_numpy(dtype=float), np.nan),
            "stat_std": np.where(quoted, bars["spread_std"].to_numpy(dtype=float), np.nan),
        }
    )
    frame["spread"] = (frame["fair"] - frame["tw_close_filled"]) / (frame["fair"] + frame["tw_close_filled"]) * 200.0
    return frame


def replay(bars: pd.DataFrame, legs: dict, base: PairSpec, regime: dict, window: int) -> dict:
    """One regime of live's bars through run_backtest, audited."""
    seg = bars.iloc[regime["first"] : regime["last"] + 1].reset_index(drop=True)
    symbol = seg["ccf_symbol"].to_numpy()
    rolls = tuple(
        seg["ts"].iloc[i].strftime("%Y-%m-%d %H:%M:%S") for i in np.flatnonzero(symbol[1:] != symbol[:-1]) + 1
    )
    spec = replace(base, name=f"{base.name}_live_replay", tw_lots=1, roll_breaks=rolls)
    params = Params(
        window=window,
        entry_z=regime["entry_z"],
        exit_z=regime["exit_z"],
        night_entry_z=regime["night_entry_z"] if regime["night_entry_z"] != regime["entry_z"] else None,
        night_exit_z=regime["night_exit_z"] if regime["night_exit_z"] != regime["exit_z"] else None,
        stats_source="frame",
        book_cost="frame",
        hole_guard=False,
        fx_accounting="accounts",
    )
    frame = replay_frame(seg, legs, spec)
    sig = engine.compute_signals(frame, spec, params)
    quoted = np.isfinite(frame["stat_std"].to_numpy())
    drift = max(
        float(np.nanmax(np.abs(sig["z_short"][quoted] - seg["short_zscore"].to_numpy(dtype=float)[quoted]))),
        float(np.nanmax(np.abs(sig["z_long"][quoted] - seg["long_zscore"].to_numpy(dtype=float)[quoted]))),
    )
    result = run_backtest(frame, spec, params)
    audit_trades(frame, spec, result["trades"], book_cost="frame")
    return {"trades": result["trades"], "summary": result["summary"], "z_drift": drift, "rolls": rolls}


def match_trades(live: pd.DataFrame, replayed: pd.DataFrame) -> pd.DataFrame:
    """Live's trades beside the replay's, one row per trade on either side.

    The same entry-signal bar and direction is the same trade. Failing that,
    the nearest replayed entry of that direction within NEAR_MINUTES. What
    is left on either side is listed alone.
    """
    replayed = replayed.reset_index(drop=True)
    r_entry = pd.DatetimeIndex(replayed["entry_signal_ts"]) if len(replayed) else pd.DatetimeIndex([], tz=TAIPEI)
    r_side = np.where(replayed["side"] == "short", -1, 1) if len(replayed) else np.array([], dtype=int)
    used: set[int] = set()
    rows = []
    for _, trade in live.iterrows():
        # minutes the replay's entry signal sits after live's
        late = np.asarray((r_entry - trade["entry_ts"]).total_seconds() / 60.0) if len(replayed) else np.array([])
        gap = np.abs(late)
        ok = [k for k in np.argsort(gap) if k not in used and r_side[k] == trade["side"] and gap[k] <= NEAR_MINUTES]
        row = {
            "trade_id": int(trade["trade_id"]),
            "side": "short" if trade["side"] < 0 else "long",
            "live_entry": trade["entry_ts"],
            "live_exit": trade["exit_ts"],
            "live_exit_reason": trade["exit_reason"],
            "live_real_net": trade["real_net_pnl_twd"],
            "live_model_net": trade["net_pnl_twd"],
        }
        if ok:
            k = int(ok[0])
            used.add(k)
            other = replayed.iloc[k]
            row.update(
                match="same bar" if gap[k] == 0 else f"{late[k]:+.0f} min",
                replay_entry=other["entry_signal_ts"],
                # a forced close has no signal bar; it is shown at its fill
                replay_exit=other["exit_signal_ts"] if pd.notna(other["exit_signal_ts"]) else other["exit_ts"],
                replay_exit_reason=other["exit_reason"],
                exit_gap_min=(other["exit_signal_ts"] - trade["exit_ts"]).total_seconds() / 60.0
                if pd.notna(other["exit_signal_ts"]) and pd.notna(trade["exit_ts"]) else np.nan,
                replay_net=float(other["net_pnl"]),
            )
        else:
            row.update(match="LIVE ONLY")
        rows.append(row)
    for k in range(len(replayed)):
        if k in used:
            continue
        other = replayed.iloc[k]
        rows.append(
            {
                "side": other["side"],
                "match": "REPLAY ONLY",
                "replay_entry": other["entry_signal_ts"],
                "replay_exit": other["exit_signal_ts"] if pd.notna(other["exit_signal_ts"]) else other["exit_ts"],
                "replay_exit_reason": other["exit_reason"],
                "replay_net": float(other["net_pnl"]),
            }
        )
    out = pd.DataFrame(rows)
    key = out["live_entry"].where(out["live_entry"].notna(), out.get("replay_entry")) if "live_entry" in out else out["replay_entry"]
    return out.assign(_key=key).sort_values("_key").drop(columns="_key").reset_index(drop=True)


# --------------------------------------------------------------------------
# A. statistics
# --------------------------------------------------------------------------


def statistics_parity(store: dict, regime: dict, spec: PairSpec, estimator: dict) -> dict:
    """Live's sigma against the profile's estimator on live's own series.

    The series is what the store shows the indicator was fed inside the
    regime: its decision bars, and the overnight bars marked as fed. The
    first ``window`` of them cannot be recomputed (live seeded that window
    from history the store does not keep); after that a bar is "clean" when
    no restart and no contract switch falls inside its window, and those are
    the bars on which the estimator alone is being tested.
    """
    bars = store["bars"].iloc[regime["first"] : regime["last"] + 1]
    t0, t1 = bars["ts"].iloc[0], bars["ts"].iloc[-1]
    ovn = store["ovn"]
    fed = ovn[(ovn["fed_statistics"] == 1) & (ovn["ts"] >= t0) & (ovn["ts"] <= t1)] if len(ovn) else ovn
    series = pd.concat(
        [
            pd.DataFrame({"ts": bars["ts"], "spread": bars["spread"], "decision": True,
                          "std": bars["spread_std"], "mean": bars["spread_mean"]}),
            pd.DataFrame({"ts": fed["ts"], "spread": fed["spread"], "decision": False, "std": np.nan, "mean": np.nan}),
        ],
        ignore_index=True,
    ).sort_values("ts", kind="stable").reset_index(drop=True)
    series = series[np.isfinite(series["spread"].to_numpy(dtype=float))].reset_index(drop=True)
    window = int(estimator["window"])
    index = pd.DatetimeIndex(series["ts"])
    values = series["spread"].to_numpy(dtype=float)
    level = estimator["sigma_model"] in (None, "level")
    kinds = {}
    if level:
        for ddof in (0, 1):
            kinds[f"ddof={ddof}"] = Params(window, 1.0, 0.0, sigma_ddof=ddof, hole_guard=False)
    else:
        kinds["dev_ewm"] = Params(window, 1.0, 0.0, sigma_kind="dev_ewm",
                                  sigma_window=int(estimator["sigma_span"]), hole_guard=False)

    # a window is disturbed if a restart or a contract switch lies inside it
    symbol = store["bars"]["ccf_symbol"].to_numpy()
    switches = ns(store["bars"]["ts"])[np.flatnonzero(symbol[1:] != symbol[:-1]) + 1]
    breaks = np.sort(np.concatenate([ns(store["restarts"]), switches]))
    stamps = ns(index)
    reach = window if level else 5 * int(estimator["sigma_span"]) + window
    start = np.concatenate([np.full(min(reach - 1, len(stamps)), stamps[0]), stamps[: max(len(stamps) - reach + 1, 0)]])
    disturbed = np.searchsorted(breaks, stamps, side="right") > np.searchsorted(breaks, start, side="right")
    seeded = np.arange(len(series)) < reach - 1
    decision = series["decision"].to_numpy(dtype=bool)
    recorded = series["std"].to_numpy(dtype=float)
    out = {"inputs": len(series), "fed_overnight_bars": int(len(fed)), "decision_bars": int(decision.sum()),
           "seeded": int((seeded & decision).sum()), "window": window, "rows": []}
    for name, params in kinds.items():
        mean, std, _ = engine.signal_stats(values, index, spec, params)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.abs(std / recorded - 1.0)
        for label, mask in (("clean window", decision & ~seeded & ~disturbed),
                            ("restart or switch in window", decision & ~seeded & disturbed)):
            use = mask & np.isfinite(rel)
            out["rows"].append(
                {
                    "estimator": name,
                    "bars": label,
                    "n": int(use.sum()),
                    "identical (<1e-6)": float((rel[use] < 1e-6).mean()) if use.any() else np.nan,
                    "within 1%": float((rel[use] < 0.01).mean()) if use.any() else np.nan,
                    "median |sigma ratio - 1|": float(np.median(rel[use])) if use.any() else np.nan,
                    "p95": float(np.percentile(rel[use], 95)) if use.any() else np.nan,
                }
            )
    return out


# --------------------------------------------------------------------------
# C. fills and fees
# --------------------------------------------------------------------------


def fill_parity(store: dict, spec: PairSpec) -> pd.DataFrame:
    """Each live fill pair against the quote it was decided on.

    ``slip_vs_quote`` is the executed spread against the executable spread of
    the signal bar, signed so that positive is worse than quoted.
    ``cost_vs_signal`` is the same against the spread live signals on (the
    futures quote's middle and the overseas last price): the one-side cost of
    crossing, set beside ``model_width``, what this repo's book charges at
    that price.
    """
    bars, fills, trades = store["bars"], store["fills"], store["trades"]
    by_row = bars.set_index("row_index")
    primary = fills[fills["order_id"].str.contains("-primary-", regex=False)]
    rows = []
    for _, trade in trades.iterrows():
        for leg, idx in (("entry", trade["entry_signal_idx"]), ("exit", trade["exit_signal_idx"])):
            if pd.isna(idx) or int(idx) not in by_row.index:
                continue
            bar = by_row.loc[int(idx)]
            mine = primary[(primary["row_index"] == int(idx)) & primary["order_id"].str.contains(f"-{leg}-", regex=False)]
            tw = mine[mine["broker"].str.contains("FUBON", regex=False)]
            us = mine[~mine["broker"].str.contains("FUBON", regex=False)]
            if tw.empty or us.empty:
                continue
            tw_price = float((tw["price"] * tw["quantity"]).sum() / tw["quantity"].sum())
            us_price = float((us["price"] * us["quantity"]).sum() / us["quantity"].sum())
            fx = float(store["legs"]["fx"].get(bar["minute"], np.nan))
            fair = us_price * fx / spec.share_ratio
            executed = (fair - tw_price) / (fair + tw_price) * 200.0
            # entering short, or leaving a long, sells the spread
            sells = (trade["side"] < 0) == (leg == "entry")
            quote = float(bar["short_spread"] if sells else bar["long_spread"])
            sign = 1.0 if sells else -1.0
            contracts = float(tw["quantity"].sum())
            notional = contracts * spec.multiplier * tw_price
            stamp = pd.DatetimeIndex([bar["ts"]])
            base, ref, _tick = engine.resolve_regimes(spec, stamp, np.array([tw_price]))
            costs = engine.leg_costs(
                spec, tw_price=tw_price, overseas_price=us_price, fx=fx, contracts=int(round(contracts)),
                qty=float(us["quantity"].sum()), disp_base=0.0, disp_ref=1.0,
                overseas_is_sell=sells, displacement=0.0,
            )
            rows.append(
                {
                    "trade_id": int(trade["trade_id"]),
                    "leg": leg,
                    "signal_bar": bar["ts"],
                    "seconds_after_bar_close": (to_taipei(tw["timestamp"]).max() - bar["ts"]).total_seconds() - 60.0,
                    "tw_price": tw_price,
                    "us_price": us_price,
                    "slip_vs_quote_pct": sign * (quote - executed),
                    "slip_vs_quote_twd": sign * (quote - executed) / 100.0 * notional,
                    "cost_vs_signal_pct": sign * (float(bar["spread"]) - executed),
                    "model_width_pct": float(base[0] * ref[0] / tw_price),
                    "notional": notional,
                    "model_fee_twd": costs["taifex_fee"] + costs["taifex_tax"] + costs["overseas_fee"],
                    "live_modelled_fee_twd": float(mine["fee_twd"].sum()),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# D. this repo's own history under the live settings
# --------------------------------------------------------------------------


def history_backtest(pair_name: str, regime: dict, estimator: dict, live_switches: bool) -> dict | None:
    """The regime's cell on this repo's history; None if there is no frame."""
    argv = ["--pair", pair_name, "--window", str(estimator["window"]),
            "--entry-z", f"{regime['entry_z']:g}", "--exit-z", f"{regime['exit_z']:g}"]
    if regime["night_entry_z"] is not None:
        argv += ["--night-entry-z", f"{regime['night_entry_z']:g}", "--night-exit-z", f"{regime['night_exit_z']:g}"]
    if estimator["sigma_model"] not in (None, "level"):
        argv += ["--sigma-kind", "dev_ewm", "--sigma-window", str(int(estimator["sigma_span"]))]
    if live_switches:
        argv += ["--no-hole-guard", "--tw-lots", "1", "--fx-accounting", "accounts"]
        if estimator["sigma_model"] in (None, "level"):
            argv += ["--sigma-ddof", "0"]
    args = engine.parse_args(argv)
    spec = engine.spec_from_args(args)
    if spec.session_model in engine.OVN_MODELS:
        spec = replace(spec, entry_sessions="rth", exit_sessions="rth")
    path = paths.feature(spec.name, "spread_1m")
    if not path.exists():
        return None
    params = engine.params_from_args(args)
    frame = engine.load_spread_frame(path, spec)
    sig = engine.compute_signals(frame, spec, params)
    result = run_backtest(frame, spec, params)
    return {
        "argv": argv + (["--entry-sessions", "rth", "--exit-sessions", "rth"] if spec.session_model in engine.OVN_MODELS else []),
        "frame": frame,
        "z": pd.Series(sig["z"], index=pd.DatetimeIndex(frame["timestamp"])),
        "z_short": pd.Series(sig["z_short"], index=pd.DatetimeIndex(frame["timestamp"])),
        "z_long": pd.Series(sig["z_long"], index=pd.DatetimeIndex(frame["timestamp"])),
        "spread": pd.Series(frame["spread"].to_numpy(dtype=float), index=pd.DatetimeIndex(frame["timestamp"])),
        "trades": result["trades"],
    }


def contract_ahead(bars: pd.DataFrame) -> np.ndarray:
    """True where live is already on a later contract than a front-month
    series: an earlier expiry the store knows of has not passed yet (the
    expiring contract trades until 13:30 Taipei on its last day)."""
    expiry = pd.to_datetime(bars["ccf_expiry"]).dt.tz_localize(TAIPEI) + pd.Timedelta(hours=13, minutes=30)
    known = np.sort(ns(pd.Series(expiry.dropna().unique())))
    if not len(known):
        return np.zeros(len(bars), dtype=bool)  # the store records no expiry
    mine, now = ns(expiry), ns(bars["ts"])
    # the earliest known expiry still ahead of the bar
    nearest = known[np.minimum(np.searchsorted(known, now, side="right"), len(known) - 1)]
    return bars["ccf_expiry"].notna().to_numpy() & (nearest < mine)


def z_gap(history: dict, bars: pd.DataFrame) -> dict:
    """This repo's z, spread and legs against live's at the minutes both have."""
    stamps = pd.DatetimeIndex(bars["ts"])
    live = pd.DataFrame(
        {
            "z": ((bars["spread"] - bars["spread_mean"]) / bars["spread_std"]).to_numpy(dtype=float),
            "spread": bars["spread"].to_numpy(dtype=float),
            "tw": bars["ccf_close_filled"].to_numpy(dtype=float),
            "fair": bars["umc_twd_fair"].to_numpy(dtype=float),
        },
        index=stamps,
    )
    frame = history["frame"].set_index("timestamp")
    common = live.index.intersection(frame.index)
    if not len(common):
        return {"minutes": 0}
    live, frame = live.reindex(common), frame.reindex(common)
    dz = (history["z"].reindex(common) - live["z"]).to_numpy()
    ds = (frame["spread"] - live["spread"]).to_numpy(dtype=float)
    ok = np.isfinite(dz)
    out = {"minutes": int(len(common))}
    if ok.any():
        out.update(
            {
                "median |dz|": float(np.median(np.abs(dz[ok]))),
                "p90 |dz|": float(np.percentile(np.abs(dz[ok]), 90)),
                "within 0.25 z": float((np.abs(dz[ok]) < 0.25).mean()),
            }
        )
    out.update(
        {
            "mean d spread %": float(np.nanmean(ds)),
            "median |d spread| %": float(np.nanmedian(np.abs(ds))),
            "median |d futures| %": float(np.nanmedian(np.abs(frame["tw_close_filled"] / live["tw"] - 1.0)) * 100.0),
            "median |d fair| %": float(np.nanmedian(np.abs(frame["fair"] / live["fair"] - 1.0)) * 100.0),
            "history futures bar is a fill-forward": float(frame["tw_was_filled"].mean()),
        }
    )
    return out


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------


def table(frame: pd.DataFrame, formats: dict | None = None) -> str:
    """A Markdown table. Timestamps to the minute, floats as asked."""
    if frame.empty:
        return "_(none)_\n"
    formats = formats or {}

    def cell(name, value):
        if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
            return ""
        if isinstance(value, pd.Timestamp):
            return value.strftime("%m-%d %H:%M")
        if name in formats:
            return formats[name].format(value)
        if isinstance(value, (float, np.floating)):
            return f"{value:,.3f}"
        return str(value)

    head = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(c, v) for c, v in zip(frame.columns, row)) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([head, rule, *body]) + "\n"


def build_report(pair: str, store: dict, store_path: Path) -> tuple[str, dict[str, pd.DataFrame]]:
    cfg = LIVE[pair]
    base = get_pair(cfg["pair"])
    bars, trades, events = store["bars"], store["trades"], store["events"]
    regimes = find_regimes(bars, base)
    stated = windows_from_events(events)
    out: list[str] = []
    tables: dict[str, pd.DataFrame] = {}
    w = out.append

    w(f"# Live parity: {pair}\n")
    still_open = int(trades["exit_ts"].isna().sum()) if len(trades) else 0
    w(f"Live record: `{store_path.name}`, opened read-only. {len(bars):,} decision bars, "
      f"{bars['ts'].iloc[0]:%Y-%m-%d %H:%M} to {bars['ts'].iloc[-1]:%Y-%m-%d %H:%M} Taipei; "
      f"{len(trades) - still_open} closed trades"
      + (f" and {still_open} still open (read off the bars' position column)" if still_open else "")
      + f"; {len(store['restarts'])} live runs (restarts); contracts "
      f"{', '.join(pd.unique(bars['ccf_symbol']))}.\n")
    if store["duplicated_bars"]:
        w(f"{store['duplicated_bars']} bars were recorded twice; the later record is used.\n")
    for r in regimes:
        r["estimator"] = estimator_for(r, bars, stated, pair)
        r["label"] = (f"{bars['ts'].iloc[r['first']]:%m-%d} to {bars['ts'].iloc[r['last']]:%m-%d}: "
                      f"entry {r['entry_z']:g} / exit {r['exit_z']:g}"
                      + (f", night {r['night_entry_z']:g} / {r['night_exit_z']:g}" if r["night_entry_z"] is not None else "")
                      + f", window {r['estimator']['window']}"
                      + (f", {r['estimator']['sigma_model']} span {r['estimator']['sigma_span']}"
                         if r["estimator"]["sigma_model"] not in (None, "level") else ""))
    w("Regimes live ran (thresholds read off the bars, the window off " + regimes[-1]["estimator"]["source"] + "):\n")
    for r in regimes:
        w(f"- {r['label']}")
        if r.get("clock_disagreements"):
            w(f"  - {r['clock_disagreements']:,} bars carry the other session's threshold than this engine's "
              "night mask gives them: the two session clocks differ there.")
    w("")

    # ---- A ----------------------------------------------------------------
    w("## A. Statistics: is the profile's estimator live's?\n")
    w("Live's sigma on each decision bar against the estimator recomputed here from the bars the store "
      "shows the indicator was fed. A window with a restart or a contract switch inside it was re-seeded "
      "from history the store does not keep, so only clean windows test the estimator itself.\n")
    for r in regimes:
        stats = statistics_parity(store, r, base, r["estimator"])
        w(f"**{r['label']}** -- {stats['inputs']:,} inputs ({stats['fed_overnight_bars']:,} overnight bars fed), "
          f"{stats['decision_bars']:,} decision bars, {stats['seeded']:,} of them inside the seeded first window.\n")
        frame = pd.DataFrame(stats["rows"])
        w(table(frame, {"identical (<1e-6)": "{:.1%}", "within 1%": "{:.1%}",
                        "median |sigma ratio - 1|": "{:.2e}", "p95": "{:.2e}", "n": "{:,}"}))
        tables[f"statistics_{r['first']}"] = frame

    # ---- B1 ---------------------------------------------------------------
    w("## B. Decisions on live's own numbers\n")
    w("### B1. Bar by bar, against live's own position\n")
    passive = events[events["event_type"] == "passive_entry_signal"]
    if len(passive):
        w(f"Live ran this pair passive: it sends no orders and logs each entry it would have taken "
          f"({len(passive):,} such signals). Those are compared as its decisions.\n")
    actions = rule_actions(bars, trades, passive)
    acted = actions[(actions["rule"] != "") | (actions["live"] != "")]
    agree = int((acted["rule"] == acted["live"]).sum())
    w(f"On {len(actions):,} bars this engine's rule and live did the same thing on "
      f"{int((actions['rule'] == actions['live']).sum()):,}. Of the {len(acted):,} bars where either acted, "
      f"{agree} are the same action on the same bar.\n")
    counts = acted.groupby(["rule", "live"]).size().reset_index(name="bars")
    counts[["rule", "live"]] = counts[["rule", "live"]].replace("", "(nothing)")
    w(table(counts, {"bars": "{:,}"}))
    diff = disagreements(actions, events)
    tables["decision_disagreements"] = diff
    if len(diff):
        w(f"The {int((actions['rule'] != actions['live']).sum()):,} differing bars form {len(diff)} runs"
          + (" (the first 40 shown; all are in decision_disagreements.csv)" if len(diff) > 40 else "") + ":\n")
        w(table(diff.head(40), {"z_short": "{:+.2f}", "z_long": "{:+.2f}", "bars": "{:,}"}))
        unexplained = diff[diff["store_says"].str.startswith("UNEXPLAINED")]
        w(f"{len(diff) - len(unexplained)} of {len(diff)} runs have an entry in the store at those minutes; "
          f"{len(unexplained)} do not.\n")
    else:
        w("No bar differs.\n")

    # ---- B2 ---------------------------------------------------------------
    w("### B2. The replay: live's bars through run_backtest\n")
    w("`stats_source=frame`, `book_cost=frame`, one lot, fills at the next bar's open (live: one to three "
      "seconds after the bar closes), a forced close where live changed contract. Each regime is run on its "
      "own.\n")
    replays = []
    for r in regimes:
        res = replay(bars, store["legs"], base, r, r["estimator"]["window"])
        replays.append(res["trades"])
        w(f"- {r['label']}: engine z equals live's on both sides to {res['z_drift']:.1e}; "
          f"{len(res['trades'])} replayed trades; exits {res['summary'].get('exit_reasons', {})}.")
    w("")
    replayed = pd.concat([t for t in replays if len(t)], ignore_index=True) if any(len(t) for t in replays) else pd.DataFrame()
    matched = match_trades(trades, replayed)
    tables["trades_live_vs_replay"] = matched
    if len(matched):
        kinds = matched["match"].where(matched["match"].isin(["same bar", "LIVE ONLY", "REPLAY ONLY"]), "near")
        w("Trades: " + ", ".join(f"{n} {k}" for k, n in kinds.value_counts().items())
          + f". The replay's {len(replayed)} trades net {float(replayed['net_pnl'].sum()):,.0f} TWD on one lot.\n")
        show = [c for c in ("trade_id", "side", "match", "live_entry", "replay_entry", "live_exit", "replay_exit",
                            "exit_gap_min", "live_exit_reason", "replay_exit_reason", "live_real_net", "replay_net")
                if c in matched.columns]
        w(table(matched[show], {"exit_gap_min": "{:+.0f}", "live_real_net": "{:,.0f}", "replay_net": "{:,.0f}",
                                "trade_id": "{:.0f}"}))
        both = matched[matched["match"].isin(["same bar"]) | matched["match"].str.contains("min", regex=False)]
        if len(both):
            priced = both[both["live_real_net"].notna() & both["replay_net"].notna()]
            w(f"Matched trades with a real result: {len(priced)}. Live real net "
              f"{priced['live_real_net'].sum():,.0f} TWD, replay net {priced['replay_net'].sum():,.0f} TWD, "
              f"difference {priced['replay_net'].sum() - priced['live_real_net'].sum():+,.0f} "
              f"(median per trade {np.median(priced['replay_net'] - priced['live_real_net']):+,.0f}).\n")
        for kind in ("LIVE ONLY", "REPLAY ONLY"):
            alone = matched[matched["match"] == kind]
            if len(alone):
                column = "live_entry" if kind == "LIVE ONLY" else "replay_entry"
                w(f"{kind.capitalize()}" + (" (the first 20)" if len(alone) > 20 else "") + ":")
                for _, row in alone.head(20).iterrows():
                    at = row[column]
                    w(f"- {at:%m-%d %H:%M} {row['side']}: " + explain(at, at, set(), events))
                w("")
    else:
        w("Neither live nor the replay traded.\n")

    # ---- C ----------------------------------------------------------------
    w("## C. Fills and fees\n")
    fills = fill_parity(store, base)
    tables["fills"] = fills
    if len(fills):
        w(f"{len(fills)} fill pairs with both legs on record. Positive is worse than the reference.\n")
        summary = fills.groupby("leg").agg(
            n=("leg", "size"),
            seconds_after_close=("seconds_after_bar_close", "median"),
            slip_vs_quote_pct=("slip_vs_quote_pct", "mean"),
            slip_vs_quote_twd=("slip_vs_quote_twd", "mean"),
            cost_vs_signal_pct=("cost_vs_signal_pct", "mean"),
            model_width_pct=("model_width_pct", "mean"),
        ).reset_index()
        w(table(summary, {"slip_vs_quote_pct": "{:+.4f}", "cost_vs_signal_pct": "{:+.4f}", "model_width_pct": "{:.4f}",
                          "slip_vs_quote_twd": "{:+,.0f}", "seconds_after_close": "{:.1f}"}))
        total_slip = fills["slip_vs_quote_twd"].sum()
        real_cost = (fills["cost_vs_signal_pct"] / 100.0 * fills["notional"]).sum()
        model_cost = (fills["model_width_pct"] / 100.0 * fills["notional"]).sum()
        w(f"- Against the quote live decided on: {total_slip:+,.0f} TWD over all fills "
          f"({total_slip / len(fills):+,.0f} per fill pair). This is what deciding on a quote and filling "
          "seconds later costs; no backtest flag stands for it.")
        w(f"- Against the spread live signals on (futures quote middle, overseas last): live paid "
          f"{real_cost:,.0f} TWD to cross; this repo's book charges {model_cost:,.0f} TWD for the same fills "
          f"({model_cost / real_cost - 1:+.0%})." if real_cost else "")
        fee_model = fills["model_fee_twd"].sum()
        real = trades[trades["real_ccf_fee_twd"].notna() & trades["real_umc_fee_usd"].notna()]
        ids = set(real["trade_id"]) & {t for t, g in fills.groupby("trade_id") if len(g) == 2}
        if ids:
            billed = real[real["trade_id"].isin(ids)]
            bill = float((billed["real_ccf_fee_twd"] + billed["real_umc_fee_usd"] * billed["real_fx"]).sum())
            ours = float(fills[fills["trade_id"].isin(ids)]["model_fee_twd"].sum())
            w(f"- Fees on the {len(ids)} round trips with a broker bill: live paid {bill:,.0f} TWD, this engine's "
              f"fee model charges {ours:,.0f} TWD ({ours / bill - 1:+.1%}).")
        else:
            w(f"- This engine's fee model on these fills: {fee_model:,.0f} TWD (no broker bill on record to compare).")
        w("")
    else:
        w("No fills on record.\n")

    # ---- D ----------------------------------------------------------------
    w("## D. The same weeks on this repo's own history\n")
    w("The regime's cell run on `data/features/<pair>/spread_1m.csv` -- the bars a backtest actually has. Three "
      "things in them are not live's, and no flag changes them: the futures price is the last trade (carried "
      "forward through minutes with no print) where live reads the quote's middle; the series rolls at expiry "
      "where live switches five business days earlier; and FX is this repo's source. z is compared at the "
      "minutes both have; trades by entry within the same window as above.\n")
    for r in regimes:
        t0, t1 = bars["ts"].iloc[r["first"]], bars["ts"].iloc[r["last"]]
        seg = bars.iloc[r["first"] : r["last"] + 1]
        fed = len(store["ovn"]) and ((store["ovn"]["fed_statistics"] == 1) & (store["ovn"]["ts"] >= t0)
                                     & (store["ovn"]["ts"] <= t1)).any()
        name = cfg["ovn_pair"] if fed and cfg["ovn_pair"] else cfg["pair"]
        w(f"**{r['label']}** on `{name}`\n")
        rows = []
        runs = {}
        ahead = contract_ahead(seg)
        for label, live_switches in (("defaults (ddof 1, hole rule)", False), ("live switches", True)):
            run = history_backtest(name, r, r["estimator"], live_switches)
            if run is None:
                w(f"- no feature frame for `{name}`; build it with scripts/features/spread.py.\n")
                break
            runs[label] = run
            for which, mask in (("all", np.ones(len(seg), dtype=bool)),
                                ("live on the history's contract", ~ahead),
                                ("live already on the next contract", ahead)):
                if mask.any():
                    rows.append({"settings": label, "minutes where": which, **z_gap(run, seg[mask])})
        if not runs:
            continue
        end = pd.DatetimeIndex(next(iter(runs.values()))["frame"]["timestamp"])[-1]
        covered = seg[seg["ts"] <= end]
        if not len(covered):
            w(f"History ends {end:%Y-%m-%d %H:%M}, before the regime's first live bar: nothing to compare until "
              "the pair's bars are refreshed and its frame rebuilt.\n")
            continue
        w(f"History ends {end:%Y-%m-%d %H:%M}; it covers {len(covered):,} of the regime's {len(seg):,} live bars. "
          f"Live was already on the next contract on {int(ahead.sum()):,} of them "
          f"({ahead.mean():.0%}): it switches five business days before expiry, the history at expiry.\n")
        frame = pd.DataFrame(rows)
        w(table(frame, {"within 0.25 z": "{:.1%}", "minutes": "{:,}", "median |d spread| %": "{:.4f}",
                        "mean d spread %": "{:+.4f}", "median |d futures| %": "{:.4f}", "median |d fair| %": "{:.4f}",
                        "history futures bar is a fill-forward": "{:.0%}"}))
        tables[f"history_z_{r['first']}"] = frame
        run = runs["live switches"]
        mine = run["trades"]
        if len(mine):
            entry = pd.DatetimeIndex(mine["entry_signal_ts"])
            mine = mine[(entry >= t0) & (entry <= min(t1, end))]
        theirs = trades[(trades["entry_ts"] >= t0) & (trades["entry_ts"] <= min(t1, end))]
        if len(covered) < 0.5 * len(seg):
            w(f"Less than half the regime is covered, so the trade lists are not compared "
              f"({len(theirs)} live trades fall inside the covered part).\n")
            continue
        both = match_trades(theirs, mine)
        live_bar = pd.Series(np.arange(len(bars)), index=pd.DatetimeIndex(bars["ts"]))
        held_before, _ = position_before(bars, trades)

        def why(row) -> str:
            """What the other side saw at the minute one side entered alone."""
            short = row["side"] == "short"
            if row["match"] == "REPLAY ONLY":
                i = live_bar.get(row["replay_entry"])
                if i is None:
                    return "live was not running that minute"
                z = float(bars["short_zscore" if short else "long_zscore"].iloc[i])
                return f"live's z {z:+.2f}" + (", live already in a position" if held_before[i] else "")
            if row["match"] == "LIVE ONLY":
                z = run["z_short" if short else "z_long"].get(row["live_entry"], np.nan)
                return f"history's z {z:+.2f}" if np.isfinite(z) else "history has no bar that minute"
            return ""

        if len(both):
            both["the other side"] = [why(row) for _, row in both.iterrows()]
        tables[f"trades_live_vs_history_{r['first']}"] = both
        kinds = (both["match"].where(both["match"].isin(["same bar", "LIVE ONLY", "REPLAY ONLY"]), "near")
                 if len(both) else pd.Series(dtype=str))
        w("`" + " ".join(run["argv"]) + "`\n")
        w(f"Live {len(theirs)} trades, history backtest {len(mine)}: "
          + ", ".join(f"{n} {k.replace('REPLAY', 'HISTORY')}" for k, n in kinds.value_counts().items()) + ".")
        live_net = theirs["real_net_pnl_twd"].where(theirs["real_net_pnl_twd"].notna(), theirs["net_pnl_twd"]).sum()
        w(f"Net over the covered part: live {live_net:,.0f} TWD (real where the bill is in, live's model "
          f"otherwise), history backtest {float(mine['net_pnl'].sum()) if len(mine) else 0.0:,.0f} TWD.")
        if len(mine):
            up = pd.DatetimeIndex(mine["entry_signal_ts"]).isin(live_bar.index)
            w(f"Leaving out the {int((~up).sum())} history trades entered in a minute live was not running: "
              f"{float(mine['net_pnl'][up].sum()):,.0f} TWD on {int(up.sum())} trades.")
        if len(both):
            alone = both[both["match"] == "REPLAY ONLY"]["the other side"]
            if len(alone):
                down = int(alone.str.startswith("live was not running").sum())
                busy = int(alone.str.contains("already in a position", regex=False).sum())
                w(f"Of the {len(alone)} trades only the history takes, {down} begin in a minute live was not "
                  f"running and {busy} while live was already in a position; the other {len(alone) - down - busy} "
                  f"begin on a z live did not see (threshold {r['entry_z']:g}).")
            w("")
            show = [c for c in ("trade_id", "side", "match", "live_entry", "replay_entry", "live_exit", "replay_exit",
                                "live_real_net", "replay_net", "the other side") if c in both.columns]
            w(table(both[show].rename(columns={"replay_entry": "history_entry", "replay_exit": "history_exit",
                                               "replay_net": "history_net"}),
                    {"live_real_net": "{:,.0f}", "history_net": "{:,.0f}", "trade_id": "{:.0f}"})
              .replace("REPLAY ONLY", "HISTORY ONLY"))
    return "\n".join(out), tables


# --------------------------------------------------------------------------
# self-test: a synthetic store with one planted round trip
# --------------------------------------------------------------------------


def _synthetic_store(path: Path, open_tail: bool = False) -> None:
    """A store with the tables read_store reads: 120 one-minute bars of an
    idle spread, a short entry planted at bar 40 and its exit at bar 70.
    The entry fills 0.01 worse than the quoted side and the exit 0.02.
    ``open_tail`` adds a long entered at bar 100 and still held at the end,
    which the trades table does not have."""
    n = 120
    stamps = pd.date_range("2026-01-05 22:30", periods=n, freq="1min", tz=TAIPEI)
    spread = np.full(n, 0.1)
    spread[1::2] = -0.1
    spread[40:60] = 2.0  # rich: short the spread
    spread[60:70] = 0.1  # back inside the exit band, not through it
    spread[70:] = -1.0  # and through the mean
    if open_tail:
        spread[100:] = -2.0
    mean, std, half = 0.0, 0.5, 0.05
    fx, ratio = 32.0, 5.0
    ccf = 100.0 + 0.01 * np.arange(n)
    fair = ccf * (200 + spread) / (200 - spread)
    held = ["short_umc_long_ccf" if 40 <= i < 70 else "long_umc_short_ccf" if open_tail and i >= 100 else "flat"
            for i in range(n)]
    con = sqlite3.connect(path)
    con.executescript(
        """
        create table bars (row_index integer, timestamp text, spread real, spread_mean real, spread_std real,
            ccf_close_filled real, umc_twd_fair real, ccf_was_filled integer, ccf_symbol text, short_spread real,
            long_spread real, short_zscore real, long_zscore real, decision_entry_z real, decision_exit_z real,
            state text, position text, ccf_expiry text);
        create table trades (trade_id integer, entry_signal_idx integer, entry_signal_time text,
            exit_signal_idx integer, exit_signal_time text, direction text, exit_reason text, ccf_contracts integer,
            umc_units real, net_pnl_twd real, executed_net_pnl_twd real, real_umc_fee_usd real,
            real_ccf_fee_twd real, real_fx real, real_net_pnl_twd real, real_pnl_status text);
        create table fills (order_id text, row_index integer, timestamp text, broker text, side text,
            quantity real, price real, fee_twd real);
        create table events (timestamp text, event_type text, message text, payload_json text);
        create table live_runs (run_id integer, started_at text);
        create table market_ticks (tick_id integer primary key, observed_at text, source text, price real);
        """
    )
    iso = [s.isoformat() for s in stamps]
    for i in range(n):
        con.execute(
            "insert into bars values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (i, iso[i], spread[i], mean, std, ccf[i], fair[i], 0, "CCFX6", spread[i] - half, spread[i] + half,
             (spread[i] - half - mean) / std, (spread[i] + half - mean) / std, 2.0, 0.5, "flat",
             held[i], "2026-01-21"),
        )
        con.execute("insert into market_ticks (observed_at, source, price) values (?,?,?)", (iso[i], "fx", fx))
        con.execute("insert into market_ticks (observed_at, source, price) values (?,?,?)",
                    (iso[i], "us", fair[i] * ratio / fx))
    con.execute("insert into trades values (1,40,?,70,?,?,?,1,-400,1000,1000,1.0,180,32.0,900,'final')",
                (iso[40], iso[70], "short_umc_long_ccf", "zscore_exit"))
    # the entry sells the spread 0.01 below the quoted short side, the exit
    # buys it back 0.02 above the quoted long side
    for leg, i, tw_side, us_side, executed in (
        ("entry", 40, "buy", "sell", spread[40] - half - 0.01),
        ("exit", 70, "sell", "buy", spread[70] + half + 0.02),
    ):
        stamp = (stamps[i] + pd.Timedelta(seconds=62)).isoformat()
        us_fill = ccf[i] * (200 + executed) / (200 - executed) * ratio / fx
        con.execute("insert into fills values (?,?,?,?,?,?,?,?)",
                    (f"X-{leg}-short-primary-FUBON_CCF", i, stamp, "FUBON_CCF", tw_side, 1.0, ccf[i], 90.0))
        con.execute("insert into fills values (?,?,?,?,?,?,?,?)",
                    (f"X-{leg}-short-primary-IBKR_UMC", i, stamp, "IBKR_UMC", us_side, 400.0, us_fill, 40.0))
    con.execute("insert into live_runs values (1, ?)", (iso[0],))
    con.execute("insert into events values (?,?,?,?)",
                (iso[0], "warmup_auto_before_live", "seed", json.dumps({"mean_window": 20, "sigma_model": "level"})))
    con.commit()
    con.close()


def self_test() -> None:
    import tempfile

    spec = replace(get_pair("ccf_umc"), price_tiers=())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "store.sqlite3"
        _synthetic_store(path)
        store = read_store(path, "us", "fx")
    bars, trades = store["bars"], store["trades"]
    assert len(bars) == 120 and len(trades) == 1 and trades["side"].iloc[0] == -1

    # B1: the rule acts on the planted bars and nowhere else
    actions = rule_actions(bars, trades)
    assert actions["rule"].iloc[40] == "enter_short" and actions["live"].iloc[40] == "enter_short"
    assert actions["rule"].iloc[70] == "exit" and actions["live"].iloc[70] == "exit"
    assert (actions["rule"] == actions["live"]).all(), "the planted trade is the rule's own"
    assert disagreements(actions, store["events"]).empty
    # an entry live did not take is one run, and the store's silence is said
    none = rule_actions(bars, trades.iloc[:0])
    runs = disagreements(none, store["events"])
    assert len(runs) == 1 and runs["rule"].iloc[0] == "enter_short" and runs["bars"].iloc[0] == 20
    assert runs["store_says"].iloc[0].startswith("UNEXPLAINED")
    paused = bars.assign(state=np.where(np.arange(120) >= 40, "paused", "flat"))
    assert "paused" in disagreements(rule_actions(paused, trades.iloc[:0]), store["events"])["store_says"].iloc[0]

    # B2: the frame reproduces its own legs, the engine's z is live's, and
    # the replay finds the planted trade on its own bars
    regime = find_regimes(bars, spec)
    assert len(regime) == 1 and regime[0]["entry_z"] == 2.0 and regime[0]["exit_z"] == 0.5
    frame = replay_frame(bars, store["legs"], spec)
    fair = frame["overseas_close"] * frame["fx_close"] / spec.share_ratio
    assert np.allclose((fair - frame["tw_close_filled"]) / (fair + frame["tw_close_filled"]) * 200, frame["spread"])
    assert np.allclose(frame["spread"], bars["spread"]), "symmetric quotes: the middle is the recorded spread"
    assert frame["tw_open"].iloc[41] == frame["tw_close"].iloc[40] != frame["tw_close"].iloc[41],         "a bar opens where the one before closed"
    res = replay(bars, store["legs"], spec, regime[0], 20)
    assert res["z_drift"] < 1e-9
    assert len(res["trades"]) == 1
    matched = match_trades(trades, res["trades"])
    assert matched["match"].tolist() == ["same bar"] and matched["exit_gap_min"].iloc[0] == 0
    # a live trade the replay has no counterpart for, and the reverse
    late = trades.assign(entry_ts=trades["entry_ts"] + pd.Timedelta(hours=3), exit_ts=trades["exit_ts"] + pd.Timedelta(hours=3))
    assert sorted(match_trades(late, res["trades"])["match"]) == ["LIVE ONLY", "REPLAY ONLY"]
    near = trades.assign(entry_ts=trades["entry_ts"] + pd.Timedelta(minutes=5))
    assert match_trades(near, res["trades"])["match"].tolist() == ["-5 min"]

    # A: the store's window is read from its events
    est = estimator_for(regime[0], bars, windows_from_events(store["events"]), "ccf_umc")
    assert est["window"] == 20 and est["sigma_model"] == "level"
    stats = statistics_parity(store, regime[0], spec, est)
    assert stats["seeded"] == 19 and {row["estimator"] for row in stats["rows"]} == {"ddof=0", "ddof=1"}

    # C: fills at the last price of a symmetric quote cost exactly the half
    # width against the quote's far side... and nothing against the last
    fills = fill_parity(store, spec)
    assert len(fills) == 2
    assert np.allclose(fills["slip_vs_quote_pct"], [0.01, 0.02], atol=1e-9), "worse than the quoted side, by leg"
    assert np.allclose(fills["cost_vs_signal_pct"], [0.06, 0.07], atol=1e-9), "half the width plus the slip"
    assert np.allclose(fills["seconds_after_bar_close"], 2.0)
    # a position live still holds is read off the bars, and holds to the end
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "store.sqlite3"
        _synthetic_store(path, open_tail=True)
        tail = read_store(path, "us", "fx")
    assert len(tail["trades"]) == 2 and tail["trades"]["exit_reason"].iloc[1] == "STILL OPEN"
    assert tail["trades"]["side"].iloc[1] == 1 and pd.isna(tail["trades"]["exit_ts"].iloc[1])
    held = rule_actions(tail["bars"], tail["trades"])
    assert held["rule"].iloc[100] == held["live"].iloc[100] == "enter_long"
    assert (held["side_before"].iloc[101:] == 1).all() and (held["rule"] == held["live"]).all()

    text, tables = build_report_from(store, "ccf_umc", spec, Path("store.sqlite3"))
    assert "## B. Decisions" in text and "same bar" in text and "decision_disagreements" in tables
    print("live_parity self-tests: all passed")


def build_report_from(store: dict, pair: str, spec: PairSpec, path: Path) -> tuple[str, dict]:
    """build_report on a store whose pair has no history here (self-test)."""
    global get_pair
    real, real_history = get_pair, globals()["history_backtest"]
    try:
        get_pair = lambda name: spec  # noqa: E731
        globals()["history_backtest"] = lambda *a, **k: None
        return build_report(pair, store, path)
    finally:
        get_pair = real
        globals()["history_backtest"] = real_history


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pair", choices=sorted(LIVE))
    parser.add_argument("--lux-data", type=Path, default=paths.REPO_ROOT.parent / "Project-Lux" / "data",
                        help="Directory holding the live stores (default: ../Project-Lux/data).")
    parser.add_argument("--store", type=Path, default=None, help="The store file itself, instead of --lux-data.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.pair:
        raise SystemExit("--pair is required")
    cfg = LIVE[args.pair]
    store_path = args.store or args.lux_data / cfg["store"]
    store = read_store(store_path, cfg["us_source"], cfg["fx_source"])
    text, tables = build_report(args.pair, store, store_path)
    report = paths.REPO_ROOT / "reports" / f"live_parity_{args.pair}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    out_dir = paths.run_dir(f"live_parity_{args.pair}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    print(f"Wrote {report}")
    print(f"Wrote {len(tables)} tables to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
