"""First-principles validation, deliberately independent of Concept-Proof.

    python scripts/report/validate.py --pair qff_tsm
    python scripts/report/validate.py --pair ccf_umc

The rebuilt system must not inherit its credibility from the system it
replaces -- that system's results are the thing under doubt. So nothing here
compares against old outputs. Instead:

1. **Spread file vs raw bars.** Every row's leg prices are re-derived straight
   from the bar CSVs with an independent read path: exact-minute matches,
   forward-fill provenance, fair/spread arithmetic, session-clock membership,
   no minute missing inside a session, the contract month and the count of
   lost sessions, and every FX price from a bar that had already closed by the
   row's own close (no hindsight leak).

2. **Walk-forward invariance.** The engine is run on the full frame and on a
   truncated prefix. Every trade completed inside the prefix must be
   IDENTICAL in both runs. Any dependence on future bars -- lookahead in
   signals, fills, sizing or costs -- breaks this equality.

3. **Trade invariants.** On a real run: fills strictly after signals, entries
   within the delay budget, entries only where the derived mask allows, no
   position held across a halt on a pair whose overseas leg trades through
   halts, and ticks/PnL arithmetic consistent on every trade.

4. **The ledger adds up.** Final equity minus starting capital equals the sum
   of recorded trade PnL.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import load_spread_frame, run_backtest  # noqa: E402
from backtest.params import Params  # noqa: E402
from lib import paths  # noqa: E402
from lib.calendars import NEW_YORK_TZ, nyse_close_minute, nyse_sessions  # noqa: E402
from lib.pairs import PairSpec, get_pair  # noqa: E402
from lib.sessions import DAY_END_MINUTE, DAY_START_MINUTE, NIGHT_END_MINUTE, asi8_ns, ovn_bars  # noqa: E402
from lib.timeutil import read_taipei  # noqa: E402


def read_bars_raw(path: Path) -> pd.DataFrame:
    """Independent bar read: no lib.barsio, just the CSV as it sits on disk."""
    frame = pd.read_csv(path)
    frame["timestamp"] = read_taipei(frame["timestamp"])
    return frame


def session_labels(stamps: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The TAIFEX session of each stamp: its date at 0:00 for a day session, at
    12:00 for a night. Not features/spread.py's way: six hours earlier, both
    halves of a date lie inside it, the day's before 8:00."""
    early = stamps.tz_localize(None) - pd.Timedelta(hours=6)
    return early.normalize() + pd.to_timedelta(np.where(early.hour < 8, 0, 12), unit="h")


def sessions_lost(spec: PairSpec, index: pd.DatetimeIndex, ovn: np.ndarray) -> np.ndarray:
    """What ``sessions_missed`` should read on every row, counted from the bar files."""
    noon = pd.Timedelta(hours=12)
    held: set[pd.Timestamp] = set()
    for path in spec.tw_bars.parent.glob("*_1m.csv"):
        dates = session_labels(pd.DatetimeIndex(read_bars_raw(path)["timestamp"])).normalize().unique()
        held |= {*dates, *(dates + noon)}
    held -= {pd.Timestamp(date) + noon for date in spec.halted_nights}
    labels = session_labels(index)
    if spec.session_model == "taifex_grid":
        whole = set(labels)
    else:
        new_york = index.tz_convert(NEW_YORK_TZ).tz_localize(None)
        labels = pd.DatetimeIndex(np.where(ovn, labels, new_york.normalize() + noon))
        last = pd.Series(new_york[~ovn]).groupby(new_york[~ovn].normalize()).max()
        whole = {
            date + noon for date, end in last.items()
            if end >= date + pd.Timedelta(minutes=nyse_close_minute(date) - 5)
        } | set(labels[ovn])
        open_dates = nyse_sessions(index[0].date(), index[-1].date())
        held &= {*(open_dates + noon), *(open_dates if ovn.any() else [])}
    lost = pd.DatetimeIndex(sorted(held - whole))
    passed = lost.searchsorted(labels)
    return np.diff(passed, prepend=passed[0])


class Checker:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def ok(self, condition: bool, message: str) -> None:
        status = "PASS" if condition else "FAIL"
        print(f"  {status} {message}")
        if not condition:
            self.failures.append(message)


# --------------------------------------------------------------------------
# 1. spread file vs raw bars
# --------------------------------------------------------------------------


def validate_spread_against_bars(spec: PairSpec, frame: pd.DataFrame, c: Checker) -> None:
    index = pd.DatetimeIndex(frame["timestamp"])

    tw = read_bars_raw(spec.tw_bars)
    tw_by_ts = tw.set_index("timestamp")

    exact = tw_by_ts["close"].reindex(index)
    native = exact.notna().to_numpy()
    c.ok(
        bool(np.array_equal(native, ~frame["tw_was_filled"].to_numpy())),
        "tw_was_filled flags exactly the minutes with no native TW bar",
    )
    tw_close = frame["tw_close"].to_numpy()
    c.ok(
        bool(
            np.allclose(tw_close[native], exact.to_numpy()[native])
            and np.isnan(tw_close[~native]).all()
        ),
        "tw_close equals the raw TW bar close on native minutes, NaN elsewhere",
    )
    open_exact = tw_by_ts["open"].reindex(index).to_numpy()
    tw_open = frame["tw_open"].to_numpy()
    c.ok(
        bool(
            np.allclose(tw_open[native], open_exact[native])
            and np.isnan(tw_open[~native]).all()
        ),
        "tw_open equals the raw TW bar open on native minutes, NaN elsewhere",
    )

    # forward-fill provenance: the filled close is the most recent raw close
    asof = pd.merge_asof(
        pd.DataFrame({"ts": index}),
        tw[["timestamp", "close"]].sort_values("timestamp"),
        left_on="ts",
        right_on="timestamp",
        direction="backward",
    )["close"].to_numpy()
    c.ok(
        bool(np.allclose(frame["tw_close_filled"].to_numpy(), asof)),
        "tw_close_filled is the most recent raw TW close at or before each row",
    )

    # An overnight row's ADR price is the quote mid, checked against the raw
    # BID_ASK bars below; every other row is an RTH bar.
    has_window = spec.session_model == "us_rth_ovn"
    ovn = ovn_bars(index) if has_window else np.zeros(len(index), dtype=bool)
    overseas = read_bars_raw(spec.overseas_bars).set_index("timestamp")
    os_close = overseas["close"].reindex(index[~ovn])
    os_open = overseas["open"].reindex(index[~ovn])
    c.ok(
        bool(
            (~ovn).any()
            and os_close.notna().all()
            and np.allclose(frame["overseas_close"].to_numpy()[~ovn], os_close.to_numpy())
            and np.allclose(frame["overseas_open"].to_numpy()[~ovn], os_open.to_numpy())
        ),
        "overseas open/close equal the raw bars on every RTH row",
    )
    if has_window:
        c.ok(bool(ovn.any()), "the frame has overnight rows to check")
        quotes = pd.read_csv(spec.overseas_ovn_bidask)
        quotes["timestamp"] = read_taipei(quotes["timestamp"], format="mixed")
        q = quotes.set_index("timestamp").reindex(index[ovn])
        mid = ((q["avg_bid"] + q["avg_ask"]) / 2).to_numpy()
        half = ((q["avg_ask"] - q["avg_bid"]) / 2).to_numpy()
        c.ok(
            bool(
                np.isfinite(mid).all()
                and np.allclose(frame["overseas_close"].to_numpy()[ovn], mid)
                and np.allclose(frame["overseas_open"].to_numpy()[ovn], mid)
                and np.allclose(frame["overseas_half_spread"].to_numpy()[ovn], half)
                and (half > 0).all()
            ),
            f"{int(ovn.sum()):,} overnight rows: ADR price is the raw quote mid, "
            "half-spread the raw quote half-width, every one two-sided",
        )
        c.ok(
            bool(np.isnan(frame["overseas_half_spread"].to_numpy()[~ovn]).all()),
            "RTH rows carry no quoted half-spread (their cost is the registry's)",
        )
        et = index[ovn].tz_convert("America/New_York")
        et_minute = np.asarray(et.hour) * 60 + np.asarray(et.minute)
        c.ok(
            bool(((et_minute >= 20 * 60) | (et_minute < 3 * 60 + 50)).all()),
            "every overnight row sits inside the ADR's overnight session (20:00-03:50 New York)",
        )
        native_day = (
            tw.assign(day=lambda d: d["timestamp"].dt.normalize())
            .loc[lambda d: (d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute).between(DAY_START_MINUTE, DAY_END_MINUTE)]
            .groupby("day")["timestamp"].min()
        )
        first_native = native_day.reindex(index[ovn].normalize()).to_numpy()
        c.ok(
            bool((index[ovn].to_numpy() >= first_native).all()),
            "no overnight row precedes that day session's first native futures bar",
        )
        tw_ns = asi8_ns(pd.DatetimeIndex(tw["timestamp"]))
        row_ns = asi8_ns(index[ovn])
        last_print = tw_ns[np.searchsorted(tw_ns, row_ns, side="right") - 1]
        c.ok(
            bool(((row_ns - last_print) / 60e9 <= 15.0).all()),
            "no overnight row stands on a futures price older than 15 minutes "
            "(the live system's carry ceiling)",
        )

    # fair & spread arithmetic on every row
    fair = frame["overseas_close"].to_numpy() * frame["fx_close"].to_numpy() / spec.share_ratio
    tw_filled = frame["tw_close_filled"].to_numpy()
    spread = (fair - tw_filled) / (fair + tw_filled) * 200
    c.ok(
        bool(
            np.allclose(fair, frame["fair"].to_numpy())
            and np.allclose(spread, frame["spread"].to_numpy())
        ),
        "fair and spread recompute from the row's own legs on every row",
    )

    # session-clock membership
    minute = index.hour * 60 + index.minute
    if spec.session_model == "taifex_grid":
        in_session = (
            ((minute >= DAY_START_MINUTE) & (minute <= DAY_END_MINUTE))
            | (minute >= spec.night_start_minute)
            | (minute <= NIGHT_END_MINUTE)
        )
        c.ok(bool(in_session.all()), "every row sits inside the TAIFEX session clock")
        rows = pd.Series(session_labels(index)).value_counts().sort_index().iloc[1:-1]
        clock = np.where(rows.index.hour == 0, 301, 24 * 60 - spec.night_start_minute + 301)
        c.ok(bool((rows == clock).all()), "every session but the first and last has all its minutes")
    else:
        traded = overseas.index
        c.ok(
            bool(pd.Index(index[~ovn]).isin(traded).all()),
            "every non-overnight row is an actual overseas RTH bar (the binding session)",
        )
        dates = index[~ovn].tz_convert(NEW_YORK_TZ).normalize().unique()
        due = traded[traded.tz_convert(NEW_YORK_TZ).normalize().isin(dates) & (traded >= index[0]) & (traded <= index[-1])]
        c.ok(bool(due.isin(index).all()), "every overseas bar of a session in the file is a row of it")

    named = tw[tw["contract_month"].notna()].sort_values("timestamp")
    month = pd.merge_asof(pd.DataFrame({"timestamp": index}), named[["timestamp", "contract_month"]], on="timestamp")
    c.ok(
        bool((month["contract_month"].to_numpy() == frame["tw_contract"].to_numpy()).all()),
        f"tw_contract is the month of the futures bar behind each row ({frame['tw_contract'].nunique()} contracts)",
    )
    lost = sessions_lost(spec, index, ovn)
    c.ok(
        bool((lost == frame["sessions_missed"].to_numpy()).all()),
        f"sessions_missed counts the {int(lost.sum())} sessions held and not whole here, each before the row that follows it",
    )

    # FX: no hindsight. The close is of the last bar to have CLOSED by the
    # row's own close (row timestamp + 1 minute), the open of the last to have
    # started by the row's start; of bars that start together the finest counts.
    if spec.fx_mode == "bars":
        fx = read_bars_raw(spec.fx_bars).set_index("timestamp").reindex(index)
        fx_open, fx_close = fx["open"], fx["close"]
    else:
        pieces = [read_bars_raw(path).assign(minutes=minutes) for minutes, path in paths.FX_IDC_SPLICE if path.exists()]
        fx = pd.concat(pieces).sort_values(["timestamp", "minutes"]).drop_duplicates("timestamp")
        fx_open = fx.set_index("timestamp")["open"].reindex(index, method="ffill")
        fx["known"] = fx["timestamp"] + pd.to_timedelta(fx["minutes"], unit="min")
        known = fx.sort_values("known", kind="stable").drop_duplicates("known", keep="last").set_index("known")["close"]
        fx_close = known.reindex(index + pd.Timedelta(minutes=1), method="ffill")
    c.ok(
        bool(
            np.allclose(frame["fx_open"].to_numpy(), fx_open.to_numpy())
            and np.allclose(frame["fx_close"].to_numpy(), fx_close.to_numpy())
        ),
        "fx_open and fx_close are the latest FX prices known at each row's start and close",
    )


# --------------------------------------------------------------------------
# 2. walk-forward invariance
# --------------------------------------------------------------------------


def validate_walk_forward(
    spec: PairSpec, frame: pd.DataFrame, params: Params, c: Checker
) -> None:
    full = run_backtest(frame, spec, params)["trades"]
    cut = int(len(frame) * 0.7)
    prefix = frame.iloc[:cut].reset_index(drop=True)
    part = run_backtest(prefix, spec, params)["trades"]

    cutoff = frame["timestamp"].iloc[cut - 1]
    done_full = full[(full["exit_ts"] <= cutoff) & (full["exit_reason"] != "end_of_data")]
    done_part = part[(part["exit_ts"] <= cutoff) & (part["exit_reason"] != "end_of_data")]

    same = len(done_full) == len(done_part)
    if same and len(done_full):
        compare = [
            "entry_signal_ts", "entry_ts", "exit_ts", "side", "contracts",
            "tw_entry", "tw_exit", "os_entry", "os_exit", "net_pnl",
        ]
        a = done_full[compare].reset_index(drop=True)
        b = done_part[compare].reset_index(drop=True)
        for column in compare:
            if a[column].dtype.kind == "f":
                if not np.allclose(a[column], b[column]):
                    same = False
                    break
            elif not a[column].equals(b[column]):
                same = False
                break
    c.ok(
        same,
        f"walk-forward invariance: {len(done_part)} trades completed inside the "
        f"70% prefix are identical with and without the future 30% of data",
    )


# --------------------------------------------------------------------------
# 3. trade invariants on a real run
# --------------------------------------------------------------------------


def validate_trade_invariants(
    spec: PairSpec, frame: pd.DataFrame, params: Params, c: Checker
) -> None:
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    if trades.empty:
        c.ok(True, "no trades at these parameters; invariant checks vacuous")
        return
    index = pd.DatetimeIndex(frame["timestamp"])
    ts_ns = asi8_ns(index)

    c.ok(
        bool((trades["entry_ts"] > trades["entry_signal_ts"]).all()),
        "every entry fills strictly after its signal bar",
    )
    delay_ns = (
        asi8_ns(pd.DatetimeIndex(trades["entry_ts"]))
        - asi8_ns(pd.DatetimeIndex(trades["entry_signal_ts"]))
    )
    c.ok(
        bool((delay_ns <= spec.max_entry_delay_minutes * 60e9).all()),
        f"every entry fills within {spec.max_entry_delay_minutes:g} minutes of its signal",
    )
    signal_exits = trades[trades["exit_reason"] == "signal"]
    c.ok(
        bool((signal_exits["exit_ts"] > signal_exits["exit_signal_ts"]).all()),
        "every signal exit fills strictly after its signal bar",
    )

    if spec.weekend_force_close:
        halt_gap_ns = int(spec.halt_gap_hours * 3600 * 1e9)
        spanning = 0
        for _, trade in trades.iterrows():
            i0 = index.get_loc(trade["entry_ts"])
            i1 = index.get_loc(trade["exit_ts"])
            if (np.diff(ts_ns[i0 : i1 + 1]) > halt_gap_ns).any():
                spanning += 1
        c.ok(
            spanning == 0,
            "no position is ever held across a halt longer than "
            f"{spec.halt_gap_hours:g}h (the hedge-integrity rule)",
        )

    contract = pd.Series(frame["tw_contract"].to_numpy(), index=index)
    opened, closed = contract.reindex(trades["entry_ts"]), contract.reindex(trades["exit_ts"])
    c.ok(
        bool((opened.to_numpy() == closed.to_numpy()).all()),
        f"every position closes on the contract it opened on ({contract.nunique()} contracts)",
    )
    native = pd.Series(~frame["tw_was_filled"].to_numpy(dtype=bool), index=index)
    rolls = trades.loc[trades["exit_reason"] == "roll", "exit_ts"]
    c.ok(bool(native.reindex(rolls).all()), f"all {len(rolls)} roll closes sit on a bar the old contract printed on")

    net = trades["net_pnl"]
    cost_columns = [
        col for col in trades.columns if col.startswith(("entry_cost_", "exit_cost_"))
    ]
    identity = np.allclose(
        net, trades["gross_pnl"] - trades[cost_columns].sum(axis=1)
    )
    c.ok(identity, "net = gross - itemised costs on every trade")
    c.ok(
        bool(
            np.allclose(
                trades["ticks"],
                net / trades["contracts"] / trades["tick_value_twd"],
            )
        ),
        "ticks = net / contracts / entry-time tick value on every trade",
    )

    equity = result["equity"]["equity"].to_numpy()
    ledger = abs((equity[-1] - spec.capital_twd) - net.sum()) < 1e-4
    c.ok(ledger, "final equity minus capital equals the sum of trade PnL")


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair", required=True)
    parser.add_argument("--window", type=int, default=1170)
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--exit-z", type=float, default=0.25)
    parser.add_argument("--spread-file", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    spec = get_pair(args.pair)
    params = Params(window=args.window, entry_z=args.entry_z, exit_z=args.exit_z)
    spread_path = args.spread_file or paths.feature(spec.name, "spread_1m")
    frame = load_spread_frame(spread_path, spec)
    c = Checker()

    print(f"[1] spread file vs raw bars ({spec.name}, {len(frame):,} rows)")
    validate_spread_against_bars(spec, frame, c)
    print(f"[2] walk-forward invariance (window={params.window}, "
          f"entry={params.entry_z:g}, exit={params.exit_z:g})")
    validate_walk_forward(spec, frame, params, c)
    print("[3] trade invariants and the ledger")
    validate_trade_invariants(spec, frame, params, c)

    if c.failures:
        print(f"\n{len(c.failures)} check(s) FAILED")
        return 1
    print("\nall first-principles checks passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
