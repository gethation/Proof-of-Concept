"""First-principles validation, deliberately independent of Concept-Proof.

    python scripts/report/validate.py --pair qff_tsm
    python scripts/report/validate.py --pair ccf_umc

The rebuilt system must not inherit its credibility from the system it
replaces -- that system's results are the thing under doubt. So nothing here
compares against old outputs. Instead:

1. **Spread file vs raw bars.** Every row's leg prices are re-derived straight
   from the bar CSVs with an independent read path: exact-minute matches,
   forward-fill provenance, fair/spread arithmetic, session-clock membership,
   and -- for the spliced FX pair -- proof that every FX close used had already
   become known by the row's own close time (no hindsight leak).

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

from backtest.engine import (  # noqa: E402
    DAY_END_MINUTE,
    DAY_START_MINUTE,
    NIGHT_END_MINUTE,
    OVN_MODELS,
    Params,
    asi8_ns,
    load_spread_frame,
    ovn_bars,
    run_backtest,
)
from lib import paths  # noqa: E402
from lib.pairs import PairSpec, get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ, parse_taipei  # noqa: E402

FX_SAMPLE_ROWS = 800
SEED = 20260901


def read_bars_raw(path: Path) -> pd.DataFrame:
    """Independent bar read: no lib.barsio, just the CSV as it sits on disk."""
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(
        TAIPEI_TZ
    )
    return frame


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
    # BID_ASK bars below; every other row is an RTH bar. us_ovn has no RTH
    # row at all, so the trade bars are neither read nor "checked" there: a
    # check over zero rows passes whatever the file says.
    ovn = (
        ovn_bars(index) if spec.session_model in OVN_MODELS else np.zeros(len(index), dtype=bool)
    )
    overseas = None
    if spec.session_model == "us_ovn":
        c.ok(bool(ovn.all()), "every us_ovn row sits on the TAIFEX day clock (the window alone)")
    else:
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
    if spec.session_model in OVN_MODELS:
        c.ok(bool(ovn.any()), "the frame has overnight rows to check")
        quotes = pd.read_csv(spec.overseas_ovn_bidask)
        quotes["timestamp"] = pd.to_datetime(
            quotes["timestamp"], utc=True, format="mixed"
        ).dt.tz_convert(TAIPEI_TZ)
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
        if spec.session_model != "us_ovn":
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
    elif overseas is not None:
        c.ok(
            bool(pd.Index(index[~ovn]).isin(overseas.index).all()),
            "every non-overnight row is an actual overseas RTH bar (the binding session)",
        )

    # FX: no hindsight. Each row's fx_close must come from a bar that had
    # already CLOSED by the row's own close time (row timestamp + 1 minute).
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(frame), size=min(FX_SAMPLE_ROWS, len(frame)), replace=False))
    if spec.fx_mode == "bars":
        fx = read_bars_raw(spec.fx_bars).set_index("timestamp")
        fx_close = fx["close"].reindex(index)
        c.ok(
            bool(
                fx_close.notna().all()
                and np.allclose(frame["fx_close"].to_numpy(), fx_close.to_numpy())
            ),
            "fx_close equals the same-minute FX bar close (known at the row's close)",
        )
    else:
        pieces = []
        for minutes, path in paths.FX_IDC_SPLICE:
            piece = read_bars_raw(path)[["timestamp", "close"]].copy()
            piece["known_time"] = piece["timestamp"] + pd.Timedelta(minutes=minutes)
            pieces.append(piece)
        fx_all = pd.concat(pieces, ignore_index=True)
        known_ns = asi8_ns(pd.DatetimeIndex(fx_all["known_time"]))
        closes = fx_all["close"].to_numpy()
        row_close_ns = asi8_ns(index + pd.Timedelta(minutes=1))
        fx_values = frame["fx_close"].to_numpy()
        bad_value = 0
        lookahead_only = 0
        for i in sample:
            already_known = closes[known_ns <= row_close_ns[i]]
            value = fx_values[i]
            if not np.isclose(already_known, value).any():
                bad_value += 1
                future = closes[known_ns > row_close_ns[i]]
                if np.isclose(future, value).any():
                    lookahead_only += 1
        c.ok(
            bad_value == 0,
            f"sampled {len(sample)} rows: every fx_close was already known at the "
            f"row's close ({bad_value} not found among known closes, "
            f"{lookahead_only} explainable only by a future bar)",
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

    if spec.roll_breaks:
        breaks = [parse_taipei(text) for text in spec.roll_breaks]
        across = sum(
            int(((trades["entry_ts"] < b) & (trades["exit_ts"] >= b)).sum()) for b in breaks
        )
        c.ok(across == 0, f"no position is held across any of the {len(breaks)} contract rolls")
        native = ~frame["tw_was_filled"].to_numpy(dtype=bool)
        rolls = trades[trades["exit_reason"] == "roll"]
        on_print = all(bool(native[index.get_loc(ts)]) for ts in rolls["exit_ts"])
        c.ok(
            on_print,
            f"all {len(rolls)} roll closes sit on a bar the old contract printed on",
        )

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
