"""Scaled entry: one position, up to three tranches, rungs in the frozen entry frame.

    python scripts/backtest/scaled.py --self-test
    python scripts/backtest/scaled.py --pair qff_tsm --window 3120 --entry-z 1.5 --exit-z 0 \
        --night-entry-z 2.5 --night-exit-z 0.25 \
        --weights 0.5,0.5 --day-rungs 0.5 --night-rungs 0.5

The first tranche is the plain engine's entry, unchanged. Further tranches
("rungs") fill when the spread has moved a further theta sigmas AGAINST the
position, measured with the mean and sigma FROZEN at the entry signal. A
rolling z cannot see a slow drift because its mean follows it; in the frozen
frame, for a common exit, a later tranche beats the first by exactly the
distance moved. Positions opened in the day session use ``day_rungs``,
night-opened ones ``night_rungs`` (the EV study found night-opened adds go
bad past about +1 sigma while day-opened ones do not). All tranches close
together on the plain engine's exit rule at the position's exit threshold.

Two sizing modes:

* ``split`` keeps the plain engine's contract count and divides it across
  the tranches the position CAN have (weights renormalised per session), by
  largest remainder, first tranche at least one contract. Peak exposure
  equals the base engine's, so Sharpe and drawdown compare directly.
* ``addon`` gives the first tranche the full count and adds rungs on top,
  weights relative to the first. Peak exposure is larger; the summary scales
  capital by the planned peak so the return figures stay honest.

Fills follow the engine: signal at a bar's close, fill at the next tradable
bar's open, cancelled if no fill inside the delay budget (a rung whose
condition still holds simply re-signals). Rungs never fill where the engine
would refuse an entry (the close-only session before a halt included), fire
in order, one per bar, and an exit signal always takes precedence.

Equivalence gate: with no rungs this engine must reproduce
backtest/engine.py trade for trade, bit for bit. The self-tests check it on
synthetic tapes; ``gate_against_engine`` checks it on real data and every
research runner calls it before trusting a ladder.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import (  # noqa: E402
    MEAN_KINDS,
    OVN_MODELS,
    SIGMA_KINDS,
    TRADING_DAYS_PER_YEAR,
    Params,
    asi8_ns,
    build_masks,
    compute_signals,
    entry_thresholds,
    fill_book,
    fill_prices,
    leg_costs,
    load_funding,
    load_spread_frame,
    ovn_bars,
    recorded_extras,
    run_backtest,
    session_phase_minutes,
    sharpe_sample_bars,
    taifex_night_bars,
)
from lib import paths  # noqa: E402
from lib.pairs import PairSpec, get_pair  # noqa: E402
from lib.timeutil import format_taipei  # noqa: E402


@dataclass(frozen=True)
class Ladder:
    weights: tuple[float, ...] = (1.0,)  # per tranche including the first
    day_rungs: tuple[float, ...] = ()  # frozen-delta thresholds, day-opened positions
    night_rungs: tuple[float, ...] = ()  # same, night-opened positions
    mode: str = "split"  # "split" | "addon"
    # If set, the next rung also fires once the position has been open this
    # many minutes, whatever the delta -- the "hovered long enough" branch.
    time_fallback_minutes: float | None = None
    # If set, the next rung also fires on a bar inside the last this-many
    # minutes of a session when the entry condition is still on for the
    # position's side, whatever the delta -- the "still dislocated at the
    # close, the gap is next" branch. close_rung_z is that condition's
    # threshold; None uses the bar's own entry threshold.
    close_rung_minutes: float | None = None
    close_rung_z: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("split", "addon"):
            raise ValueError(f"mode must be split or addon, got {self.mode!r}")
        if self.time_fallback_minutes is not None and self.time_fallback_minutes <= 0:
            raise ValueError("time_fallback_minutes must be positive")
        if self.close_rung_minutes is not None and self.close_rung_minutes <= 0:
            raise ValueError("close_rung_minutes must be positive")
        if self.close_rung_z is not None and self.close_rung_minutes is None:
            raise ValueError("close_rung_z needs close_rung_minutes")
        need = 1 + max(len(self.day_rungs), len(self.night_rungs))
        if len(self.weights) < need:
            raise ValueError(f"{need} tranches need {need} weights, got {len(self.weights)}")
        if any(w <= 0 for w in self.weights):
            raise ValueError("weights must be positive")
        for rungs in (self.day_rungs, self.night_rungs):
            if any(b <= a for a, b in zip(rungs, rungs[1:])):
                raise ValueError("rungs must be strictly increasing")
            if any(r <= 0 for r in rungs):
                raise ValueError("rungs must be positive deltas")

    @property
    def max_tranches(self) -> int:
        return 1 + max(len(self.day_rungs), len(self.night_rungs))

    @property
    def is_plain(self) -> bool:
        return not self.day_rungs and not self.night_rungs

    def peak_exposure_multiple(self) -> float:
        """Planned peak leg exposure relative to the plain engine's."""
        if self.mode == "split":
            return 1.0
        k = self.max_tranches
        w = np.asarray(self.weights[:k], dtype=float)
        return float(w.sum() / w[0])

    def label(self) -> str:
        if self.is_plain:
            return "plain"
        return (
            f"{self.mode}_w{'-'.join(f'{w:g}' for w in self.weights[: self.max_tranches])}"
            f"_d{'-'.join(f'{r:g}' for r in self.day_rungs) or 'none'}"
            f"_n{'-'.join(f'{r:g}' for r in self.night_rungs) or 'none'}"
            + (f"_t{self.time_fallback_minutes:g}" if self.time_fallback_minutes else "")
            + (
                f"_c{self.close_rung_minutes:g}"
                + (f"z{self.close_rung_z:g}" if self.close_rung_z is not None else "")
                if self.close_rung_minutes
                else ""
            )
        )


def largest_remainder(total: int, weights: np.ndarray) -> list[int]:
    """Integer allocation of ``total`` by ``weights`` (sum 1), first >= 1."""
    raw = total * weights
    alloc = np.floor(raw).astype(int)
    for k in np.argsort(-(raw - alloc), kind="stable")[: total - int(alloc.sum())]:
        alloc[k] += 1
    if alloc[0] < 1 and total >= 1:
        donor = int(np.argmax(alloc))
        alloc[donor] -= 1
        alloc[0] += 1
    return [int(a) for a in alloc]


def plan_tranches(ladder: Ladder, contracts: int, night: bool) -> tuple[tuple[float, ...], list[int]]:
    """(rungs, contracts per tranche) for a position opened in this session.

    Tranches allocated zero contracts are dropped along with their rung, so
    a one-contract position is a one-tranche position in either mode.
    """
    rungs = ladder.night_rungs if night else ladder.day_rungs
    k = 1 + len(rungs)
    w = np.asarray(ladder.weights[:k], dtype=float)
    if ladder.mode == "split":
        alloc = largest_remainder(contracts, w / w.sum())
    else:
        alloc = [contracts] + [int(round(contracts * wk / w[0])) for wk in w[1:]]
    kept = [(r, a) for r, a in zip(rungs, alloc[1:]) if a >= 1]
    return tuple(r for r, _ in kept), [alloc[0]] + [a for _, a in kept]


# --------------------------------------------------------------------------
# the backtest
# --------------------------------------------------------------------------


def run_scaled(frame: pd.DataFrame, spec: PairSpec, params: Params, ladder: Ladder) -> dict:
    if params.fx_accounting != "notional":
        raise ValueError(
            "scaled.py books FX on notional only; account-level FX lives in engine.py"
        )
    if params.session_flat:
        raise ValueError("scaled.py has no session_flat; it lives in engine.py")
    if spec.roll_breaks:
        raise ValueError("scaled.py does not implement roll_breaks; engine.py does")
    if params.ex_settle_minutes is not None:
        raise ValueError("scaled.py has no ex_settle_minutes; it lives in engine.py")
    if params.fill_at != "next_open":
        raise ValueError("scaled.py fills at the next open; fill_at='signal' lives in engine.py")
    if spec.tw_lots is not None:
        raise ValueError("scaled.py sizes tranches by notional weight; tw_lots lives in engine.py")
    if params.book_cost != "regime":
        # Its fills charge the regime's width; a measured book here would gate
        # on one width and charge another.
        raise ValueError(
            "scaled.py charges the regime's book width; book_cost='frame' lives in engine.py"
        )
    if params.ovn_exit_z is not None:
        # Refused, not ignored: a run that records a threshold it never
        # applied reports numbers for a rule nobody ran.
        raise ValueError("scaled.py does not implement ovn_exit_z; it lives in engine.py")
    sig = compute_signals(frame, spec, params)
    index = sig["index"]
    n = len(frame)
    session_id, entry_allowed, close_allowed, force_close, force_is_halt = build_masks(spec, index)
    arrays = {
        "tw_open": frame["tw_open"].to_numpy(dtype=float),
        "tw_close_filled": frame["tw_close_filled"].to_numpy(dtype=float),
        "overseas_open": frame["overseas_open"].to_numpy(dtype=float),
        "overseas_close": frame["overseas_close"].to_numpy(dtype=float),
        "fx_open": frame["fx_open"].to_numpy(dtype=float),
        "fx_close": frame["fx_close"].to_numpy(dtype=float),
    }
    ts_ns = asi8_ns(index)
    max_delay_ns = int(spec.max_entry_delay_minutes * 60 * 1e9)
    z_short, z_long, valid = sig["z_short"], sig["z_long"], sig["valid"]
    disp_base, disp_ref, tick_size = sig["disp_base"], sig["disp_ref"], sig["tick_size"]
    ovn_quote = sig["ovn_quote"]
    spread = sig["spread"]
    mean, std = sig["mean"], sig["std"]  # whatever estimator the params chose

    if (ladder.day_rungs != ladder.night_rungs) and spec.session_model != "taifex_grid":
        raise RuntimeError("day/night rung lists differ but the pair has no TAIFEX clock")
    is_night = (
        taifex_night_bars(index, spec.night_start_minute)
        if spec.session_model == "taifex_grid"
        else np.zeros(n, dtype=bool)
    )
    is_ovn = ovn_bars(index) if spec.session_model in OVN_MODELS else np.zeros(n, dtype=bool)
    # the same per-bar entry threshold as engine.py: night rule, then phases
    entry_thr = entry_thresholds(params, spec, index, session_id, is_night)

    if params.funding and spec.funding_bars is None:
        raise RuntimeError(
            f"--funding was asked for but {spec.name} declares no funding series."
        )
    funding = load_funding(spec, index) if params.funding else None
    if funding is not None and funding["dividend"].any():
        raise ValueError("scaled.py does not book a dividend settled as funding; engine.py does")

    positions: list[dict] = []
    fills: list[dict] = []
    equity = np.empty(n, dtype=float)
    # addon mode needs the planned peak exposure funded; the extra sits as cash
    base_capital = spec.capital_twd * ladder.peak_exposure_multiple()
    time_fallback_ns = (
        int(ladder.time_fallback_minutes * 60 * 1e9) if ladder.time_fallback_minutes else None
    )
    if ladder.close_rung_minutes is not None:
        to_close = session_phase_minutes(index, session_id)[1]
        close_thr = (
            np.full(n, float(ladder.close_rung_z)) if ladder.close_rung_z is not None else entry_thr
        )
    else:
        to_close = close_thr = None
    realized = 0.0
    pos: dict | None = None
    pending_entry: dict | None = None
    pending_exit: dict | None = None
    pending_rung: dict | None = None
    counters = {
        "cancelled_entries_delay": 0,
        "cancelled_entries_size": 0,
        "cancelled_exits_window": 0,
        "cancelled_rungs_delay": 0,
        "rung_fills_after_exit_signal": 0,
    }

    def frozen_delta(p: dict, i: int) -> float:
        d = -p["side"] * (spread[i] - p["mean_e"]) / p["std_e"]
        return d - p["d_entry"]

    def open_tranche(i: int, p: dict, k: int, contracts: int, signal_i: int, trigger: str = "entry") -> dict:
        nonlocal realized
        tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i)
        notional = contracts * spec.multiplier * tw_price
        qty = notional / (os_price * fx_rate)
        book_base, book_ref, book_tick = fill_book(
            spec, i, tw_price, disp_base, disp_ref, tick_size, params.displacement_scale, ovn_quote
        )
        costs = leg_costs(
            spec,
            tw_price=tw_price,
            overseas_price=os_price,
            fx=fx_rate,
            contracts=contracts,
            qty=qty,
            disp_base=book_base,
            disp_ref=book_ref,
            overseas_is_sell=p["os_dir"] < 0,
        )
        realized -= sum(costs.values())
        return {
            "k": k,
            "signal_i": signal_i,
            "fill_i": i,
            "contracts": contracts,
            "qty": qty,
            "tw_entry": tw_price,
            "tw_entry_basis": tw_basis,
            "os_entry": os_price,
            "fx_entry": fx_rate,
            "entry_notional": notional,
            "entry_costs": costs,
            "tick_value": book_tick * spec.multiplier,
            "delta_at_signal": 0.0 if k == 1 else frozen_delta(p, signal_i),
            "trigger": trigger,
        }

    def close_all(p: dict, i: int, *, at_close: bool, reason: str, exit_signal_i: int | None) -> None:
        nonlocal realized
        if at_close:
            tw_price, tw_basis = float(arrays["tw_close_filled"][i]), "close"
            os_price = float(arrays["overseas_close"][i])
            fx_rate = float(arrays["fx_close"][i])
        else:
            tw_price, tw_basis, os_price, fx_rate = fill_prices(arrays, i)
        gross_total = 0.0
        entry_cost_total = 0.0
        exit_cost_total = 0.0
        tranche_nets: list[float] = []
        book_base, book_ref, _ = fill_book(
            spec, i, tw_price, disp_base, disp_ref, tick_size, params.displacement_scale, ovn_quote
        )
        for t in p["tranches"]:
            costs = leg_costs(
                spec,
                tw_price=tw_price,
                overseas_price=os_price,
                fx=fx_rate,
                contracts=t["contracts"],
                qty=t["qty"],
                disp_base=book_base,
                disp_ref=book_ref,
                overseas_is_sell=p["os_dir"] > 0,
            )
            tw_pnl = (tw_price - t["tw_entry"]) * spec.multiplier * t["contracts"] * p["tw_dir"]
            os_pnl = p["os_dir"] * t["qty"] * (os_price * fx_rate - t["os_entry"] * t["fx_entry"])
            gross = tw_pnl + os_pnl
            entry_costs = sum(t["entry_costs"].values())
            exit_costs = sum(costs.values())
            net = gross - entry_costs - exit_costs
            realized += gross - exit_costs
            gross_total += gross
            entry_cost_total += entry_costs
            exit_cost_total += exit_costs
            tranche_nets.append(net)
            fills.append(
                {
                    "position": len(positions),
                    "tranche": t["k"],
                    "signal_ts": index[t["signal_i"]],
                    "fill_ts": index[t["fill_i"]],
                    "contracts": t["contracts"],
                    "qty": t["qty"],
                    "tw_entry": t["tw_entry"],
                    "tw_entry_basis": t["tw_entry_basis"],
                    "os_entry": t["os_entry"],
                    "fx_entry": t["fx_entry"],
                    "delta_at_signal": t["delta_at_signal"],
                    "trigger": t["trigger"],
                    "entry_costs": entry_costs,
                    "exit_costs": exit_costs,
                    "gross_pnl": gross,
                    "net_pnl": net,
                    "net_per_contract": net / t["contracts"],
                    "exit_ts": index[i],
                }
            )
        first = p["tranches"][0]
        contracts_filled = sum(t["contracts"] for t in p["tranches"])
        # Funding already left `realized` at each settlement; it is taken out
        # here only so the position's own net is honest.
        net_total = gross_total - entry_cost_total - exit_cost_total - p["funding_twd"]
        positions.append(
            {
                "side": "short" if p["side"] < 0 else "long",
                "entry_session": (
                    ("night" if p["entry_night"] else "day")
                    if spec.session_model == "taifex_grid"
                    else ("ovn" if is_ovn[p["signal_i"]] else "rth")
                ),
                "entry_signal_ts": index[p["signal_i"]],
                "entry_ts": index[first["fill_i"]],
                "exit_signal_ts": index[exit_signal_i] if exit_signal_i is not None else pd.NaT,
                "exit_ts": index[i],
                "exit_reason": reason,
                "exit_z_used": p["exit_z"],
                "contracts_planned": p["contracts_planned"],
                "contracts_filled": contracts_filled,
                "n_tranches": len(p["tranches"]),
                "n_time_rungs": sum(1 for t in p["tranches"] if t["trigger"] == "time"),
                "tranche_contracts": "+".join(str(t["contracts"]) for t in p["tranches"]),
                "rungs_available": len(p["rungs"]),
                "max_delta_seen": p["max_delta"],
                "tw_entry": first["tw_entry"],
                "tw_exit": tw_price,
                "tw_entry_basis": first["tw_entry_basis"],
                "tw_exit_basis": tw_basis,
                "os_entry": first["os_entry"],
                "os_exit": os_price,
                "fx_entry": first["fx_entry"],
                "fx_exit": fx_rate,
                "gross_pnl": gross_total,
                "entry_costs": entry_cost_total,
                "exit_costs": exit_cost_total,
                "funding_twd": p["funding_twd"],
                "funding_settlements": p["funding_settlements"],
                "net_pnl": net_total,
                "tranche1_net": tranche_nets[0],
                "rungs_net": sum(tranche_nets[1:]),
                "tranche1_net_per_contract": tranche_nets[0] / first["contracts"],
                "rungs_net_per_contract": (
                    sum(tranche_nets[1:]) / (contracts_filled - first["contracts"])
                    if contracts_filled > first["contracts"]
                    else float("nan")
                ),
                "tick_value_twd": first["tick_value"],
                "ticks": net_total / contracts_filled / first["tick_value"],
                "entry_delay_minutes": (ts_ns[first["fill_i"]] - ts_ns[p["signal_i"]]) / 60e9,
                "holding_minutes": (ts_ns[i] - ts_ns[first["fill_i"]]) / 60e9,
            }
        )

    for i in range(n):
        # 0. funding settled since the previous bar. Charged on the tranches
        # actually open across it -- a rung filled at this bar was not yet on
        # the book when the settlement happened, so it is excluded by the
        # same "strictly after the fill" rule the single-tranche engine uses.
        if funding is not None and pos is not None and funding["count"][i]:
            open_qty = sum(t["qty"] for t in pos["tranches"] if t["fill_i"] < i)
            if open_qty:
                rate = float(funding["rate"][i])
                paid = (
                    pos["os_dir"]
                    * rate
                    * open_qty
                    * arrays["overseas_close"][i]
                    * arrays["fx_close"][i]
                )
                realized -= paid
                pos["funding_twd"] += paid
                pos["funding_settlements"] += int(funding["count"][i])

        # 1. pending exit fills first (an exit always beats an add)
        if pos is not None and pending_exit is not None:
            if close_allowed[i]:
                close_all(pos, i, at_close=False, reason="signal", exit_signal_i=pending_exit["signal_i"])
                pos = None
                pending_exit = None
                pending_rung = None
            elif (ts_ns[i] - ts_ns[pending_exit["signal_i"]]) > max_delay_ns:
                pending_exit = None
                counters["cancelled_exits_window"] += 1

        # 2. pending first tranche
        if pending_entry is not None:
            if (ts_ns[i] - ts_ns[pending_entry["signal_i"]]) > max_delay_ns:
                pending_entry = None
                counters["cancelled_entries_delay"] += 1
            elif entry_allowed[i]:
                tw_price, _, _, _ = fill_prices(arrays, i)
                contracts = int(round(spec.leg_notional_twd / (spec.multiplier * tw_price)))
                if contracts < 1:
                    counters["cancelled_entries_size"] += 1
                else:
                    side = pending_entry["side"]
                    signal_i = pending_entry["signal_i"]
                    night = bool(is_night[signal_i])
                    rungs, alloc = plan_tranches(ladder, contracts, night)
                    tw_dir, os_dir = (1, -1) if side < 0 else (-1, 1)
                    std_e = float(std[signal_i])
                    mean_e = float(mean[signal_i])
                    pos = {
                        "side": side,
                        "signal_i": signal_i,
                        "tw_dir": tw_dir,
                        "os_dir": os_dir,
                        "entry_night": night,
                        "exit_z": (
                            float(params.night_exit_z)
                            if night and params.night_exit_z is not None
                            else float(params.exit_z)
                        ),
                        "mean_e": mean_e,
                        "std_e": std_e,
                        "d_entry": -side * (spread[signal_i] - mean_e) / std_e,
                        "contracts_planned": contracts,
                        "rungs": rungs,
                        "alloc": alloc,
                        "tranches": [],
                        "max_delta": 0.0,
                        "funding_twd": 0.0,
                        "funding_settlements": 0,
                    }
                    pos["tranches"].append(open_tranche(i, pos, 1, alloc[0], signal_i))
                pending_entry = None

        # 3. pending rung
        if pos is not None and pending_rung is not None:
            if (ts_ns[i] - ts_ns[pending_rung["signal_i"]]) > max_delay_ns:
                pending_rung = None
                counters["cancelled_rungs_delay"] += 1
            elif entry_allowed[i]:
                k = pending_rung["k"]
                pos["tranches"].append(
                    open_tranche(
                        i, pos, k, pos["alloc"][k - 1], pending_rung["signal_i"], pending_rung["trigger"]
                    )
                )
                pending_rung = None

        # 4. signals at this bar's close
        if pos is None and pending_entry is None and valid[i]:
            if z_short[i] > entry_thr[i]:
                pending_entry = {"side": -1, "signal_i": i}
            elif z_long[i] < -entry_thr[i]:
                pending_entry = {"side": 1, "signal_i": i}
        elif pos is not None and pending_exit is None and not force_close[i]:
            exited = False
            if close_allowed[i]:
                zs, zl = z_short[i], z_long[i]
                if pos["side"] < 0 and np.isfinite(zl) and zl < -pos["exit_z"]:
                    pending_exit = {"signal_i": i}
                    exited = True
                elif pos["side"] > 0 and np.isfinite(zs) and zs > pos["exit_z"]:
                    pending_exit = {"signal_i": i}
                    exited = True
            if not exited and pos["rungs"]:
                delta = frozen_delta(pos, i)
                if np.isfinite(delta):
                    pos["max_delta"] = max(pos["max_delta"], delta)
                    next_k = len(pos["tranches"]) + 1
                    if pending_rung is None and next_k <= len(pos["alloc"]):
                        if delta >= pos["rungs"][next_k - 2]:
                            pending_rung = {"k": next_k, "signal_i": i, "trigger": "delta"}
                        elif (
                            time_fallback_ns is not None
                            and (ts_ns[i] - ts_ns[pos["tranches"][0]["fill_i"]]) >= time_fallback_ns
                        ):
                            pending_rung = {"k": next_k, "signal_i": i, "trigger": "time"}
                        elif (
                            to_close is not None
                            and to_close[i] < ladder.close_rung_minutes
                            and valid[i]
                            and (
                                (pos["side"] < 0 and z_short[i] > close_thr[i])
                                or (pos["side"] > 0 and z_long[i] < -close_thr[i])
                            )
                        ):
                            pending_rung = {"k": next_k, "signal_i": i, "trigger": "close"}
            if exited and pending_rung is not None:
                pending_rung = None  # the exit wins

        # 5. forced close at this bar's end
        if pos is not None and force_close[i]:
            close_all(
                pos,
                i,
                at_close=True,
                reason="halt" if force_is_halt[i] else "end_of_data",
                exit_signal_i=None,
            )
            pos = None
            pending_exit = None
            pending_rung = None

        # 6. mark to market
        eq = base_capital + realized
        if pos is not None:
            for t in pos["tranches"]:
                eq += (arrays["tw_close_filled"][i] - t["tw_entry"]) * spec.multiplier * t[
                    "contracts"
                ] * pos["tw_dir"] + pos["os_dir"] * t["qty"] * (
                    arrays["overseas_close"][i] * arrays["fx_close"][i]
                    - t["os_entry"] * t["fx_entry"]
                )
        equity[i] = eq

    positions_df = pd.DataFrame(positions)
    fills_df = pd.DataFrame(fills)
    # a rung filled at or after the bar whose close produced the exit signal
    if not fills_df.empty and not positions_df.empty:
        # A forced close has no exit signal. Left in, a run of nothing but
        # forced closes makes this column all-NaT without a time zone, and
        # comparing it with the fills' stamps is a TypeError.
        exit_sig = positions_df["exit_signal_ts"].dropna()
        late = fills_df[fills_df["tranche"] > 1].merge(
            exit_sig.rename("exit_signal_ts"), left_on="position", right_index=True
        )
        counters["rung_fills_after_exit_signal"] = (
            int((late["fill_ts"] >= late["exit_signal_ts"]).sum()) if len(late) else 0
        )
    equity_df = pd.DataFrame({"timestamp": index, "equity": equity})
    summary = summarise_scaled(positions_df, fills_df, equity, index, session_id, spec, params, ladder, counters)
    return {"positions": positions_df, "fills": fills_df, "equity": equity_df, "summary": summary}


def session_sharpe(
    equity: np.ndarray, session_id: np.ndarray, spec: PairSpec, index: pd.DatetimeIndex
) -> float:
    # the bars engine.py samples, so the two report one number
    se = equity[sharpe_sample_bars(spec, index, session_id)]
    r = np.diff(se) / se[:-1]
    if len(r) > 1 and r.std(ddof=1) > 0:
        return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    return float("nan")


def summarise_scaled(
    positions: pd.DataFrame,
    fills: pd.DataFrame,
    equity: np.ndarray,
    index: pd.DatetimeIndex,
    session_id: np.ndarray,
    spec: PairSpec,
    params: Params,
    ladder: Ladder,
    counters: dict,
) -> dict:
    capital = spec.capital_twd * ladder.peak_exposure_multiple()
    running_max = np.maximum.accumulate(equity)
    summary = {
        "pair": spec.name,
        "ladder": {
            "label": ladder.label(),
            "mode": ladder.mode,
            "weights": list(ladder.weights[: ladder.max_tranches]),
            "day_rungs": list(ladder.day_rungs),
            "night_rungs": list(ladder.night_rungs),
            "peak_exposure_multiple": ladder.peak_exposure_multiple(),
        },
        "params": {
            "window": params.window,
            "entry_z": params.entry_z,
            "exit_z": params.exit_z,
            "night_entry_z": params.night_entry_z,
            "night_exit_z": params.night_exit_z,
            "mean_kind": params.mean_kind,
            "sigma_kind": params.sigma_kind,
            "sigma_window": params.sigma_bars,
            **recorded_extras(params),
        },
        "capital_twd_for_returns": capital,
        "bars": int(len(index)),
        "n_positions": int(len(positions)),
        "n_fills": int(len(fills)),
        "sharpe_session": session_sharpe(equity, session_id, spec, index),
        "max_drawdown": float(((equity - running_max) / running_max).min()),
        **counters,
    }
    if ladder.close_rung_minutes is not None:  # recorded only when in use
        summary["ladder"]["close_rung_minutes"] = ladder.close_rung_minutes
        summary["ladder"]["close_rung_z"] = ladder.close_rung_z
        summary["n_close_rung_fills"] = int((fills["trigger"] == "close").sum()) if not fills.empty else 0
    if positions.empty:
        summary.update({"net_pnl_twd": 0.0, "period_return": 0.0})
        return summary
    net = positions["net_pnl"]
    with_rung = positions["n_tranches"] > 1
    summary.update(
        {
            "net_pnl_twd": float(net.sum()),
            "gross_pnl_twd": float(positions["gross_pnl"].sum()),
            "total_costs_twd": float((positions["entry_costs"] + positions["exit_costs"]).sum()),
            "period_return": float(net.sum() / capital),
            "win_rate": float((net > 0).mean()),
            "median_ticks": float(positions["ticks"].median()),
            "mean_ticks": float(positions["ticks"].mean()),
            "pct_positions_under_1_tick": float((positions["ticks"] < 1).mean()),
            "positions_with_rung": int(with_rung.sum()),
            "rung_fill_share": float(with_rung.mean()),
            "n_rung_fills": int((fills["tranche"] > 1).sum()) if not fills.empty else 0,
            "n_time_rung_fills": int((fills["trigger"] == "time").sum()) if not fills.empty else 0,
            "deployed_share_mean": float(
                (positions["contracts_filled"] / positions["contracts_planned"]).mean()
            ),
            "tranche1_net_twd": float(positions["tranche1_net"].sum()),
            "rungs_net_twd": float(positions["rungs_net"].sum()),
            "rungs_net_per_contract_mean": float(positions["rungs_net_per_contract"].mean()),
            "tranche1_net_per_contract_mean": float(positions["tranche1_net_per_contract"].mean()),
            "entries_by_session": positions["entry_session"].value_counts().to_dict(),
            "exit_reasons": positions["exit_reason"].value_counts().to_dict(),
        }
    )
    return summary


# --------------------------------------------------------------------------
# equivalence gate
# --------------------------------------------------------------------------


def gate_against_engine(frame: pd.DataFrame, spec: PairSpec, params: Params) -> dict:
    """No-rung run vs backtest/engine.py: trades and equity must be identical."""
    base = run_backtest(frame, spec, params)
    mine = run_scaled(frame, spec, params, Ladder())
    bt, mt = base["trades"], mine["positions"]
    problems = []
    if len(bt) != len(mt):
        problems.append(f"trade count {len(bt)} vs {len(mt)}")
    else:
        for col in ("entry_ts", "exit_ts", "exit_reason", "side", "entry_session"):
            if not (bt[col].to_numpy() == mt[col].to_numpy()).all():
                problems.append(f"column {col} differs")
        for col in ("net_pnl", "gross_pnl", "ticks"):
            if not np.array_equal(bt[col].to_numpy(), mt[col].to_numpy()):
                problems.append(f"column {col} not bit-identical")
        if not (bt["contracts"].to_numpy() == mt["contracts_filled"].to_numpy()).all():
            problems.append("contracts differ")
    if not np.array_equal(base["equity"]["equity"].to_numpy(), mine["equity"]["equity"].to_numpy()):
        problems.append("equity curve not bit-identical")
    sharpes = np.array([base["summary"]["sharpe_session"], mine["summary"]["sharpe_session"]])
    if not np.array_equal(sharpes[:1], sharpes[1:], equal_nan=True):
        problems.append(f"sharpe_session {sharpes[0]} vs {sharpes[1]}")
    return {"passed": not problems, "problems": problems, "n_trades": int(len(bt))}


# --------------------------------------------------------------------------
# self-tests
# --------------------------------------------------------------------------


def self_test() -> None:
    from backtest.engine import _base_spread, _minutes, _synthetic_frame, _synthetic_spec

    failures: list[str] = []

    def check(name: str, fn) -> None:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failures.append(name)
            print(f"  FAIL {name}: {exc}")

    def day_tape(extra_adverse: float = 0.5) -> tuple[np.ndarray, pd.DatetimeIndex]:
        # entry spike at bar 30 (fills at 31, where the tape still sits at
        # 0.3), a further adverse move from bar 34, then hard reversion
        stamps = _minutes("2026-01-06 08:45", 200)
        s = _base_spread(len(stamps))
        s[30:34] = 0.3
        s[34:40] = extra_adverse
        s[40:] = -3.0
        s[41::2] = -2.9
        return s, stamps

    def test_gate_synthetic():
        spec = _synthetic_spec(session_model="taifex_grid")
        s, stamps = day_tape()
        frame = _synthetic_frame(s, stamps)
        for params in (Params(10, 2.0, 0.0), Params(10, 2.0, 0.0, 2.5, 0.25)):
            gate = gate_against_engine(frame, spec, params)
            assert gate["passed"], gate["problems"]
            assert gate["n_trades"] >= 1

    def test_gate_overnight_model():
        # us_rth_ovn: an entry inside the overnight window, three RTH closes.
        # Label, quoted book, per-day Sharpe sampling and the untradable
        # 13:45 row all have to match engine.py for the gate to pass.
        from dataclasses import replace

        from backtest.engine import ovn_bars as _ovn

        stamps = (
            _minutes("2026-01-05 22:30", 40)
            .append(_minutes("2026-01-06 13:06", 40))  # 13:06 .. 13:45
            .append(_minutes("2026-01-06 22:30", 40))
            .append(_minutes("2026-01-07 09:00", 40))
            .append(_minutes("2026-01-07 22:30", 40))
        )
        s = _base_spread(200)
        s[50:56] = 3.0
        s[56:79] = 2.9
        s[78:130] = -3.0
        s[79:130:2] = -2.9
        s[130:136] = 3.0
        s[136:] = -3.0
        frame = _synthetic_frame(s, stamps)
        frame["overseas_half_spread"] = np.where(_ovn(stamps), 0.0001, np.nan)
        spec = _synthetic_spec(session_model="us_rth_ovn")
        params = Params(10, 2.0, 0.0)
        gate = gate_against_engine(frame, spec, params)
        assert gate["passed"], gate["problems"]
        assert gate["n_trades"] >= 2
        positions = run_scaled(frame, spec, params, Ladder())["positions"]
        assert (positions["entry_session"] == "ovn").any(), "an entry inside the window is labelled ovn"
        assert not (positions["exit_ts"] == stamps[79]).any(), "nothing fills on the 13:45 row"
        try:
            run_scaled(frame, spec, replace(params, ovn_exit_z=0.0), Ladder())
        except ValueError:
            pass
        else:
            raise AssertionError("ovn_exit_z must be refused, not silently ignored")
        for refused in (replace(params, session_flat=True), replace(params, book_cost="frame")):
            try:
                run_scaled(frame, spec, refused, Ladder())
            except ValueError:
                continue
            raise AssertionError("session_flat and a measured book must be refused, not ignored")
        try:
            run_scaled(frame, replace(spec, tw_lots=1), params, Ladder())
        except ValueError:
            pass
        else:
            raise AssertionError("fixed lots must be refused, not sized by notional anyway")

    def test_allocation():
        assert largest_remainder(5, np.array([1 / 3, 1 / 3, 1 / 3])) == [2, 2, 1]
        assert largest_remainder(4, np.array([0.75, 0.25])) == [3, 1]
        assert largest_remainder(1, np.array([0.5, 0.5])) == [1, 0]
        assert largest_remainder(2, np.array([0.2, 0.8])) == [1, 1], "first tranche keeps one"
        rungs, alloc = plan_tranches(Ladder((0.5, 0.5), (0.5,), (0.5,)), 1, night=False)
        assert rungs == () and alloc == [1], "one contract cannot be split"
        rungs, alloc = plan_tranches(Ladder((1.0, 0.5), (0.5,), (0.5,), mode="addon"), 10, night=False)
        assert alloc == [10, 5]
        rungs, alloc = plan_tranches(Ladder((1 / 3, 1 / 3, 1 / 3), (0.5, 1.0), (0.5,)), 6, night=True)
        assert rungs == (0.5,) and alloc == [3, 3], "night has two tranches, renormalised"

    def test_rung_fires_and_beats_first():
        spec = _synthetic_spec(session_model="taifex_grid")
        s, stamps = day_tape()
        frame = _synthetic_frame(s, stamps)
        ladder = Ladder((0.5, 0.5), (0.5,), (0.5,))
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
        p = out["positions"]
        assert len(p) >= 1 and p.iloc[0]["side"] == "short"
        assert p.iloc[0]["n_tranches"] == 2, p.iloc[0]["tranche_contracts"]
        assert p.iloc[0]["contracts_filled"] == p.iloc[0]["contracts_planned"] == 10
        assert p.iloc[0]["tranche_contracts"] == "5+5"
        f = out["fills"]
        assert f.iloc[1]["fill_ts"] == stamps[35], "rung signals at bar 34 close, fills at 35 open"
        assert f.iloc[1]["delta_at_signal"] >= 0.5
        assert p.iloc[0]["rungs_net_per_contract"] > p.iloc[0]["tranche1_net_per_contract"], (
            "for a common exit the rung must beat the first tranche per contract"
        )
        # rung fills are charged at fill: ledger identity
        assert abs(out["equity"]["equity"].iloc[-1] - spec.capital_twd - p["net_pnl"].sum()) < 1e-6

    def test_no_rung_without_adverse_move():
        spec = _synthetic_spec(session_model="taifex_grid")
        s, stamps = day_tape(extra_adverse=0.3)  # hovers at the entry level
        frame = _synthetic_frame(s, stamps)
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
        assert out["positions"].iloc[0]["n_tranches"] == 1
        assert out["summary"]["rung_fill_share"] == 0.0

    def test_session_rung_lists():
        spec = _synthetic_spec(session_model="taifex_grid")
        night = _minutes("2026-01-05 17:25", 200)
        s, _ = day_tape()
        frame = _synthetic_frame(s, night)
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), ()))
        p = out["positions"].iloc[0]
        assert p["entry_session"] == "night" and p["n_tranches"] == 1, "night has no rungs here"
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (), (0.5,)))
        assert out["positions"].iloc[0]["n_tranches"] == 2

    def test_no_rung_in_close_only_session():
        spec = _synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
        fri_day = _minutes("2026-01-09 08:45", 100)
        fri_night = _minutes("2026-01-09 17:25", 100)
        mon_day = _minutes("2026-01-12 08:45", 60)
        stamps = fri_day.append([fri_night, mon_day])
        s = _base_spread(len(stamps))
        s[50] = 0.3  # Friday-day entry
        s[51:100] = 0.3
        s[100:200] = 0.6  # adverse move only in the close-only Friday night
        frame = _synthetic_frame(s, stamps)
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
        p = out["positions"].iloc[0]
        assert p["exit_reason"] == "halt"
        assert p["n_tranches"] == 1, "no add where the engine refuses entries"
        assert out["summary"]["cancelled_rungs_delay"] >= 1

    def test_only_forced_exits():
        # Two tranches, then the data ends and closes the only position of
        # the run: no exit signal anywhere, and the run still has to finish.
        spec = _synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
        stamps = _minutes("2026-01-09 08:45", 100).append([_minutes("2026-01-09 17:25", 100)])
        s = _base_spread(len(stamps))
        s[50:60] = 0.3
        s[60:] = 0.6  # the add fills in the Friday day session
        out = run_scaled(_synthetic_frame(s, stamps), spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
        assert len(out["positions"]) == 1
        p = out["positions"].iloc[0]
        assert p["exit_reason"] == "end_of_data" and p["n_tranches"] == 2 and pd.isna(p["exit_signal_ts"])
        assert out["summary"]["rung_fills_after_exit_signal"] == 0

    def test_funding_across_tranches():
        # A rung filled at the settlement bar was not on the book when the
        # settlement happened, so only the earlier tranche pays.
        import tempfile

        from backtest.engine import _synthetic_funding

        spec_plain = _synthetic_spec(session_model="taifex_grid")
        s, stamps = day_tape()
        frame = _synthetic_frame(s, stamps)
        tmp = Path(tempfile.mkdtemp())
        # the rung signals at bar 34 and fills at 35; settle at 35 and at 38
        path = _synthetic_funding(pd.DatetimeIndex([stamps[35], stamps[38]]), [0.001, 0.001], tmp)
        spec = _synthetic_spec(session_model="taifex_grid", funding_bars=path)
        ladder = Ladder((0.5, 0.5), (0.5,), (0.5,))
        off = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
        on = run_scaled(frame, spec, Params(10, 2.0, 0.0, funding=True), ladder)
        p_off, p_on = off["positions"].iloc[0], on["positions"].iloc[0]
        assert p_off["funding_twd"] == 0.0, "funding off must charge nothing"
        assert p_on["n_tranches"] == 2 and p_on["funding_settlements"] == 2
        # This tape shorts the spread, so the perp leg is short and RECEIVES
        # a positive rate: the charge is negative.
        assert p_on["funding_twd"] < 0, p_on["funding_twd"]
        # Exactly: the bar-35 settlement sees only tranche 1 (tranche 2 fills
        # at bar 35 itself), the bar-38 one sees both.
        f1, f2 = off["fills"].iloc[0], off["fills"].iloc[1]
        os_close = frame["overseas_close"].to_numpy()
        fx_close = frame["fx_close"].to_numpy()
        expected = -0.001 * (
            f1["qty"] * os_close[35] * fx_close[35]
            + (f1["qty"] + f2["qty"]) * os_close[38] * fx_close[38]
        )
        assert abs(p_on["funding_twd"] - expected) < 1e-6, (
            f"funding must scale with the qty open at each settlement: "
            f"got {p_on['funding_twd']}, expected {expected}"
        )
        assert abs(p_on["net_pnl"] - (p_off["net_pnl"] - p_on["funding_twd"])) < 1e-6
        # ledger identity with funding on
        eq = on["equity"]["equity"]
        assert abs(eq.iloc[-1] - eq.iloc[0] - on["positions"]["net_pnl"].sum()) < 1e-6
        # and the no-rung run still matches engine.py with funding on
        gate_on = gate_against_engine(frame, spec, Params(10, 2.0, 0.0, funding=True))
        assert gate_on["passed"], gate_on["problems"]

    def test_addon_sizing():
        spec = _synthetic_spec(session_model="taifex_grid")
        s, stamps = day_tape()
        frame = _synthetic_frame(s, stamps)
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((1.0, 0.5), (0.5,), (0.5,), mode="addon"))
        p = out["positions"].iloc[0]
        assert p["tranche_contracts"] == "10+5"
        assert out["summary"]["capital_twd_for_returns"] == spec.capital_twd * 1.5
        eq = out["equity"]["equity"]
        assert eq.iloc[0] == spec.capital_twd * 1.5, "addon equity starts at the funded peak"
        assert abs(eq.iloc[-1] - spec.capital_twd * 1.5 - out["positions"]["net_pnl"].sum()) < 1e-6

    def test_time_fallback():
        spec = _synthetic_spec(session_model="taifex_grid")
        s, stamps = day_tape(extra_adverse=0.3)  # never reaches the delta rung
        frame = _synthetic_frame(s, stamps)
        ladder = Ladder((0.5, 0.5), (0.5,), (0.5,), time_fallback_minutes=5)
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
        p = out["positions"].iloc[0]
        assert p["n_tranches"] == 2 and p["n_time_rungs"] == 1
        f = out["fills"]
        assert f.iloc[1]["trigger"] == "time"
        # first fill at bar 31; 5 minutes later is bar 36 close -> fill bar 37
        assert f.iloc[1]["fill_ts"] == stamps[37], f.iloc[1]["fill_ts"]
        strict = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (0.5,), (0.5,)))
        assert strict["positions"].iloc[0]["n_tranches"] == 1

    def test_close_rung():
        # A position still dislocated inside the close window adds the next
        # tranche on the "close" trigger; nothing happens by default, and
        # nothing when the signal is off.
        spec = _synthetic_spec()  # us_rth: one session per calendar day
        stamps = _minutes("2026-01-05 09:00", 100).append(_minutes("2026-01-06 09:00", 40))
        s = _base_spread(len(stamps))
        s[30:100] = 3.0 + 0.02 * np.arange(70)  # a drift the mean never catches: z stays on
        s[100:] = -3.0
        s[101::2] = -2.9
        frame = _synthetic_frame(s, stamps)
        ladder = Ladder((0.5, 0.5), (99.0,), (99.0,), close_rung_minutes=10, close_rung_z=1.0)
        out = run_scaled(frame, spec, Params(10, 2.0, 0.0), ladder)
        p = out["positions"].iloc[0]
        f = out["fills"]
        assert p["n_tranches"] == 2 and f.iloc[1]["trigger"] == "close", (p["n_tranches"], list(f["trigger"]))
        assert f.iloc[1]["signal_ts"] == stamps[90] and f.iloc[1]["fill_ts"] == stamps[91], f.iloc[1]["signal_ts"]
        assert out["summary"]["n_close_rung_fills"] == 1
        assert ladder.label().endswith("_c10z1")
        off = run_scaled(frame, spec, Params(10, 2.0, 0.0), Ladder((0.5, 0.5), (99.0,), (99.0,)))
        assert off["positions"].iloc[0]["n_tranches"] == 1 and "n_close_rung_fills" not in off["summary"]
        quiet = run_scaled(
            frame, spec, Params(10, 2.0, 0.0),
            Ladder((0.5, 0.5), (99.0,), (99.0,), close_rung_minutes=10, close_rung_z=5.0),
        )
        assert quiet["positions"].iloc[0]["n_tranches"] == 1, "a z of 5 must keep the close rung silent"
        try:
            Ladder((0.5, 0.5), (99.0,), (99.0,), close_rung_z=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("close_rung_z without close_rung_minutes must be refused")

    print("scaled-engine self-tests:")
    check("no-rung run is bit-identical to engine.py (plain and session thresholds)", test_gate_synthetic)
    check("no-rung run is bit-identical to engine.py on the overnight model", test_gate_overnight_model)
    check("largest-remainder allocation and per-session tranche plans", test_allocation)
    check("rung fires on frozen delta, fills next bar, beats the first tranche", test_rung_fires_and_beats_first)
    check("no adverse move, no rung", test_no_rung_without_adverse_move)
    check("day and night positions use their own rung lists", test_session_rung_lists)
    check("no rung in the close-only session before a halt", test_no_rung_in_close_only_session)
    check("a run whose only exit is a forced close still finishes", test_only_forced_exits)
    check("addon sizing and capital scaling", test_addon_sizing)
    check("time fallback fires the next rung after T minutes", test_time_fallback)
    check("funding charges only the tranches open at each settlement", test_funding_across_tranches)
    check("close rung: fires in the close window while the signal is on, silent otherwise", test_close_rung)
    if failures:
        raise SystemExit(f"{len(failures)} self-test(s) failed: {failures}")
    print("all self-tests passed")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_floats(text: str) -> tuple[float, ...]:
    text = (text or "").strip()
    if not text or text.lower() == "none":
        return ()
    return tuple(float(x) for x in text.split(","))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pair")
    parser.add_argument("--window", type=int)
    parser.add_argument("--entry-z", type=float)
    parser.add_argument("--exit-z", type=float)
    parser.add_argument("--night-entry-z", type=float, default=None)
    parser.add_argument("--night-exit-z", type=float, default=None)
    parser.add_argument("--mean-kind", choices=list(MEAN_KINDS), default="sma")
    parser.add_argument("--sigma-kind", choices=list(SIGMA_KINDS), default="sma")
    parser.add_argument("--sigma-window", type=int, default=None, help="bars; default --window")
    parser.add_argument("--mean-sessions", type=int, default=None, help="sessions behind a session_close / session_mean mean")
    parser.add_argument("--open-minutes", type=float, default=None)
    parser.add_argument("--open-entry-z", type=float, default=None)
    parser.add_argument("--close-minutes", type=float, default=None)
    parser.add_argument("--close-entry-z", type=float, default=None)
    parser.add_argument("--weights", default="1", help="per tranche incl. the first, e.g. 0.5,0.5")
    parser.add_argument("--day-rungs", default="", help="frozen-delta thresholds, e.g. 0.5,1.0")
    parser.add_argument("--night-rungs", default="", help="frozen-delta thresholds, e.g. 0.5")
    parser.add_argument("--mode", choices=["split", "addon"], default="split")
    parser.add_argument("--time-fallback-minutes", type=float, default=None)
    parser.add_argument("--close-rung-minutes", type=float, default=None, help="the next rung also fires in the last N minutes of a session while the entry condition is on")
    parser.add_argument("--close-rung-z", type=float, default=None, help="threshold for that condition (default: the bar's entry threshold)")
    parser.add_argument("--spread-file", type=Path, default=None)
    parser.add_argument("--tag", default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not (args.pair and args.window and args.entry_z is not None and args.exit_z is not None):
        raise SystemExit("--pair, --window, --entry-z and --exit-z are required")
    spec = get_pair(args.pair)
    params = Params(
        args.window, args.entry_z, args.exit_z, args.night_entry_z, args.night_exit_z,
        args.mean_kind, args.sigma_kind, args.sigma_window,
        mean_sessions=args.mean_sessions,
        open_minutes=args.open_minutes, open_entry_z=args.open_entry_z,
        close_minutes=args.close_minutes, close_entry_z=args.close_entry_z,
    )
    ladder = Ladder(
        parse_floats(args.weights),
        parse_floats(args.day_rungs),
        parse_floats(args.night_rungs),
        args.mode,
        args.time_fallback_minutes,
        close_rung_minutes=args.close_rung_minutes,
        close_rung_z=args.close_rung_z,
    )
    frame = load_spread_frame(args.spread_file or paths.feature(spec.name, "spread_1m"), spec)
    gate = gate_against_engine(frame, spec, params)
    if not gate["passed"]:
        raise SystemExit(f"EQUIVALENCE GATE FAILED: {gate['problems']}")
    print(f"equivalence gate: PASS ({gate['n_trades']} trades identical to engine.py)")
    out = run_scaled(frame, spec, params, ladder)
    print(json.dumps(out["summary"], indent=2, default=str))
    tag = args.tag or (
        f"{spec.name}_scaled_w{params.window}_e{params.entry_z:g}_x{params.exit_z:g}"
        + (f"_ne{params.night_entry_z:g}" if params.night_entry_z is not None else "")
        + (f"_nx{params.night_exit_z:g}" if params.night_exit_z is not None else "")
        + params.estimator_label()
        + params.phase_label()
        + f"_{ladder.label()}"
    )
    out_dir = paths.run_dir(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in (("positions", out["positions"]), ("fills", out["fills"])):
        disk = df.copy()
        for col in disk.columns:
            if col.endswith("_ts") and not disk.empty:
                disk[col] = format_taipei(pd.to_datetime(disk[col]))
        disk.to_csv(out_dir / f"{name}.csv", index=False)
    eq = out["equity"].copy()
    eq["timestamp"] = format_taipei(eq["timestamp"])
    eq.to_csv(out_dir / "equity.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(out["summary"], indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
