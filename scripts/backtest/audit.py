"""The independent audit: every trade recomputed from the input frame."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.book import frame_book_cost, load_funding, overnight_quote, resolve_displacement
from lib.ibkr_fees import ibkr_adr_fee_usd
from lib.pairs import PairSpec


def audit_fx_ledger(result: dict, spec: PairSpec) -> None:
    """Account mode: the marked equity must close on the trade and FX ledgers.

    final equity - capital == sum(trade net) + FX revaluation.
    The equity side comes from the bar loop's two cash balances and marks; the
    right side from each trade's own valuation and what the USD came home as. They
    are booked by different code, so a flow charged to the wrong account or
    valued at the wrong bar's FX breaks the identity.
    """
    fx = result["summary"].get("fx_accounts")
    if fx is None:
        return
    equity = result["equity"]["equity"].to_numpy()
    lhs = float(equity[-1] - spec.capital_twd)
    rhs = fx["trade_net_twd"] + fx["fx_revaluation_twd"]
    if abs(lhs - rhs) > 1e-6 * max(1.0, abs(spec.capital_twd) / 1e6):
        raise RuntimeError(
            f"FX LEDGER: final equity - capital {lhs:.6f} != trade net + revaluation {rhs:.6f}"
        )


class Auditor:
    """Re-derives each trade's fills, costs and PnL from the input frame at the
    trade's own fill timestamps -- independently of the fields the run recorded
    and of the functions the run used.

    The previous system's validator re-derived fees from values the engine had
    recorded on the trade, so a run charging the wrong bar's displacement
    reproduced its own error and passed. This one looks the bars up fresh and
    writes every formula out again, a column at a time where the engine goes a
    fill at a time: nothing here calls fill_prices, fill_book or leg_costs, or
    reads a run's Prepared, so a mistake in one of them cannot be repeated by
    the check on it. Only the IBKR fee table (lib.ibkr_fees) is read by both.

    ``audit_trades`` checks one run. A sweep builds one Auditor and checks
    every run of it, so the frame's lookups are made once.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        spec: PairSpec,
        *,
        displacement_scale: float = 1.0,
        book_cost: str = "regime",
        fill_at: str = "next_open",
    ) -> None:
        self.spec = spec
        self.fill_at = fill_at
        self.scale = displacement_scale
        self.index = pd.DatetimeIndex(frame["timestamp"])
        names = ("tw_open", "tw_close_filled", "overseas_open", "overseas_close", "fx_open", "fx_close")
        self.columns = {name: frame[name].to_numpy(dtype=float) for name in names}
        self.disp_base, self.disp_ref, self.tick_size = resolve_displacement(spec, frame)
        self.quote = overnight_quote(spec, frame)
        self.measured = frame_book_cost(frame, displacement_scale) if book_cost == "frame" else None

    def crossing_and_tick(
        self, i: np.ndarray, price: np.ndarray, selling: np.ndarray, contracts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The book each fill met: by date the fill bar's; by price the tier
        that holds the fill's own price (never the bar's close, which a fill
        at the open has not seen); as measured, the bar's width on the side
        it traded."""
        tiers = self.spec.price_tiers
        if tiers:
            tier = np.searchsorted([t.price_floor for t in tiers], price, side="right") - 1
            tick = np.array([t.tick_size_twd for t in tiers])[tier]
            percent = np.array([t.displacement * t.displacement_ref_price for t in tiers])[tier] / price
            if self.quote is not None:
                # an overnight bar: half the fill's own tick plus the bar's quote
                overnight = (50.0 * tick + self.quote[i]) / price
                percent = np.where(np.isfinite(self.quote[i]), overnight, percent)
        else:
            tick = self.tick_size[i]
            percent = self.disp_base[i] * self.disp_ref[i] / price
        percent = percent * self.scale
        if self.measured is not None:
            sell, buy = self.measured
            percent = np.where(selling, sell[i], buy[i])
        return contracts * self.spec.multiplier * price * percent / 100, tick

    def overseas_fee(
        self, notional: np.ndarray, qty: np.ndarray, price: np.ndarray, fx: np.ndarray, selling: np.ndarray
    ) -> np.ndarray:
        if self.spec.overseas_fee_model == "bps":
            return notional * self.spec.overseas_fee_bps / 10_000
        usd = [ibkr_adr_fee_usd(q, p, is_sell=bool(s)) for q, p, s in zip(qty, price, selling)]
        return np.array(usd) * fx

    def check(self, trades: pd.DataFrame) -> None:
        """Raise on the first field of the first trade that does not re-derive."""
        if trades.empty:
            return
        spec, col = self.spec, self.columns

        def same(name: str, expected: np.ndarray, tolerance: float) -> None:
            recorded = trades[name].to_numpy(dtype=float)
            # written so that a NaN on either side fails
            bad = np.flatnonzero(~(np.abs(expected - recorded) <= tolerance))
            if len(bad):
                t = bad[0]
                raise RuntimeError(
                    f"AUDIT: trade {t} {name} mismatch: recomputed {expected[t]}, "
                    f"run recorded {recorded[t]}"
                )

        entry_i = self.index.get_indexer(pd.DatetimeIndex(trades["entry_ts"]))
        exit_i = self.index.get_indexer(pd.DatetimeIndex(trades["exit_ts"]))
        if (entry_i < 0).any() or (exit_i < 0).any():
            raise RuntimeError("AUDIT: a trade is stamped at a minute the frame does not have")

        # Fill prices: the bar's open, except that a forced close takes the
        # close and a futures leg with no print of its own takes the last
        # known close. A run that fills at the signal takes every close, and
        # each order's bar is then the bar that signalled it.
        tw_open, tw_close = col["tw_open"], col["tw_close_filled"]
        signalled = (trades["exit_reason"] == "signal").to_numpy()
        at_signal = self.fill_at == "signal"
        if at_signal:
            same_bar = (trades["entry_ts"] == trades["entry_signal_ts"]).to_numpy() & (
                ~signalled | (trades["exit_ts"] == trades["exit_signal_ts"]).to_numpy()
            )
            if not same_bar.all():
                raise RuntimeError(f"AUDIT: trade {np.argmin(same_bar)} did not fill on the bar that signalled it")
        entry_open = np.full(len(trades), not at_signal)
        at_open = signalled & entry_open
        entry_native = entry_open & np.isfinite(tw_open[entry_i])
        exit_native = at_open & np.isfinite(tw_open[exit_i])
        tw_entry = np.where(entry_native, tw_open[entry_i], tw_close[entry_i])
        tw_exit = np.where(exit_native, tw_open[exit_i], tw_close[exit_i])
        os_entry = np.where(entry_open, col["overseas_open"][entry_i], col["overseas_close"][entry_i])
        fx_entry = np.where(entry_open, col["fx_open"][entry_i], col["fx_close"][entry_i])
        os_exit = np.where(at_open, col["overseas_open"][exit_i], col["overseas_close"][exit_i])
        fx_exit = np.where(at_open, col["fx_open"][exit_i], col["fx_close"][exit_i])
        for name, expected in (
            ("tw_entry", tw_entry), ("tw_exit", tw_exit), ("os_entry", os_entry),
            ("os_exit", os_exit), ("fx_entry", fx_entry), ("fx_exit", fx_exit),
        ):
            same(name, expected, 1e-9)
        for name, native in (("tw_entry_basis", entry_native), ("tw_exit_basis", exit_native)):
            if (np.where(native, "open", "close") != trades[name].to_numpy()).any():
                raise RuntimeError(f"AUDIT: {name} mislabels a fill")

        # Size, from the registry's own terms.
        if spec.tw_lots is not None:
            contracts = np.full(len(trades), float(spec.tw_lots))
        else:
            contracts = np.round(spec.leg_notional_twd / (spec.multiplier * tw_entry))
        notional = contracts * spec.multiplier * tw_entry
        qty = notional / (os_entry * fx_entry)
        same("contracts", contracts, 0.0)
        same("entry_notional", notional, 1e-6)
        same("qty", qty, 1e-6)
        os_dir = np.where(trades["side"] == "short", -1, 1)  # short the spread = short overseas

        costs = np.zeros(len(trades))
        for leg, i, tw_price, os_price, fx, selling in (
            ("exit", exit_i, tw_exit, os_exit, fx_exit, os_dir > 0),
            ("entry", entry_i, tw_entry, os_entry, fx_entry, os_dir < 0),
        ):
            crossing, tick = self.crossing_and_tick(i, tw_price, selling, contracts)
            value = contracts * spec.multiplier * tw_price
            tax = np.round(tw_price * spec.multiplier * spec.taifex_tax_rate) * contracts
            for item, expected in (
                ("crossing", crossing),
                ("taifex_fee", spec.taifex_fee_twd * contracts),
                ("taifex_tax", tax),
                ("overseas", self.overseas_fee(value, qty, os_price, fx, selling)),
            ):
                same(f"{leg}_cost_{item}", expected, 1e-6)
                costs += expected
        tick_value = tick * spec.multiplier  # the tick in force at the entry FILL

        gross = -os_dir * (tw_exit - tw_entry) * spec.multiplier * contracts
        gross = gross + os_dir * qty * (os_exit * fx_exit - os_entry * fx_entry)
        if "fx_term_twd" in trades.columns:
            # Account-level FX, read off the run's own columns: those trades
            # value the USD leg's PnL at exit FX and leave the notional's FX out.
            fx_term = os_dir * qty * os_entry * (fx_exit - fx_entry)
            same("os_pnl_usd", os_dir * qty * (os_exit - os_entry), 1e-6)
            same("fx_term_twd", fx_term, 1e-6)
            gross = gross - fx_term
        same("gross_pnl", gross, 1e-6)

        # Funding. Whether it was charged is read off the run's own settlement
        # counts rather than passed in, so the audit cannot be pointed at the
        # wrong mode by a caller; the rates are re-read from the funding file.
        funding_paid = np.zeros(len(trades))
        if "funding_twd" in trades.columns:
            if trades["funding_settlements"].sum() > 0:
                table = load_funding(spec, self.index, self.fill_at)
                paid = table["rate"] * col["overseas_close"]
                paid = paid + table["dividend"] * col["overseas_close"][table["dividend_mark"]]
                per_unit = np.cumsum(paid * col["fx_close"])
                funding_paid = os_dir * qty * (per_unit[exit_i] - per_unit[entry_i])
                settled = np.cumsum(table["count"])
                same("funding_settlements", settled[exit_i] - settled[entry_i], 0.0)
            same("funding_twd", funding_paid, 1e-6)

        net = gross - costs - funding_paid
        same("net_pnl", net, 1e-6)
        same("tick_value_twd", tick_value, 1e-9)
        same("ticks", net / contracts / tick_value, 1e-9)


def audit_trades(
    frame: pd.DataFrame,
    spec: PairSpec,
    trades: pd.DataFrame,
    *,
    displacement_scale: float = 1.0,
    book_cost: str = "regime",
    fill_at: str = "next_open",
) -> None:
    """Check one run's trades; see Auditor."""
    if not trades.empty:
        Auditor(
            frame, spec, displacement_scale=displacement_scale, book_cost=book_cost, fill_at=fill_at
        ).check(trades)
