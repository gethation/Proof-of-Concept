"""What a fill meets and what it costs: the book's width, the fees, the
fill price, and the funding a position pays while it is open.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lib.ibkr_fees import ibkr_adr_fee_usd
from lib.pairs import PairSpec
from lib.sessions import ovn_bars
from lib.timeutil import parse_taipei, read_taipei

FRAME_BOOK_COLUMNS = ("disp_sell", "disp_buy")


def frame_book_cost(frame: pd.DataFrame, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """(disp_sell, disp_buy) per bar from the spread file, times ``scale``.

    Guarded like the regime's resolved displacement: a missing, zero or
    non-finite width would let a bar trade against no book at all.
    """
    missing = [c for c in FRAME_BOOK_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError(f"book_cost='frame' needs the spread file to carry {missing}")
    out = []
    for column in FRAME_BOOK_COLUMNS:
        values = frame[column].to_numpy(dtype=float) * scale
        if not np.isfinite(values).all() or (values <= 0).any():
            raise RuntimeError(f"{column} must be finite and > 0 on every bar")
        out.append(values)
    return out[0], out[1]


def frame_book_record(frame: pd.DataFrame) -> dict:
    """What a run on a measured book says about the book it used.

    The registry's provenance line describes a width this run never read, so
    the summary carries this instead: the two columns' medians and a
    fingerprint of their bytes. Two measurements of the same pair are then
    two different records -- and two different default tags.
    """
    import hashlib

    sell = np.ascontiguousarray(frame["disp_sell"].to_numpy(dtype=np.float64))
    buy = np.ascontiguousarray(frame["disp_buy"].to_numpy(dtype=np.float64))
    digest = hashlib.sha1(sell.tobytes() + buy.tobytes()).hexdigest()[:8]
    return {
        "source": "frame",
        "bars": int(len(frame)),
        "median_disp_sell": float(np.median(sell)),
        "median_disp_buy": float(np.median(buy)),
        "fingerprint": digest,
    }


def resolve_regimes(
    spec: PairSpec, index: pd.DatetimeIndex, price: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(displacement, displacement_ref_price, tick_size) arrays per bar.

    By date from ``spec.regimes``, or -- when the pair carries a price-tier
    schedule -- by the tier holding each bar's own TW close, which is why the
    per-bar ``price`` is required then. The date path is the previous engine
    bit for bit and never reads ``price``.
    """
    if spec.price_tiers:
        if price is None:
            raise ValueError(
                f"{spec.name} has a price-tier schedule; the per-bar TW price is required"
            )
        if len(spec.regimes) != 1:
            raise RuntimeError(
                f"{spec.name}: a price-tier schedule and more than one date regime "
                "cannot both decide a bar"
            )
        floors = np.array([t.price_floor for t in spec.price_tiers], dtype=float)
        if len(floors) > 1 and not (np.diff(floors) > 0).all():
            raise RuntimeError(f"{spec.name}: price tiers must ascend by floor")
        price = np.asarray(price, dtype=float)
        tier_idx = np.searchsorted(floors, price, side="right") - 1
        if not np.isfinite(price).all() or (tier_idx < 0).any():
            raise RuntimeError(
                f"{spec.name}: a bar's TW price is below the lowest tier floor"
            )
        disp = np.array([t.displacement for t in spec.price_tiers])[tier_idx]
        ref = np.array([t.displacement_ref_price for t in spec.price_tiers])[tier_idx]
        tick = np.array([t.tick_size_twd for t in spec.price_tiers])[tier_idx]
        return disp, ref, tick
    regime_idx = np.zeros(len(index), dtype=np.int64)
    for k, regime in enumerate(spec.regimes[1:], start=1):
        regime_idx[index >= regime.effective_ts] = k
    disp = np.array([r.displacement for r in spec.regimes])[regime_idx]
    ref = np.array([r.displacement_ref_price for r in spec.regimes])[regime_idx]
    tick = np.array([r.tick_size_twd for r in spec.regimes])[regime_idx]
    return disp, ref, tick


def resolve_displacement(
    spec: PairSpec, frame: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """resolve_regimes, plus the overnight window's quoted book (us_rth_ovn).

    On an overnight bar the book width is not a measured constant: the ADR
    half is that bar's own quoted half-spread (USD per ADR), the futures half
    is half the regime's tick. Expressed in the (base, ref) form every fill
    site already reads -- displacement = base * ref / tw_price, in percent --
    with ref = 1 and base = 100 * TWD-per-share half-book. Every other model
    returns resolve_regimes unchanged, so their runs cannot move.
    """
    index = pd.DatetimeIndex(frame["timestamp"])
    price = frame["tw_close_filled"].to_numpy(dtype=float)
    disp, ref, tick = resolve_regimes(spec, index, price)
    quote = overnight_quote(spec, frame)
    if quote is None:
        return disp, ref, tick
    ovn = np.isfinite(quote)
    disp = disp.astype(float).copy()
    ref = ref.astype(float).copy()
    disp[ovn] = 100.0 * tick[ovn] / 2.0 + quote[ovn]
    ref[ovn] = 1.0
    return disp, ref, tick


def overnight_quote(spec: PairSpec, frame: pd.DataFrame) -> np.ndarray | None:
    """The overseas half of an overnight bar's book, as a displacement base:
    100 * TWD-per-share of that bar's quoted half-spread. NaN off the window;
    None on a model that has no window.

    Kept apart from the futures half (half a tick) because the tick can
    depend on the price a fill actually gets (``fill_book``), while the quote
    is the bar's own.
    """
    if spec.session_model != "us_rth_ovn":
        return None
    if "overseas_half_spread" not in frame.columns:
        raise RuntimeError(f"a {spec.session_model} frame must carry overseas_half_spread")
    index = pd.DatetimeIndex(frame["timestamp"])
    ovn = ovn_bars(index)
    half = frame["overseas_half_spread"].to_numpy(dtype=float)
    if not (np.isfinite(half[ovn]).all() and (half[ovn] > 0).all()):
        raise RuntimeError("every overnight bar needs a finite, positive quoted half-spread")
    fx = frame["fx_open"].to_numpy(dtype=float)
    quote = np.full(len(index), np.nan)
    quote[ovn] = 100.0 * half[ovn] * fx[ovn] / spec.share_ratio
    return quote


def taifex_tax_twd(price: float, spec: PairSpec, contracts: int) -> float:
    return round(price * spec.multiplier * spec.taifex_tax_rate) * contracts


def overseas_fee_twd(
    spec: PairSpec,
    qty: float,
    price: float,
    fx: float,
    notional_twd: float,
    *,
    is_sell: bool,
) -> float:
    if spec.overseas_fee_model == "ibkr_adr":
        return ibkr_adr_fee_usd(qty, price, is_sell=is_sell) * fx
    if spec.overseas_fee_model == "bps":
        return notional_twd * spec.overseas_fee_bps / 10_000
    raise RuntimeError(f"Unknown overseas fee model: {spec.overseas_fee_model}")


def fill_prices(arrays: dict, i: int, *, at_close: bool = False) -> tuple[float, str, float, float]:
    """(tw_price, tw_basis, overseas_price, fx_rate) at bar i's open, or its close.

    The overseas and FX legs always carry an open. The futures leg only has
    one where a native bar printed; otherwise the fill takes the last known
    close and says so -- never both substitute and mislabel.
    """
    if at_close:
        return (
            float(arrays["tw_close_filled"][i]),
            "close",
            float(arrays["overseas_close"][i]),
            float(arrays["fx_close"][i]),
        )
    tw_open = arrays["tw_open"][i]
    if np.isfinite(tw_open):
        tw_price, tw_basis = float(tw_open), "open"
    else:
        tw_price, tw_basis = float(arrays["tw_close_filled"][i]), "close"
    return tw_price, tw_basis, float(arrays["overseas_open"][i]), float(
        arrays["fx_open"][i]
    )


def fill_book(
    spec: PairSpec,
    i: int,
    tw_price: float,
    disp_base: np.ndarray,
    disp_ref: np.ndarray,
    tick_size: np.ndarray,
    displacement_scale: float,
    ovn_quote: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """(disp_base, disp_ref, tick) the fill at bar ``i`` at ``tw_price`` meets.

    By date the bar decides, and these are its resolved values unchanged. By
    price the FILL decides. The per-bar arrays hold the tier of the bar's
    close, which is right for the signal gate and wrong for a fill at the
    bar's open: it would charge a bar that opens at 99.9 and closes at 100.0
    the 0.5-tick book and report it in 0.5 ticks, from a price the fill had
    not seen yet.
    """
    if spec.price_tiers:
        tier = spec.tier_at(tw_price)
        if ovn_quote is not None and np.isfinite(ovn_quote[i]):
            # An overnight bar: half the fill's own tick plus the bar's quote.
            base = 100.0 * tier.tick_size_twd / 2.0 + float(ovn_quote[i])
            return base * displacement_scale, 1.0, tier.tick_size_twd
        return (
            tier.displacement * displacement_scale,
            tier.displacement_ref_price,
            tier.tick_size_twd,
        )
    return float(disp_base[i]), float(disp_ref[i]), float(tick_size[i])


def leg_costs(
    spec: PairSpec,
    *,
    tw_price: float,
    overseas_price: float,
    fx: float,
    contracts: int,
    qty: float,
    disp_base: float,
    disp_ref: float,
    overseas_is_sell: bool,
    displacement: float | None = None,
) -> dict:
    """All costs of one fill (one side), in TWD, itemised.

    ``displacement`` is the measured width of the side this fill trades
    (book_cost="frame"); None resolves the regime's, as it always did.
    """
    notional = contracts * spec.multiplier * tw_price
    if displacement is None:
        displacement = disp_base * disp_ref / tw_price
    return {
        "crossing": notional * displacement / 100,
        "taifex_fee": spec.taifex_fee_twd * contracts,
        "taifex_tax": taifex_tax_twd(tw_price, spec, contracts),
        "overseas_fee": overseas_fee_twd(
            spec, qty, overseas_price, fx, notional, is_sell=overseas_is_sell
        ),
    }


def read_funding(spec: PairSpec) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """(settlement times, rates) of the pair's funding file, checked."""
    if not spec.funding_bars.exists():
        raise FileNotFoundError(
            f"{spec.name} declares funding at {spec.funding_bars}, which does not exist. "
            "Run scripts/ingest/funding.py -- and note OKX only serves ~3 months, so a "
            "gap at the start of the sample cannot be backfilled."
        )
    table = pd.read_csv(spec.funding_bars)
    for column in ("timestamp", "funding_rate"):
        if column not in table.columns:
            raise RuntimeError(f"{spec.funding_bars} is missing column {column!r}")
    stamps = pd.DatetimeIndex(read_taipei(table["timestamp"], format="mixed"))
    rates = pd.to_numeric(table["funding_rate"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(rates).all():
        raise RuntimeError(f"{spec.funding_bars} has non-numeric funding rates")
    if not stamps.is_monotonic_increasing or stamps.has_duplicates:
        raise RuntimeError(f"{spec.funding_bars} is not sorted and unique by timestamp")
    return stamps, rates


@dataclass(frozen=True)
class ExDividend:
    """One of the pair's ``ex_events`` inside the bars, and what was settled."""

    at: pd.Timestamp
    rate: float | None  # what the price lost, a negative fraction; None: no dividend
    settlement: int | None  # its row in the funding file


def ex_dividends(spec: PairSpec, index: pd.DatetimeIndex) -> list[ExDividend]:
    """The pair's ex-dividends that fall inside ``index``, oldest first.

    The dividend is the lowest rate settled in the event's minute, where it is
    past the ordinary cap or is one of two (the venue goes over to hourly
    funding before the event, so the hour's own settles beside it: -0.0679% and
    -9.1649% on 2026-12-15). One ordinary rate alone means none was paid.

    Refused rather than guessed: a funding file that ends before the event, and
    a rate past the ordinary cap at a time the registry does not list.
    """
    if spec.funding_bars is None:
        return []
    stamps, rates = read_funding(spec)
    minutes = stamps.floor("min")
    listed = [parse_taipei(text) for text in spec.ex_events]
    cap = spec.ordinary_funding_cap
    if cap is not None:
        stray = (rates < -cap) & ~minutes.isin(listed)
        if stray.any():
            at = int(np.flatnonzero(stray)[0])
            raise RuntimeError(
                f"{spec.funding_bars} settles {rates[at]:.4%} at {stamps[at]}, past the "
                f"ordinary cap of {cap:.0%}: a dividend that {spec.name}'s ex_events does not list"
            )
    out = []
    for at in sorted(listed):
        if not index[0] < at <= index[-1]:
            continue
        if stamps[-1] < at:
            raise RuntimeError(
                f"{spec.funding_bars} ends at {stamps[-1]}, before the ex-dividend listed "
                f"for {at}: run scripts/ingest/funding.py"
            )
        settled = np.flatnonzero(minutes == at)
        rate = settlement = None
        if len(settled):
            lowest = int(settled[np.argmin(rates[settled])])
            if rates[lowest] < 0 and (len(settled) > 1 or (cap is not None and rates[lowest] < -cap)):
                rate, settlement = float(rates[lowest]), lowest
        out.append(ExDividend(at, rate, settlement))
    return out


def load_funding(spec: PairSpec, index: pd.DatetimeIndex, fill_at: str = "next_open") -> dict:
    """Funding settlements mapped onto the bars that can book them.

    A perpetual exchanges funding at fixed settlement times on whatever
    position is open at that instant, so unlike every other cost here it
    accrues over a holding period rather than at a fill. Four facts shape
    how it is applied:

    * **The settlement times are the venue's, not a grid.** Binance has ten
      settlements off the 8-hour schedule in this sample. The file's stamps
      are read as given; nothing is generated.
    * **Most settlements have no bar.** Two of the three daily stamps (16:00
      and 08:00 Taipei) fall in TAIFEX's gaps, so the charge is booked at the
      first bar at or after the settlement -- the position was open through
      it either way, and this keeps the ledger identity intact.
    * **A settlement past the last bar is dropped**, since no bar can book
      it. That only bites a position still open at the end of the data,
      which the engine force-closes anyway.
    * **A dividend is a fraction of the price it came off.** The bar that
      books it already trades below that price, by the dividend itself, so it
      is kept out of ``rate`` and charged on the last close before the event.

    With fills at a bar's close (``fill_at="signal"``) a settlement belongs to
    the bar whose minute it falls in: a position closed at that bar's close was
    still open at it, and one opened there was not yet.

    Returns per-bar arrays: ``rate`` summed over the settlements that bar
    books, ``count`` of them, and ``dividend`` with ``dividend_mark``, the bar
    whose close it is a fraction of.
    """
    n = len(index)
    rate, count = np.zeros(n), np.zeros(n, dtype=int)
    dividend, dividend_mark = np.zeros(n), np.zeros(n, dtype=int)
    per_bar = {"rate": rate, "count": count, "dividend": dividend, "dividend_mark": dividend_mark}
    if spec.funding_bars is None:
        return {**per_bar, "settlements": 0, "booked": 0}
    stamps, rates = read_funding(spec)

    # searchsorted "left" gives the first bar at or after each settlement.
    slot = index.searchsorted(stamps.floor("min") if fill_at == "signal" else stamps, side="left")
    inside = slot < n
    ordinary = inside.copy()
    for event in ex_dividends(spec, index):
        if event.settlement is None or not inside[event.settlement]:
            continue
        ordinary[event.settlement] = False
        at = slot[event.settlement]
        dividend[at] = event.rate
        dividend_mark[at] = index.searchsorted(event.at, side="left") - 1
    np.add.at(rate, slot[ordinary], rates[ordinary])
    np.add.at(count, slot[inside], 1)
    return {
        **per_bar,
        "settlements": int(len(stamps)),
        "booked": int(inside.sum()),
        "first": stamps[0] if len(stamps) else None,
        "last": stamps[-1] if len(stamps) else None,
    }
