"""The pair registry: everything the pipeline needs to know about one pair.

One table owns market structure (sessions, contract terms, tick and
displacement schedules, fees, the weekend rule) so that no engine, feature
builder or report hard-codes a per-pair fact. The previous system let a second
engine mirror this by hand and fall three fields behind; deriving everything
from here is the fix.

Two structural decisions worth restating:

* **Masks are derived by the engine from this spec, never shipped in data
  files.** The old split (mask columns in the CCF/UMC spread file, clock-derived
  masks for QFF/TSM) is how a weekend rule that belongs to one pair silently
  reached the other.

* **The weekend rule is a hedge-integrity property, not prudence.** QFF/TSM
  pairs a 24/7 perpetual against a futures leg frozen from Friday night to
  Monday morning; holding through that freeze is a naked perp position, so the
  last session before any long halt takes no new entries and force-closes at
  its end. CCF/UMC's legs halt together, so it carries no such rule -- adding
  it cost 19.7% of net return and protected against nothing. The engine
  implements the rule as "next session starts more than ``halt_gap_hours``
  later", which also covers single-leg holidays, the same failure with a
  different calendar.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from lib import paths
from lib.timeutil import parse_taipei

# TAIFEX single-stock futures are quoted per share; the overseas unit (ADR or
# perp contract) represents this many underlying shares. Both pairs use 5.
ADR_SHARE_RATIO = 5.0


@dataclass(frozen=True)
class Regime:
    """Contract terms in force from ``effective`` (Taipei, inclusive) onward.

    ``displacement`` is half the round-trip book width in spread units (one
    unit is about 1% of leg notional), measured at ``displacement_ref_price``.
    A tick is a fixed number of TWD while a spread unit is a percentage, so the
    engine rescales per bar as ``displacement * ref_price / price``.
    """

    effective: str
    tick_size_twd: float
    displacement: float
    displacement_ref_price: float

    @property
    def effective_ts(self) -> pd.Timestamp:
        return parse_taipei(self.effective)


@dataclass(frozen=True)
class PriceTier:
    """Contract terms in force while the TW leg trades at or above
    ``price_floor`` and below the next tier's floor.

    TAIFEX single stock futures inherit the underlying's tick schedule, and
    that schedule steps by PRICE, not by date: 0.05 TWD from 10 to 50, 0.1
    from 50 to 100, 0.5 from 100 to 500. A book measured in one tier says
    nothing about the tick in another, so each tier carries its own
    ``displacement`` at its own ``displacement_ref_price``, rescaled per bar
    exactly as a Regime's is.
    """

    price_floor: float
    tick_size_twd: float
    displacement: float
    displacement_ref_price: float


@dataclass(frozen=True)
class PairSpec:
    name: str

    # market structure
    session_model: str  # "taifex_grid" | "us_rth" | "us_rth_ovn"
    share_ratio: float
    multiplier: int  # shares per futures contract
    regimes: tuple[Regime, ...]  # ascending by effective date

    # data inputs
    tw_bars: Path
    overseas_bars: Path
    fx_mode: str  # "bars" (one 1m file) | "splice" (FX_IDC multi-interval)
    fx_bars: Path | None
    # Perpetual funding settlements for the overseas leg, or None where the
    # leg is not a perpetual and pays none (an ADR). Deliberately has no
    # default: every pair must say which it is. Must come from the same venue
    # as ``overseas_bars`` -- a rate from one book against fills from another
    # is not a cost model, it is two half-models.
    funding_bars: Path | None

    # costs
    overseas_fee_model: str  # "ibkr_adr" | "bps"
    displacement_provenance: str
    # A price-tier schedule for the TW leg's tick and book, ascending by
    # floor. Empty (the default) means the date regimes decide alone, bit
    # for bit. When given, the tier holding each bar's own TW close decides
    # that bar's tick and displacement, and ``regimes`` must be a single
    # entry: two schedules deciding one bar is a question nobody has asked.
    price_tiers: tuple[PriceTier, ...] = ()
    taifex_fee_twd: float = 88.0  # per contract per side
    taifex_tax_rate: float = 2e-5  # round(price * multiplier * rate) per contract/side
    overseas_fee_bps: float = 5.0  # used when overseas_fee_model == "bps"

    # sessions
    weekend_force_close: bool = False
    halt_gap_hours: float = 24.0  # inter-session gap that counts as a halt
    # Which sessions may OPEN a position: "all", "day" (TAIFEX day session
    # only), or "night" (TAIFEX night session only) on the taifex_grid model;
    # "all", "rth" or "ovn" on us_rth_ovn. The us_rth window has no overlap
    # with either TAIFEX half, so it takes "all" only.
    entry_sessions: str = "all"
    # Which sessions may CLOSE a position: "all" (default -- exits fill at the
    # first open bar), or "night" (taifex_grid) / "rth" (us_rth_ovn).
    # Restricting exits requires the same or a narrower entry restriction, or
    # a position could open it cannot close.
    exit_sessions: str = "all"

    # TAIFEX clock: minute (Taipei, past midnight) the night session opens.
    # Stock futures open at 17:25; the index futures (TX, the US index
    # contracts) at 15:00. The day session (08:45-13:45) and the 05:00 close
    # are shared.
    night_start_minute: int = 17 * 60 + 25
    # Taipei timestamps of the first bar on a new front contract. Before each
    # the engine is flat: it closes at the last bar on which the old contract
    # actually printed, labelled "roll", and takes no entry from there to the
    # break -- so neither a calendar spread nor a stale forward-filled price
    # is ever booked as PnL. Empty = no rolls marked: every pair whose series
    # switches contract at expiry, where the two prices have converged.
    roll_breaks: tuple[str, ...] = ()
    # Taipei timestamps at which the overseas leg goes ex-dividend, or may: a
    # date the issuer only reserves is listed too. The venue takes the dividend
    # off the perp's price there and settles it as a special funding; the TW leg
    # does not move, so the spread changes base. How much is not written here:
    # the engine reads it from ``funding_bars`` (engine.ex_dividends). Empty =
    # none known, and a funding past ``ordinary_funding_cap`` is then refused.
    ex_events: tuple[str, ...] = ()
    # The venue's cap on an ordinary funding, as a fraction. None = not looked
    # up, and nothing is checked against it.
    ordinary_funding_cap: float | None = None

    # The overnight window (us_rth_ovn only). UMC's overnight session -- IBKR
    # exchange OVERNIGHT, 20:00-03:50 New York -- is the only ADR price while
    # TAIFEX's day session trades, so the us_rth_ovn model adds those minutes
    # to the RTH ones. Its book is quoted, not measured once: the ADR half of
    # the crossing cost on an overnight bar is that bar's own quoted
    # half-spread (from ``overseas_ovn_bidask``), and the futures half is half
    # a tick -- the same one-tick book the RTH displacement was measured on,
    # on a session with ~7x the volume. None everywhere else.
    overseas_ovn_bidask: Path | None = None

    # engine defaults
    max_entry_delay_minutes: float = 15.0
    capital_twd: float = 2_000_000.0
    leg_notional_twd: float = 1_000_000.0
    # Size every position at this many TW contracts instead of the number
    # leg_notional_twd buys at the fill price. None is notional sizing, the
    # engine as it was. The live system trades fixed lots: at one lot a
    # position's notional follows the price, where notional sizing changes
    # the lot count instead.
    tw_lots: int | None = None

    def contracts_at(self, tw_price: float) -> int:
        """TW contracts a position opened at ``tw_price`` holds."""
        if self.tw_lots is not None:
            return int(self.tw_lots)
        return int(round(self.leg_notional_twd / (self.multiplier * tw_price)))
    # A rolling window counts bars, not time; one spanning a hole wider than
    # the widest legitimate weekend (~3.2 days) averages across a market that
    # did not exist and must be invalidated, not traded.
    max_window_gap_days: float = 3.3

    def regime_at(self, ts: pd.Timestamp) -> Regime:
        """The regime in force at ``ts``. Schedules are short; linear scan."""
        current = self.regimes[0]
        for regime in self.regimes[1:]:
            if ts >= regime.effective_ts:
                current = regime
            else:
                break
        return current

    def tick_value_twd(self, ts: pd.Timestamp) -> float:
        regime = self.regime_at(ts)
        return regime.tick_size_twd * self.multiplier

    def tier_at(self, price: float) -> PriceTier:
        """The price tier holding ``price``; the schedule must reach it."""
        current = None
        for tier in self.price_tiers:
            if price >= tier.price_floor:
                current = tier
            else:
                break
        if current is None:
            raise RuntimeError(
                f"{self.name}: price {price} is below the lowest tier floor"
            )
        return current

    def tick_size_at(self, ts: pd.Timestamp, price: float) -> float:
        """The tick in force at ``ts`` for a TW leg trading at ``price``:
        by tier where the pair has a price schedule, by date otherwise."""
        if self.price_tiers:
            return self.tier_at(price).tick_size_twd
        return self.regime_at(ts).tick_size_twd


# ccf_umc's measured book, 0.2317 spread units at 121.50, is 0.2815 TWD per
# share: the CCF half-tick (0.25) plus what is left, the ADR's half-cent
# (0.005 USD x ~31.5 TWD / 5 shares). That remainder is the part of the
# book that does not change when CCF's tick does.
CCF_ADR_HALF_CENT_TWD = 0.2317 * 121.50 / 100 - 0.25


def _ccf_tier(
    floor: float, tick: float, ref_price: float, displacement: float | None = None
) -> PriceTier:
    """A CCF tier whose half-width is the half-tick plus the ADR's half-cent,
    at ``ref_price``, unless a measured ``displacement`` is given."""
    if displacement is None:
        displacement = (tick / 2 + CCF_ADR_HALF_CENT_TWD) / ref_price * 100
    return PriceTier(floor, tick, displacement, ref_price)


PAIRS: dict[str, PairSpec] = {
    # TAIFEX CCF (UMC stock futures, 2,000 shares) vs NYSE:UMC ADR (1 ADR = 5
    # shares). Tradable only inside NYSE RTH, both legs halt together at the
    # weekend, so no weekend rule.
    #
    # The tick follows TAIFEX's own schedule, which for single stock futures
    # steps by PRICE, not by date: CCF printed on a 0.1 TWD grid from January
    # to 2026-05-13 (price 50-100), on 0.5 from then, and on 0.1 again from
    # 2026-11-05. Until 2026-11-21 this pair carried the 0.5-tier book for
    # every bar -- right above 100, about three times too wide below it (study
    # ccf-low-price, registered there as ccf_umc_tiered; adopted here on the
    # user's decision). The >= 100 tier IS the measured book, verbatim, so no
    # bar above 100 moves; every other tier is the same rule at its own tick,
    # half-tick plus the ADR's half-cent -- derived, not measured, though the
    # 0.1 tier's book was checked on time & sales in that study (Roll
    # half-spread 0.13-0.23 ticks, 90-94% of non-zero trade-to-trade changes
    # one tick, in the RTH window).
    "ccf_umc": PairSpec(
        name="ccf_umc",
        session_model="us_rth",
        share_ratio=ADR_SHARE_RATIO,
        multiplier=2000,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.5,
                displacement=0.2317,
                displacement_ref_price=121.50,
            ),
        ),
        price_tiers=(
            _ccf_tier(10.0, 0.05, 45.0),
            _ccf_tier(50.0, 0.1, 60.0),
            _ccf_tier(100.0, 0.5, 121.50, displacement=0.2317),
            _ccf_tier(500.0, 1.0, 600.0),
            _ccf_tier(1000.0, 5.0, 1200.0),
        ),
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.UMC_1M,
        fx_mode="splice",
        fx_bars=None,
        funding_bars=None,  # an NYSE ADR pays no funding
        overseas_fee_model="ibkr_adr",
        displacement_provenance=(
            "the >= 100 TWD tier is the measured book (2,618 live CCF quote "
            "bars at 121.50; validated three independent ways against live "
            "fills to ~1%); every other tier is that book's rule at its own "
            "tick -- half-tick plus the ADR's half-cent -- derived, not measured"
        ),
        weekend_force_close=False,
    ),
    # TAIFEX QFF (TSMC stock futures, 100 shares) vs OKX TSM-USDT perpetual
    # (1 unit = 5 shares). Runs on the TAIFEX clock; the perp trades 24/7, so
    # the last session before any halt longer than halt_gap_hours is
    # close-only and force-closes at its end.
    "qff_tsm": PairSpec(
        name="qff_tsm",
        session_model="taifex_grid",
        share_ratio=ADR_SHARE_RATIO,
        multiplier=100,
        regimes=(
            # TAIFEX cut QFF's tick from 5 TWD to 1 TWD on 2026-07-05, which
            # cut the crossing cost -- and the noise floor -- by four fifths.
            Regime(
                effective="2000-01-01",
                tick_size_twd=5.0,
                displacement=0.1589,
                displacement_ref_price=2390.0,
            ),
            Regime(
                effective="2026-07-05",
                tick_size_twd=1.0,
                displacement=0.0755,
                displacement_ref_price=2390.0,
            ),
        ),
        tw_bars=paths.QFF1_1M,
        overseas_bars=paths.OKX_TSMUSDTP_1M,
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.OKX_TSMUSDTP_FUNDING,
        overseas_fee_model="bps",
        displacement_provenance=(
            "INHERITED, NOT OBSERVED: measured on Binance's TSM-USDT book, but "
            "the data leg is now OKX, which is thinner -- costs are probably "
            "understated until re-measured on OKX"
        ),
        weekend_force_close=True,
    ),
    # qff_tsm against Binance's TSM-USDT perpetual instead of OKX's. Everything
    # but the overseas leg is qff_tsm's, so a difference between the two runs is
    # a venue difference and nothing else. Two independent studies reached for
    # this same pair for two different reasons, which is why it lives here once
    # rather than twice on two branches:
    #
    #   * the sigma study needed it to rule out a venue artifact -- does the
    #     deviation estimator's gain survive on another exchange's bars?
    #   * the funding study needed it because OKX's endpoint serves only about
    #     three months of settlements while Binance reaches back to listing, so
    #     only Binance can supply a leg whose bars and whose funding are the
    #     same book.
    #
    # Two things to know before comparing its numbers with qff_tsm's. The sample
    # is shorter: Binance listed TSM on 2026-04-03 against OKX's 2026-03-11, so
    # roughly a month of the QFF history has no Binance leg. And its
    # displacement is the OBSERVED one -- the schedule below was measured on
    # Binance's own book, which is where qff_tsm inherited it from, so the
    # crossing cost is right here and understated there. A gap between the two
    # pairs is therefore never purely a venue or funding difference, and a
    # report comparing them has to say so.
    "qff_tsm_binance": PairSpec(
        name="qff_tsm_binance",
        session_model="taifex_grid",
        share_ratio=ADR_SHARE_RATIO,
        multiplier=100,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=5.0,
                displacement=0.1589,
                displacement_ref_price=2390.0,
            ),
            Regime(
                effective="2026-07-05",
                tick_size_twd=1.0,
                displacement=0.0755,
                displacement_ref_price=2390.0,
            ),
        ),
        tw_bars=paths.QFF1_1M,
        overseas_bars=paths.BINANCE_TSMUSDTP_1M,
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.BINANCE_TSMUSDTP_FUNDING,
        overseas_fee_model="bps",
        displacement_provenance=(
            "OBSERVED on this venue: the schedule was measured on Binance's "
            "TSM-USDT book, which is the leg traded here. qff_tsm carries the "
            "same numbers against OKX, where they are inherited and thin"
        ),
        weekend_force_close=True,
    ),
    # TAIFEX TMF (micro TAIEX futures, 10 TWD a point) vs Binance's EWTUSDT
    # perpetual (iShares MSCI Taiwan, a TradFi perp listed 2026-06-01). Study
    # pair of docs/tmf_ewtperp_plan.md. share_ratio is a units constant, not a
    # share count: perp x USDT/TWD runs at 0.072-0.075 of the TMF price
    # (median 0.074, 2026-06..11), so fair stays within a few percent of TMF
    # and one spread unit stays ~1% of notional. The shared TAIFEX clock is
    # the stock-futures one, so TMF's 15:00-17:24 night minutes are not used.
    "tmf_ewtperp": PairSpec(
        name="tmf_ewtperp",
        session_model="taifex_grid",
        share_ratio=0.074,
        multiplier=10,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=1.0,
                displacement=0.1213,
                displacement_ref_price=39363.0,
            ),
        ),
        tw_bars=paths.TAIFEX / "tmf1_1m_ticks2026.csv",
        overseas_bars=paths.BARS / "binance" / "ewtusdtp_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "binance_ewtusdtp.csv",
        # The live system's list (Project Lux, trading_calendar.us_leg_ex_dates),
        # from the issuer's distribution schedule. The mid-December dates are the
        # yearly distribution; the 12-30s are only reserved for an extra one.
        ex_events=(
            "2026-12-15 09:00",
            "2026-12-30 09:00",
            "2027-12-14 09:00",
            "2027-12-30 09:00",
        ),
        ordinary_funding_cap=0.02,
        overseas_fee_model="bps",
        overseas_fee_bps=5.0,
        taifex_fee_twd=20.0,
        displacement_provenance=(
            "OBSERVED ONCE, ON A WEEKEND: Binance EWTUSDT book walked for $13.5k "
            "(one TMF) on Saturday 2026-11-28, 12.0 bps to mid (buy 13.3, sell "
            "10.8), plus half a TMF tick; Binance's archive has no best-bid/ask "
            "history for this symbol, so weekday books are unmeasured"
        ),
        weekend_force_close=True,
        capital_twd=900_000.0,
        leg_notional_twd=450_000.0,
    ),
}

# tmf_ewtperp on the other venues whose $14k book walk (Saturday 2026-11-28,
# median of 3) was under 25 bps and that serve more than a few days of 1m
# history (docs/ewtperp_venues_plan.md). Everything but the perp bars, its
# funding, its displacement and its fee is tmf_ewtperp's. The bar files are
# completed to every minute (a minute a venue omits is its last close with
# volume 0) and their opens are the previous close on all three venues, so
# only the +1/+5 minute close-based fills of the venue study are meaningful.
# Funding files cover only what each venue serves (about the last month).
_VENUES = {
    # venue: (snapshot $14k slip bps, taker fee bps, fee provenance)
    "bitget": (15.72, 6.0, "listed takerFeeRate 0.0006"),
    "deepcoin": (10.72, 5.0, "ASSUMED 5 bps; ccxt lists 15 bps"),
    "mexc": (5.81, 2.0, "listed takerFeeRate 0.0002"),
}
for _venue, (_slip, _fee, _fee_note) in _VENUES.items():
    PAIRS[f"tmf_ewtperp_{_venue}"] = PairSpec(
        name=f"tmf_ewtperp_{_venue}",
        session_model="taifex_grid",
        share_ratio=0.074,
        multiplier=10,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=1.0,
                displacement=round((_slip + 0.127) / 100, 4),
                displacement_ref_price=39363.0,
            ),
        ),
        tw_bars=paths.TAIFEX / "tmf1_1m_ticks2026.csv",
        overseas_bars=paths.BARS / "ewtperp" / f"{_venue}_1m_filled.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "ewtperp" / f"{_venue}.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=_fee,
        taifex_fee_twd=20.0,
        displacement_provenance=(
            f"OBSERVED ONCE, ON A WEEKEND: {_venue} book walked for $14k, {_slip} bps "
            f"to mid (median of 3, Saturday 2026-11-28), plus half a TMF tick; fee {_fee_note}"
        ),
        weekend_force_close=True,
        capital_twd=900_000.0,
        leg_notional_twd=450_000.0,
    )


# ccf_umc plus the overnight window: the same RTH minutes, and TAIFEX's day
# session (08:45-13:45) wherever UMC's overnight session is open beside it.
# DERIVED from ccf_umc, not registered beside it: contract terms, the tick
# schedule, the measured RTH book, fees and the weekend policy are that
# entry's by construction, so a difference between the two runs is the
# overnight window and nothing else -- and a change to ccf_umc cannot leave
# this pair behind. (The study branches registered it as a separate copy; it
# missed the price tiers and costed every bar below 100 TWD on the 0.5 tick.)
PAIRS["ccf_umc_ovn"] = replace(
    PAIRS["ccf_umc"],
    name="ccf_umc_ovn",
    session_model="us_rth_ovn",
    overseas_ovn_bidask=paths.UMC_OVN_BIDASK_1M,
    displacement_provenance=(
        "RTH: ccf_umc's book, tier by tier. Overnight: half a CCF tick (the "
        "tier of the fill's own price) plus each bar's quoted UMC half-spread "
        "on IBKR OVERNIGHT"
    ),
)


def get_pair(name: str) -> PairSpec:
    try:
        return PAIRS[name]
    except KeyError:
        raise SystemExit(
            f"Unknown pair {name!r}. Available: {', '.join(sorted(PAIRS))}"
        ) from None
