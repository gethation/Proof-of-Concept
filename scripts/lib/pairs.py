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

from dataclasses import dataclass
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


# TAIFEX single stock futures tick by price, the underlying's TWSE schedule:
# (floor, tick). Checked on OZF's bars: 99.7% of prints in 100-500 sit on the
# 0.5 grid and 51% on the 1.0 grid, 99.9% of prints above 500 on the 1.0 grid.
TAIFEX_STOCK_TICKS = (
    (0.0, 0.01),
    (10.0, 0.05),
    (50.0, 0.1),
    (100.0, 0.5),
    (500.0, 1.0),
    (1000.0, 5.0),
)


def _half_tick_tiers() -> tuple[PriceTier, ...]:
    """The tick schedule with each tier's book set to the futures half-tick
    alone (ref price 1.0, so the resolved width is half a tick over the bar's
    price). On us_ovn every bar's width is resolved as that half-tick plus the
    bar's own quoted ADR half-spread, so this is the futures share of it."""
    return tuple(PriceTier(floor, tick, 100.0 * tick / 2, 1.0) for floor, tick in TAIFEX_STOCK_TICKS)


def _ovn_pair(
    name: str,
    *,
    multiplier: int,
    share_ratio: float,
    tw_bars: Path,
    symbol: str,
    taifex_fee_twd: float = 88.0,
) -> PairSpec:
    """A TAIFEX stock future against its ADR on IBKR OVERNIGHT, window only.

    These futures trade no night session, so the overnight window -- TAIFEX's
    day session while the ADR's overnight venue is open -- is the only time
    both legs trade. The ADR price is the quote mid and every fill pays half
    the bar's quoted ADR spread plus half the futures tick at the bar's
    price. The ADR trades through the futures' daily halt (US RTH), so a
    position carried to the next window is an unhedged ADR leg for those
    hours; the engine's session_flat is the version that never carries it.
    """
    return PairSpec(
        name=name,
        session_model="us_ovn",
        share_ratio=share_ratio,
        multiplier=multiplier,
        # one date regime, required beside a price schedule; the tiers decide
        regimes=(Regime("2000-01-01", 0.5, 25.0, 1.0),),
        price_tiers=_half_tick_tiers(),
        tw_bars=tw_bars,
        overseas_bars=paths.ibkr_overnight(symbol, "trades"),
        fx_mode="splice",
        fx_bars=None,
        funding_bars=None,  # an ADR pays no funding
        overseas_fee_model="ibkr_adr",
        displacement_provenance=(
            f"per bar: half the TAIFEX tick at the bar's price plus {symbol}'s "
            "quoted half-spread on IBKR OVERNIGHT (time-averaged 1m BID_ASK); "
            "the futures book is assumed one tick wide, not measured"
        ),
        taifex_fee_twd=taifex_fee_twd,
        weekend_force_close=False,
        overseas_ovn_bidask=paths.ibkr_overnight(symbol, "bidask"),
    )


PAIRS: dict[str, PairSpec] = {
    # TAIFEX CCF (UMC stock futures, 2,000 shares) vs NYSE:UMC ADR (1 ADR = 5
    # shares). Tradable only inside NYSE RTH, both legs halt together at the
    # weekend, so no weekend rule.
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
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.UMC_1M,
        fx_mode="splice",
        fx_bars=None,
        funding_bars=None,  # an NYSE ADR pays no funding
        overseas_fee_model="ibkr_adr",
        displacement_provenance=(
            "measured from 2,618 live CCF quote bars at ref price 121.50; "
            "validated three independent ways against live fills to ~1%"
        ),
        weekend_force_close=False,
    ),
    # ccf_umc plus the overnight window: the same RTH minutes, and TAIFEX's
    # day session (08:45-13:45) wherever UMC's overnight session is open
    # beside it. Everything RTH is ccf_umc's verbatim -- same bars, same
    # measured displacement -- so a difference between the two runs is the
    # overnight window and nothing else.
    "ccf_umc_ovn": PairSpec(
        name="ccf_umc_ovn",
        session_model="us_rth_ovn",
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
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.UMC_1M,
        fx_mode="splice",
        fx_bars=None,
        funding_bars=None,
        overseas_fee_model="ibkr_adr",
        displacement_provenance=(
            "RTH: ccf_umc's measured 0.2317 at 121.50. Overnight: half a CCF "
            "tick plus each bar's quoted UMC half-spread on IBKR OVERNIGHT"
        ),
        weekend_force_close=False,
        overseas_ovn_bidask=paths.UMC_OVN_BIDASK_1M,
    ),
    # ccf_umc under the tick schedule TAIFEX actually applies. Single stock
    # futures inherit the underlying's tick, which steps by price: CCF printed
    # on a 0.1 TWD grid from January to 2026-05-13 (price 50-100) and on 0.5
    # since. ccf_umc above carries the 0.5-tier book for every bar -- right
    # above 100, three times too wide below it. Here the >= 100 tier IS the
    # measured book, verbatim, and every other tier is the same rule at its
    # own tick: half-tick plus the ADR's half-cent -- derived, not measured,
    # though the 0.1 tier's book was checked on time & sales in study
    # ccf-low-price (Roll half-spread 0.13-0.23 ticks, 90-94% of non-zero
    # trade-to-trade changes one tick, in the RTH window). A separate pair,
    # so ccf_umc's tracked run does not move until the schedule is adopted
    # on purpose.
    "ccf_umc_tiered": PairSpec(
        name="ccf_umc_tiered",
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
        funding_bars=None,
        overseas_fee_model="ibkr_adr",
        displacement_provenance=(
            "the >= 100 TWD tier is ccf_umc's measured book (2,618 live CCF "
            "quote bars at 121.50); every other tier is that book's rule at "
            "its own tick -- half-tick plus the ADR's half-cent -- derived, "
            "not measured"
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
    # Three TAIFEX stock futures with no night session, against their ADRs'
    # overnight quotes (study adr-overnight). ADS ratios from the depositary
    # terms, checked against the data: ASX 1 ADS = 2 shares of 3711, CHT 1 =
    # 10 of 2412, IMOS 1 = 20 of 8150.
    "ozf_asx": _ovn_pair(
        "ozf_asx", multiplier=2000, share_ratio=2.0, tw_bars=paths.OZF1_1M, symbol="ASX"
    ),
    # ASE's mini future (100 shares) against the same ADR quotes: the same
    # spread series at a twentieth of the contract.
    "vpf_asx": _ovn_pair(
        "vpf_asx", multiplier=100, share_ratio=2.0, tw_bars=paths.VPF1_1M, symbol="ASX"
    ),
    "dlf_cht": _ovn_pair(
        "dlf_cht", multiplier=2000, share_ratio=10.0, tw_bars=paths.DLF1_1M, symbol="CHT"
    ),
    "quf_imos": _ovn_pair(
        "quf_imos", multiplier=2000, share_ratio=20.0, tw_bars=paths.QUF1_1M, symbol="IMOS"
    ),
}


def get_pair(name: str) -> PairSpec:
    try:
        return PAIRS[name]
    except KeyError:
        raise SystemExit(
            f"Unknown pair {name!r}. Available: {', '.join(sorted(PAIRS))}"
        ) from None
