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
    session_model: str  # "taifex_grid" | "us_rth"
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
    # (Ported 2026-11-22 from main's uncommitted ccf-low-price adoption.)
    price_tiers: tuple[PriceTier, ...] = ()
    taifex_fee_twd: float = 88.0  # per contract per side
    taifex_tax_rate: float = 2e-5  # round(price * multiplier * rate) per contract/side
    overseas_fee_bps: float = 5.0  # used when overseas_fee_model == "bps"

    # sessions
    weekend_force_close: bool = False
    halt_gap_hours: float = 24.0  # inter-session gap that counts as a halt
    # Which sessions may OPEN a position: "all", "day" (TAIFEX day session
    # only), or "night" (TAIFEX night session only). Only meaningful on the
    # taifex_grid model -- the us_rth window has no overlap with either.
    entry_sessions: str = "all"
    # Which sessions may CLOSE a position: "all" (default -- exits fill at the
    # first open bar), or "night". Restricting exits requires the same or a
    # narrower entry restriction, or a position could open it cannot close.
    exit_sessions: str = "all"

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
# book that does not change when CCF's tick does. (Ported from main's
# uncommitted ccf-low-price adoption, 2026-11-22.)
CCF_ADR_HALF_CENT_TWD = 0.2317 * 121.50 / 100 - 0.25


def _ccf_tier(
    floor: float, tick: float, ref_price: float, displacement: float | None = None
) -> PriceTier:
    """A CCF tier whose half-width is the half-tick plus the ADR's half-cent,
    at ``ref_price``, unless a measured ``displacement`` is given."""
    if displacement is None:
        displacement = (tick / 2 + CCF_ADR_HALF_CENT_TWD) / ref_price * 100
    return PriceTier(floor, tick, displacement, ref_price)


CCF_TIERS = (
    _ccf_tier(10.0, 0.05, 45.0),
    _ccf_tier(50.0, 0.1, 60.0),
    _ccf_tier(100.0, 0.5, 121.50, displacement=0.2317),
    _ccf_tier(500.0, 1.0, 600.0),
    _ccf_tier(1000.0, 5.0, 1200.0),
)

# ADR-linked UMC perps (1 unit = 1 ADR = 5 shares) as ccf_umc's overseas leg,
# 2026-11-22. A tier's half-width is CCF's half-tick plus the perp's half
# book-crossing in bps (fee charged separately), at the tier's ref price.
UMC_ADR_PERP_HALF_BPS = 10.0  # optimistic: ~half the quoted spread seen in trades, no walk


def _perp_tiers(half_bps: float) -> tuple[PriceTier, ...]:
    def tier(floor: float, tick: float, ref: float) -> PriceTier:
        return PriceTier(floor, tick, tick / 2 / ref * 100 + half_bps / 100, ref)
    return (tier(10.0, 0.05, 45.0), tier(50.0, 0.1, 92.0), tier(100.0, 0.5, 115.0),
            tier(500.0, 1.0, 600.0), tier(1000.0, 5.0, 1200.0))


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
        price_tiers=CCF_TIERS,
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
    # TAIFEX CCF against the perps that track 2303.TW itself (1 unit = 1 share,
    # no ADR premium), built by scripts/research/umc_perp_bars.py. Research
    # pairs on branch umc-perp: the perps listed 2026-09-24 (mexc) and 10-14
    # (bitget), so the sample is weeks long. Runs on the TAIFEX clock with the
    # weekend rule, like qff_tsm: the perp trades through every TAIFEX halt.
    #
    # Displacement = CCF's half tick plus the perp's half book-crossing at one
    # leg (1M TWD), in spread units at the sample's median CCF price 139.5:
    # 0.25 / 139.5 = 0.179, plus 0.230 (mexc) or 0.202 (mexc+bitget merged),
    # the TAIFEX-clock-weighted median of 3-minute book snapshots 10-26..10-30
    # (day session 36.9 / 34.3 bps, night 17.0 / 14.2). The engine rescales the
    # whole number by ref/price, which is right for the tick and only roughly
    # right for the perp's part.
    # CCF against the ADR-linked UMC perps (OKX listed 11-02, Bybit 10-09).
    # Taifex clock with the weekend rule, like every perp pair; displacement
    # by CCF price tier, at the optimistic UMC_ADR_PERP_HALF_BPS book.
    "ccf_umcadr_okx": PairSpec(
        name="ccf_umcadr_okx",
        session_model="taifex_grid",
        share_ratio=ADR_SHARE_RATIO,
        multiplier=2000,
        regimes=(Regime("2000-01-01", 0.5, 0.2317, 121.50),),
        price_tiers=_perp_tiers(UMC_ADR_PERP_HALF_BPS),
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.BARS / "umc_perp" / "okx_umc_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "okx_umc.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=5.0,
        displacement_provenance=(
            "ASSUMED, OPTIMISTIC: CCF half tick plus 10 bps for the perp, about "
            "half its quoted spread from trade bounces (11-03..11-20); larger "
            "orders walked 15-50 bps outside US RTH"
        ),
        weekend_force_close=True,
    ),
    "ccf_umcadr_bybit": PairSpec(
        name="ccf_umcadr_bybit",
        session_model="taifex_grid",
        share_ratio=ADR_SHARE_RATIO,
        multiplier=2000,
        regimes=(Regime("2000-01-01", 0.5, 0.2317, 121.50),),
        price_tiers=_perp_tiers(UMC_ADR_PERP_HALF_BPS),
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.BARS / "umc_perp" / "bybit_umc_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "bybit_umc.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=5.5,
        displacement_provenance=(
            "ASSUMED, OPTIMISTIC: CCF half tick plus 10 bps for the perp; the "
            "10-26 snapshots had Bybit at ~200 bps/side for $7.5k"
        ),
        weekend_force_close=True,
    ),
    "ccf_umcperp_mexc": PairSpec(
        name="ccf_umcperp_mexc",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=2000,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.5,
                displacement=0.409,
                displacement_ref_price=139.5,
            ),
        ),
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.BARS / "umc_perp" / "mexc_umcstock_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "mexc_umcstock.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=2.0,
        displacement_provenance=(
            "OBSERVED, THIN: CCF half tick plus mexc's half crossing at 1M TWD, "
            "median of 3-minute snapshots over 4 nights and 3 day sessions "
            "(10-26..10-30); day sessions cost twice the nights"
        ),
        weekend_force_close=True,
    ),
    # The same with mexc's and bitget's prints as one leg: each minute's bar is
    # their volume-weighted price, and the book is the two merged. Funding is
    # mexc's, so this leg's funding comes from a different book than half its
    # fills -- charge it (--funding) knowing that.
    "ccf_umcperp": PairSpec(
        name="ccf_umcperp",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=2000,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.5,
                displacement=0.381,
                displacement_ref_price=139.5,
            ),
        ),
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.BARS / "umc_perp" / "tw_umc_composite_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "mexc_umcstock.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=2.0,
        displacement_provenance=(
            "OBSERVED, THIN: CCF half tick plus the merged mexc+bitget book's half "
            "crossing at 1M TWD, median of 3-minute snapshots over 4 nights and 3 "
            "day sessions (10-26..10-30); fee is mexc's 2 bps"
        ),
        weekend_force_close=True,
    ),
    # bitget's TWUMCUSDT alone, from its first bar (10-19). Half crossing 0.276
    # (day 48.4 bps, night 18.6), taker fee 6 bps. It prints in only ~20% of
    # minutes, so most bars carry the last trade forward: the leg's price and
    # fills are stale wherever it did not trade.
    "ccf_umcperp_bitget": PairSpec(
        name="ccf_umcperp_bitget",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=2000,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.5,
                displacement=0.455,
                displacement_ref_price=139.5,
            ),
        ),
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.BARS / "umc_perp" / "bitget_twumc_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "bitget_twumc.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=6.0,
        displacement_provenance=(
            "OBSERVED, THIN: CCF half tick plus bitget's half crossing at 1M TWD, "
            "median of 3-minute snapshots over 4 nights and 3 day sessions "
            "(10-26..10-30); the leg trades in ~20% of minutes"
        ),
        weekend_force_close=True,
    ),
    # QFF against bitget's TWTSMUSDT, the one TSMC perp that tracks 2330.TW
    # (1 unit = 1 share; bitget's TSMUSDT is the ADR). Bars from 10-19, so the
    # whole sample is after QFF's 1-TWD tick. Displacement at 2247 = QFF half
    # tick 0.5/2247 = 0.022 plus the perp's half crossing at one leg (4 QFF =
    # 400 shares) 0.228, from ONE book snapshot (11-05 16:12, both TAIFEX
    # sessions closed). The leg trades in ~14% of minutes.
    "qff_twtsm_bitget": PairSpec(
        name="qff_twtsm_bitget",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=100,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=1.0,
                displacement=0.250,
                displacement_ref_price=2247.0,
            ),
        ),
        tw_bars=paths.QFF1_1M,
        overseas_bars=paths.BARS / "umc_perp" / "bitget_twtsm_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "bitget_twtsm.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=6.0,
        displacement_provenance=(
            "OBSERVED ONCE: QFF half tick plus bitget TWTSM's half crossing at "
            "400 shares from a single book snapshot (11-05 16:12) taken while "
            "TAIFEX was closed; the leg trades in ~14% of minutes"
        ),
        weekend_force_close=True,
    ),
    # OZF (ASE 3711, 2,000 shares) against bitget's TWASXUSDT, the ASE perp
    # that tracks 3711.TW (every "ASXUSDT" elsewhere is the ADR). OZF trades no
    # night session, so the TAIFEX grid holds day sessions only and a position
    # rides the night unobserved. Displacement at 698 = OZF half tick
    # 0.5/698 = 0.072 plus the perp's day-session half crossing at one OZF
    # lot, 0.412 (median of 100 three-minute snapshots on ONE day, 10-29; the
    # night book was 0.251). Bars from 10-19; the leg trades in ~26% of minutes.
    "ozf_twasx_bitget": PairSpec(
        name="ozf_twasx_bitget",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=2000,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=1.0,
                displacement=0.484,
                displacement_ref_price=698.0,
            ),
        ),
        tw_bars=paths.TAIFEX / "ozf1_1m.csv",
        overseas_bars=paths.BARS / "umc_perp" / "bitget_twasx_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "bitget_twasx.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=6.0,
        displacement_provenance=(
            "OBSERVED, ONE DAY: OZF half tick plus bitget TWASX's day-session half "
            "crossing at one OZF lot, median of 100 three-minute snapshots on "
            "10-29; the leg trades in ~26% of minutes"
        ),
        weekend_force_close=True,
    ),
    # The same against VPF, ASE's 100-share mini future, at ONE lot: the leg
    # is sized at 70k TWD (one lot from ~350 to ~1,050 TWD) and capital is the
    # two legs. Displacement at 698 = VPF half tick 0.072 plus the perp's
    # day-session half crossing at 100 shares, 0.257 (10-29 snapshots). The
    # 88-TWD fee per lot is 12.6 bps a side at 698 and 16.7 at 527.
    "vpf_twasx_bitget": PairSpec(
        name="vpf_twasx_bitget",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=100,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=1.0,
                displacement=0.329,
                displacement_ref_price=698.0,
            ),
        ),
        tw_bars=paths.TAIFEX / "vpf1_1m.csv",
        overseas_bars=paths.BARS / "umc_perp" / "bitget_twasx_1m.csv",
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / "bitget_twasx.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=6.0,
        displacement_provenance=(
            "OBSERVED, ONE DAY: VPF half tick plus bitget TWASX's day-session half "
            "crossing at 100 shares, median of 100 three-minute snapshots on 10-29"
        ),
        weekend_force_close=True,
        capital_twd=140_000.0,
        leg_notional_twd=70_000.0,
    ),
}


# CCF at ONE lot against each Taiwan-linked UMC perp, 2026-11-22: gate's
# TWUMC_USDT (listed 11-05) next to mexc and bitget on the same cost rule,
# so the venues differ only in their prints and their fee. CCF is under 100
# TWD from 11-05 (tick 0.1), so the displacement goes by CCF price tier: the
# half tick plus an ASSUMED perp half crossing (UMC_TW_PERP_HALF_BPS). Gate's
# weekday book has never been sampled; mexc and bitget measured 17-48 bps at
# 1M TWD (10-26..10-30), and one lot is a fifth of that size. The leg is sized
# so every trade is one CCF contract between ~60 and ~135 TWD.
UMC_TW_PERP_HALF_BPS = 25.0


def _ccf_tw_perp_lot(name: str, bars: str, funding: str, fee_bps: float, note: str) -> PairSpec:
    return PairSpec(
        name=name,
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=2000,
        regimes=(Regime("2000-01-01", 0.5, 0.2317, 121.50),),
        price_tiers=_perp_tiers(UMC_TW_PERP_HALF_BPS),
        tw_bars=paths.CCF1_1M,
        overseas_bars=paths.BARS / "umc_perp" / bars,
        fx_mode="bars",
        fx_bars=paths.USDTTWD_1M,
        funding_bars=paths.FUNDING / funding,
        overseas_fee_model="bps",
        overseas_fee_bps=fee_bps,
        displacement_provenance=(
            f"ASSUMED: CCF half tick by price tier plus {UMC_TW_PERP_HALF_BPS:g} bps for the "
            f"perp's half crossing at one CCF lot; {note}"
        ),
        weekend_force_close=True,
        capital_twd=360_000.0,
        leg_notional_twd=180_000.0,
    )


PAIRS.update({
    "ccf_umcperp_gate": _ccf_tw_perp_lot(
        "ccf_umcperp_gate", "gate_twumc_1m.csv", "gate_twumc.csv", 7.5,
        "gate's weekday book unmeasured; bars rebuilt from its trades, ~2% of minutes traded"),
    "ccf_umcperp_mexc_lot": _ccf_tw_perp_lot(
        "ccf_umcperp_mexc_lot", "mexc_umcstock_1m.csv", "mexc_umcstock.csv", 2.0,
        "mexc measured 17.0 night / 36.8 day at 1M TWD"),
    "ccf_umcperp_bitget_lot": _ccf_tw_perp_lot(
        "ccf_umcperp_bitget_lot", "bitget_twumc_1m.csv", "bitget_twumc.csv", 6.0,
        "bitget measured 18.4 night / 48.3 day at 1M TWD"),
})


def get_pair(name: str) -> PairSpec:
    try:
        return PAIRS[name]
    except KeyError:
        raise SystemExit(
            f"Unknown pair {name!r}. Available: {', '.join(sorted(PAIRS))}"
        ) from None
