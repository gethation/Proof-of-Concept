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

    # TAIFEX clock: minute (Taipei, past midnight) the night session opens.
    # Stock futures open at 17:25; the US index futures (UNF/SPF/UDF/SXF) at
    # 15:00. The day session (08:45-13:45) and the 05:00 close are shared.
    night_start_minute: int = 17 * 60 + 25
    # Taipei timestamps of the first bar on a new front contract. The bar
    # before each is force-closed (labelled a halt), so no position carries a
    # calendar spread across a roll as if it were profit. Empty = no rolls
    # marked, which is every pair before the US index futures.
    roll_breaks: tuple[str, ...] = ()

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
    # TAIFEX's US index futures against Binance's TradFi ETF perps (listed
    # 2026-04-06, 24/7), branch us-index-perp. UNF = Nasdaq-100 x TWD 50, tick
    # 1 point; SPF = S&P 500 x TWD 200, tick 0.25 point. Both trade day
    # 08:45-13:45 and night 15:00-05:00, so the clock's night opens at 15:00.
    #
    # The overseas leg is the perp multiplied into index points with FX fixed
    # at 1 (scripts/research/us_index_perp_bars.py): both legs reference a USD
    # index, so USD/TWD has no place in the spread. k steps at each quarterly
    # roll by the calendar ratio measured before the roll; roll_breaks force a
    # close on the old contract so the calendar spread is never booked as PnL.
    #
    # One contract per leg at every price in the sample (leg 1M rounds to 1 lot
    # from ~13k to ~40k UNF, ~3.3k to ~10k SPF). Capital = the two legs' gross
    # notional, ~1.5M each, so returns are on unlevered money.
    #
    # Displacement = futures half tick + the perp's half crossing at one lot:
    # UNF 0.5 / 29,339 = 0.0017, SPF 0.125 / 7,528 = 0.0017, plus 0.005 for the
    # perp, five times the 0.1 bps measured on Binance's book during US RTH
    # (11-17 01:25, inside spread 0.13-0.15 bps, $45-48k walked) because no
    # off-hours book was sampled. The futures book is assumed one tick wide:
    # no UNF/SPF quotes are on hand. Taker fee 5 bps; TAIFEX fee 88 TWD/lot is
    # carried over from the stock futures.
    "unf_qqq_binance": PairSpec(
        name="unf_qqq_binance",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=50,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=1.0,
                displacement=0.0067,
                displacement_ref_price=29339.0,
            ),
        ),
        tw_bars=paths.TAIFEX / "unf1_1m.csv",
        overseas_bars=paths.BARS / "us_index_perp" / "unf_qqq_leg_1m.csv",
        fx_mode="bars",
        fx_bars=paths.BARS / "us_index_perp" / "fx_one_1m.csv",
        funding_bars=paths.FUNDING / "binance_qqqusdtp.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=5.0,
        displacement_provenance=(
            "ASSUMED FUTURES SIDE: UNF book taken as one tick wide (no quotes); "
            "perp half crossing 0.5 bps = 5x one RTH snapshot of Binance QQQ"
        ),
        weekend_force_close=True,
        night_start_minute=15 * 60,
        roll_breaks=("2026-06-18 15:00", "2026-09-18 15:11"),
        capital_twd=3_000_000.0,
        leg_notional_twd=1_000_000.0,
    ),
    "spf_spy_binance": PairSpec(
        name="spf_spy_binance",
        session_model="taifex_grid",
        share_ratio=1.0,
        multiplier=200,
        regimes=(
            Regime(
                effective="2000-01-01",
                tick_size_twd=0.25,
                displacement=0.0067,
                displacement_ref_price=7528.0,
            ),
        ),
        tw_bars=paths.TAIFEX / "spf1_1m.csv",
        overseas_bars=paths.BARS / "us_index_perp" / "spf_spy_leg_1m.csv",
        fx_mode="bars",
        fx_bars=paths.BARS / "us_index_perp" / "fx_one_1m.csv",
        funding_bars=paths.FUNDING / "binance_spyusdtp.csv",
        overseas_fee_model="bps",
        overseas_fee_bps=5.0,
        displacement_provenance=(
            "ASSUMED FUTURES SIDE: SPF book taken as one tick wide (no quotes, "
            "~7 printing minutes a day); perp half crossing 0.5 bps = 5x one RTH "
            "snapshot of Binance SPY"
        ),
        weekend_force_close=True,
        night_start_minute=15 * 60,
        roll_breaks=("2026-06-18 15:31", "2026-09-18 21:25"),
        capital_twd=3_000_000.0,
        leg_notional_twd=1_000_000.0,
    ),
}


def get_pair(name: str) -> PairSpec:
    try:
        return PAIRS[name]
    except KeyError:
        raise SystemExit(
            f"Unknown pair {name!r}. Available: {', '.join(sorted(PAIRS))}"
        ) from None
