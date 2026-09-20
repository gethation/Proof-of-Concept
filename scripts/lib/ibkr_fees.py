"""What IBKR charges to trade and to HOLD the overseas leg.

Two schedules, because the leg can be run two ways.

**ADR** (`ibkr_adr_fee_usd`). Per share, not per dollar: $0.005/share with a
$1.00 minimum, capped at 1% of trade value, plus SEC (0.0000278 x value) and
FINRA TAF (0.000166/share, capped at $8.30) on sells only. The per-share model
crosses over with a flat 2.5 bps near $23.2/ADR; below that it charges MORE
than the flat rate -- over the previous system's sample the realised median was
5.39 bps, more than double the flat rate its report used to print. That is why
this schedule exists instead of a bps constant.

**Share CFD** (`ibkr_cfd_fee_usd`). Same $0.005/share on US shares, and then
the schedules diverge on one line that matters: **a CFD is not a security, so
there is no SEC fee and no FINRA TAF.** Those are levied on the seller of a
security and a CFD has no seller of one. Everything the ADR schedule charges a
sell that it does not charge a buy simply is not there.

**Carry** (`carry_rate_annual`). Neither schedule is the whole cost, because
neither says anything about holding. Three separate rates:

* *Borrow.* A short cash equity pays stock-loan fee per day held. Not a
  constant -- see scripts/ingest/ibkr_borrow.py -- so the caller passes the
  day's measured rate.
* *Margin interest.* A long cash equity on margin finances only the part it
  borrowed, which under Reg T is at most half the notional.
* *CFD financing.* A CFD finances the WHOLE notional, because the client posted
  margin rather than cash: long pays benchmark + spread on 100% of the
  position, short receives benchmark - spread on 100% of it. That is the real
  trade the CFD makes -- less capital tied up, more of the position financed --
  and it FLIPS the sign of the directional asymmetry. Under the ADR the short
  side pays (borrow) and the long side pays a little (margin on half); under
  the CFD the long side pays more (financing on all of it) and the short side
  is paid (benchmark - spread), less whatever the borrow costs.

Financing accrues only on a position held past a session close -- IBKR
calculates it on positions open at the close of the trading session -- so a
round trip inside one session carries nothing. A 360-day year is the USD
convention and IBKR's.

RATES ARE NOT CONSTANTS OF NATURE. The benchmark below was the Fed Funds
effective rate on the date named; the regulatory rates are reset by the SEC
annually and by FINRA rule filing. Every one of them is a default that a run
may override, and all of them should be re-checked before a number from here
is used to justify a live decision.
"""
from __future__ import annotations

COMMISSION_PER_SHARE_USD = 0.005
COMMISSION_MIN_USD = 1.00
COMMISSION_VALUE_CAP = 0.01  # 1% of trade value
SEC_FEE_RATE = 0.0000278  # of trade value, sells only
FINRA_TAF_PER_SHARE = 0.000166  # sells only
FINRA_TAF_CAP_USD = 8.30

# IBKR share CFDs: US shares from 0.005/share, minimum 1.00 per order, and no
# regulatory fees at all. Recorded 2026-09-20 from IBKR's published schedule.
CFD_COMMISSION_PER_SHARE_USD = 0.005
CFD_COMMISSION_MIN_USD = 1.00

# Fed Funds effective, 2026-09-18 (target range 3.75-4.00%). IBKR's USD
# benchmark for both margin interest and CFD financing.
BENCHMARK_USD = 0.0388
# IBKR's published share-CFD financing spread: benchmark +/- 1.5%, lower for
# larger balances. This account is not large, so the headline spread applies.
CFD_FINANCING_SPREAD = 0.015
# Margin loan spread over benchmark for a small Reg T balance. Same 1.5%.
MARGIN_LOAN_SPREAD = 0.015
# Under Reg T the initial requirement is 50%, so at most half the notional is
# financed. The measured requirement on UMC was 48.3% (whatIf, 2026-09-20),
# i.e. the loan is 51.7% -- but 0.5 is the rule and the difference is noise
# next to the benchmark's own uncertainty.
MARGIN_LOAN_FRACTION = 0.5
# A short cash equity's proceeds earn credit interest only above a balance
# floor IBKR sets near USD 100k. This account is nowhere near it, so a short
# ADR receives nothing and this is 0 rather than benchmark - spread.
SHORT_CREDIT_RATE = 0.0

DAYS_PER_YEAR = 360.0

RATES_AS_OF = "2026-09-20"


def ibkr_adr_fee_usd(shares: float, price_usd: float, *, is_sell: bool) -> float:
    """Total IBKR fee in USD for one fill of ``shares`` ADRs at ``price_usd``."""
    if shares <= 0 or price_usd <= 0:
        raise ValueError(f"shares and price must be positive: {shares}, {price_usd}")
    value = shares * price_usd
    commission = max(COMMISSION_MIN_USD, COMMISSION_PER_SHARE_USD * shares)
    commission = min(commission, COMMISSION_VALUE_CAP * value)
    fee = commission
    if is_sell:
        fee += SEC_FEE_RATE * value
        fee += min(FINRA_TAF_PER_SHARE * shares, FINRA_TAF_CAP_USD)
    return fee


def ibkr_cfd_fee_usd(shares: float, price_usd: float, *, is_sell: bool) -> float:
    """Total IBKR fee in USD for one fill of ``shares`` US share CFDs.

    ``is_sell`` is accepted and deliberately unused: the signature matches the
    ADR schedule so the engine can swap models without branching, and the whole
    point of this one is that the side does not change the price. A CFD is not
    a security, so neither regulatory fee applies.
    """
    del is_sell  # the asymmetry is exactly what this schedule does not have
    if shares <= 0 or price_usd <= 0:
        raise ValueError(f"shares and price must be positive: {shares}, {price_usd}")
    value = shares * price_usd
    commission = max(CFD_COMMISSION_MIN_USD, CFD_COMMISSION_PER_SHARE_USD * shares)
    return min(commission, COMMISSION_VALUE_CAP * value)


def carry_rate_annual(
    model: str,
    *,
    is_short: bool,
    borrow_rate: float,
    benchmark: float = BENCHMARK_USD,
    cfd_spread: float = CFD_FINANCING_SPREAD,
    margin_spread: float = MARGIN_LOAN_SPREAD,
    margin_loan_fraction: float = MARGIN_LOAN_FRACTION,
    short_credit_rate: float = SHORT_CREDIT_RATE,
) -> float:
    """Annual carry rate on the FULL overseas notional. Positive = a cost.

    Returning a rate against the whole notional, rather than against whatever
    each model happens to finance, is what makes the two comparable: the
    ADR's long side is charged on half the position and the CFD's on all of
    it, and folding that into the rate means the caller multiplies by the same
    number either way and cannot mix the bases up.

    ``borrow_rate`` is the day's measured stock-loan fee as a fraction
    (0.0025 == 0.25% p.a.); it is ignored on a long.
    """
    if borrow_rate < 0:
        raise ValueError(f"borrow_rate must not be negative: {borrow_rate}")
    if model == "none":
        return 0.0
    if model == "ibkr_adr":
        if is_short:
            # Pay the loan fee, receive nothing on the proceeds at this size.
            return borrow_rate - short_credit_rate
        return (benchmark + margin_spread) * margin_loan_fraction
    if model == "ibkr_cfd":
        if is_short:
            # Credited benchmark - spread on the whole notional, and still
            # charged the borrow: IBKR hedges the CFD in the cash market and
            # passes a hard-to-borrow name straight through.
            return borrow_rate - (benchmark - cfd_spread)
        return benchmark + cfd_spread
    raise RuntimeError(f"Unknown carry model: {model}")
