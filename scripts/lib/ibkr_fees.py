"""IBKR tiered per-share fee schedule for the US ADR leg.

Per ADR, not per dollar: $0.005/share with a $1.00 minimum, capped at 1% of
trade value, plus SEC (0.0000278 x value) and FINRA TAF (0.000166/share,
capped at $8.30) on sells only. The per-share model crosses over with a flat
2.5 bps near $23.2/ADR; below that it charges MORE than the flat rate -- over
the previous system's sample the realised median was 5.39 bps, more than
double the flat rate its report used to print. That is why this schedule
exists instead of a bps constant.
"""
from __future__ import annotations

COMMISSION_PER_SHARE_USD = 0.005
COMMISSION_MIN_USD = 1.00
COMMISSION_VALUE_CAP = 0.01  # 1% of trade value
SEC_FEE_RATE = 0.0000278  # of trade value, sells only
FINRA_TAF_PER_SHARE = 0.000166  # sells only
FINRA_TAF_CAP_USD = 8.30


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
