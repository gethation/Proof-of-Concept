"""Where everything lives on disk.

One module owns the layout so a path appears once instead of once per script.
Files are separated by *lifetime*:

    data/raw/      exchange downloads, byte-for-byte as received
    data/bars/     canonical bar series -- one file per symbol+interval,
                   append-merged forever, expensive or impossible to re-fetch
    data/features/ spread files, a pure function of bars + parameters
    data/runs/     one directory per backtest or grid run
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA = REPO_ROOT / "data"
RAW = DATA / "raw"
BARS = DATA / "bars"
# Perpetual funding settlements. Same lifetime as BARS -- source that cannot be
# re-fetched, append-merged forever -- but not bar series, so its own directory.
# OKX's endpoint serves only about three months, so every day not captured is a
# day of history gone for good.
FUNDING = DATA / "funding"
FEATURES = DATA / "features"
RUNS = DATA / "runs"

TAIFEX_RAW = RAW / "taifex_time_sales"

TAIFEX = BARS / "taifex"
NYSE = BARS / "nyse"
OKX = BARS / "okx"
BINANCE = BARS / "binance"
BITOPRO = BARS / "bitopro"
FXIDC = BARS / "fxidc"


def taifex_1m(product: str) -> Path:
    """A TAIFEX product's cumulative front-month series."""
    return TAIFEX / f"{product.lower()}1_1m.csv"


CCF1_1M = taifex_1m("CCF")
QFF1_1M = taifex_1m("QFF")
UMC_1M = NYSE / "umc_1m.csv"
# A US listing on IBKR's OVERNIGHT venue -- a separate book from NYSE RTH, so
# separate files (scripts/ingest/ibkr_overnight.py).
IBKR_OVERNIGHT = BARS / "ibkr_overnight"


def ibkr_overnight(symbol: str, what: str) -> Path:
    """A listing's IBKR OVERNIGHT series, what = 'trades' or 'bidask'."""
    return IBKR_OVERNIGHT / f"{symbol.lower()}_{what}_1m.csv"


UMC_OVN_BIDASK_1M = ibkr_overnight("UMC", "bidask")
OKX_TSMUSDTP_1M = OKX / "tsmusdtp_1m.csv"
BINANCE_TSMUSDTP_1M = BINANCE / "tsmusdtp_1m.csv"
BINANCE_EWTUSDTP_1M = BINANCE / "ewtusdtp_1m.csv"
OKX_TSMUSDTP_FUNDING = FUNDING / "okx_tsmusdtp.csv"
BINANCE_TSMUSDTP_FUNDING = FUNDING / "binance_tsmusdtp.csv"
BINANCE_EWTUSDTP_FUNDING = FUNDING / "binance_ewtusdtp.csv"
USDTTWD_1M = BITOPRO / "usdttwd_1m.csv"

# FX_IDC splice inputs, finest interval first (see lib.fx.build_fx_series).
FX_IDC_SPLICE: list[tuple[int, Path]] = [
    (5, FXIDC / "usdtwd_5m.csv"),
    (15, FXIDC / "usdtwd_15m.csv"),
    (60, FXIDC / "usdtwd_1h.csv"),
]


def feature(pair: str, name: str) -> Path:
    """A derived series for one pair, e.g. feature('ccf_umc', 'spread_1m')."""
    return FEATURES / pair / f"{name}.csv"


def run_dir(tag: str) -> Path:
    """The directory holding one backtest or grid run's outputs."""
    return RUNS / tag
