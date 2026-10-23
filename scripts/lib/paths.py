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

CCF1_1M = TAIFEX / "ccf1_1m.csv"
QFF1_1M = TAIFEX / "qff1_1m.csv"
UMC_1M = NYSE / "umc_1m.csv"
# UMC on IBKR's OVERNIGHT venue -- a separate book from NYSE RTH, so separate
# files (scripts/ingest/ibkr_umc_overnight.py).
IBKR_OVERNIGHT = BARS / "ibkr_overnight"
UMC_OVN_TRADES_1M = IBKR_OVERNIGHT / "umc_trades_1m.csv"
UMC_OVN_BIDASK_1M = IBKR_OVERNIGHT / "umc_bidask_1m.csv"
# Three more TAIFEX stock futures with an ADR on that venue. The futures trade
# a day session only, so the overnight window is their only pairing.
OZF1_1M = TAIFEX / "ozf1_1m.csv"  # ASE Technology (3711), 2,000 shares
VPF1_1M = TAIFEX / "vpf1_1m.csv"  # ASE Technology mini, 100 shares
DLF1_1M = TAIFEX / "dlf1_1m.csv"  # Chunghwa Telecom (2412), 2,000 shares
QUF1_1M = TAIFEX / "quf1_1m.csv"  # ChipMOS (8150), 2,000 shares


def ibkr_overnight(symbol: str, what: str) -> Path:
    """An ADR's IBKR OVERNIGHT series, what = 'trades' or 'bidask'
    (scripts/ingest/ibkr_overnight.py)."""
    return IBKR_OVERNIGHT / f"{symbol.lower()}_{what}_1m.csv"
OKX_TSMUSDTP_1M = OKX / "tsmusdtp_1m.csv"
BINANCE_TSMUSDTP_1M = BINANCE / "tsmusdtp_1m.csv"
OKX_TSMUSDTP_FUNDING = FUNDING / "okx_tsmusdtp.csv"
BINANCE_TSMUSDTP_FUNDING = FUNDING / "binance_tsmusdtp.csv"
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
