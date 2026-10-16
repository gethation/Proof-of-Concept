"""Notional vs account-level FX on the three tracked configurations.

    python scripts/research/fx_accounts.py --run     # 12 engine runs, then the comparison
    python scripts/research/fx_accounts.py           # the comparison over runs already on disk

The engine's default book marks the overseas leg as price x FX on its whole
notional, which converts the notional at every entry and exit for free and
makes every trade FX-neutral. `--fx-accounting accounts` books what a live
account does instead (see engine.py). This study runs each tracked
configuration four ways in that mode and puts the books side by side:

  live     the USD principal at the live account's own ratio to one leg,
           repatriated at the last bar
  live_m   the same, with a monthly sweep at 1 bp per conversion (so the
           conversion cost it reports is the cost per bp)
  c1000k   principal = one whole leg (half of the 2M capital)
  c0       no principal: what the trades alone do to the account

Each configuration's command is read back out of its tracked run's own
summary.json (report/reproduce.py), never retyped here, so the study follows
main's configuration rather than a copy of it. Output goes under
data/runs/study_fx_accounts/: the 12 runs, report.txt (this script's console
record) and one equity_compare chart per configuration.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from report.reproduce import session_args, threshold_args  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
STUDY = "study_fx_accounts"
CONFIGS = ["ccf_umc_best", "qff_tsm_best", "qff_tsm_recommended"]

# The live accounts' USD principal over one leg's USD notional, from
# Project-Lux's execute configs: ccf_umc 5,653 USD of IBKR equity against
# ~400 UMC shares (~7.4k USD); qff_tsm 2,346 USDT against ~8,300 USDT of TSM
# perp at 4x (measured 2026-09-03; the live leg is Binance, the backtest's
# OKX). Scaled to the backtest's 1,000,000 TWD leg.
LIVE_RATIO = {"ccf_umc": 5653 / 7400, "qff_tsm": 2346 / 8300}

VARIANTS = {
    "live": ("accounts, live C", lambda c: ["--usd-capital-twd", f"{c:.0f}"]),
    "live_m": (
        "  + monthly sweep 1bp",
        lambda c: ["--usd-capital-twd", f"{c:.0f}", "--fx-sweep", "monthly", "--fx-cost-bps", "1"],
    ),
    "c1000k": ("accounts, C = 1M", lambda c: ["--usd-capital-twd", "1000000"]),
    "c0": ("accounts, C = 0", lambda c: ["--usd-capital-twd", "0"]),
}


def summary_of(tag: str) -> dict:
    return json.loads((paths.run_dir(tag) / "summary.json").read_text(encoding="utf-8"))


def live_capital(pair: str) -> float:
    return round(get_pair(pair).leg_notional_twd * LIVE_RATIO[pair], -3)


def run_all() -> None:
    for base in CONFIGS:
        s = summary_of(base)
        argv = ["--pair", s["pair"], *threshold_args(s["params"]), *session_args(s)]
        c = live_capital(s["pair"])
        for key, (_, extra) in VARIANTS.items():
            tag = f"{STUDY}/{base}_{key}"
            cmd = [sys.executable, "scripts/backtest/engine.py", *argv,
                   "--fx-accounting", "accounts", *extra(c), "--tag", tag]
            print(" ".join(cmd[1:]))
            out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            if out.returncode != 0 or "FX account ledger closes" not in out.stdout:
                raise SystemExit(f"{tag} failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")


def compare() -> None:
    for base in CONFIGS:
        s0 = summary_of(base)
        t0 = pd.read_csv(paths.run_dir(base) / "trades.csv")
        print(f"\n=== {base}  ({s0['n_trades']} trades, {s0['period_start'][:10]} .. {s0['period_end'][:10]})")
        print(f"{'book':<22}{'trade net':>11}{'account':>11}{'return':>8}{'Sharpe':>8}{'maxDD':>8}"
              f"{'reval:principal':>17}{'reval:USD PnL':>15}{'conv cost':>11}{'ticks med':>10}{'<1 tick':>8}")
        print(f"{'notional (default)':<22}{s0['net_pnl_twd']:>11,.0f}{s0['net_pnl_twd']:>11,.0f}"
              f"{s0['period_return']:>8.2%}{s0['sharpe_session']:>8.2f}{s0['max_drawdown']:>8.2%}"
              f"{'-':>17}{'-':>15}{'-':>11}{s0['median_ticks']:>10.2f}{s0['pct_trades_under_1_tick']:>8.0%}")
        for key, (label, _) in VARIANTS.items():
            tag = f"{STUDY}/{base}_{key}"
            s = summary_of(tag)
            t = pd.read_csv(paths.run_dir(tag) / "trades.csv")
            fx = s["fx_accounts"]
            if len(t) != len(t0) or not (t["entry_ts"] == t0["entry_ts"]).all():
                raise SystemExit(f"{tag}: not the same trades as {base} -- the book must not move a signal")
            print(f"{label:<22}{s['net_pnl_twd']:>11,.0f}{s['account_pnl_twd']:>11,.0f}"
                  f"{s['period_return']:>8.2%}{s['sharpe_session']:>8.2f}{s['max_drawdown']:>8.2%}"
                  f"{fx['fx_revaluation_principal_twd']:>17,.0f}{fx['fx_revaluation_usd_pnl_twd']:>15,.0f}"
                  f"{fx['conversion_cost_twd']:>11,.0f}{s['median_ticks']:>10.2f}{s['pct_trades_under_1_tick']:>8.0%}")
        s = summary_of(f"{STUDY}/{base}_live")
        t = pd.read_csv(paths.run_dir(f"{STUDY}/{base}_live") / "trades.csv")
        fx = s["fx_accounts"]
        gap = t0["net_pnl"] - t["net_pnl"]  # = fx_term_twd, trade by trade
        flips = int(((t0["net_pnl"] > 0) != (t["net_pnl"] > 0)).sum())
        print(f"  C = {fx['usd_capital_twd']:,.0f} TWD = {fx['usd_capital_usd']:,.0f} USD at {fx['fx_start']:.3f}; "
              f"home at {fx['fx_end']:.3f} ({fx['fx_end'] / fx['fx_start'] - 1:+.2%}); "
              f"USD cash range {fx['usd_cash_min']:,.0f} .. {fx['usd_cash_max']:,.0f}")
        print(f"  notional - accounts trade net (= fx_term_twd): total {gap.sum():+,.0f}, "
              f"median |{gap.abs().median():,.0f}|, max |{gap.abs().max():,.0f}|; "
              f"win/loss flips {flips}; win rate {s0['win_rate']:.0%} -> {s['win_rate']:.0%}")
        by_side = t.groupby("side")["fx_term_twd"].sum()
        print("  fx_term_twd by side: " + ", ".join(f"{k} {v:+,.0f}" for k, v in by_side.items()))


def parity() -> None:
    """Does the overseas leg's USD price carry FX? Regress its daily log return on
    the TW leg's and the FX's, sampled at one bar a day where both legs trade."""
    import numpy as np

    print("\n=== parity: d ln(overseas USD) = a + b * d ln(TW TWD) + k * d ln(FX)")
    for pair, at in (("qff_tsm", "13:44"), ("ccf_umc", "03:59")):
        f = pd.read_csv(paths.feature(pair, "spread_1m"),
                        usecols=["timestamp", "tw_close_filled", "overseas_close", "fx_close"])
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True).dt.tz_convert("Asia/Taipei")
        f = f.set_index("timestamp")
        r = np.log(f[f.index.strftime("%H:%M") == at]).diff().dropna()
        for h in (1, 5):
            x = r.rolling(h).sum().iloc[h - 1::h].dropna()
            design = np.column_stack([np.ones(len(x)), x["tw_close_filled"], x["fx_close"]])
            b, *_ = np.linalg.lstsq(design, x["overseas_close"], rcond=None)
            print(f"  {pair} {h}d at {at} (n={len(x)}): b = {b[1]:.2f}, k = {b[2]:+.2f}"
                  f"   (std: overseas {x['overseas_close'].std():.2%}, TW {x['tw_close_filled'].std():.2%},"
                  f" FX {x['fx_close'].std():.2%})")
    print("  parity is b = 1, k = -1: the USD price absorbs FX, so a USD-priced leg is a TWD asset.")


def charts() -> None:
    for base in CONFIGS:
        out = paths.run_dir(STUDY) / f"{base}_compare.html"
        cmd = [sys.executable, "scripts/report/equity_compare.py",
               "--run", f"{base}=notional (default)",
               "--run", f"{STUDY}/{base}_live=accounts, live C",
               "--run", f"{STUDY}/{base}_live_m=accounts, live C, monthly sweep",
               "--title", f"{base}: FX booked on the notional vs per account",
               "--out", str(out)]
        subprocess.run(cmd, cwd=REPO, check=True, capture_output=True)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="store_true", help="re-run the 12 engine runs first")
    args = ap.parse_args(argv)
    if args.run:
        run_all()
    buf = io.StringIO()
    with redirect_stdout(buf):
        compare()
        parity()
    print(buf.getvalue(), end="")
    (paths.run_dir(STUDY) / "report.txt").write_text(buf.getvalue(), encoding="utf-8")
    charts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
