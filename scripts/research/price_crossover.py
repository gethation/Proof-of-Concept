"""At what CCF price level does ccf_umc's annualised return pass qff_tsm's?

    # baselines that need the estimator engine (branch qff-signal-variants):
    python scripts/research/price_crossover.py --qff-only --out qff_baselines.json
    # the sweep and the comparison (this branch):
    python scripts/research/price_crossover.py --qff-extra qff_baselines.json

The question looks like a data-slicing question and is not one. Slicing the 43
ccf_umc trades by entry price answers it only if price and calendar can be told
apart, and in this sample they cannot: every trade below 70 TWD happened in
January-April and every trade above 110 in May-August, monthly average price
running 62 -> 148. The +0.52 rank correlation between entry price and net ticks
is +0.00 inside May-August, where the price range is actually WIDER. So the
empirical slice measures the calendar, not the price.

What can be asked cleanly is a counterfactual, because the price channel is
arithmetic and already in the engine. Displacement is a fixed TWD tick divided
by the price level, so it scales as 1/price, and the engine already rescales it
per bar. Multiplying the measured book width by 1/k is therefore exactly "the
same contract quoted at k times the price" -- the spread series stays whatever
the market did, and only the width the strategy must cross moves. That single
scale reaches both channels that matter: which trades clear the entry gate
(gap_z = displacement / sigma) and what every fill is charged.

Three things this counterfactual does NOT model, all of which argue the same
way -- it is OPTIMISTIC at low prices:

* the spread's own tick quantisation. At half the price one CCF tick is twice
  as many spread units, so the signal itself gets coarser, not just costlier.
* the contract count. Notional targeting buys more contracts at a lower price,
  so the flat TAIFEX fee (88 TWD per contract per side) rises per unit of
  notional; this sweep holds the observed contract count.
* liquidity. A cheaper contract is not the same book merely quoted wider.

Parameters are held FIXED at each pair's own configuration and never re-fitted
per price. Re-optimising at every point would reintroduce exactly the selection
overfit walk_forward.py measured on this pipeline.

Both pairs are scored on the SAME session window, by the same session-Sharpe
machinery the walk-forward study uses. Their published runs cover different
periods (ccf_umc from January, qff_tsm from March) and ccf_umc's excluded months
are its losing ones, so comparing the two runs as published would flatter
ccf_umc for a reason that has nothing to do with either pair.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import (  # noqa: E402
    Params,
    audit_trades,
    load_spread_frame,
    run_backtest,
)
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.walk_forward import net_on, session_frame, sharpe_on, to_run  # noqa: E402

# The overlap of the two pairs' own runs: qff_tsm's spread frame starts
# 2026-03-12, ccf_umc's UMC leg ends 2026-08-26.
COMMON_START = "2026-03-12"
COMMON_END = "2026-08-26"

# Hypothetical CCF price levels in TWD. The observed sample ran 49-185.
PRICE_LEVELS = [40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 145, 160, 180, 200, 250, 300]

CCF_PARAMS = dict(window=1560, entry_z=1.5, exit_z=0.5)
QFF_PARAMS = dict(
    window=2340, entry_z=1.5, exit_z=0.25, night_entry_z=2.5, night_exit_z=0.25
)
# The sigma README declares in force for qff_tsm, adopted 2026-09-03.
ADOPTED_SIGMA_KIND = "dev_ewm"
ADOPTED_SIGMA_WINDOW = 995

_PARAM_FIELDS = {f.name for f in fields(Params)}
HAS_SCALE = "displacement_scale" in _PARAM_FIELDS
HAS_SIGMA = "sigma_kind" in _PARAM_FIELDS


def make_params(**kw) -> Params:
    """Build Params, refusing to silently drop a knob this engine lacks.

    The two capabilities live on different branches -- displacement_scale here,
    the sigma estimators on qff-signal-variants. Dropping either quietly would
    produce a plausible number for a configuration nobody asked for.
    """
    for knob, present in (("displacement_scale", HAS_SCALE), ("sigma_kind", HAS_SIGMA)):
        if kw.get(knob) is not None and not present:
            raise SystemExit(
                f"this checkout's engine has no {knob}; run this part from the "
                "branch that has it (see the module docstring)"
            )
    return Params(**{k: v for k, v in kw.items() if v is not None})


def windowed(pair: str, params: Params, frame, spec) -> dict:
    """Run on all available bars, then score only the common window.

    The window is applied to SESSIONS, not to the input frame: slicing the frame
    would burn a different number of warmup bars for each pair (w1560 against
    w2340) and hand one of them a later effective start.
    """
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    audit_kw = (
        {"displacement_scale": params.displacement_scale} if HAS_SCALE else {}
    )
    audit_trades(frame, spec, trades, **audit_kw)

    session_id, end_pos, starts = session_frame(spec, frame)
    run = to_run(
        params,
        pair,
        result["equity"]["equity"].to_numpy(),
        trades["exit_ts"] if len(trades) else [],
        pd.DatetimeIndex(frame["timestamp"]),
        session_id,
        end_pos,
        spec.capital_twd,
    )
    lo = pd.Timestamp(COMMON_START, tz=starts.tz)
    hi = pd.Timestamp(COMMON_END, tz=starts.tz)
    mask = (starts >= lo) & (starts <= hi)
    span = starts[mask]
    days = float((span[-1] - span[0]).total_seconds() / 86400)
    net = net_on(run, mask)
    if len(trades):
        exits = pd.DatetimeIndex(trades["exit_ts"])
        held = trades[(exits >= lo) & (exits <= hi)]
    else:
        held = trades
    return {
        "net_twd": net,
        "annualised_return": net / spec.capital_twd * 365.0 / days,
        "sharpe": sharpe_on(run, mask),
        "n_trades": int(len(held)),
        "median_ticks": float(held["ticks"].median()) if len(held) else float("nan"),
        "pct_under_1_tick": (
            float((held["ticks"] < 1).mean()) if len(held) else float("nan")
        ),
        "window_days": days,
        "sessions": int(mask.sum()),
    }


def show(label: str, row: dict, note: str = "") -> None:
    print(
        f"{label:36s} ann {row['annualised_return']:7.2%}  Sharpe {row['sharpe']:5.2f}  "
        f"{row['n_trades']:3d} trades  net {row['net_twd']:>10,.0f}{note}"
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--qff-only",
        action="store_true",
        help="compute a qff_tsm baseline only (for the estimator branch)",
    )
    ap.add_argument("--sigma-kind", default=None)
    ap.add_argument("--sigma-window", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--qff-extra",
        type=Path,
        default=None,
        help="JSON of baselines computed on another branch",
    )
    args = ap.parse_args(argv)

    out: dict = {
        "common_window": [COMMON_START, COMMON_END],
        "baselines": {},
        "sweep": [],
    }

    if args.qff_only:
        spec = get_pair("qff_tsm")
        frame = load_spread_frame(paths.feature("qff_tsm", "spread_1m"), spec)
        kw = dict(QFF_PARAMS)
        label = "qff_tsm frozen w2340 1.5/0.25 n2.5"
        if args.sigma_kind:
            kw.update(sigma_kind=args.sigma_kind, sigma_window=args.sigma_window)
            label = f"qff_tsm adopted {args.sigma_kind}{args.sigma_window}"
        row = windowed("qff_tsm", make_params(**kw), frame, spec)
        row["provenance"] = f"computed on the estimator branch; {label}"
        out["baselines"][label] = row
        show(label, row)
        if args.out:
            args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"wrote {args.out}")
        return 0

    # ---- qff_tsm baselines this branch can compute -------------------------
    qspec = get_pair("qff_tsm")
    qframe = load_spread_frame(paths.feature("qff_tsm", "spread_1m"), qspec)
    for scale in (1.0, 1.5, 2.0):
        label = f"qff_tsm frozen, book x{scale:g}"
        row = windowed(
            "qff_tsm",
            make_params(**QFF_PARAMS, displacement_scale=scale),
            qframe,
            qspec,
        )
        row["provenance"] = (
            "qff_tsm's displacement is INHERITED from Binance and flagged in "
            "pairs.py as probably understated against the thinner OKX book; "
            "x1.5 and x2.0 are that uncertainty, not a price sweep"
        )
        out["baselines"][label] = row
        show(label, row)

    # The adopted configuration's baseline. This used to be computed on
    # qff-signal-variants and imported through --qff-extra, because the sigma
    # estimators lived there and this branch's engine had none; both knobs are
    # on main now, so it is computed here with everything else and the import
    # is only a fallback for an older checkout.
    if HAS_SIGMA:
        label = f"qff_tsm adopted {ADOPTED_SIGMA_KIND}{ADOPTED_SIGMA_WINDOW}"
        row = windowed(
            "qff_tsm",
            make_params(**QFF_PARAMS, sigma_kind=ADOPTED_SIGMA_KIND,
                        sigma_window=ADOPTED_SIGMA_WINDOW),
            qframe,
            qspec,
        )
        row["provenance"] = (
            "the configuration README declares in force: same thresholds as "
            "the frozen run, EWMA RMS of the deviation over one trading day"
        )
        out["baselines"][label] = row
        show(label, row)

    if args.qff_extra:
        extra = json.loads(args.qff_extra.read_text(encoding="utf-8"))
        for label, row in extra.get("baselines", {}).items():
            out["baselines"].setdefault(label, row)
            show(label, row, "   [imported]")

    # ---- the ccf_umc price sweep -------------------------------------------
    cspec = get_pair("ccf_umc")
    cframe = load_spread_frame(paths.feature("ccf_umc", "spread_1m"), cspec)
    stamps = pd.DatetimeIndex(cframe["timestamp"])
    lo = pd.Timestamp(COMMON_START, tz=stamps.tz)
    hi = pd.Timestamp(COMMON_END, tz=stamps.tz)
    in_win = (stamps >= lo) & (stamps <= hi)
    observed_median = float(np.median(cframe.loc[in_win, "tw_close_filled"]))
    out["observed_median_ccf_price"] = observed_median
    ref = cspec.regimes[0]
    print(
        f"\nobserved median CCF price in the common window: {observed_median:.2f} TWD"
        f"   (displacement {ref.displacement:g} measured at "
        f"{ref.displacement_ref_price:g})\n"
    )

    for price in PRICE_LEVELS:
        scale = observed_median / price
        row = windowed(
            "ccf_umc",
            make_params(**CCF_PARAMS, displacement_scale=scale),
            cframe,
            cspec,
        )
        row.update(
            price_level=price,
            displacement_scale=scale,
            round_trip_bps=2 * ref.displacement * ref.displacement_ref_price / price * 100,
        )
        out["sweep"].append(row)
        print(
            f"CCF @ {price:5.0f} TWD  (scale {scale:5.3f}, round trip "
            f"{row['round_trip_bps']:5.1f} bps)  ann {row['annualised_return']:7.2%}  "
            f"Sharpe {row['sharpe']:5.2f}  {row['n_trades']:3d} trades  "
            f"median {row['median_ticks']:5.2f} ticks"
        )

    dest = args.out or (paths.run_dir("study_price_crossover") / "results.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
