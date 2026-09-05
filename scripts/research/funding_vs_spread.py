"""Is funding related to the pair's own spread -- and if so, for or against us?

    python scripts/research/funding_vs_spread.py

This is the version of the question that matters for costing. Funding is the
perp's richness to its own index; the spread is the perp's richness to the
TAIFEX futures leg. Both contain the phrase "perp richness", so a relationship
is mechanically plausible -- and its SIGN decides whether funding is an
independent cost or a second charge for the position the strategy already
wanted.

The naive measurement is wrong three ways, so this one does not make them:

* **Level, not z.** The spread's mean drifts (8.1 to 19.3 over this sample),
  so correlating funding with the raw level mostly measures basis drift. The
  strategy trades the deviation, so the deviation is what is tested, with the
  same rolling window the frozen configuration uses.
* **Halt settlements dropped.** QFF does not trade at the weekend, so those
  settlements have no live spread and a "within an hour" filter silently
  deletes the only ones that matter. They are kept here and asked a different,
  answerable question: does the spread the market CLOSED at predict the
  weekend's funding?
* **One direction only.** Funding is also tested against the spread's CHANGE
  over the settlement window, and against the decomposition of that change --
  the identity Dspread ~ 100*(dlnTSM + dlnFX - dlnQFF) says a move is either
  perp-driven or futures-driven, and only the perp-driven part should touch
  funding.

Finally the practical question: over the trades the engine actually took, is
funding with the position or against it?
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import audit_trades, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.funding_study import FROZEN, in_taifex_halt  # noqa: E402

WINDOW = 2340  # the frozen configuration's rolling window


def corr(label: str, x, y, extra: dict | None = None) -> dict:
    x, y = pd.Series(np.asarray(x, dtype=float)), pd.Series(np.asarray(y, dtype=float))
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    row = {"relationship": label, "n": int(len(x))}
    if len(x) < 10 or x.nunique() < 2 or y.nunique() < 2:
        row.update({"pearson": np.nan, "spearman": np.nan})
    else:
        row.update({"pearson": float(x.corr(y)), "spearman": float(x.corr(y, method="spearman"))})
    if extra:
        row.update(extra)
    return row


def main() -> int:
    pd.set_option("display.width", 250)
    out: dict = {}
    for pair in ("qff_tsm_binance", "qff_tsm"):
        spec = get_pair(pair)
        frame = load_spread_frame(paths.feature(pair, "spread_1m"), spec)
        idx = pd.DatetimeIndex(frame["timestamp"])
        spread = frame["spread"].to_numpy(dtype=float)
        roll = pd.Series(spread).rolling(WINDOW, min_periods=WINDOW)
        mean, std = roll.mean().to_numpy(), roll.std(ddof=1).to_numpy()
        with np.errstate(invalid="ignore"):
            z = (spread - mean) / std

        # legs, for the decomposition
        ln_perp = np.log(frame["overseas_close"].to_numpy(dtype=float))
        ln_fx = np.log(frame["fx_close"].to_numpy(dtype=float))
        ln_tw = np.log(frame["tw_close_filled"].to_numpy(dtype=float))

        t = pd.read_csv(spec.funding_bars)
        ts = pd.DatetimeIndex(
            pd.to_datetime(t["timestamp"], utc=True, format="mixed")
        ).tz_convert("Asia/Taipei")
        bps = pd.to_numeric(t["funding_rate"]).to_numpy() * 1e4
        halt = in_taifex_halt(ts)

        # last bar at or before the settlement, and 8h before it
        j_now = idx.searchsorted(ts, side="right") - 1
        j_pre = idx.searchsorted(ts - pd.Timedelta(hours=8), side="right") - 1
        ok = (j_now >= 0) & (j_pre >= 0)
        jn, jp = np.clip(j_now, 0, None), np.clip(j_pre, 0, None)
        age_h = np.where(ok, (ts - idx[jn]).total_seconds() / 3600, np.inf)

        d = pd.DataFrame(
            {
                "bps": bps,
                "halt": halt,
                "age_h": age_h,
                "z": np.where(ok, z[jn], np.nan),
                "spread": np.where(ok, spread[jn], np.nan),
                "d_spread": np.where(ok, spread[jn] - spread[jp], np.nan),
                "perp_part": np.where(ok, 100 * (ln_perp[jn] - ln_perp[jp] + ln_fx[jn] - ln_fx[jp]), np.nan),
                "qff_part": np.where(ok, -100 * (ln_tw[jn] - ln_tw[jp]), np.nan),
            }
        )
        live = d[(~d.halt) & (d.age_h <= 1.0)]
        stale = d[d.halt & np.isfinite(d.age_h)]

        print(f"=== {pair} ===")
        print(f"    {len(d)} settlements: {len(live)} with a live spread bar (open, <=1h old), "
              f"{len(stale)} inside a halt (last bar {stale.age_h.median():.0f}h old at the median)")

        rows = [
            corr("funding vs spread z (live)", live.bps, live.z),
            corr("funding vs spread level (live)", live.bps, live.spread),
            corr("funding vs spread CHANGE over the window (live)", live.bps, live.d_spread),
            corr("funding vs the PERP part of that change", live.bps, live.perp_part),
            corr("funding vs the QFF part of that change", live.bps, live.qff_part),
        ]
        nz = live[live.bps != 0]
        rows.append(corr("nonzero only: funding vs spread z", nz.bps, nz.z))
        rows.append(corr("nonzero only: funding vs perp part", nz.bps, nz.perp_part))
        print(pd.DataFrame(rows).round(3).to_string(index=False))

        print("\n  the weekend question -- does the z the market CLOSED at predict the halt's funding?")
        wrows = [
            corr("halt funding vs the last z before it", stale.bps, stale.z),
            corr("halt funding vs |last z|", stale.bps, stale.z.abs()),
        ]
        hw = stale.copy()
        hw["wk"] = pd.DatetimeIndex(ts[stale.index]).tz_localize(None).to_period("W")
        per = hw.groupby("wk").agg(net_bps=("bps", "sum"), z_at_close=("z", "first"), n=("bps", "size"))
        wrows.append(corr("weekend NET funding vs the z at close", per.net_bps, per.z_at_close))
        print(pd.DataFrame(wrows).round(3).to_string(index=False))
        print(f"    per weekend, n={len(per)}:")
        print(per.round(2).to_string())

        # by z bucket, since a correlation hides a one-sided response
        live_b = live.assign(bucket=pd.cut(live.z, [-np.inf, -2, -1, 0, 1, 2, np.inf],
                                           labels=["z<-2", "-2..-1", "-1..0", "0..1", "1..2", "z>2"]))
        g = live_b.groupby("bucket", observed=True).agg(
            n=("bps", "size"), mean_bps=("bps", "mean"), median_bps=("bps", "median"),
            pos=("bps", lambda s: (s > 0).mean()),
        )
        print("\n  funding by where the spread sat (live settlements):")
        print(g.round(3).to_string())

        # the practical question, on the trades actually taken
        out_run = run_backtest(frame, replace(spec, weekend_force_close=False), replace(FROZEN, funding=True))
        audit_trades(frame, replace(spec, weekend_force_close=False), out_run["trades"])
        tr = out_run["trades"]
        tr = tr[tr["funding_settlements"] > 0]
        print(f"\n  on the {len(tr)} trades that met a settlement (halt rule off, most exposure):")
        by = tr.assign(side_lbl=np.where(tr.side == "short", "short spread (short perp)", "long spread (long perp)")).groupby("side_lbl").agg(
            trades=("funding_twd", "size"),
            funding_twd=("funding_twd", "sum"),
            mean=("funding_twd", "mean"),
            income_share=("funding_twd", lambda s: (s < 0).mean()),
        )
        print(by.round(1).to_string())
        print("    negative funding_twd = the position RECEIVED; the strategy shorts the perp when")
        print("    the spread is high, which is the side a positive rate pays.")

        out[pair] = {r["relationship"]: {"n": r["n"], "spearman": r["spearman"]} for r in rows + wrows}
        print()

    dd = paths.run_dir("study_funding_vs_spread")
    dd.mkdir(parents=True, exist_ok=True)
    (dd / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {dd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
