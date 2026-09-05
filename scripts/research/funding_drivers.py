"""Is the funding rate related to TSM's move, or to the pair's own spread?

    python scripts/research/funding_drivers.py

Funding on a perpetual is set by its premium to an index, so the natural
question is what that premium tracks. Three readings, all testable:

1. **Direction.** Does funding turn positive when TSM rises -- longs crowding
   a rally until the exchange charges them for it?
2. **Magnitude.** Does it spike when TSM moves hard in either direction,
   regardless of sign? That would make it a volatility toll.
3. **The pair's own spread.** Funding is the perp's richness to its index;
   the strategy's spread is the perp's richness to the TAIFEX futures leg.
   If those move together, funding is not an independent cost -- it is a
   second reading of the same signal, and it will be systematically against
   the position at exactly the moment the strategy wants to be in one.

**The ADR proxy, stated plainly.** This repo has no NYSE:TSM bars: tv_bars.py
fetches UMC and FX only, and tvdatafeed's anonymous endpoint serves ~19 days
at 1m, far short of this sample. The perp price is used instead. The previous
project measured perp-vs-ADR correlation at 0.99998 with an ~11 bps US-hours
premium, which makes the perp's return a faithful stand-in for the ADR's --
but that figure is INHERITED here, not re-verified, and the perp is by
construction the thing whose premium sets funding, so reading 1 is mildly
self-referential. Reading 3 is not, and is the one that matters for costing.

Each settlement is matched to the 8 hours of perp bars that precede it, which
is the interval the rate is computed over. Weekend settlements are included:
the perp trades through the TAIFEX halt, so those windows exist.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.funding_study import in_taifex_halt  # noqa: E402

PAIRS = ("qff_tsm_binance", "qff_tsm")


def load_perp(path: Path) -> pd.Series:
    f = pd.read_csv(path, usecols=["timestamp", "close"])
    ts = pd.DatetimeIndex(
        pd.to_datetime(f["timestamp"], utc=True, format="mixed")
    ).tz_convert("Asia/Taipei")
    return pd.Series(f["close"].to_numpy(dtype=float), index=ts).sort_index()


def corr_row(label: str, x: pd.Series, y: pd.Series) -> dict:
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    if len(x) < 10 or x.nunique() < 2 or y.nunique() < 2:
        return {"relationship": label, "n": len(x), "pearson": np.nan, "spearman": np.nan}
    return {
        "relationship": label,
        "n": len(x),
        "pearson": float(x.corr(y)),
        "spearman": float(x.corr(y, method="spearman")),
    }


def main() -> int:
    pd.set_option("display.width", 250)
    out: dict = {}
    for pair in PAIRS:
        spec = get_pair(pair)
        perp = load_perp(spec.overseas_bars)
        t = pd.read_csv(spec.funding_bars)
        ts = pd.DatetimeIndex(
            pd.to_datetime(t["timestamp"], utc=True, format="mixed")
        ).tz_convert("Asia/Taipei")
        bps = pd.to_numeric(t["funding_rate"]).to_numpy() * 1e4

        # the 8 hours the rate is computed over: price at the settlement vs 8h before
        idx_now = perp.index.searchsorted(ts, side="right") - 1
        idx_pre = perp.index.searchsorted(ts - pd.Timedelta(hours=8), side="right") - 1
        good = (idx_now >= 0) & (idx_pre >= 0)
        px_now = np.where(good, perp.to_numpy()[np.clip(idx_now, 0, None)], np.nan)
        px_pre = np.where(good, perp.to_numpy()[np.clip(idx_pre, 0, None)], np.nan)
        ret = (px_now / px_pre - 1) * 100  # percent over the funding window

        # the NEXT 8 hours, to ask whether funding leads the price
        idx_nxt = perp.index.searchsorted(ts + pd.Timedelta(hours=8), side="right") - 1
        px_nxt = np.where(idx_nxt >= 0, perp.to_numpy()[np.clip(idx_nxt, 0, None)], np.nan)
        fwd = (px_nxt / px_now - 1) * 100

        # the pair's own spread at the settlement
        feat = paths.feature(pair, "spread_1m")
        spread = None
        if feat.exists():
            fr = pd.read_csv(feat, usecols=["timestamp", "spread"])
            fts = pd.DatetimeIndex(
                pd.to_datetime(fr["timestamp"], utc=True, format="mixed")
            ).tz_convert("Asia/Taipei")
            ss = pd.Series(fr["spread"].to_numpy(dtype=float), index=fts).sort_index()
            j = ss.index.searchsorted(ts, side="right") - 1
            # only where a bar exists within an hour (halt settlements have none)
            age = np.where(j >= 0, (ts - ss.index[np.clip(j, 0, None)]).total_seconds() / 3600, np.inf)
            spread = pd.Series(
                np.where(age <= 1.0, ss.to_numpy()[np.clip(j, 0, None)], np.nan), index=range(len(ts))
            )

        d = pd.DataFrame(
            {
                "bps": bps,
                "ret_8h": ret,
                "abs_ret_8h": np.abs(ret),
                "fwd_8h": fwd,
                "halt": in_taifex_halt(ts),
            }
        )
        if spread is not None:
            d["spread"] = spread.to_numpy()

        print(f"=== {pair} ({spec.overseas_bars.parent.name} perp as the ADR proxy) ===")
        print(f"    {len(d)} settlements, {int(d.ret_8h.notna().sum())} with a full 8h window")
        rows = [
            corr_row("funding vs TSM return, prior 8h", d.bps, d.ret_8h),
            corr_row("funding vs |TSM return|, prior 8h", d.bps, d.abs_ret_8h),
            corr_row("funding vs TSM return, NEXT 8h", d.bps, d.fwd_8h),
        ]
        if "spread" in d:
            rows.append(corr_row("funding vs the pair's spread level", d.bps, d.spread))
        nz = d[d.bps != 0]
        rows.append(corr_row("nonzero only: funding vs return", nz.bps, nz.ret_8h))
        rows.append(corr_row("nonzero only: funding vs |return|", nz.bps, nz.abs_ret_8h))
        print(pd.DataFrame(rows).round(3).to_string(index=False))

        # the shape, by return bucket -- a correlation can hide a one-sided response
        edges = [-np.inf, -2, -1, -0.3, 0.3, 1, 2, np.inf]
        names = ["<-2%", "-2..-1", "-1..-0.3", "-0.3..0.3", "0.3..1", "1..2", ">2%"]
        d["bucket"] = pd.cut(d.ret_8h, edges, labels=names)
        g = d.groupby("bucket", observed=True).agg(
            n=("bps", "size"),
            mean_bps=("bps", "mean"),
            median_bps=("bps", "median"),
            pos_share=("bps", lambda s: (s > 0).mean()),
            neg_share=("bps", lambda s: (s < 0).mean()),
        )
        print("\n  funding by the size of TSM's move over the same 8 hours:")
        print(g.round(3).to_string())

        print("\n  same, split by whether the TAIFEX market was shut:")
        for name, sub in (("in halt", d[d.halt]), ("open", d[~d.halt])):
            r = corr_row(name, sub.bps, sub.ret_8h)
            ra = corr_row(name, sub.bps, sub.abs_ret_8h)
            print(f"    {name:8s} n={r['n']:3d}  vs return: pearson {r['pearson']:+.3f} "
                  f"spearman {r['spearman']:+.3f}   |  vs |return|: pearson {ra['pearson']:+.3f}")

        # the extremes: what was TSM doing?
        big = d.reindex(d.bps.abs().sort_values(ascending=False).index).head(6)
        big = big.assign(when=ts[big.index])
        print("\n  the six largest settlements and TSM's move into them:")
        print(big[["when", "bps", "ret_8h", "fwd_8h", "halt"]].round(3).to_string(index=False))
        out[pair] = {r["relationship"]: {"n": r["n"], "spearman": r["spearman"]} for r in rows}
        print()

    d_out = paths.run_dir("study_funding_drivers")
    d_out.mkdir(parents=True, exist_ok=True)
    (d_out / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {d_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
