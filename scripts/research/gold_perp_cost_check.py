"""How much PAXG-XAUT spread is there to trade, measured against its cost?

    python scripts/research/gold_perp_cost_check.py

Three checks, all per venue, all independent of the grid's entry rule:

1. **Headroom.** The most a round trip can earn is the spread's deviation from
   its rolling mean at entry. The round-trip cost (taker on four fills plus
   two book crossings, on one leg's notional) is fixed. Report the share of
   minutes, and the number of separate episodes, where |deviation| exceeds
   that cost -- if this is near zero, no entry rule can make money.
2. **Stale prints.** Share of 1m bars with zero volume per leg, and whether
   big bar-based deviations coincide with zero-volume bars. A deviation made
   of a leg that did not trade is not a price anyone can fill.
3. **Bars vs book.** At every book snapshot, the spread from the latest bar
   closes against the spread from the two books' mids. If big bar deviations
   are not in the mids, they are print noise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gold_perp_grid import FEES_BPS, VENUES, build_frame, crossing_bps  # noqa: E402
from lib import paths  # noqa: E402

WINDOWS = [240, 1440, 5760, 20160]


def volumes(venue: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    out = {}
    for leg in ("paxg", "xaut"):
        f = pd.read_csv(paths.BARS / venue / f"{leg}usdtp_1m.csv", usecols=["timestamp", "volume"])
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True, format="mixed")
        out[leg] = f.drop_duplicates("timestamp").set_index("timestamp")["volume"].reindex(index).fillna(0)
    return pd.DataFrame(out)


def episodes(mask: np.ndarray) -> int:
    return int(np.sum(mask[1:] & ~mask[:-1]) + (1 if len(mask) and mask[0] else 0))


def main(argv: list[str]) -> int:
    books = pd.read_csv(paths.RAW / "gold_perp" / "books.csv")
    books["ts"] = pd.to_datetime(books["ts_utc"], utc=True)
    for venue in argv or VENUES:
        frame = build_frame(venue)
        fee = FEES_BPS[venue]
        xb = crossing_bps(venue, 100)
        rt = 2 * (fee["paxg"] + fee["xaut"]) + 2 * xb["p50"]
        days = len(frame) / 1440
        print(f"\n=== {venue}: {days:.0f} days, round trip {rt:.1f} bps "
              f"(fees {2 * (fee['paxg'] + fee['xaut']):.0f} + crossing 2x{xb['p50']:.2f})")
        s = frame["spread"]
        print(f"spread level: mean {s.mean():+.2f} sd {s.std():.2f}  p1 {s.quantile(.01):+.2f} p99 {s.quantile(.99):+.2f} bps")
        for w in WINDOWS:
            if w * 3 > len(frame):
                continue
            dev = (s - s.rolling(w, min_periods=w).mean()).dropna()
            a = dev.abs().to_numpy()
            line = f"  w{w:>5}: sd {dev.std():5.2f}  p99 |dev| {np.quantile(a, .99):6.2f}"
            for k in (0.5, 1.0, 1.5):
                m = a > k * rt
                line += f" | >{k:g}xRT {m.mean():6.2%} ({episodes(m) / days * 7:5.1f}/wk)"
            print(line)

        vol = volumes(venue, frame.index)
        zero = (vol == 0)
        print(f"zero-volume bars: paxg {zero['paxg'].mean():.1%}  xaut {zero['xaut'].mean():.1%}")
        dev = s - s.rolling(1440, min_periods=1440).mean()
        big = dev.abs() > dev.abs().quantile(0.99)
        either = zero["paxg"] | zero["xaut"]
        print(f"  among the top 1% |dev| (w1440) bars: either leg zero-volume {either[big].mean():.1%} "
              f"vs {either.mean():.1%} overall")

        # the sampler stamps each leg at its own fetch second: pair by nearest stamp
        bk = books[books["venue"] == venue].sort_values("ts")
        pair = pd.merge_asof(
            bk[bk["leg"] == "paxg"][["ts", "mid"]], bk[bk["leg"] == "xaut"][["ts", "mid"]],
            on="ts", direction="nearest", tolerance=pd.Timedelta(seconds=10), suffixes=("_p", "_x"),
        ).dropna()
        if len(pair) > 10:
            mid_spread = (1e4 * np.log(pair["mid_p"] / pair["mid_x"])).to_numpy()
            # last completed bar close strictly before the snapshot
            pos = frame.index.searchsorted(pair["ts"].dt.floor("min"), side="left") - 1
            ok = (pos >= 0) & (pair["ts"].to_numpy() <= frame.index[-1] + pd.Timedelta(minutes=1))
            bar_spread = s.to_numpy()[pos[ok]]
            mids = mid_spread[ok]
            diff = bar_spread - mids
            # changes over 10 snapshots (~5 min), so a bar that has not moved yet does not dominate
            step = 10
            dc = np.corrcoef(np.diff(bar_spread[::step]), np.diff(mids[::step]))[0, 1]
            dev_b = bar_spread - bar_spread.mean()
            dev_m = mids - mids.mean()
            print(f"bars vs book mids ({ok.sum()} snapshots {pair['ts'].min():%m-%d %H:%M}.."
                  f"{pair['ts'].max():%m-%d %H:%M} UTC): mid spread mean {mids.mean():+.2f} sd {mids.std():.2f}; "
                  f"bar-mid diff mean {diff.mean():+.2f} sd {diff.std():.2f}, |diff| p90 {np.quantile(abs(diff), 0.9):.2f} "
                  f"p99 {np.quantile(abs(diff), 0.99):.2f} bps; corr of ~5-min changes {dc:.2f}; "
                  f"sd of level around sample mean: bars {dev_b.std():.2f} vs mids {dev_m.std():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
