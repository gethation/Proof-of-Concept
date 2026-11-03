"""Can a 2303.TW-linked perp stand in for CCF during US RTH? Tracking vs the ADR.

ccf_umc trades only inside NYSE RTH, i.e. against CCF's night session. A
replacement for CCF has to move with the ADR in those hours. Compares CCF
night and the mexc/bitget/weex perps on 60-minute returns, on where each
catches up to the ADR's session move, and on the ADR premium each implies.

    python scripts/research/umc_perp_tw_leg.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "scripts" / "research"))
sys.path.insert(0, str(repo / "scripts"))
import umc_perp_report as R
pd.set_option("display.width", 200)
from lib import paths

adr = R.read_bars(paths.UMC_1M)
ccf = R.read_bars(paths.CCF1_1M)
fx = R.read_bars(paths.USDTTWD_1M).resample("1min").last().ffill()
ccf_usd = (ccf / fx.reindex(ccf.index).ffill()).dropna()
legs = {"CCF night": ccf_usd}
for k in ("mexc", "bitget", "weex"):
    legs[k] = R.read_perp(k)["close"]

def rth_hours(s):
    g = s.resample("60min").last().dropna()
    r = np.log(g).diff()
    r = r[g.index.to_series().diff() == pd.Timedelta("60min")]
    return r[R.us_rth(r.index)].dropna()

ra = rth_hours(adr)
print("60m returns inside US RTH vs the ADR (same hours only)")
rows = []
for name, s in legs.items():
    rl = rth_hours(s)
    j = pd.concat([ra.rename("a"), rl.rename("l")], axis=1, join="inner").dropna()
    j = j[j.index >= pd.Timestamp("2026-09-24", tz=R.TZ)]
    lag = pd.concat([ra.shift(1).rename("a1"), rl.rename("l")], axis=1, join="inner").dropna()
    lag = lag[lag.index.isin(j.index)]
    rows.append({"leg": name, "hours": len(j), "from": j.index.min().date(), "to": j.index.max().date(),
                 "corr": j.a.corr(j.l), "beta": j.l.cov(j.a) / j.a.var(),
                 "vol_ratio": j.l.std() / j.a.std(), "corr_to_prev_adr_hour": lag.a1.corr(lag.l)})
print(pd.DataFrame(rows).set_index("leg").round(2).to_string())

# where does the perp do its catching up? split each ADR session move into the
# perp's move during RTH and its move from the US close to 10:00 Taipei next day
print("\nper US session: ADR open->close vs perp over the same window and after it")
for name in ("mexc", "CCF night"):
    s = legs[name]
    out = []
    for d, grp in adr[R.us_rth(adr.index)].groupby(adr[R.us_rth(adr.index)].index.tz_convert("America/New_York").date):
        if len(grp) < 300:
            continue
        t0, t1 = grp.index[0], grp.index[-1]
        nxt = t1.normalize() + pd.Timedelta(hours=10)  # 10:00 Taipei after the US close
        try:
            p0 = s[:t0].iloc[-1]; p1 = s[:t1].iloc[-1]; p2 = s[:nxt].iloc[-1]
        except IndexError:
            continue
        if s.index[-1] < nxt or s[:t0].index[-1] < t0 - pd.Timedelta("30min"):
            continue
        out.append({"ny": d, "adr_rth": np.log(grp.iloc[-1] / grp.iloc[0]) * 1e4,
                    "leg_rth": np.log(p1 / p0) * 1e4, "leg_close_to_10tp": np.log(p2 / p1) * 1e4})
    o = pd.DataFrame(out)
    b_rth = (o.leg_rth * o.adr_rth).sum() / (o.adr_rth ** 2).sum()
    b_aft = (o.leg_close_to_10tp * o.adr_rth).sum() / (o.adr_rth ** 2).sum()
    print(f"{name}: {len(o)} sessions; beta of leg to ADR's session move: during RTH {b_rth:.2f}, "
          f"US close -> 10:00 Taipei {b_aft:.2f}")

# the premium the strategy trades, built from CCF vs from the perp, same minutes
print("\nADR premium in US RTH, bps (5 shares per ADR)")
j = pd.concat([adr.rename("a"), ccf_usd.rename("c"), legs["mexc"].rename("m")], axis=1, join="inner").dropna()
j = j[R.us_rth(j.index) & (j.index >= pd.Timestamp("2026-09-24", tz=R.TZ))]
pc = (j.a / (5 * j.c) - 1) * 1e4; pm = (j.a / (5 * j.m) - 1) * 1e4
day = j.index.tz_convert("America/New_York").date
print(pd.DataFrame({"with CCF": pc, "with mexc": pm}).describe().round(1).loc[["count", "mean", "std"]])
dm = lambda x: x - x.groupby(day).transform("mean")
print(f"within-session sd: CCF {dm(pc).std():.1f}, mexc {dm(pm).std():.1f}; "
      f"corr of the two premiums (demeaned per session) {dm(pc).corr(dm(pm)):.2f}")
