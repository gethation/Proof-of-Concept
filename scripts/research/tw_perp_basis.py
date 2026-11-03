"""TAIFEX stock futures against Taiwan-linked perps on the same share.

    python scripts/research/tw_perp_basis.py

CCF (UMC 2303, 2,000 sh; day and night session) against mexc UMCSTOCK,
bitget TWUMC and weex UMC; OZF (ASE 3711, 2,000 sh) and its 100-share mini
VPF (day session only -- neither trades at night) against bitget TWASX and
weex ASE. Both legs reference the same Taiwan share, so the basis

    perp (USDT) * USDT/TWD / futures (TWD) - 1

carries no ADR premium: whatever it does is the perp straying from the share
and coming back, or not. The questions, in order: how wide does the basis
swing, in which session, how fast does it come back, and does a plain
threshold rule on it clear both legs' costs.

Both legs are sampled on 5-minute buckets in which each of them printed (the
last trade of each), because bitget's perps trade in a minority of minutes and
a stale close against a fresh futures print is not a price anyone could hit.

Costs are taker, per side. Futures: CCF the registry's measured book
(``ccf_umc`` displacement), OZF and VPF half their 1-TWD tick (as the
adr-overnight study assumed), plus the 88-TWD fee and the 2e-5 tax -- on a
100-share VPF the fee alone is ~13 bps. Perps: the venue's taker fee plus half
the book crossing at one futures lot's notional, the median of the 3-minute
book snapshots in that session.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import umc_perp_report as R  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw" / "umc_perp"
OUT = REPO / "data" / "runs" / "study_tw_perp_basis"
TZ = R.TZ
BUCKET = "5min"

FUTURES = {
    #       bars                                 shares  night session
    "CCF": (paths.CCF1_1M,                       2000,   True),
    "OZF": (paths.TAIFEX / "ozf1_1m.csv",        2000,   False),
    "VPF": (paths.TAIFEX / "vpf1_1m.csv",        100,    False),
}
PAIRS = (("CCF", "mexc"), ("CCF", "bitget"), ("CCF", "weex"),
         ("OZF", "bitget_ase"), ("OZF", "weex_ase"),
         ("VPF", "bitget_ase"), ("VPF", "weex_ase"))
# taker / maker bps; bitget and mexc from their contract APIs (umc_perp_report),
# weex and both ASE contracts from ccxt market metadata, unconfirmed
PERP_FEES = {"mexc": (2.0, 0.0), "bitget": (6.0, 2.0), "weex": (8.0, 2.0),
             "bitget_ase": (6.0, 2.0), "weex_ase": (8.0, 2.0)}
TAIFEX_FEE_TWD = 88.0
TAIFEX_TAX = 2e-5
# TAIFEX stock-futures tick by price
TICKS = ((0, 0.01), (10, 0.05), (50, 0.1), (100, 0.5), (500, 1.0), (1000, 5.0))
ENTRY_BPS = (30, 50, 75, 100, 150, 200)
REF_WINDOW = "2D"  # trailing median the deviation is measured from


def tick(p: float) -> float:
    return [t for floor, t in TICKS if p >= floor][-1]


def session(ix: pd.DatetimeIndex) -> np.ndarray:
    """day / night (US RTH) / night (other) / closed, on the Taipei clock."""
    tp = ix.tz_convert(TZ)
    hm = tp.hour * 60 + tp.minute
    wd = tp.dayofweek
    day = (wd <= 4) & (hm >= 8 * 60 + 45) & (hm < 13 * 60 + 45)
    # night: Mon-Fri 15:00 -> 05:00 next morning
    night = ((wd <= 4) & (hm >= 15 * 60)) | ((wd >= 1) & (wd <= 5) & (hm < 5 * 60))
    rth = R.us_rth(ix)
    return np.select([day, night & rth, night], ["day", "night US RTH", "night other"], "closed")


# --- data ---------------------------------------------------------------------

def futures_bars(code: str) -> pd.DataFrame:
    path, _, _ = FUTURES[code]
    d = pd.read_csv(path, usecols=["timestamp", "close", "volume"])
    d.index = pd.DatetimeIndex(pd.to_datetime(d["timestamp"])).tz_convert(TZ)
    return d[d["volume"] > 0]


def perp_bars(key: str) -> pd.DataFrame:
    d = R.read_perp(key)
    return d[d["volume_base"] > 0]


def fx() -> pd.Series:
    return R.read_bars(paths.USDTTWD_1M).resample("1min").last().ffill()


def basis(code: str, key: str, usdttwd: pd.Series) -> pd.DataFrame:
    """Last trade of each leg per bucket, buckets where both printed."""
    f = futures_bars(code)["close"].resample(BUCKET, label="right", closed="right").last()
    p = perp_bars(key)["close"].resample(BUCKET, label="right", closed="right").last()
    j = pd.concat([f.rename("fut"), p.rename("perp")], axis=1, join="inner").dropna()
    j["fx"] = usdttwd.reindex(j.index, method="ffill")
    j = j.dropna()
    j["basis_bps"] = (j["perp"] * j["fx"] / j["fut"] - 1) * 1e4
    j["session"] = session(j.index - pd.Timedelta("1min"))  # label by the bucket's last minute
    return j[j["session"] != "closed"]


def funding(key: str) -> pd.Series:
    d = pd.read_csv(RAW / f"funding_{key}.csv").dropna()
    return pd.Series(d["rate"].to_numpy(), index=pd.to_datetime(d["ts"], unit="ms", utc=True))


# --- costs --------------------------------------------------------------------

def futures_cost_bps(code: str, price: float) -> float:
    """Taker cost per side, bps of notional."""
    _, shares, _ = FUTURES[code]
    if code == "CCF":
        reg = get_pair("ccf_umc").regimes[-1]
        book = reg.displacement * reg.displacement_ref_price / price * 100  # spread units -> bps
    else:
        book = tick(price) / 2 / price * 1e4
    return book + TAIFEX_FEE_TWD / (price * shares) * 1e4 + TAIFEX_TAX * 1e4


def book_snapshots() -> pd.DataFrame:
    rows = []
    files = sorted(glob.glob(str(RAW / "snapshots_*.jsonl.gz")) + glob.glob(str(RAW / "books_tw_*.jsonl.gz")))
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("venue") not in PERP_FEES or "error" in r or not r.get("bids") or not r.get("asks"):
                    continue
                b = sorted(r["bids"], key=lambda x: -x[0])
                a = sorted(r["asks"], key=lambda x: x[0])
                if b[0][0] >= a[0][0]:
                    continue
                rows.append({"venue": r["venue"], "ts": r["ts"], "bids": b, "asks": a})
    d = pd.DataFrame(rows)
    d.index = pd.DatetimeIndex(pd.to_datetime(d["ts"], unit="ms", utc=True)).tz_convert(TZ)
    d["session"] = session(d.index)
    return d.drop_duplicates(["venue", "ts"])


def perp_take_bps(snaps: pd.DataFrame, key: str, usd: float) -> pd.DataFrame:
    """Median half-crossing at ``usd`` per session, plus how often the book was too thin."""
    s = snaps[snaps["venue"] == key]
    out = []
    for _, r in s.iterrows():
        mid = (r["bids"][0][0] + r["asks"][0][0]) / 2
        vb, va = R._vwap(r["bids"], usd), R._vwap(r["asks"], usd)
        take = np.nan if vb is None or va is None else (va - vb) / mid / 2 * 1e4
        out.append({"session": r["session"], "take": take,
                    "spread": (r["asks"][0][0] - r["bids"][0][0]) / mid * 1e4})
    o = pd.DataFrame(out)
    if o.empty:
        return o
    g = o.groupby("session")
    return pd.DataFrame({"snapshots": g.size(), "spread_bps": g["spread"].median(),
                         "take_bps": g["take"].median(),
                         "pct_too_thin": g["take"].apply(lambda x: x.isna().mean() * 100)})


# --- dynamics -----------------------------------------------------------------

def session_runs(j: pd.DataFrame) -> pd.Series:
    """An id per contiguous stretch of one session (a new id after any gap > 1h)."""
    new = (j["session"] != j["session"].shift()) | (j.index.to_series().diff() > pd.Timedelta("1h"))
    return new.cumsum()


def dynamics(j: pd.DataFrame) -> pd.DataFrame:
    j = j.copy()
    j["run"] = session_runs(j)
    j["dev"] = j["basis_bps"] - j.groupby("run")["basis_bps"].transform("mean")
    rows = []
    for name, q in j.groupby("session"):
        lag = q.groupby("run")["dev"].shift()
        ok = lag.notna()
        phi = np.polyfit(lag[ok], q.loc[ok, "dev"], 1)[0] if ok.sum() > 20 else np.nan
        half = np.log(0.5) / np.log(phi) * 5 if 0 < phi < 1 else np.nan
        rows.append({"session": name, "buckets": len(q), "runs": q["run"].nunique(),
                     "basis_med": q["basis_bps"].median(), "basis_sd": q["basis_bps"].std(),
                     "within_run_sd": q["dev"].std(), "ar1_5m": phi, "half_life_min": half})
    return pd.DataFrame(rows).set_index("session")


def open_gap(j: pd.DataFrame) -> dict:
    """CCF only: does the night's closing basis carry into the next day session?"""
    j = j.copy()
    j["run"] = session_runs(j)
    last = j.groupby("run").agg(session=("session", "last"), end=("basis_bps", "last"),
                                start=("basis_bps", "first"), mean=("basis_bps", "mean"))
    pairs = []
    for i in range(1, len(last)):
        prev, cur = last.iloc[i - 1], last.iloc[i]
        if prev["session"].startswith("night") and cur["session"] == "day":
            pairs.append((prev["end"], cur["start"], cur["mean"]))
    if len(pairs) < 5:
        return {}
    p = np.array(pairs)
    return {"nights": len(p), "corr_night_close_vs_day_open": np.corrcoef(p[:, 0], p[:, 1])[0, 1],
            "corr_night_close_vs_day_mean": np.corrcoef(p[:, 0], p[:, 2])[0, 1],
            "sd_night_close": p[:, 0].std(), "sd_day_mean": p[:, 2].std()}


# --- the night-to-open catch-up (CCF only) -----------------------------------

EXIT_MARKS = ("08:50", "09:00", "09:15", "09:30", "10:00", "13:45")


def night_to_open(j: pd.DataFrame) -> pd.DataFrame:
    """One row per night that runs straight into a day session (no weekend).

    The deviation is the basis minus the previous day session's median, where
    the perp and the share it tracks last agreed. ``signal`` is its median over
    the 30 minutes before the night's last bucket; ``fill`` is that last
    bucket (CCF's final prints before 05:00), so the print that fills is not
    the one that decided. The marks are the deviation at each time next day."""
    j = j.copy()
    j["run"] = session_runs(j)
    day_med = j[j["session"] == "day"].groupby("run")["basis_bps"].median()
    day_end = j[j["session"] == "day"].groupby("run").apply(lambda q: q.index[-1], include_groups=False)
    rows = []
    night = j[j["session"] != "day"]
    for _, q in night.groupby(night.index.to_series().diff().gt(pd.Timedelta("2h")).cumsum()):
        end = q.index[-1]
        nxt = j[(j.index > end) & (j["session"] == "day")]
        if nxt.empty or nxt.index[0] - end > pd.Timedelta("5h"):
            continue  # a weekend or holiday sits between them
        prev = day_end[day_end < q.index[0]]
        if prev.empty:
            continue
        ref = day_med[prev.index[-1]]
        sig = j[(j.index >= end - pd.Timedelta("35min")) & (j.index < end)]["basis_bps"].median()
        day = nxt[nxt["run"] == nxt["run"].iloc[0]]
        d0 = day.index[0].normalize()
        row = {"night_end": end, "ref": ref, "signal": sig - ref, "fill": j.at[end, "basis_bps"] - ref,
               "fut_fill": j.at[end, "fut"]}
        for m in EXIT_MARKS:
            q2 = day[day.index <= d0 + pd.Timedelta(hours=int(m[:2]), minutes=int(m[3:]))]
            row[m] = q2["basis_bps"].iloc[-1] - ref if len(q2) else np.nan
            row[f"fut_{m}"] = q2["fut"].iloc[-1] if len(q2) else np.nan
            row[f"t_{m}"] = q2.index[-1] if len(q2) else pd.NaT
        w = day[(day.index > d0 + pd.Timedelta(hours=9)) & (day.index <= d0 + pd.Timedelta(hours=9, minutes=30))]
        row["09:00-09:30 median"] = w["basis_bps"].median() - ref if len(w) else np.nan
        row["fut_09:00-09:30 median"] = w["fut"].median() if len(w) else np.nan
        row["t_09:00-09:30 median"] = w.index[-1] if len(w) else pd.NaT
        rows.append(row)
    return pd.DataFrame(rows)


def night_to_open_rule(n: pd.DataFrame, perp_cost: dict, fund: pd.Series) -> pd.DataFrame:
    """Trade the catch-up: at the night's last bucket, take the side that
    profits if the deviation closes; out at an exit mark next morning."""
    out = []
    for k in (50, 100, 150):
        q = n[n["signal"].abs() > k]
        for m in EXIT_MARKS[1:] + ("09:00-09:30 median",):
            if q.empty:
                continue
            pos = -np.sign(q["signal"])  # +1 = long the basis = long the perp
            gross = pos * (q[m] - q["fill"])
            cost = (q["fut_fill"].map(lambda p: futures_cost_bps("CCF", p))
                    + q[f"fut_{m}"].map(lambda p: futures_cost_bps("CCF", p))
                    + perp_cost.get("night other", np.nan) + perp_cost.get("day", np.nan))
            fr = [fund[(fund.index > a.tz_convert("UTC")) & (fund.index <= b.tz_convert("UTC"))].sum()
                  for a, b in zip(q["night_end"], q[f"t_{m}"])]
            fbps = -pos * np.array(fr) * 1e4
            net = gross + fbps - cost
            out.append({"entry_bps": k, "exit": m, "nights": len(q), "right_way": (gross > 0).mean() * 100,
                        "gross_mean": gross.mean(), "gross_med": gross.median(), "cost": cost.mean(),
                        "funding": fbps.mean(), "net_mean": net.mean(), "net_sum": net.sum(),
                        "net_worst": net.min()})
    return pd.DataFrame(out).set_index(["entry_bps", "exit"])


MORNING_MARKS = ("09:15", "09:30", "10:00")


def morning(j: pd.DataFrame) -> pd.DataFrame:
    """Day session only, so it needs no night session (OZF and VPF have none):
    the deviation from the previous day session's median at 08:50, once both
    markets are open, filled at 08:55, and its value at each exit mark."""
    j = j.copy()
    j["run"] = session_runs(j)
    day = j[j["session"] == "day"]
    rows = []
    runs = list(day.groupby("run"))
    for (_, a), (_, b) in zip(runs, runs[1:]):
        d0 = b.index[0].normalize()

        def at(hh: int, mm: int) -> pd.DataFrame:
            return b[b.index <= d0 + pd.Timedelta(hours=hh, minutes=mm)]

        s, f = at(8, 50), at(8, 55)
        if s.empty or f.empty or s.index[-1] == f.index[-1]:
            continue  # a leg did not print in both opening buckets
        ref = a["basis_bps"].median()
        row = {"day": d0, "signal": s["basis_bps"].iloc[-1] - ref, "fill": f["basis_bps"].iloc[-1] - ref,
               "fut_fill": f["fut"].iloc[-1]}
        for m in MORNING_MARKS:
            x = at(int(m[:2]), int(m[3:]))
            row[m], row[f"fut_{m}"] = x["basis_bps"].iloc[-1] - ref, x["fut"].iloc[-1]
        rows.append(row)
    return pd.DataFrame(rows)


def morning_rule(d: pd.DataFrame, code: str, perp_cost_day: float) -> pd.DataFrame:
    out = []
    for k in (50, 100):
        q = d[d["signal"].abs() > k]
        for m in MORNING_MARKS:
            if q.empty:
                continue
            gross = -np.sign(q["signal"]) * (q[m] - q["fill"])
            cost = (q["fut_fill"].map(lambda p: futures_cost_bps(code, p))
                    + q[f"fut_{m}"].map(lambda p: futures_cost_bps(code, p)) + 2 * perp_cost_day)
            net = gross - cost
            out.append({"entry_bps": k, "exit": m, "mornings": len(q), "right_way": (gross > 0).mean() * 100,
                        "gross_mean": gross.mean(), "gross_med": gross.median(), "cost": cost.mean(),
                        "net_mean": net.mean(), "net_sum": net.sum()})
    return pd.DataFrame(out).set_index(["entry_bps", "exit"]) if out else pd.DataFrame()


# --- a plain threshold rule ---------------------------------------------------

def reference(j: pd.DataFrame, by_session: bool) -> pd.Series:
    """Trailing median of the basis, excluding the current bucket; per session
    when the basis sits at a different level in each."""
    if not by_session:
        return j["basis_bps"].rolling(REF_WINDOW).median().shift()
    ref = pd.Series(np.nan, index=j.index)
    for _, q in j.groupby("session"):
        ref.loc[q.index] = q["basis_bps"].rolling(REF_WINDOW).median().shift()
    return ref


# variants, each stricter than the last: (fill one bucket after the signal,
# per-session reference, flat at the end of every session run)
VARIANTS = {"A same-bucket fill": (0, False, False),
            "B next-bucket fill": (1, False, False),
            "C + per-session ref": (1, True, False),
            "D + flat each session": (1, True, True)}


def backtest(j: pd.DataFrame, code: str, cost_by_session: dict, entry_bps: float,
             fund: pd.Series, delay: int = 0, by_session: bool = False,
             flat: bool = False) -> pd.DataFrame:
    """Short the basis (sell perp, buy futures) when it sits ``entry_bps`` over
    its trailing median, long it when under; out when it crosses back.
    Acts only on buckets where both legs printed, so never in a closed market.

    ``delay`` = 1 fills at the next bucket's prints, so a signal made of one
    print's bid-ask bounce does not also set its own fill price."""
    dev = (j["basis_bps"] - reference(j, by_session)).to_numpy()
    b = j["basis_bps"].to_numpy()
    fut = j["fut"].to_numpy()
    leg = np.log(j["perp"] * j["fx"]).to_numpy()
    lf = np.log(j["fut"]).to_numpy()
    ses = j["session"].to_numpy()
    run = session_runs(j).to_numpy()
    ix = j.index
    n = len(j)
    trades, pos, e = [], 0, None

    def close(i: int) -> None:
        fr = fund[(fund.index > ix[e].tz_convert("UTC")) & (fund.index <= ix[i].tz_convert("UTC"))].sum()
        cost = (futures_cost_bps(code, fut[e]) + futures_cost_bps(code, fut[i])
                + cost_by_session.get(ses[e], np.nan) + cost_by_session.get(ses[i], np.nan))
        trades.append({"entry": ix[e], "exit": ix[i], "dir": pos, "entry_session": ses[e],
                       "exit_session": ses[i], "hold_h": (ix[i] - ix[e]) / pd.Timedelta("1h"),
                       "gross_bps": pos * (b[i] - b[e]),
                       "perp_leg_bps": pos * (leg[i] - leg[e]) * 1e4,
                       "fut_leg_bps": -pos * (lf[i] - lf[e]) * 1e4,
                       # long the basis = long the perp: pays positive funding
                       "funding_bps": -pos * fr * 1e4, "cost_bps": cost})

    for i in range(n - delay):
        last_of_run = i + 1 == n or run[i + 1] != run[i]
        if pos != 0 and flat and last_of_run:
            close(i)
            pos = 0
            continue
        if np.isnan(dev[i]):
            continue
        f = i + delay  # the bucket whose prints fill
        if flat and run[f] != run[i]:
            continue
        if pos == 0:
            if dev[i] > entry_bps:
                pos, e = -1, f
            elif dev[i] < -entry_bps:
                pos, e = 1, f
            continue
        if i >= e and ((pos == -1 and dev[i] <= 0) or (pos == 1 and dev[i] >= 0)):
            close(f)
            pos = 0
    t = pd.DataFrame(trades)
    if len(t):
        t["net_bps"] = t["gross_bps"] + t["funding_bps"] - t["cost_bps"]
    return t


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    usdttwd = fx()
    snaps = book_snapshots()
    lines = []

    def emit(title: str, obj) -> None:
        text = obj.to_string() if hasattr(obj, "to_string") else json.dumps(obj, indent=1, default=str)
        lines.append(f"\n=== {title} ===\n{text}")
        print(lines[-1], flush=True)

    # lot notionals at the latest prices
    lots = {}
    for code, (_, shares, _) in FUTURES.items():
        f = futures_bars(code)
        px = f["close"].iloc[-1]
        lots[code] = {"price_twd": px, "lot_usd": px * shares / usdttwd.iloc[-1],
                      "cost_per_side_bps": futures_cost_bps(code, px),
                      "of_which_fee_bps": TAIFEX_FEE_TWD / (px * shares) * 1e4,
                      "bars_from": f.index[0].date(), "bars_to": f.index[-1]}
    emit("futures legs at the latest price", pd.DataFrame(lots).T)

    books, costs = [], {}
    for code, key in PAIRS:
        tb = perp_take_bps(snaps, key, lots[code]["lot_usd"])
        if tb.empty:
            continue
        tb["fee_bps"] = PERP_FEES[key][0]
        tb["cost_per_side_bps"] = tb["take_bps"] + tb["fee_bps"]
        costs[(code, key)] = (2 * tb["cost_per_side_bps"]).to_dict()  # both sides of the perp
        tb.insert(0, "pair", f"{code}/{key}")
        books.append(tb)
    emit("perp books at one futures lot, median per session (snapshots so far)", pd.concat(books))

    dyn, gaps, grid, all_trades = [], {}, [], []
    for code, key in PAIRS:
        j = basis(code, key, usdttwd)
        if len(j) < 50:
            continue
        d = dynamics(j)
        d.insert(0, "pair", f"{code}/{key}")
        d["from"], d["to"] = j.index[0].date(), j.index[-1].date()
        dyn.append(d)
        if code == "CCF":
            gaps[f"{code}/{key}"] = open_gap(j)
            n = night_to_open(j)
            if len(n) >= 3:
                big = n[n["signal"].abs() > 100]
                still = big[list(EXIT_MARKS)].div(big["fill"], axis=0).median()
                show = n[["night_end", "signal", "fill", *EXIT_MARKS]].copy()
                show["night_end"] = show["night_end"].dt.strftime("%m-%d %H:%M")
                emit(f"CCF/{key}: deviation from the previous day's median basis, each night into the next "
                     f"morning (bps); share still open after the fill, median of {len(big)} nights "
                     f"with |signal| > 100: " + ", ".join(f"{m} {v:.2f}" for m, v in still.items()),
                     show.round(0).set_index("night_end"))
                if not key.startswith("weex"):
                    emit(f"CCF/{key}: the catch-up as a trade (bps per night, both legs' costs, funding)",
                         night_to_open_rule(n, {s: c / 2 for s, c in costs.get((code, key), {}).items()},
                                            funding(key)).round(1))
        mo = morning(j)
        if len(mo):
            day_cost = costs.get((code, key), {}).get("day", np.nan) / 2
            emit(f"{code}/{key}: the morning catch-up, day session only (deviation at 08:50, fill 08:55); "
                 f"perp cost per side at the open {day_cost:.1f} bps", morning_rule(mo, code, day_cost).round(1))
        if key.startswith("weex"):
            continue  # its book costs 370-650 bps a side: no rule survives it
        fund = funding(key)
        days = (j.index[-1] - j.index[0]) / pd.Timedelta("1D")
        # the perp's cost per side by session; futures' at each fill's price
        perp_cost = {s: c / 2 for s, c in costs.get((code, key), {}).items()}
        for vname, (delay, by_ses, flat) in VARIANTS.items():
            for k in ENTRY_BPS:
                t = backtest(j, code, perp_cost, k, fund, delay, by_ses, flat)
                row = {"pair": f"{code}/{key}", "variant": vname, "entry_bps": k, "trades": len(t)}
                if len(t):
                    t.insert(0, "pair", f"{code}/{key}")
                    t["variant"], t["entry_bps"] = vname, k
                    all_trades.append(t)
                    row.update({"per_week": len(t) / days * 7, "gross": t["gross_bps"].mean(),
                                "perp_leg": t["perp_leg_bps"].mean(), "fut_leg": t["fut_leg_bps"].mean(),
                                "cost": t["cost_bps"].mean(), "funding": t["funding_bps"].mean(),
                                "net": t["net_bps"].mean(), "net_sum": t["net_bps"].sum(),
                                "win_pct": (t["net_bps"] > 0).mean() * 100,
                                "hold_h_med": t["hold_h"].median(),
                                "pct_cost_unknown": t["cost_bps"].isna().mean() * 100})
                grid.append(row)
    emit("basis by session (5-minute buckets where both legs printed)", pd.concat(dyn).round(2))
    emit("CCF: night's closing basis vs the next day session", gaps)
    g = pd.DataFrame(grid).set_index(["pair", "variant", "entry_bps"])
    emit(f"threshold rule on the deviation from the trailing {REF_WINDOW} median (bps per trade)", g.round(1))
    if all_trades:
        t = pd.concat(all_trades)
        t.to_csv(OUT / "trades.csv", index=False)
        by = t.groupby(["pair", "variant", "entry_bps", "entry_session"]).agg(
            trades=("net_bps", "size"), gross=("gross_bps", "mean"), perp_leg=("perp_leg_bps", "mean"),
            fut_leg=("fut_leg_bps", "mean"), net=("net_bps", "mean"))
        emit("rule by entry session", by.round(1))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
