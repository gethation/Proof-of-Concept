"""Grid search on the night-to-open catch-up, the perp leg costed on mexc's
and bitget's books together.

    python scripts/research/tw_perp_night_grid.py

tw_perp_basis.py found one effect that survives next-bucket fills: mexc's UMC
perp drifts from CCF during the night and snaps back at the 09:00 TW open.
Its rule was one cell, partly picked after looking (|signal| > 100 over the
last 30 minutes, entered in the night's last bucket, out at 09:30). This
script lays out the neighbourhood:

    entry threshold   |signal| > 50 .. 200 bps
    signal lookback   15 / 30 / 60 minutes before the entry bucket
    entry time        04:00 / 04:30 / 05:00 (the night's last bucket)
    exit time         08:50 .. 13:45
    reference         previous day session's median / its last 30 minutes
    size              1 / 5 / 10 CCF lots

Fourteen nights cannot pick a cell honestly, so the selection itself is
scored too: leave-one-night-out and expanding-window, each night traded with
the cell that did best on the other (earlier) nights.

The perp leg's cost comes from one book merging mexc's and bitget's levels:
a level costs its distance from its own venue's mid plus that venue's taker
fee, and a fill takes the cheapest levels across both. Both contracts are one
Taiwan share and their basis to CCF correlates 0.96-0.99 at night (10-19 on),
so the gross is mexc's basis for the whole leg; bitget has 3 nights of its
own. Book costs are medians of the 3-minute snapshots in the window each fill
falls in, so they rest on the few mornings sampled (printed with the table).
CCF's cost is the registry's per-lot book at any size: its depth at 05:00 is
not measured.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tw_perp_basis as T  # noqa: E402

OUT = T.OUT
SHARES = T.FUTURES["CCF"][1]

THRESHOLDS = (50, 75, 100, 125, 150, 200)
LOOKBACKS = (15, 30, 60)          # minutes of buckets before the entry bucket
ENTRIES = ("04:00", "04:30", "05:00")
EXITS = ("08:50", "09:00", "09:05", "09:10", "09:15", "09:20", "09:30", "09:45",
         "10:00", "10:30", "11:00", "12:00", "13:45")
REFS = ("day_median", "day_close")
SIZES = (1, 5, 10)                # CCF lots; the perp leg matches the notional
BOOKS = {"mexc": ("mexc",), "bitget": ("bitget",), "mexc+bitget": ("mexc", "bitget")}
BASE = {"k": 100, "lookback": 30, "entry": "05:00", "exit": "09:30", "ref": "day_median"}
MIN_TRADES = 4                    # a cell must trade this often to be selectable

# where on the Taipei clock each fill's book cost is measured (minutes, [lo, hi))
WINDOWS = {"04:00-05:00": (240, 300), "08:45-09:00": (525, 540), "09:00-09:15": (540, 555),
           "09:15-10:00": (555, 600), "10:00-13:45": (600, 825)}


def minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def exit_window(hhmm: str) -> str:
    m = minutes(hhmm)
    return ("08:45-09:00" if m <= 540 else "09:00-09:15" if m <= 555
            else "09:15-10:00" if m <= 600 else "10:00-13:45")


# --- the merged book ------------------------------------------------------------

def side_cost(books: dict, usd: float, side: str) -> float:
    """Taker cost of ``usd`` on one side, bps, across every venue in ``books``."""
    levels = []
    for venue, (bids, asks) in books.items():
        mid = (bids[0][0] + asks[0][0]) / 2
        fee = T.PERP_FEES[venue][0]
        for p, q in (asks if side == "buy" else bids):
            away = (p / mid - 1) if side == "buy" else (1 - p / mid)
            levels.append((away * 1e4 + fee, p * q))
    levels.sort()
    rem, total = usd, 0.0
    for bps, n in levels:
        take = min(n, rem)
        total += take * bps
        rem -= take
        if rem <= 1e-9:
            return total / usd
    return np.nan


def book_costs(snaps: pd.DataFrame, lot_usd: float) -> pd.DataFrame:
    """Per-side cost (fee included) by window, book and size: median over rounds."""
    s = snaps[snaps["venue"].isin(["mexc", "bitget"])].sort_index()
    tp = s.index.tz_convert(T.TZ)
    s = s[tp.dayofweek <= 4]
    # one sampler pass snapshots every venue within seconds; passes are 3 minutes apart
    rnd = s.index.to_series().diff().gt(pd.Timedelta("60s")).cumsum().to_numpy()
    rows = []
    for _, g in s.groupby(rnd):
        t = g.index[0].tz_convert(T.TZ)
        m = t.hour * 60 + t.minute
        win = next((w for w, (lo, hi) in WINDOWS.items() if lo <= m < hi), None)
        if win is None:
            continue
        have = {r["venue"]: (r["bids"], r["asks"]) for _, r in g.iterrows()}
        for book, venues in BOOKS.items():
            if not all(v in have for v in venues):
                continue
            sub = {v: have[v] for v in venues}
            for size in SIZES:
                usd = size * lot_usd
                rows.append({"window": win, "book": book, "size": size, "date": t.date(),
                             "cost": (side_cost(sub, usd, "buy") + side_cost(sub, usd, "sell")) / 2})
    d = pd.DataFrame(rows)
    out = d.groupby(["window", "book", "size"]).agg(
        cost=("cost", "median"), rounds=("cost", "size"),
        unfilled_pct=("cost", lambda x: x.isna().mean() * 100), days=("date", "nunique"))
    return out


# --- the nights -------------------------------------------------------------------

def nights(j: pd.DataFrame) -> list[dict]:
    """Each night that runs straight into a day session, with the day before it."""
    j = j.copy()
    j["run"] = T.session_runs(j)
    day = j[j["session"] == "day"]
    day_end = day.groupby("run").apply(lambda q: q.index[-1], include_groups=False)
    night = j[j["session"] != "day"]
    out = []
    for _, q in night.groupby(night.index.to_series().diff().gt(pd.Timedelta("2h")).cumsum()):
        end = q.index[-1]
        nxt = j[(j.index > end) & (j["session"] == "day")]
        if nxt.empty or nxt.index[0] - end > pd.Timedelta("5h"):
            continue  # a weekend or holiday sits between them
        prev = day_end[day_end < q.index[0]]
        if prev.empty:
            continue
        out.append({"end": end, "d0": end.normalize(), "night": q,
                    "prev_day": day[day["run"] == prev.index[-1]],
                    "next_day": nxt[nxt["run"] == nxt["run"].iloc[0]]})
    return out


def entries(ns: list[dict]) -> pd.DataFrame:
    """One row per night x reference x entry time x lookback: the signal and the fill."""
    rows = []
    for i, n in enumerate(ns):
        q, pdy = n["night"], n["prev_day"]
        refs = {"day_median": pdy["basis_bps"].median(),
                "day_close": pdy[pdy.index > pdy.index[-1] - pd.Timedelta("30min")]["basis_bps"].median()}
        for e in ENTRIES:
            at = n["d0"] + pd.Timedelta(minutes=minutes(e))
            cand = q[(q.index <= at) & (q.index > at - pd.Timedelta("30min"))]
            if cand.empty:
                continue
            t = cand.index[-1]
            for lb in LOOKBACKS:
                w = q[(q.index >= t - pd.Timedelta(minutes=lb)) & (q.index < t)]["basis_bps"]
                if len(w) < 2:
                    continue
                for ref, rv in refs.items():
                    rows.append({"night": i, "end": n["end"], "ref": ref, "entry": e, "lookback": lb,
                                 "t_in": t, "signal": w.median() - rv, "basis_in": q.at[t, "basis_bps"],
                                 "fut_in": q.at[t, "fut"]})
    return pd.DataFrame(rows)


def exits(ns: list[dict]) -> pd.DataFrame:
    rows = []
    for i, n in enumerate(ns):
        d = n["next_day"]
        for x in EXITS:
            q = d[d.index <= n["d0"] + pd.Timedelta(minutes=minutes(x))]
            if len(q):
                rows.append({"night": i, "exit": x, "t_out": q.index[-1],
                             "basis_out": q["basis_bps"].iloc[-1], "fut_out": q["fut"].iloc[-1]})
    return pd.DataFrame(rows)


def trades(en: pd.DataFrame, ex: pd.DataFrame, costs: pd.DataFrame, fund: pd.Series) -> pd.DataFrame:
    """Every night x cell x size x book with a signal past the smallest threshold."""
    t = en[en["signal"].abs() > min(THRESHOLDS)].merge(ex, on="night")
    t["pos"] = -np.sign(t["signal"])  # +1 = long the basis = long the perp
    t["gross"] = t["pos"] * (t["basis_out"] - t["basis_in"])
    t["ccf_cost"] = (t["fut_in"].map(lambda p: T.futures_cost_bps("CCF", p))
                     + t["fut_out"].map(lambda p: T.futures_cost_bps("CCF", p)))
    fr = [fund[(fund.index > a.tz_convert("UTC")) & (fund.index <= b.tz_convert("UTC"))].sum()
          for a, b in zip(t["t_in"], t["t_out"])]
    t["funding"] = -t["pos"] * np.array(fr) * 1e4
    t["window_out"] = t["exit"].map(exit_window)
    parts = []
    for (book, size), _ in costs.groupby(level=["book", "size"]):
        c = costs.xs((book, size), level=["book", "size"])["cost"]
        if "04:00-05:00" not in c.index:
            continue
        p = t.copy()
        p["book"], p["size"] = book, size
        p["perp_cost"] = c["04:00-05:00"] + p["window_out"].map(c)
        parts.append(p)
    t = pd.concat(parts, ignore_index=True)
    t["cost"] = t["ccf_cost"] + t["perp_cost"]
    t["net"] = t["gross"] + t["funding"] - t["cost"]
    return t


# --- grid and selection -------------------------------------------------------------

CELL = ["k", "lookback", "entry", "exit", "ref"]


def grid(t: pd.DataFrame, n_nights: int) -> pd.DataFrame:
    rows = []
    for k in THRESHOLDS:
        q = t[t["signal"].abs() > k]
        for key, g in q.groupby(["lookback", "entry", "exit", "ref", "book", "size"]):
            rows.append(dict(zip(["lookback", "entry", "exit", "ref", "book", "size"], key), k=k,
                             trades=len(g), right_way=(g["gross"] > 0).mean() * 100,
                             gross=g["gross"].mean(), cost=g["cost"].mean(), net=g["net"].mean(),
                             net_med=g["net"].median(), net_sum=g["net"].sum(), worst=g["net"].min(),
                             t_stat=g["net"].mean() / (g["net"].std(ddof=1) / np.sqrt(len(g))) if len(g) > 2 else np.nan,
                             per_night=g["net"].sum() / n_nights))
    return pd.DataFrame(rows)


def per_night(t: pd.DataFrame, k: int, lookback: int, entry: str, exit: str, ref: str) -> pd.Series:
    q = t[(t["signal"].abs() > k) & (t["lookback"] == lookback) & (t["entry"] == entry)
          & (t["exit"] == exit) & (t["ref"] == ref)]
    return q.set_index("night")["net"]


def selection(t: pd.DataFrame, n_nights: int, warmup: int = 5) -> dict:
    """Score picking the best cell: leave-one-out and expanding, net bps per night."""
    cells = list(itertools.product(THRESHOLDS, LOOKBACKS, ENTRIES, EXITS, REFS))
    nets = {c: per_night(t, *c).reindex(range(n_nights), fill_value=0.0) for c in cells}
    traded = {c: per_night(t, *c).index for c in cells}
    m = pd.DataFrame(nets)  # nights x cells, 0 where the cell did not trade
    out = {}
    loo, picks = [], []
    for i in range(n_nights):
        other = m.drop(index=i)
        ok = [c for c in cells if len(traded[c].difference([i])) >= MIN_TRADES]
        best = other[ok].sum().idxmax()
        loo.append(m.at[i, best])
        picks.append(best)
    out["leave-one-out"] = (np.mean(loo), pd.Series(picks).value_counts().head(3).to_dict(), loo)
    exp, picks = [], []
    for i in range(warmup, n_nights):
        past = m.iloc[:i]
        ok = [c for c in cells if (traded[c] < i).sum() >= min(MIN_TRADES, 3)]
        if not ok:
            continue
        best = past[ok].sum().idxmax()
        exp.append(m.at[i, best])
        picks.append(best)
    out[f"expanding (from night {warmup + 1})"] = (np.mean(exp), pd.Series(picks).value_counts().head(3).to_dict(), exp)
    base = tuple(BASE[c] for c in CELL)
    out["base cell, all nights"] = (m[base].mean(), {base: n_nights}, m[base].tolist())
    out[f"base cell, nights {warmup + 1}+"] = (m[base].iloc[warmup:].mean(), {base: n_nights - warmup},
                                              m[base].iloc[warmup:].tolist())
    return out


def slices(g: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Vary one parameter, hold the others at the base cell."""
    out = []
    for p in CELL:
        q = g
        for o in CELL:
            if o != p:
                q = q[q[o] == BASE[o]]
        out.append((p, q.set_index(p)[["trades", "right_way", "gross", "cost", "net", "net_med", "worst",
                                        "t_stat", "per_night"]].sort_index(
            key=(lambda s: s.map(minutes)) if p in ("entry", "exit") else None)))
    return out


def volumes(window: tuple[str, str]) -> pd.DataFrame:
    """Traded notional per weekday in a Taipei clock window, USD, both venues."""
    lo, hi = (minutes(x) for x in window)
    rows = {}
    for key in ("mexc", "bitget"):
        d = T.perp_bars(key)
        tp = d.index
        m = tp.hour * 60 + tp.minute
        q = d[(m >= lo) & (m < hi) & (tp.dayofweek <= 4) & (tp >= pd.Timestamp("2026-10-20", tz=T.TZ))]
        rows[key] = (q["close"] * q["volume_base"]).groupby(q.index.date).sum()
    v = pd.DataFrame(rows).fillna(0.0)
    v["total"] = v.sum(axis=1)
    return v


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    lines = []

    def emit(title: str, obj) -> None:
        text = obj.to_string() if hasattr(obj, "to_string") else str(obj)
        lines.append(f"\n=== {title} ===\n{text}")
        print(lines[-1], flush=True)

    usdttwd = T.fx()
    px = T.futures_bars("CCF")["close"].iloc[-1]
    lot_usd = px * SHARES / usdttwd.iloc[-1]
    costs = book_costs(T.book_snapshots(), lot_usd)
    emit(f"perp cost per side incl. taker fee, bps, at 1 / 5 / 10 CCF lots (1 lot = ${lot_usd:,.0f}); "
         "median of 3-minute rounds, weekdays", costs["cost"].unstack(["book"]).unstack("size").round(1))
    emit("rounds and mornings behind each window (merged book, 1 lot)",
         costs.xs(("mexc+bitget", 1), level=["book", "size"])[["rounds", "days", "unfilled_pct"]])
    emit("traded notional, USD per weekday since 10-20: 04:00-05:00", volumes(("04:00", "05:00")).round(0))
    emit("traded notional, USD per weekday since 10-20: 09:00-10:00", volumes(("09:00", "10:00")).round(0))

    j = T.basis("CCF", "mexc", usdttwd)
    ns = nights(j)
    en, ex = entries(ns), exits(ns)
    t = trades(en, ex, costs, T.funding("mexc"))
    n = len(ns)
    emit(f"nights: {n}, {ns[0]['end']:%m-%d} .. {ns[-1]['end']:%m-%d}", pd.Series(
        {i: f"{x['end']:%m-%d}" for i, x in enumerate(ns)}))

    g = grid(t, n)
    g.to_csv(OUT / "night_grid.csv", index=False)
    main_book = g[(g["book"] == "mexc+bitget") & (g["size"] == 1)]
    for p, s in slices(main_book):
        emit(f"merged book, 1 lot: vary {p}, rest at the base cell {BASE}", s.round(1))
    top = main_book[main_book["trades"] >= MIN_TRADES].sort_values("per_night", ascending=False)
    emit(f"merged book, 1 lot: top 20 cells by net bps per night (>= {MIN_TRADES} trades), of {len(main_book)}",
         top.head(20)[CELL + ["trades", "right_way", "gross", "cost", "net", "net_med", "worst", "t_stat",
                              "per_night"]].round(1).to_string(index=False))
    share = (main_book[main_book["trades"] >= MIN_TRADES]["net"] > 0).mean() * 100
    emit("merged book, 1 lot: share of cells (>= 4 trades) with positive mean net", f"{share:.0f}%")

    base = g
    for c in CELL:
        base = base[base[c] == BASE[c]]
    emit("base cell by book and size", base.set_index(["book", "size"])[
        ["trades", "gross", "cost", "net", "net_sum", "worst"]].round(1))

    tm = t[(t["book"] == "mexc+bitget") & (t["size"] == 1)]
    sel = selection(tm, n)
    emit("selection scored out of sample, merged book, 1 lot (net bps per night, 0 when flat)",
         pd.DataFrame({k: {"mean_per_night": round(v[0], 1), "most_picked": v[1],
                           "nights": [round(x) for x in v[2]]} for k, v in sel.items()}).T)
    (OUT / "night_grid_report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
