"""Check the ccf_umcperp grid against CCF's real book, from Project Lux's live quotes.

    python scripts/research/umc_perp_lux_quotes.py

The grid fills CCF at the next bar's last-trade print and charges half a tick
on top. umc_perp_grid_check.py showed most of that profit goes when every fill
is moved 5 minutes later, which says the prints bounce -- but moving a fill
5 minutes also moves it off the signal. Project Lux records Fubon's CCF book
about once a second while it runs, Taipei 21:30-04:00 (US RTH), so inside
that window the real executable price is known. This script:

* builds per-minute CCF quotes from Lux's ``market_ticks`` (read only): the
  book at the first sample of the minute (the engine's fill-at-open) and at
  the last (its signal-at-close), five levels deep;
* keeps a minute only where Lux's contract is the month data/bars/taifex/ccf1
  traded then (Lux rolls days before ccf1 does);
* re-prices every CCF fill that lands in a covered minute at the side of the
  book it would have hit, walking the levels for the trade's contracts, and
  refunds the half tick the engine charged for it (the book already holds
  it). Fills outside the window keep the engine's print + half tick.

Three versions per cell: A the engine as is; B A's trades with covered CCF
fills at the book; C signals too on CCF's mid wherever covered (the spread is
rebuilt from the mid, and a covered minute is fillable with no print), fills
as B. The perp leg stays on prints throughout -- Lux has no perp quotes, and
its tick is 2.6 bps against CCF's ~40.

Writes data/runs/grid_ccf_umcperp/lux_quotes.txt and lux_quotes_grid.csv.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest.engine import Params, load_spread_frame, run_backtest  # noqa: E402
from features.spread import fair_and_spread  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402

LUX_DB = Path.home() / "workplace" / "Project-Lux" / "data" / "live_ccf_umc_execute.sqlite3"
PAIR = "ccf_umcperp"
START = "2026-09-28"
TICK = 0.5
LEVELS_KEEP = 5


def month_of(symbol: str) -> int:
    """TAIFEX codes months A..L: CCFK6 = November 2026."""
    return 2020_00 + int(symbol[-1]) * 100 + ord(symbol[-2]) - ord("A") + 1


def lux_minutes() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{LUX_DB.as_posix()}?mode=ro", uri=True)
    t = pd.read_sql_query(
        "select tick_id, observed_at, symbol, bid, ask from market_ticks "
        "where source = 'fubon_ccf' and observed_at >= ?", con, params=(START,))
    t["ts"] = pd.to_datetime(t["observed_at"], format="ISO8601").dt.tz_convert("Asia/Taipei")
    t = t[(t["bid"] > 0) & (t["ask"] > t["bid"])]
    t["minute"] = t["ts"].dt.floor("min")
    g = t.groupby("minute")
    m = pd.DataFrame({"first_id": g["tick_id"].min(), "last_id": g["tick_id"].max(),
                      "samples": g.size(), "symbol": g["symbol"].last()})
    ids = sorted(set(m["first_id"]) | set(m["last_id"]))
    books = {}
    for k in range(0, len(ids), 900):
        chunk = ids[k:k + 900]
        q = f"select tick_id, raw_json from market_ticks where tick_id in ({','.join('?' * len(chunk))})"
        for tid, raw in con.execute(q, chunk):
            b = json.loads(raw)["books"]
            books[tid] = ([(x["price"], x["size"]) for x in b["bids"][:LEVELS_KEEP]],
                          [(x["price"], x["size"]) for x in b["asks"][:LEVELS_KEEP]])
    con.close()
    m["open_book"] = m["first_id"].map(books)
    m["close_book"] = m["last_id"].map(books)
    m = m.dropna(subset=["open_book", "close_book"])
    m["month"] = m["symbol"].map(month_of)
    for when in ("open", "close"):
        m[f"{when}_bid"] = m[f"{when}_book"].map(lambda b: b[0][0][0])
        m[f"{when}_ask"] = m[f"{when}_book"].map(lambda b: b[1][0][0])
        m[f"{when}_mid"] = (m[f"{when}_bid"] + m[f"{when}_ask"]) / 2
    return m


def walk(levels: list[tuple[float, float]], contracts: int) -> float:
    """Average price of ``contracts`` taken from the top of one side; the last level beyond depth."""
    need, cost = contracts, 0.0
    for price, size in levels:
        take = min(need, size)
        cost += take * price
        need -= take
        if need <= 0:
            return cost / contracts
    return (cost + need * levels[-1][0]) / contracts


def covered_quotes(frame: pd.DataFrame, lux: pd.DataFrame) -> pd.DataFrame:
    """Lux minutes aligned to the frame, kept only where the contract month is ccf1's."""
    bars = pd.read_csv(paths.CCF1_1M, usecols=["timestamp", "contract_month"])
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars["timestamp"], utc=True)).tz_convert("Asia/Taipei")
    ix = pd.DatetimeIndex(frame["timestamp"])
    month = bars["contract_month"].reindex(bars.index.union(ix)).ffill().reindex(ix)
    q = lux.reindex(ix)
    q["ccf1_month"] = month.to_numpy()
    q["covered"] = q["month"].notna() & (q["month"] == q["ccf1_month"])
    return q


def reprice(trades: pd.DataFrame, q: pd.DataFrame, half_tick_twd: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Covered CCF fills at the book; returns the trades and one row per covered fill."""
    t = trades.copy()
    fills = []
    adj = np.zeros(len(t))
    for n, (_, r) in enumerate(t.iterrows()):
        ccf_dir = 1 if r["side"] == "short" else -1  # short the spread = long CCF
        legs = (("entry", r["entry_ts"], "open", ccf_dir, r["tw_entry"]),
                ("exit", r["exit_ts"], "open" if r["exit_reason"] == "signal" else "close", -ccf_dir, r["tw_exit"]))
        for leg, ts, when, buy_sell, printed in legs:
            if ts not in q.index or not bool(q.at[ts, "covered"]):
                continue
            bids, asks = q.at[ts, f"{when}_book"]
            price = walk(asks, int(r["contracts"])) if buy_sell > 0 else walk(bids, int(r["contracts"]))
            # P&L of a long CCF position moves with +price; buying higher or selling lower costs
            delta = -(price - printed) * buy_sell * r["contracts"] * 2000
            adj[n] += delta + half_tick_twd * r["contracts"]
            fills.append({"leg": leg, "ts": ts, "buy": buy_sell > 0, "contracts": r["contracts"],
                          "print": printed, "book": price, "bid": bids[0][0], "ask": asks[0][0],
                          "worse_ticks": (price - printed) * buy_sell / TICK})
    t["net_pnl"] = t["net_pnl"] + adj
    return t, pd.DataFrame(fills)


def mid_frame(frame: pd.DataFrame, q: pd.DataFrame, share_ratio: float) -> pd.DataFrame:
    """The spread rebuilt on CCF's mid wherever a covered quote exists."""
    f = frame.copy()
    cov = q["covered"].to_numpy()
    f.loc[cov, "tw_close"] = q.loc[cov, "close_mid"].to_numpy()
    f.loc[cov, "tw_close_filled"] = q.loc[cov, "close_mid"].to_numpy()
    f.loc[cov, "tw_open"] = q.loc[cov, "open_mid"].to_numpy()
    f.loc[cov, "tw_was_filled"] = False
    fair, spread = fair_and_spread(f["overseas_close"].to_numpy(), f["fx_close"].to_numpy(),
                                   f["tw_close_filled"].to_numpy(), share_ratio)
    f["fair"], f["spread"] = fair, spread
    return f


DECAY_CELLS = ((390, 2.0, 0.0), (780, 2.0, 0.0), (1950, 1.5, 0.5), (2340, 1.5, 0.5))
DECAY_K = (0, 1, 2, 5, 15)


def decay(frame: pd.DataFrame, q: pd.DataFrame, spec, p: Params, half_tick_twd: float) -> pd.DataFrame:
    """Fully covered trades re-filled k minutes late: how fast the edge goes at real CCF prices."""
    t = run_backtest(frame, spec, p)["trades"]
    ix = pd.DatetimeIndex(frame["timestamp"])
    pos = pd.Series(np.arange(len(ix)), index=ix)
    os_open = frame["overseas_open"].to_numpy()
    rows = []
    for _, r in t.iterrows():
        if r["exit_reason"] != "signal":
            continue
        ccf_dir = 1 if r["side"] == "short" else -1
        out = {"entry": r["entry_ts"]}
        for k in DECAY_K:
            ie, ix_ = pos[r["entry_ts"]] + k, pos[r["exit_ts"]] + k
            if ix_ >= len(ix):
                break
            te, tx = ix[ie], ix[ix_]
            if not (bool(q.at[te, "covered"]) and bool(q.at[tx, "covered"])):
                break
            bids_e, asks_e = q.at[te, "open_book"]
            bids_x, asks_x = q.at[tx, "open_book"]
            n = int(r["contracts"])
            ccf_in = walk(asks_e, n) if ccf_dir > 0 else walk(bids_e, n)
            ccf_out = walk(bids_x, n) if ccf_dir > 0 else walk(asks_x, n)
            ccf_pnl = ccf_dir * (ccf_out - ccf_in) * n * 2000
            perp_pnl = -ccf_dir * r["qty"] * (os_open[ix_] - os_open[ie]) * r["fx_entry"]
            costs = (r["gross_pnl"] - r["net_pnl"]) - 2 * half_tick_twd * n  # perp crossing + fees stay
            out[f"k={k}"] = ccf_pnl + perp_pnl - costs
        else:
            rows.append(out)
    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame()
    s = d.drop(columns="entry")
    return pd.DataFrame({"trades": s.count(), "net_sum": s.sum(), "net_mean": s.mean(),
                         "win_rate": (s > 0).mean()}).round(2)


def main() -> int:
    spec = get_pair(PAIR)
    half_tick_twd = TICK / 2 * spec.multiplier  # the CCF part of the engine's per-fill crossing
    frame = load_spread_frame(paths.feature(spec.name, "spread_1m"), spec)
    run = paths.run_dir(f"grid_{spec.name}")
    lux = lux_minutes()
    q = covered_quotes(frame, lux)
    fm = mid_frame(frame, q, spec.share_ratio)
    lines = []

    def emit(title: str, obj) -> None:
        lines.append(f"\n=== {title} ===\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")
        print(lines[-1], flush=True)

    cov = q[q["covered"]]
    width = ((cov["close_ask"] - cov["close_bid"]) / TICK).round().astype(int)
    emit("coverage", pd.Series({
        "frame minutes": len(q), "Lux minutes in the frame": int(q["month"].notna().sum()),
        "covered (contract matches ccf1)": len(cov),
        "covered share of frame": f"{len(cov) / len(q):.1%}",
        "nights covered": cov.index.normalize().nunique(),
        "hours covered (Taipei)": " ".join(f"{h:02d}" for h in sorted(set(cov.index.hour))),
        "quoted width 1 tick": f"{(width == 1).mean():.0%}", "2 ticks": f"{(width == 2).mean():.0%}",
        "3+ ticks": f"{(width >= 3).mean():.0%}"}))
    # where do the ccf1 prints sit in the book, on covered minutes with a print
    native = frame["tw_close"].notna().to_numpy() & q["covered"].to_numpy()
    pr = frame.loc[native, "tw_close"].to_numpy()
    b, a = q.loc[native, "close_bid"].to_numpy(), q.loc[native, "close_ask"].to_numpy()
    emit("covered minutes with a CCF print: where the minute's last print sits against the closing book",
         pd.Series({"at the bid or below": f"{(pr <= b).mean():.0%}", "at the ask or above": f"{(pr >= a).mean():.0%}",
                    "inside": f"{((pr > b) & (pr < a)).mean():.0%}", "minutes": int(native.sum())}))

    grid = pd.read_csv(run / "grid.csv")
    late = pd.read_csv(run / "grid_fill5m.csv").set_index(["window", "entry_z", "exit_z"])
    rows, fills_all = [], []
    for _, c in grid.iterrows():
        p = Params(int(c["window"]), float(c["entry_z"]), float(c["exit_z"]))
        a_tr = run_backtest(frame, spec, p)["trades"]
        if len(a_tr) == 0:
            continue
        b_tr, b_fills = reprice(a_tr, q, half_tick_twd)
        c_res = run_backtest(fm, spec, p)
        c_tr, _ = reprice(c_res["trades"], q, half_tick_twd) if len(c_res["trades"]) else (c_res["trades"], None)
        key = (c["window"], c["entry_z"], c["exit_z"])
        b_fills["cell"] = f"w{p.window} e{p.entry_z:g} x{p.exit_z:g}"
        fills_all.append(b_fills)
        rows.append({"window": p.window, "entry_z": p.entry_z, "exit_z": p.exit_z,
                     "trades_A": len(a_tr), "covered_fills_A": len(b_fills),
                     "fills_A": 2 * len(a_tr),
                     "net_A_engine": a_tr["net_pnl"].sum(), "net_A_fill+5m": late.at[key, "net_fill+5m"],
                     "net_B_book_fills": b_tr["net_pnl"].sum(),
                     "trades_C": len(c_tr), "net_C_mid_signals": c_tr["net_pnl"].sum() if len(c_tr) else 0.0})
    g = pd.DataFrame(rows)
    g.to_csv(run / "lux_quotes_grid.csv", index=False)
    f = pd.concat(fills_all, ignore_index=True)

    emit("covered CCF fills, all cells: how much worse the book was than the print the engine used "
         "(ticks; the engine charges 0.5 on top of the print)",
         f["worse_ticks"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(2))
    emit("same, split by entry / exit", f.groupby("leg")["worse_ticks"].agg(["count", "mean", "median"]).round(2))

    top = pd.read_csv(run / "survivors.csv").head(6)[["window", "entry_z", "exit_z"]]
    top5 = late.reset_index()
    top5 = top5[top5["trades"] >= 10].sort_values("sharpe_fill+5m", ascending=False).head(6)[["window", "entry_z", "exit_z"]]
    pick = pd.concat([top, top5]).drop_duplicates()
    show = g.merge(pick, on=["window", "entry_z", "exit_z"])
    money = [c for c in show.columns if c.startswith("net_")]
    emit("top cells (engine screen + 5-min-late ranking): net TWD by version",
         show.round({c: 0 for c in money}).to_string(index=False))
    ok = g[g["trades_A"] >= 10]
    emit("whole grid, cells with >= 10 trades: share net positive and the summed net by version",
         pd.DataFrame({
             "share > 0": [(ok[c] > 0).mean() for c in ("net_A_engine", "net_A_fill+5m", "net_B_book_fills", "net_C_mid_signals")],
             "sum TWD": [ok[c].sum() for c in ("net_A_engine", "net_A_fill+5m", "net_B_book_fills", "net_C_mid_signals")]},
             index=["A engine", "A fills +5m", "B book fills", "C mid signals + book fills"]).round(2))
    emit("whole grid: top 10 by C (mid signals, book fills where covered), >= 10 trades",
         ok.sort_values("net_C_mid_signals", ascending=False).head(10)
         .round({c: 0 for c in ok.columns if c.startswith("net_")}).to_string(index=False))
    for cell in DECAY_CELLS:
        emit(f"w{cell[0]} e{cell[1]:g} x{cell[2]:g}, version C, trades with BOTH fills inside Lux's window: "
             "net TWD with both legs filled k minutes later (CCF at the book, perp at its print)",
             decay(fm, q, spec, Params(*cell), half_tick_twd))
    (run / "lux_quotes.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
