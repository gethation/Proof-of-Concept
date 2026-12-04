"""B0, B0p and H3 with each frame's cell chosen month by month, on the past only.

    python scripts/research/b0p_walk_forward.py grid     # 360 backtests
    python scripts/research/b0p_walk_forward.py select   # walk-forward + references
    python scripts/research/b0p_walk_forward.py viz      # dashboard JSON

``docs/b0p_walk_forward_plan.md`` holds the design and the hypotheses,
written before the runs. B0 is ccf_umc on its RTH frame; B0p is the same
strategy on the ``ccf_umc_ovn`` frame (the overnight quotes enter the rolling
statistics) with entries and exits held to RTH; H3 (added 2026-10-28, see the
plan's addendum) is that frame with no session limit. Every cell runs once on the
full frame and months are read off its daily equity, the way
``walk_forward.py`` reads blocks: a position straddling a month boundary is
marked to market on both sides. Outputs go to
``data/runs/study_b0p_walk_forward/``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import Params  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from research.umc_overnight import daily_equity, daily_sharpe, day_key, load_frames, run_variant  # noqa: E402

OUT = paths.run_dir("study_b0p_walk_forward")
WINDOWS = [780, 1170, 1560, 1950, 2340, 2730, 3120, 3900]
ENTRY_Z = [1.0, 1.25, 1.5, 2.0, 2.5]
EXIT_Z = [0.0, 0.25, 0.5]
MIN_TRAIN_TRADES = 10
TEST_MONTHS = ["2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10"]
FRAMES = {
    "B0": ("ccf_umc", {}),
    "B0p": ("ccf_umc_ovn", {"entry_sessions": "rth", "exit_sessions": "rth"}),
    "H3": ("ccf_umc_ovn", {}),
}
REF_CELL = (1560, 1.5, 0.5)  # ccf_umc_best's cell, which both ran in umc_overnight
METRICS = ("sharpe", "net")
CAPITAL = get_pair("ccf_umc").capital_twd

_frames: dict[str, pd.DataFrame] | None = None


def label(frame: str, cell: tuple[int, float, float]) -> str:
    w, e, x = cell
    return f"{frame} w{w} e{e:g}/x{x:g}"


def _init() -> None:
    global _frames
    _frames = load_frames()


def _run(job: tuple[str, tuple[int, float, float]]) -> tuple[str, pd.Series, pd.DataFrame]:
    frame_name, (w, e, x) = job
    pair, over = FRAMES[frame_name]
    result = run_variant(_frames[pair], pair, Params(window=w, entry_z=e, exit_z=x), **over)
    daily = daily_equity(result["equity"])
    daily.index = daily.index.strftime("%Y-%m-%d")
    t = result["trades"]
    trades = pd.DataFrame({
        "run": label(frame_name, (w, e, x)),
        "entry_signal_ts": t["entry_signal_ts"].astype(str),
        "exit_day": day_key(pd.to_datetime(t["exit_ts"])).strftime("%Y-%m-%d"),
        "net_pnl": t["net_pnl"].to_numpy(),
    })
    return label(frame_name, (w, e, x)), daily, trades


def grid() -> None:
    if get_pair("ccf_umc_ovn").capital_twd != CAPITAL:
        raise RuntimeError("the two frames must share one capital for their PnL to compare")
    cells = list(itertools.product(WINDOWS, ENTRY_Z, EXIT_Z))
    jobs = [(f, c) for f in FRAMES for c in cells]
    dailies, trades = {}, []
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as pool:
        for i, (name, daily, t) in enumerate(pool.map(_run, jobs), 1):
            dailies[name] = daily
            trades.append(t)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs", flush=True)
    days = sorted(set().union(*[set(d.index) for d in dailies.values()]))
    # one day index for both frames: a day a frame has no bar on is a day its equity did not move
    table = pd.DataFrame({n: d.reindex(days).ffill().fillna(CAPITAL) for n, d in dailies.items()}, index=days)
    table.index.name = "day"
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "grid_daily.csv")
    pd.concat(trades, ignore_index=True).to_csv(OUT / "grid_trades.csv", index=False)
    rows = []
    for n in table.columns:
        t = trades[list(dailies).index(n)]
        rows.append({"run": n, "frame": n.split()[0], "trades": len(t), "net": float(t["net_pnl"].sum()),
                     "sharpe_daily": daily_sharpe(table[n])})
    pd.DataFrame(rows).to_csv(OUT / "grid.csv", index=False)
    print(f"wrote grid_daily.csv ({table.shape[0]} days x {table.shape[1]} runs), grid_trades.csv, grid.csv")


def curve_stats(pnl: pd.Series) -> dict:
    """pnl: cumulative PnL from a base day (first value 0), indexed by day."""
    eq = CAPITAL + pnl
    return {
        "net": float(pnl.iloc[-1]),
        "ret": float(pnl.iloc[-1] / CAPITAL),
        "sharpe_daily": daily_sharpe(eq),
        "max_dd": float((eq / eq.cummax() - 1).min()),
    }


def select() -> None:
    table = pd.read_csv(OUT / "grid_daily.csv", index_col="day")
    trades = pd.read_csv(OUT / "grid_trades.csv")
    full = pd.read_csv(OUT / "grid.csv").set_index("run")
    days = table.index.to_numpy()
    month = np.array([d[:7] for d in days])
    first_test = np.flatnonzero(month == TEST_MONTHS[0])[0]
    base_day = days[first_test - 1]
    test_days = days[first_test:]
    exit_counts = trades.groupby("run")["exit_day"].apply(lambda s: np.sort(s.to_numpy()))

    def trained(run: str, before: str) -> int:
        return int(np.searchsorted(exit_counts.get(run, np.array([])), before))

    series: dict[str, pd.Series] = {}
    picks = []
    for frame in FRAMES:
        runs = [c for c in table.columns if c.split()[0] == frame]
        for metric in METRICS:
            pieces, carried = [], 0.0
            for m in TEST_MONTHS:
                start = f"{m}-01"
                train = days[days < start]
                test = days[month == m]
                if not len(test):
                    continue
                last = train[-1]
                best, best_score = None, -np.inf
                for r in runs:
                    if trained(r, start) < MIN_TRAIN_TRADES:
                        continue
                    eq = table.loc[train, r]
                    score = daily_sharpe(eq) if metric == "sharpe" else float(eq.iloc[-1] - CAPITAL)
                    if np.isfinite(score) and score > best_score:
                        best, best_score = r, score
                if best is None:
                    raise RuntimeError(f"{frame} {metric} {m}: no cell has {MIN_TRAIN_TRADES} training trades")
                month_pnl = table.loc[test, best] - table.loc[last, best]
                pieces.append(carried + month_pnl)
                carried += float(month_pnl.iloc[-1])
                picks.append({
                    "frame": frame, "metric": metric, "month": m, "cell": best.split(" ", 1)[1],
                    "train_score": best_score, "train_trades": trained(best, start),
                    "test_net": float(month_pnl.iloc[-1]),
                    "test_trades": int(((trades.run == best) & (trades.exit_day.str[:7] == m)).sum()),
                })
            series[f"{frame} WF {metric}"] = pd.concat([pd.Series([0.0], index=[base_day]), *pieces])
        ref = label(frame, REF_CELL)
        series[f"{frame} fixed w1560"] = table.loc[[base_day, *test_days], ref] - table.loc[base_day, ref]
        for metric in METRICS:
            cand = full[(full.frame == frame) & (full.trades >= MIN_TRAIN_TRADES)]
            col = "sharpe_daily" if metric == "sharpe" else "net"
            best = cand[col].idxmax()
            series[f"{frame} hindsight {metric}"] = table.loc[[base_day, *test_days], best] - table.loc[base_day, best]
            picks.append({"frame": frame, "metric": metric, "month": "hindsight", "cell": best.split(" ", 1)[1],
                          "train_score": float(cand.loc[best, col]), "train_trades": int(cand.loc[best, "trades"]),
                          "test_net": float(series[f"{frame} hindsight {metric}"].iloc[-1]), "test_trades": None})

    picks = pd.DataFrame(picks)
    picks.to_csv(OUT / "selections.csv", index=False)
    stats = {name: curve_stats(s) for name, s in series.items()}
    monthly = pd.DataFrame({
        name: s.groupby(s.index.str[:7]).last().diff().fillna(s.groupby(s.index.str[:7]).last().iloc[0])
        for name, s in series.items()
    }).loc[TEST_MONTHS]
    monthly.index.name = "month"
    monthly.to_csv(OUT / "monthly.csv")
    long = pd.concat(
        [pd.DataFrame({"series": n, "day": s.index, "pnl": s.to_numpy()}) for n, s in series.items()],
        ignore_index=True,
    )
    long["ret"] = long["pnl"] / CAPITAL
    long.to_csv(OUT / "oos_daily.csv", index=False)

    verdict = {}
    for metric in METRICS:
        b, p = stats[f"B0 WF {metric}"], stats[f"B0p WF {metric}"]
        ahead = int((monthly[f"B0p WF {metric}"] > monthly[f"B0 WF {metric}"]).sum())
        verdict[metric] = {
            "H1_sharpe": p["sharpe_daily"] > b["sharpe_daily"],
            "H2_net": p["net"] > b["net"],
            "H4_months_ahead": ahead,
            "H4": ahead >= 5,
        }
    verdict["H3_B0_wf_below_fixed"] = {
        m: stats[f"B0 WF {m}"]["net"] < stats["B0 fixed w1560"]["net"] for m in METRICS
    }
    verdict["B0p_better"] = all(verdict[m]["H1_sharpe"] and verdict[m]["H2_net"] and verdict[m]["H4"] for m in METRICS)
    for metric in METRICS:
        h, p = stats[f"H3 WF {metric}"], stats[f"B0p WF {metric}"]
        verdict[metric].update({
            "H5_H3_net_above_B0p": h["net"] > p["net"],
            "H6_H3_sharpe_not_above_B0p": h["sharpe_daily"] <= p["sharpe_daily"],
            "H3_months_ahead_of_B0p": int((monthly[f"H3 WF {metric}"] > monthly[f"B0p WF {metric}"]).sum()),
        })

    # the B0 fixed cell before the hole the refresh filled must reproduce umc_overnight's trades
    old = pd.read_csv(paths.run_dir("study_umc_overnight") / "trades_B0.csv")
    new = trades[trades.run == label("B0", REF_CELL)]
    cut = "2026-09-22"
    o = old[old.entry_signal_ts < cut][["entry_signal_ts", "net_pnl"]].reset_index(drop=True)
    n = new[new.entry_signal_ts < cut][["entry_signal_ts", "net_pnl"]].reset_index(drop=True)
    same = len(o) == len(n) and (o.entry_signal_ts == n.entry_signal_ts).all() and np.allclose(o.net_pnl, n.net_pnl)
    summary = {
        "test_span": [str(test_days[0]), str(test_days[-1])], "base_day": str(base_day),
        "stats": stats, "verdict": verdict,
        "reproduces_umc_overnight_B0_before_2026-09-22": bool(same),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(picks.to_string(index=False))
        print(pd.DataFrame(stats).T.round(4).to_string())
        print((monthly / 1e3).round(1).to_string())
    print(json.dumps(verdict, indent=2))
    print(f"B0 fixed reproduces umc_overnight's trades before {cut}: {same} ({len(n)} vs {len(o)})")


def viz() -> None:
    viz_dir = OUT / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)
    long = pd.read_csv(OUT / "oos_daily.csv")
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    picks = pd.read_csv(OUT / "selections.csv")
    monthly = pd.read_csv(OUT / "monthly.csv")
    curves = [{"key": f"{r.series} {r.day}", "series": r.series, "day": r.day,
               "pnl": round(float(r.pnl)), "ret": round(float(r.ret), 5)} for r in long.itertuples()]
    stats = [{"series": n, "net": round(s["net"]), "ret": round(s["ret"], 5),
              "sharpe_daily": round(s["sharpe_daily"], 2), "max_dd": round(s["max_dd"], 4)}
             for n, s in summary["stats"].items()]
    sel = [{"key": f"{r.frame} {r.metric} {r.month}", "frame": r.frame, "metric": r.metric, "month": r.month,
            "cell": r.cell, "train_score": round(float(r.train_score), 2), "train_trades": int(r.train_trades),
            "test_net": round(float(r.test_net))} for r in picks.itertuples()]
    mon = [{"key": f"{s} {r['month']}", "series": s, "month": r["month"], "net": round(float(r[s]))}
           for _, r in monthly.iterrows() for s in monthly.columns if s != "month"]
    cells = pd.read_csv(OUT / "grid.csv")
    parts = cells["run"].str.extract(r"^(?P<frame>\S+) w(?P<window>\d+) e(?P<entry>[\d.]+)/x(?P<exit>[\d.]+)$")
    grid_rows = [{"key": r.run, "frame": p.frame, "window": int(p.window), "entry": float(p.entry),
                  "exit": float(p.exit), "trades": int(r.trades), "net": round(float(r.net)),
                  "sharpe": round(float(r.sharpe_daily), 3)}
                 for r, p in zip(cells.itertuples(), parts.itertuples())]
    for name, rows in (("curves", curves), ("stats", stats), ("selections", sel), ("monthly", mon), ("grid", grid_rows)):
        (viz_dir / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"wrote viz/{name}.json ({len(rows)} rows)")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["grid", "select", "viz"])
    args = parser.parse_args(argv)
    {"grid": grid, "select": select, "viz": viz}[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
