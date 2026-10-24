"""ccf_umc and ozf_asx run together on one pool of capital: how to size them.

    python scripts/research/adr_umc_portfolio.py phase0
    python scripts/research/adr_umc_portfolio.py round1

The question (2026-10-24): with a fixed amount of capital, how should the two
existing strategies -- ccf_umc_best (CCF vs UMC in NYSE RTH) and ozf_asx's
best carry cell (OZF vs ASX in the overnight window) -- be sized to make the
most money? Their signals are left exactly as they are; only how many
contracts each trades, and from which pool, is studied. ``docs/
adr_umc_portfolio_plan.md`` holds each round's schemes and hypotheses,
written before that round runs. Outputs go to data/runs/study_adr_umc_portfolio/.

The unit is one futures contract and the ADRs that hedge it, priced bar by
bar from each pair's own frame (the engine's trades at a 1M-TWD leg, divided
by their contract count: crossing, TAIFEX fee and tax and the IBKR per-share
fee are all linear in size at these quantities).

Capital. Each leg sits at its own broker -- the futures at a TAIFEX broker,
the ADR at IBKR -- so a leg's loss must be funded where it lands; the other
leg's offsetting gain is in the other account. At every bar the capital a
position needs is its initial margin on both legs plus each leg's own
unrealised loss; realised profit is cash that stays and counts toward it. The
capital a sizing needs is the worst of that over the sample:

    required = max_t [ sum_p k_p * (margin_p(t) + loss_tw_p(t) + loss_adr_p(t) - realised_p(t)) ]

Money is assumed to move freely between the two accounts only while flat.
Margin rates are assumptions, stated in MARGIN, with a sensitivity run.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.engine import TRADING_DAYS_PER_YEAR, Params, audit_trades, load_spread_frame, run_backtest  # noqa: E402
from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

OUT = paths.run_dir("study_adr_umc_portfolio")

STRATEGIES = {
    # the two existing strategies, as configured
    "U": ("ccf_umc", Params(window=1560, entry_z=1.5, exit_z=0.5)),
    "A": ("ozf_asx", Params(window=600, entry_z=2.5, exit_z=0.0)),
    # sensitivity only: the parameters Project Lux runs live on ccf_umc
    "U_live": ("ccf_umc", Params(window=2500, entry_z=1.0, exit_z=0.25)),
}
# Initial margin as a share of each leg's notional. TAIFEX single stock
# futures: 13.5% (the first risk tier); IBKR ADR, long or short: 50% (Reg T).
MARGIN = {"tw": 0.135, "adr": 0.50}
MARGIN_STRESS = {"tw": 0.2025, "adr": 0.50}  # TAIFEX's third tier
# The expectation window the user chose for ASX (2026-10-24), used for both
# pairs so they are compared on the same months. The futures bars end on the
# 15th of October.
EXPECT_START = pd.Timestamp("2026-08-01", tz=TAIPEI_TZ)
EXPECT_END = pd.Timestamp("2026-10-15 23:59", tz=TAIPEI_TZ)
EXPECT_MONTHS = 2.5
# A fill may take at most this share of the volume its pair's market printed
# in that session's window (median over fills): ASX's overnight window
# volume for A, CCF's RTH-window volume for U.
MAX_PARTICIPATION = 0.10
CAPITALS = [500_000, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 10_000_000, 20_000_000]


def day_key(ts) -> pd.DatetimeIndex:
    """One key per Taipei trading day for both pairs: the overnight window of
    date D and the RTH session that opens on the evening of D share key D."""
    return pd.DatetimeIndex(pd.DatetimeIndex(ts) - pd.Timedelta(hours=5)).normalize()


def write_json(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {OUT / name}")


# --------------------------------------------------------------------------
# one strategy, per contract, bar by bar
# --------------------------------------------------------------------------


@dataclass
class Path1:
    """One strategy at one contract, on its own frame's bars."""

    key: str
    ts: pd.DatetimeIndex
    need_ex_realised: np.ndarray  # margin + each leg's loss, before realised cash
    realised: np.ndarray  # cumulative realised net, per contract, at each bar's end
    equity: np.ndarray  # realised + open net MTM (entry costs paid), per contract
    in_pos: np.ndarray
    trades: pd.DataFrame  # per-contract fields added
    fills: pd.DataFrame  # one row per fill: ts, adr_qty_pc, session volume


def strategy_path(key: str, margin: dict = MARGIN) -> Path1:
    name, params = STRATEGIES[key]
    spec = get_pair(name)
    frame = load_spread_frame(paths.feature(name, "spread_1m"), spec)
    res = run_backtest(frame, spec, params)
    trades = res["trades"].copy()
    audit_trades(frame, spec, trades)
    ts = pd.DatetimeIndex(frame["timestamp"])
    n = len(ts)
    tw = frame["tw_close_filled"].to_numpy(dtype=float)
    os_ = frame["overseas_close"].to_numpy(dtype=float)
    fx = frame["fx_close"].to_numpy(dtype=float)

    need = np.zeros(n)
    open_net = np.zeros(n)
    in_pos = np.zeros(n, dtype=bool)
    realised_step = np.zeros(n)
    entry_cost_cols = [c for c in trades.columns if c.startswith("entry_cost_")]
    pc_rows = []
    for _, t in trades.iterrows():
        e, x = ts.get_loc(t["entry_ts"]), ts.get_loc(t["exit_ts"])
        c = int(t["contracts"])
        tw_dir, os_dir = (1, -1) if t["side"] == "short" else (-1, 1)
        q = t["qty"] / c
        sl = slice(e, x + 1)
        tw_mtm = (tw[sl] - t["tw_entry"]) * spec.multiplier * tw_dir
        adr_mtm = os_dir * q * (os_[sl] * fx[sl] - t["os_entry"] * t["fx_entry"])
        marg = margin["tw"] * tw[sl] * spec.multiplier + margin["adr"] * q * os_[sl] * fx[sl]
        need[sl] = marg + np.maximum(0, -tw_mtm) + np.maximum(0, -adr_mtm)
        entry_costs = float(t[entry_cost_cols].sum()) / c
        open_net[sl] = tw_mtm + adr_mtm - entry_costs
        in_pos[sl] = True
        # the exit bar books the trade: realised from its end, MTM no longer
        open_net[x] = 0.0
        realised_step[x] += t["net_pnl"] / c
        pc_rows.append({"net_pc": t["net_pnl"] / c, "gross_pc": t["gross_pnl"] / c, "adr_qty_pc": q})
    realised = np.cumsum(realised_step)
    equity = realised + open_net
    trades = pd.concat([trades.reset_index(drop=True), pd.DataFrame(pc_rows)], axis=1)

    # fills against the session's printed volume in the pair's window
    if name == "ozf_asx":
        vol = pd.read_csv(spec.overseas_bars)
        vol["timestamp"] = pd.to_datetime(vol["timestamp"], utc=True, format="mixed").dt.tz_convert(TAIPEI_TZ)
        v = vol.set_index("timestamp")["volume"].reindex(ts).fillna(0)
        unit = "adr"
    else:
        tw_bars = pd.read_csv(spec.tw_bars)
        tw_bars["timestamp"] = pd.to_datetime(tw_bars["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
        v = tw_bars.set_index("timestamp")["volume"].reindex(ts).fillna(0)
        unit = "contract"
    sess_vol = pd.Series(v.to_numpy(), index=day_key(ts)).groupby(level=0).sum()
    rows = []
    for _, t in trades.iterrows():
        for col in ("entry_ts", "exit_ts"):
            k = day_key(pd.DatetimeIndex([t[col]]))[0]
            size = t["adr_qty_pc"] if unit == "adr" else 1.0
            rows.append({"ts": t[col], "size_pc": size, "session_volume": float(sess_vol.get(k, 0.0)), "unit": unit})
    fills = pd.DataFrame(rows)
    return Path1(key, ts, need, realised, equity, in_pos, trades, fills)


def on_union(paths_: list[Path1]) -> tuple[pd.DatetimeIndex, dict]:
    """Every strategy's per-contract series on the union of their bars,
    carried forward through the other's bars (a held position keeps its last
    need and mark; a flat one needs nothing)."""
    union = paths_[0].ts
    for p in paths_[1:]:
        union = union.union(p.ts)
    out = {}
    for p in paths_:
        idx = p.ts.get_indexer(union, method="pad")
        valid = idx >= 0
        safe = np.where(valid, idx, 0)
        out[p.key] = {
            "need_net": np.where(valid, p.need_ex_realised[safe] - p.realised[safe], 0.0),
            "equity": np.where(valid, p.equity[safe], 0.0),
            "in_pos": np.where(valid, p.in_pos[safe], False),
        }
    return union, out


def required_capital(series: dict, k: dict) -> float:
    total = sum(k[s] * series[s]["need_net"] for s in k if k[s])
    if isinstance(total, int):
        return 0.0
    return float(max(0.0, np.max(total)))


def capacity(p: Path1, window: tuple[pd.Timestamp, pd.Timestamp] | None = None) -> int:
    """The most contracts at which the median fill is <= MAX_PARTICIPATION of
    its session's window volume."""
    f = p.fills
    if window is not None:
        f = f[(f["ts"] >= window[0]) & (f["ts"] <= window[1])]
    share_pc = (f["size_pc"] / f["session_volume"].replace(0, np.nan)).fillna(np.inf)
    med = float(np.median(share_pc)) if len(share_pc) else np.inf
    return int(np.floor(MAX_PARTICIPATION / med)) if med > 0 and np.isfinite(med) else 0


def portfolio_stats(union: pd.DatetimeIndex, series: dict, k: dict, capital: float) -> dict:
    eq = sum(k[s] * series[s]["equity"] for s in k if k[s])
    if isinstance(eq, int):
        eq = np.zeros(len(union))
    keys = day_key(union)
    daily = pd.Series(eq, index=keys).groupby(level=0).last()
    level = capital + daily
    r = level.pct_change().dropna()
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if r.std(ddof=1) > 0 else float("nan")
    bar_level = capital + eq
    dd = float(np.min(bar_level / np.maximum.accumulate(np.maximum(bar_level, capital)) - 1))
    in_exp = (union >= EXPECT_START) & (union <= EXPECT_END)
    before = eq[union < EXPECT_START]
    start = float(before[-1]) if len(before) else 0.0
    exp_net = float(eq[in_exp][-1] - start) if in_exp.any() else 0.0
    exp_r = r[r.index >= EXPECT_START.normalize()]
    return {
        "net_full": float(eq[-1]),
        "net_expect_per_month": exp_net / EXPECT_MONTHS,
        "max_drawdown": dd,
        "sharpe_full": sharpe,
        "sharpe_expect": float(exp_r.mean() / exp_r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(exp_r) > 2 and exp_r.std(ddof=1) > 0 else float("nan"),
    }


# --------------------------------------------------------------------------
# phase 0
# --------------------------------------------------------------------------


def phase0() -> dict:
    ps = {k: strategy_path(k) for k in STRATEGIES}
    union, series = on_union([ps["U"], ps["A"], ps["U_live"]])
    out: dict = {"margin": MARGIN, "expectation_window": [str(EXPECT_START), str(EXPECT_END)]}
    for k, p in ps.items():
        t = p.trades
        exp = (t["exit_ts"] >= EXPECT_START) & (t["exit_ts"] <= EXPECT_END)
        months = t.groupby(pd.DatetimeIndex(t["exit_ts"]).strftime("%Y-%m"))["net_pc"].sum()
        out[k] = {
            "pair": STRATEGIES[k][0],
            "trades": int(len(t)),
            "contracts_median_at_1M_leg": float(t["contracts"].median()),
            "net_per_contract_full": float(t["net_pc"].sum()),
            "net_per_contract_expect_per_month": float(t.loc[exp, "net_pc"].sum() / EXPECT_MONTHS),
            "trades_expect": int(exp.sum()),
            "net_per_contract_by_month": months.round(0).to_dict(),
            "required_capital_one_contract": required_capital(series, {k: 1}),
            "need_median_in_position": float(np.median(p.need_ex_realised[p.in_pos])),
            "share_of_bars_in_position": float(p.in_pos.mean()),
            "capacity_contracts_full": capacity(p),
            "capacity_contracts_expect": capacity(p, (EXPECT_START, EXPECT_END)),
        }
        out[k]["expect_profit_per_month_per_million_required"] = (
            out[k]["net_per_contract_expect_per_month"] / out[k]["required_capital_one_contract"] * 1e6
        )
        months_full = (p.ts[-1] - p.ts[0]).total_seconds() / 86400 / 30.4375
        out[k]["sample_months"] = months_full
        out[k]["full_profit_per_month_per_million_required"] = (
            out[k]["net_per_contract_full"] / months_full / out[k]["required_capital_one_contract"] * 1e6
        )
    # how the two overlap
    both = series["U"]["in_pos"] & series["A"]["in_pos"]
    keys = day_key(union)
    held = pd.DataFrame({"U": series["U"]["in_pos"], "A": series["A"]["in_pos"], "both": both}, index=keys).groupby(level=0).max()
    dU = pd.Series(series["U"]["equity"], index=keys).groupby(level=0).last().diff()
    dA = pd.Series(series["A"]["equity"], index=keys).groupby(level=0).last().diff()
    pair = pd.concat([dU, dA], axis=1, keys=["U", "A"]).dropna()
    late = pair[pair.index >= EXPECT_START.normalize()]
    out["overlap"] = {
        "days_U_held": int(held["U"].sum()),
        "days_A_held": int(held["A"].sum()),
        "days_both_held": int(held["both"].sum()),
        "days": int(len(held)),
        "daily_pnl_corr_full": float(pair["U"].corr(pair["A"])),
        "daily_pnl_corr_expect": float(late["U"].corr(late["A"])),
        "required_one_each_joint": required_capital(series, {"U": 1, "A": 1}),
        "required_one_each_separate": required_capital(series, {"U": 1}) + required_capital(series, {"A": 1}),
    }
    for k in ("U", "A", "U_live"):
        o = out[k]
        print(
            f"{k:7s} {o['pair']}: {o['trades']} trades, {o['net_per_contract_full']:,.0f} TWD/contract full, "
            f"{o['net_per_contract_expect_per_month']:,.0f}/month Aug-Oct ({o['trades_expect']} trades); "
            f"needs {o['required_capital_one_contract']:,.0f} per contract -> "
            f"{o['expect_profit_per_month_per_million_required']:,.0f}/month per 1M Aug-Oct, "
            f"{o['full_profit_per_month_per_million_required']:,.0f} full ({o['sample_months']:.2f} months); capacity "
            f"{o['capacity_contracts_full']} (full) / {o['capacity_contracts_expect']} (Aug-Oct) contracts"
        )
    print(json.dumps(out["overlap"], indent=1))
    write_json("phase0.json", out)
    return out


# --------------------------------------------------------------------------
# round 1: five ways to split a fixed capital
# --------------------------------------------------------------------------

# U's market-impact cap: a median fill at most this share of CCF's volume in
# the five minutes around it, over the expectation window's fills.
CCF_CAP_SHARE_5MIN = 0.25


def ccf_cap_strict(p: Path1) -> int:
    spec = get_pair(STRATEGIES[p.key][0])
    b = pd.read_csv(spec.tw_bars)
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    v = b.set_index("timestamp")["volume"].sort_index()
    fills = pd.concat([p.trades["entry_ts"], p.trades["exit_ts"]])
    fills = fills[(fills >= EXPECT_START) & (fills <= EXPECT_END)]
    vol5 = [
        float(v[(v.index >= t - pd.Timedelta(minutes=2)) & (v.index <= t + pd.Timedelta(minutes=2))].sum())
        for t in fills
    ]
    return int(np.floor(CCF_CAP_SHARE_5MIN * float(np.median(vol5))))


def per_contract_rate(union: pd.DatetimeIndex, series: dict, key: str, expectation: str) -> float:
    """Net a month per contract: over August-October, or over the sample."""
    eq = series[key]["equity"]
    if expectation == "aug_oct":
        before = eq[union < EXPECT_START]
        start = float(before[-1]) if len(before) else 0.0
        end = float(eq[union <= EXPECT_END][-1])
        return (end - start) / EXPECT_MONTHS
    months = (union[-1] - union[0]).total_seconds() / 86400 / 30.4375
    return float(eq[-1]) / months


def max_affordable(series: dict, key: str, capital: float, cap: int, fixed: dict | None = None) -> int:
    fixed = fixed or {}
    best = 0
    for k in range(1, cap + 1):
        if required_capital(series, {**fixed, key: k}) <= capital:
            best = k
        else:
            break
    return best


def allocations(series: dict, capital: float, caps: dict, rate: dict) -> dict:
    out = {}
    out["S0a UMC only"] = {"U": max_affordable(series, "U", capital, caps["U"]), "A": 0}
    out["S0b ASX only"] = {"U": 0, "A": max_affordable(series, "A", capital, caps["A"])}
    out["S1 two halves"] = {
        "U": max_affordable(series, "U", capital / 2, caps["U"]),
        "A": max_affordable(series, "A", capital / 2, caps["A"]),
    }
    # S2: equal capital, contract counts in the ratio 1/required per contract,
    # scaled up until the joint requirement reaches the capital
    r1 = {s: required_capital(series, {s: 1}) for s in ("U", "A")}
    best = {"U": 0, "A": 0}
    for scale in np.linspace(0, 2 * capital, 801)[1:]:
        k = {s: min(caps[s], int(np.floor(scale / 2 / r1[s]))) for s in ("U", "A")}
        if required_capital(series, k) <= capital:
            best = k
    out["S2 one pool, equal capital"] = best
    # S3: for every A count, the most U that still fits; keep the best
    best, best_score = {"U": 0, "A": 0}, -np.inf
    for ka in range(0, caps["A"] + 1):
        if ka and required_capital(series, {"A": ka}) > capital:
            break
        ku = max_affordable(series, "U", capital, caps["U"], fixed={"A": ka})
        score = ku * rate["U"] + ka * rate["A"]
        if score > best_score:
            best, best_score = {"U": ku, "A": ka}, score
    out["S3 one pool, optimised"] = best
    return out


def run_scenario(label: str, pu: Path1, pa: Path1, caps: dict, expectation: str) -> list[dict]:
    union, series = on_union([pu, pa])
    series = {"U": series[pu.key], "A": series[pa.key]}
    rate = {s: per_contract_rate(union, series, s, expectation) for s in ("U", "A")}
    rows = []
    for c in CAPITALS:
        for scheme, k in allocations(series, c, caps, rate).items():
            req = required_capital(series, k)
            st = portfolio_stats(union, series, k, c)
            separate = required_capital(series, {"U": k["U"]}) + required_capital(series, {"A": k["A"]})
            rows.append(
                {
                    "scenario": label,
                    "capital": c,
                    "scheme": scheme,
                    "k_U": k["U"],
                    "k_A": k["A"],
                    "required": req,
                    "objective_per_month": k["U"] * rate["U"] + k["A"] * rate["A"],
                    **st,
                    "joint_saving_vs_separate": (1 - req / separate) if k["U"] and k["A"] else 0.0,
                    "rate_U": rate["U"],
                    "rate_A": rate["A"],
                }
            )
    return rows


def round1() -> pd.DataFrame:
    pu, pa, pl = strategy_path("U"), strategy_path("A"), strategy_path("U_live")
    pus, pas = strategy_path("U", MARGIN_STRESS), strategy_path("A", MARGIN_STRESS)
    pus.key, pas.key = "U", "A"
    caps = {"U": ccf_cap_strict(pu), "A": capacity(pa, (EXPECT_START, EXPECT_END))}
    loose = {"U": capacity(pu, (EXPECT_START, EXPECT_END)), "A": caps["A"]}
    live_caps = {"U": ccf_cap_strict(pl), "A": caps["A"]}
    print(f"caps: U strict {caps['U']}, U loose {loose['U']}, A {caps['A']}, U_live strict {live_caps['U']}")
    rows = []
    rows += run_scenario("base", pu, pa, caps, "aug_oct")
    rows += run_scenario("full_sample_expectation", pu, pa, caps, "full")
    rows += run_scenario("margin_stress", pus, pas, caps, "aug_oct")
    rows += run_scenario("loose_ccf_cap", pu, pa, loose, "aug_oct")
    rows += run_scenario("U_live", pl, pa, live_caps, "aug_oct")
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "round1.csv", index=False)
    print(f"wrote {OUT / 'round1.csv'}")
    write_json("round1_caps.json", {"base": caps, "loose_ccf_cap": loose, "U_live": live_caps})
    return table


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["phase0", "round1"])
    args = parser.parse_args(argv)
    globals()[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
