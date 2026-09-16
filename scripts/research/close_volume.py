"""How old is UMC's close-of-session volume surge, and is it UMC's at all?

Question 1 and question 3 of the close-volume study (question 2, what the surge
does to prices, is `close_impact.py`). Reads the study bar files written by
`close_volume_fetch.py` and writes a session table, a monthly table and an
intraday profile per symbol under `data/runs/study_umc_close/`.

    python scripts/research/close_volume.py --symbols UMC,TSM,ASX,SPY
    python scripts/research/close_volume.py --self-test

THE CLOCK IS THE EXCHANGE'S, NOT TAIPEI'S. The surge was noticed at 04:00
Taipei, which is 16:00 New York -- but only from March to November. Under US
winter time the same event happens at 05:00 Taipei. Every window here is
defined by position in the NYSE session (the last k bars), so the DST shift
cannot smear it, and a half day (13:00 ET close, 210 bars) keeps its own last
k bars instead of being compared against a window it never traded in.

WHAT THE SHARE IS A SHARE OF. The denominator is the session's own IB intraday
volume. That tape excludes off-exchange prints and the 16:00 closing cross (see
`close_volume_fetch.py`), so these shares are internally comparable -- across
days, across symbols, across years -- and are not the same number a exchange
statistics page would publish. The absolute level is not the claim; the
comparison is.

TWO MEASURES, DELIBERATELY. `volume` is shares and `barcount` is prints. A
surge in both is many participants trading; a surge in volume alone is a few
large ones. They are reported side by side rather than one standing in for the
other.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402

ET = "America/New_York"
BARS_DIR = paths.NYSE / "study_close"
OUT = paths.RUNS / "study_umc_close"

# A full NYSE session is 390 one-minute bars, 09:30-15:59 ET.
FULL_SESSION_BARS = 390
# Windows measured from the end of the session, in bars.
TAIL_WINDOWS = (1, 5, 15, 30)
# Minimum months either side of a candidate break, so the scan cannot "find" a
# break by isolating one month.
MIN_BREAK_SIDE = 6
PERMUTATIONS = 10_000
SEED = 20260916


def read_study_bars(symbol: str, bars_dir: Path) -> pd.DataFrame:
    path = bars_dir / f"{symbol.lower()}_1m.csv"
    if not path.exists():
        raise FileNotFoundError(f"no study bars for {symbol}: {path}")
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True, format="mixed"
    ).dt.tz_convert(TAIPEI_TZ)
    for column in ("open", "high", "low", "close", "volume", "barcount"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    return frame.reset_index(drop=True)


def session_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per NYSE session, with tail-window volume shares and returns.

    The session key is the New York calendar date: an RTH session never crosses
    midnight there, while in Taipei it always does.
    """
    work = frame.copy()
    et = work["timestamp"].dt.tz_convert(ET)
    work["date"] = et.dt.date
    work["et_minute"] = et.dt.hour * 60 + et.dt.minute
    work = work.sort_values(["date", "et_minute"])
    # Rank from the END of each session: 0 is the last bar. Position, not clock,
    # so a half day and a DST change are both handled without a special case.
    work["from_end"] = work.groupby("date").cumcount(ascending=False)

    rows = []
    for date, group in work.groupby("date", sort=True):
        total_volume = float(group["volume"].sum())
        total_prints = float(group["barcount"].sum())
        row: dict[str, object] = {
            "date": pd.Timestamp(date),
            "n_bars": int(len(group)),
            "volume": total_volume,
            "prints": total_prints,
            "open": float(group["open"].iloc[0]),
            "close": float(group["close"].iloc[-1]),
            "high": float(group["high"].max()),
            "low": float(group["low"].min()),
            # Taipei wall-clock edges of the session and of the ramp window.
            # close_impact.py needs the actual instants to line CCF up against,
            # and deriving them from the date would mean re-deriving DST.
            "ts_open": group["timestamp"].iloc[0],
            "ts_close": group["timestamp"].iloc[-1],
        }
        for k in TAIL_WINDOWS:
            tail = group[group["from_end"] < k]
            row[f"vol_l{k}"] = float(tail["volume"].sum())
            row[f"prints_l{k}"] = float(tail["barcount"].sum())
            row[f"share_l{k}"] = row[f"vol_l{k}"] / total_volume if total_volume else np.nan
            row[f"pshare_l{k}"] = (
                row[f"prints_l{k}"] / total_prints if total_prints else np.nan
            )
        head = group[group["from_end"] >= len(group) - 15]
        row["vol_f15"] = float(head["volume"].sum())
        row["share_f15"] = row["vol_f15"] / total_volume if total_volume else np.nan
        row["close_f15"] = float(head["close"].iloc[-1])
        # Prices at the window edges, for the return decomposition in
        # close_impact.py. close_pre15 is the close of the bar 15 from the end,
        # i.e. the last price before the ramp window begins.
        pre = group[group["from_end"] == 15]
        row["close_pre15"] = float(pre["close"].iloc[0]) if len(pre) else np.nan
        row["ts_pre15"] = pre["timestamp"].iloc[0] if len(pre) else pd.NaT
        pre30 = group[group["from_end"] == 30]
        row["close_pre30"] = float(pre30["close"].iloc[0]) if len(pre30) else np.nan
        row["ts_pre30"] = pre30["timestamp"].iloc[0] if len(pre30) else pd.NaT
        rows.append(row)

    table = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    table["date"] = pd.to_datetime(table["date"])
    table["weekday"] = table["date"].dt.day_name()
    table["month"] = table["date"].dt.to_period("M").astype(str)
    table["day_ret"] = np.log(table["close_pre15"] / table["open"])
    table["ramp_ret"] = np.log(table["close"] / table["close_pre15"])
    # The 15 minutes immediately before the ramp: the same length of clock, a
    # fifth of the volume. Comparing the two is how you tell a liquidity event
    # from a price-impact one.
    table["pre_ret"] = np.log(table["close_pre15"] / table["close_pre30"])
    table["session_ret"] = np.log(table["close"] / table["open"])
    table["overnight_ret"] = np.log(table["open"].shift(-1) / table["close"])
    # The next session's opening 15 minutes, which is where a reversal of the
    # ramp would land if the overnight gap does not already carry it.
    table["next_first15_ret"] = np.log(
        table["close_f15"].shift(-1) / table["open"].shift(-1)
    )
    table["next_close_ret"] = np.log(table["close"].shift(-1) / table["close"])
    table["next_range"] = (
        np.log(table["high"].shift(-1) / table["low"].shift(-1))
    )
    table["range"] = np.log(table["high"] / table["low"])
    table["is_full"] = table["n_bars"] == FULL_SESSION_BARS
    table["is_triple_witching"] = _triple_witching(table["date"])
    # The last session of each calendar month. The final row has no successor,
    # so the comparison would flag it whether or not the month has ended; it is
    # excluded rather than counted.
    table["is_month_end"] = (
        table["date"].dt.to_period("M") != table["date"].shift(-1).dt.to_period("M")
    ) & table["date"].shift(-1).notna()
    return table


def _triple_witching(dates: pd.Series) -> pd.Series:
    """Third Friday of March, June, September, December.

    Index futures and options expire together and index funds reweight, so if
    the surge is index-driven this is where its tail should be.
    """
    is_friday = dates.dt.weekday == 4
    is_quarter = dates.dt.month.isin((3, 6, 9, 12))
    third = (dates.dt.day >= 15) & (dates.dt.day <= 21)
    return is_friday & is_quarter & third


def monthly(table: pd.DataFrame) -> pd.DataFrame:
    full = table[table["is_full"]]
    grouped = full.groupby("month")
    out = pd.DataFrame(
        {
            "sessions": grouped.size(),
            "volume": grouped["volume"].median(),
            "share_l1": grouped["share_l1"].median(),
            "share_l5": grouped["share_l5"].median(),
            "share_l15": grouped["share_l15"].median(),
            "share_l30": grouped["share_l30"].median(),
            "pshare_l15": grouped["pshare_l15"].median(),
            "share_f15": grouped["share_f15"].median(),
        }
    )
    return out.reset_index()


def profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean share of session volume by bars-from-close, per calendar year.

    The whole-session shape is what separates "the close is busy" from "the
    close is busy and getting busier": a U that deepens on the right only.
    """
    work = frame.copy()
    et = work["timestamp"].dt.tz_convert(ET)
    work["date"] = et.dt.date
    work["year"] = et.dt.year
    work["from_end"] = (
        work.sort_values("timestamp").groupby("date").cumcount(ascending=False)
    )
    counts = work.groupby("date")["volume"].transform("size")
    work = work[counts == FULL_SESSION_BARS]
    work["share"] = work["volume"] / work.groupby("date")["volume"].transform("sum")
    pivot = work.pivot_table(
        index="from_end", columns="year", values="share", aggfunc="mean"
    )
    return pivot.sort_index().reset_index()


def mann_kendall(values: np.ndarray) -> tuple[float, float]:
    """Kendall tau of a series against its own order, and its p-value."""
    from scipy import stats

    index = np.arange(len(values), dtype=float)
    result = stats.kendalltau(index, values)
    return float(result.statistic), float(result.pvalue)


def break_scan(values: np.ndarray, rng: np.random.Generator) -> dict[str, object]:
    """Largest two-sample mean gap over all split points, with a permutation p.

    A scan over every split will always find *a* best split, so the number that
    matters is how often a reshuffle of the same values finds one as large.
    """
    n = len(values)
    if n < 2 * MIN_BREAK_SIDE:
        return {"break_index": None, "gap": np.nan, "p_value": np.nan}

    def best_gap(series: np.ndarray) -> tuple[int, float]:
        gaps = [
            (i, abs(series[i:].mean() - series[:i].mean()))
            for i in range(MIN_BREAK_SIDE, n - MIN_BREAK_SIDE + 1)
        ]
        return max(gaps, key=lambda pair: pair[1])

    index, gap = best_gap(values)
    null = np.array(
        [best_gap(rng.permutation(values))[1] for _ in range(PERMUTATIONS // 20)]
    )
    return {
        "break_index": int(index),
        "gap": float(gap),
        "p_value": float((null >= gap).mean()),
    }


def describe(symbol: str, table: pd.DataFrame, months: pd.DataFrame,
             rng: np.random.Generator) -> dict[str, object]:
    full = table[table["is_full"]]
    uniform = 15 / FULL_SESSION_BARS
    series = months["share_l15"].to_numpy()
    tau, tau_p = mann_kendall(series)
    scan = break_scan(series, rng)
    return {
        "symbol": symbol,
        "sessions": int(len(full)),
        "start": str(table["date"].min().date()),
        "end": str(table["date"].max().date()),
        "median_share_l15": float(full["share_l15"].median()),
        "median_share_l5": float(full["share_l5"].median()),
        "median_share_l1": float(full["share_l1"].median()),
        "median_pshare_l15": float(full["pshare_l15"].median()),
        "median_share_f15": float(full["share_f15"].median()),
        "x_uniform_l15": float(full["share_l15"].median() / uniform),
        "months": int(len(months)),
        "months_above_2x_uniform": int((series > 2 * uniform).sum()),
        "min_month": float(series.min()),
        "max_month": float(series.max()),
        "kendall_tau": tau,
        "kendall_p": tau_p,
        "first_12m_mean": float(series[: min(12, len(series))].mean()),
        "last_12m_mean": float(series[-min(12, len(series)) :].mean()),
        "break_month": months["month"].iloc[scan["break_index"]]
        if scan["break_index"]
        else None,
        "break_gap": scan["gap"],
        "break_p": scan["p_value"],
    }


def calendar_effects(table: pd.DataFrame) -> pd.DataFrame:
    """Does the surge concentrate on the days an index story predicts?"""
    full = table[table["is_full"]].copy()
    full["abs_day_ret"] = full["day_ret"].abs()
    rows = []

    def add(label: str, mask: pd.Series) -> None:
        hit, rest = full[mask], full[~mask]
        if hit.empty or rest.empty:
            return
        rows.append(
            {
                "effect": label,
                "n": int(len(hit)),
                "share_l15": float(hit["share_l15"].median()),
                "share_l15_other": float(rest["share_l15"].median()),
                "diff": float(hit["share_l15"].median() - rest["share_l15"].median()),
                # Both, deliberately. share_l15 is a ratio, so a busy day can
                # cut it while trading far more shares at the close than usual;
                # only the pair of columns says which of the two happened.
                "close_volume_x": float(
                    hit["vol_l15"].median() / rest["vol_l15"].median()
                ),
                "volume_x": float(hit["volume"].median() / rest["volume"].median()),
            }
        )

    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        add(f"weekday={day}", full["weekday"] == day)
    add("triple witching", full["is_triple_witching"])
    add("month end", full["is_month_end"])
    add("|day move| top quartile", full["abs_day_ret"] >= full["abs_day_ret"].quantile(0.75))
    add("volume top quartile", full["volume"] >= full["volume"].quantile(0.75))
    return pd.DataFrame(rows)


def co_movement(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Do the symbols have heavy closes on the *same days*?

    The level comparison says whether UMC is unusual. This says whether the
    thing driving it is shared: if one day's index-fund pressure lifts every
    symbol's close at once, the daily shares move together, and a UMC-specific
    story has to explain why they do.
    """
    frames = {
        symbol: table[table["is_full"]].set_index("date")["share_l15"]
        for symbol, table in tables.items()
    }
    joined = pd.DataFrame(frames).dropna()
    if len(joined) < 20:
        return pd.DataFrame()
    correlation = joined.corr(method="spearman")
    correlation.insert(0, "overlapping_sessions", len(joined))
    return correlation.reset_index(names="symbol")


def daily_ratio(symbol: str, table: pd.DataFrame, bars_dir: Path) -> str:
    """How much of the consolidated day the intraday tape actually carries."""
    path = bars_dir / f"{symbol.lower()}_1d.csv"
    if not path.exists():
        return f"{symbol}: no daily bars stored, tape coverage unmeasured"
    daily = pd.read_csv(path)
    stamps = pd.to_datetime(daily["timestamp"], utc=True, format="mixed")
    # A daily bar is stamped at UTC midnight of its trading date, which renders
    # as 19:00/20:00 the previous evening in New York. Read the date in UTC.
    daily["date"] = pd.to_datetime(stamps.dt.tz_convert("UTC").dt.date)
    merged = table.merge(daily[["date", "volume"]], on="date",
                         suffixes=("_intraday", "_daily"))
    if merged.empty:
        return f"{symbol}: daily bars do not line up with sessions"
    ratio = merged["volume_daily"] / merged["volume_intraday"]
    return (
        f"{symbol}: consolidated/intraday volume median {ratio.median():.2f}x "
        f"(p10 {ratio.quantile(0.1):.2f}, p90 {ratio.quantile(0.9):.2f}, "
        f"n={len(merged)}) -- the intraday tape is "
        f"{100 / ratio.median():.0f}% of the published day"
    )


def self_test() -> None:
    """Synthetic sessions with a known tail share, and a known half day."""
    stamps = []
    volumes = []
    for day in ("2026-03-02", "2026-03-03"):
        start = pd.Timestamp(f"{day} 09:30", tz=ET)
        for i in range(FULL_SESSION_BARS):
            stamps.append(start + pd.Timedelta(minutes=i))
            # 10 per bar for 375 bars, 100 per bar for the last 15: the tail is
            # 1500 of 5250, exactly 2/7.
            volumes.append(100.0 if i >= FULL_SESSION_BARS - 15 else 10.0)
    half = pd.Timestamp("2026-03-04 09:30", tz=ET)
    for i in range(210):
        stamps.append(half + pd.Timedelta(minutes=i))
        volumes.append(100.0 if i >= 210 - 15 else 10.0)
    frame = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(stamps).tz_convert(TAIPEI_TZ),
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": volumes, "barcount": 1.0,
        }
    )
    table = session_table(frame)
    assert len(table) == 3, table
    expected = 1500 / (375 * 10 + 1500)
    assert np.allclose(table["share_l15"].iloc[:2], expected), table["share_l15"]
    # The half day must be measured against its own 210 bars, not 390.
    assert table["n_bars"].iloc[2] == 210
    half_expected = 1500 / (195 * 10 + 1500)
    assert np.isclose(table["share_l15"].iloc[2], half_expected)
    assert list(table["is_full"]) == [True, True, False]
    # prints share: every bar has barcount 1, so the tail share is 15/390.
    assert np.isclose(table["pshare_l15"].iloc[0], 15 / 390)
    print("close_volume self-test: ok")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--symbols", default="UMC,TSM,ASX,SPY")
    p.add_argument("--bars-dir", type=Path, default=BARS_DIR)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--self-test", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summaries = []
    coverage = []
    tables: dict[str, pd.DataFrame] = {}
    for symbol in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
        frame = read_study_bars(symbol, args.bars_dir)
        table = session_table(frame)
        tables[symbol] = table
        months = monthly(table)
        table.to_csv(args.out / f"sessions_{symbol.lower()}.csv", index=False)
        months.to_csv(args.out / f"monthly_{symbol.lower()}.csv", index=False)
        profile(frame).to_csv(args.out / f"profile_{symbol.lower()}.csv", index=False)
        summaries.append(describe(symbol, table, months, rng))
        coverage.append(daily_ratio(symbol, table, args.bars_dir))
        if symbol == "UMC":
            calendar_effects(table).to_csv(
                args.out / "calendar_umc.csv", index=False
            )

    summary = pd.DataFrame(summaries)
    summary.to_csv(args.out / "persistence.csv", index=False)

    uniform = 15 / FULL_SESSION_BARS
    print(f"\nA flat session would put {uniform:.3%} of its volume in the last "
          f"15 minutes. What is actually there:\n")
    show = summary[
        ["symbol", "sessions", "start", "end", "median_share_l15", "x_uniform_l15",
         "median_share_l5", "median_share_l1", "median_pshare_l15",
         "median_share_f15"]
    ]
    print(show.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print("\nPersistence and trend (monthly medians of share_l15):\n")
    print(
        summary[
            ["symbol", "months", "months_above_2x_uniform", "min_month", "max_month",
             "first_12m_mean", "last_12m_mean", "kendall_tau", "kendall_p",
             "break_month", "break_gap", "break_p"]
        ].to_string(index=False, float_format=lambda v: f"{v:,.4f}")
    )
    together = co_movement(tables)
    if not together.empty:
        together.to_csv(args.out / "co_movement.csv", index=False)
        print("\nDo they have heavy closes on the same days? "
              "(Spearman on daily share_l15)\n")
        print(together.to_string(index=False,
                                 float_format=lambda v: f"{v:,.3f}"))

    if "UMC" in tables:
        print("\nWhere UMC's heavy closes fall:\n")
        print(
            calendar_effects(tables["UMC"]).to_string(
                index=False, float_format=lambda v: f"{v:,.4f}"
            )
        )

    print("\nTape coverage:")
    for line in coverage:
        print(f"  {line}")
    print(f"\nWrote tables to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
