"""What the close-of-session surge does -- to UMC's own price, and to CCF's.

Question 2 of the close-volume study. `close_volume.py` establishes that the
surge exists and how old it is; this asks whether it is worth anything.

    python scripts/research/close_impact.py
    python scripts/research/close_impact.py --self-test

FOUR SAMPLES, THREE LENGTHS, AND THAT IS THE HONEST LIMIT OF THIS. UMC's own
price is measured on the deep IBKR series (about five years). Everything with
CCF in it is measured on the TAIFEX archive, which begins 2025-12-31 -- roughly
170 sessions -- and the spread work on `data/features/ccf_umc/spread_1m.csv`,
which begins 2026-01-06. A beta estimated on 170 overlapping sessions is not the
same evidence as one estimated on 1,200, so every table prints its own n and a
weekly-block bootstrap interval rather than a t-statistic that would pretend the
sessions are independent.

THE WINDOW IS THE LAST 15 BARS OF THE NYSE SESSION, in the exchange's clock.
In Taipei that is 03:45-04:00 in US summer and 04:45-05:00 in US winter.

WHAT CCF IS DOING AT THAT MOMENT MATTERS FOR HOW THE QUESTION IS ASKED. TAIFEX
runs an after-hours session that covers the whole US day, so CCF is open during
UMC's close and has already reacted to it before Taipei wakes up. "The next
day's CCF price" therefore splits into three distinct things, and they are
measured separately:

    ccf_ramp   CCF's move over the same 15 minutes         (does it follow live?)
    ccf_gap    CCF's day-session open vs its last night price (what survived
               the four hours between the US close and TAIFEX's 08:45)
    ccf_day    CCF's 08:45 -> 13:44 day session            (what Taipei then did)

A CONTRACT ROLL IS NOT A RETURN. CCF prices are the front month; across a roll
the level jumps for a reason that has nothing to do with UMC. Every CCF return
here requires the same `contract_month` at both endpoints and is dropped
otherwise, and the count of dropped pairs is printed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402
from research.close_volume import BARS_DIR, OUT, read_study_bars, session_table  # noqa: E402

# TAIFEX equity-futures day session, Taipei minutes past midnight.
DAY_START_MINUTE = 8 * 60 + 45
DAY_END_MINUTE = 13 * 60 + 45
# A CCF night price older than this at the moment of the US close is not a
# price, it is a memory. Nights are thin; the count that fails is reported.
MAX_CCF_STALENESS_MINUTES = 60.0
BOOTSTRAP = 2_000
SEED = 20260916


# --------------------------------------------------------------------------
# small statistics, kept explicit


def ols(y: np.ndarray, columns: list[np.ndarray]) -> np.ndarray:
    """Least squares with an intercept prepended. Returns [a, b1, b2, ...]."""
    design = np.column_stack([np.ones(len(y))] + columns)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta


def r_squared(y: np.ndarray, columns: list[np.ndarray], beta: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(y))] + columns)
    resid = y - design @ beta
    total = ((y - y.mean()) ** 2).sum()
    return float(1 - (resid**2).sum() / total) if total > 0 else np.nan


def block_bootstrap_beta(
    y: np.ndarray,
    columns: list[np.ndarray],
    blocks: np.ndarray,
    which: int = 1,
    draws: int = BOOTSTRAP,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Percentile interval and P(beta<0) resampling whole weeks with replacement.

    Sessions inside a week share a regime, an index event and a news cycle;
    resampling single sessions would treat that shared structure as independent
    evidence and shrink every interval.
    """
    rng = np.random.default_rng(seed)
    keys = np.unique(blocks)
    index_by_block = {key: np.flatnonzero(blocks == key) for key in keys}
    draws_out = []
    for _ in range(draws):
        chosen = rng.choice(keys, size=len(keys), replace=True)
        index = np.concatenate([index_by_block[key] for key in chosen])
        if len(index) < len(columns) + 2:
            continue
        try:
            beta = ols(y[index], [column[index] for column in columns])
        except np.linalg.LinAlgError:
            continue
        draws_out.append(beta[which])
    array = np.asarray(draws_out)
    if array.size == 0:
        return np.nan, np.nan, np.nan
    return (
        float(np.percentile(array, 2.5)),
        float(np.percentile(array, 97.5)),
        float((array < 0).mean()),
    )


def regression_row(
    label: str,
    frame: pd.DataFrame,
    target: str,
    drivers: list[str],
    scale: float = 1.0,
) -> dict[str, object]:
    """One regression, reported as a row: beta on the first driver, and its CI."""
    columns = [target, *drivers, "week"]
    clean = frame.dropna(subset=columns)
    if len(clean) < 20:
        return {"relation": label, "n": int(len(clean)), "beta": np.nan}
    y = clean[target].to_numpy() * scale
    xs = [clean[name].to_numpy() for name in drivers]
    beta = ols(y, xs)
    low, high, p_negative = block_bootstrap_beta(
        y, xs, clean["week"].to_numpy()
    )
    row = {
        "relation": label,
        "n": int(len(clean)),
        "beta": float(beta[1]),
        "ci_low": low,
        "ci_high": high,
        "p_beta_negative": p_negative,
        "r2": r_squared(y, xs, beta),
    }
    for i, name in enumerate(drivers[1:], start=2):
        row[f"beta_{name}"] = float(beta[i])
    return row


# --------------------------------------------------------------------------
# CCF


def read_ccf(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True, format="mixed"
    ).dt.tz_convert(TAIPEI_TZ)
    frame = frame.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    return frame.reset_index(drop=True)


def ccf_day_sessions(ccf: pd.DataFrame) -> pd.DataFrame:
    """One row per TAIFEX day session: its open, its close, its volume."""
    minute = ccf["timestamp"].dt.hour * 60 + ccf["timestamp"].dt.minute
    day = ccf[(minute >= DAY_START_MINUTE) & (minute < DAY_END_MINUTE)].copy()
    day["date"] = day["timestamp"].dt.date
    grouped = day.groupby("date")
    out = pd.DataFrame(
        {
            "ccf_day_open": grouped["open"].first(),
            "ccf_day_close": grouped["close"].last(),
            "ccf_day_open_ts": grouped["timestamp"].first(),
            "ccf_day_volume": grouped["volume"].sum(),
            "ccf_day_month_first": grouped["contract_month"].first(),
            "ccf_day_month_last": grouped["contract_month"].last(),
        }
    ).reset_index()
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


def asof(ccf: pd.DataFrame, instants: pd.Series) -> pd.DataFrame:
    """Last CCF trade at or before each instant, with its age and contract."""
    left = pd.DataFrame({"timestamp": pd.DatetimeIndex(instants)}).sort_values(
        "timestamp"
    )
    right = ccf[["timestamp", "close", "contract_month"]].rename(
        columns={"timestamp": "ccf_ts", "close": "ccf_close"}
    )
    merged = pd.merge_asof(
        left,
        right.assign(timestamp=right["ccf_ts"]).sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )
    merged["age_minutes"] = (
        merged["timestamp"] - merged["ccf_ts"]
    ).dt.total_seconds() / 60.0
    return merged.set_index("timestamp")


def ccf_window_volume(ccf: pd.DataFrame, start: pd.Series, end: pd.Series) -> np.ndarray:
    """CCF volume traded inside each [start, end] window, by direct search.

    Windows are 15 minutes and sessions number in the hundreds, so a loop is
    both fast enough and obviously right.
    """
    stamps = pd.DatetimeIndex(ccf["timestamp"])
    volume = ccf["volume"].to_numpy()
    left = stamps.searchsorted(pd.DatetimeIndex(start), side="left")
    right = stamps.searchsorted(pd.DatetimeIndex(end), side="right")
    cumulative = np.concatenate([[0.0], np.cumsum(volume)])
    return cumulative[right] - cumulative[left]


def build_joint(umc: pd.DataFrame, ccf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """UMC sessions joined to what CCF did around and after each US close."""
    table = umc[umc["is_full"]].copy()
    table = table.dropna(subset=["ts_pre15", "ts_close"])

    at_close = asof(ccf, table["ts_close"])
    at_pre15 = asof(ccf, table["ts_pre15"])
    table["ccf_close_px"] = at_close.loc[table["ts_close"], "ccf_close"].to_numpy()
    table["ccf_close_age"] = at_close.loc[table["ts_close"], "age_minutes"].to_numpy()
    table["ccf_close_month"] = at_close.loc[
        table["ts_close"], "contract_month"
    ].to_numpy()
    table["ccf_pre15_px"] = at_pre15.loc[table["ts_pre15"], "ccf_close"].to_numpy()
    table["ccf_pre15_age"] = at_pre15.loc[table["ts_pre15"], "age_minutes"].to_numpy()
    table["ccf_pre15_month"] = at_pre15.loc[
        table["ts_pre15"], "contract_month"
    ].to_numpy()
    table["ccf_ramp_volume"] = ccf_window_volume(
        ccf, table["ts_pre15"], table["ts_close"]
    )
    # The whole TAIFEX night session the US close sits inside: 17:25 the
    # previous Taipei evening to 05:00. 695 minutes, so a 15-minute window is
    # 2.16% of it if CCF trades evenly through the night.
    night_start = (
        table["ts_close"].dt.normalize() - pd.Timedelta(days=1)
    ) + pd.Timedelta(hours=17, minutes=25)
    night_end = table["ts_close"].dt.normalize() + pd.Timedelta(hours=5)
    table["ccf_night_volume"] = ccf_window_volume(ccf, night_start, night_end)

    # The TAIFEX day session that follows this US close is the first one on or
    # after the Taipei date the close fell on.
    days = ccf_day_sessions(ccf)
    table["taipei_date"] = pd.to_datetime(table["ts_close"].dt.date)
    table = pd.merge_asof(
        table.sort_values("taipei_date"),
        days.rename(columns={"date": "taipei_date"}).sort_values("taipei_date"),
        on="taipei_date",
        direction="forward",
    )

    # UMC's series is years deep and CCF's begins 2025-12-31. Sessions before
    # the TAIFEX archive starts are not stale quotes and not rolls -- they are
    # absence -- and counting them as either would make the diagnostics below
    # read like a data-quality problem instead of a shorter sample.
    covered = table["ts_close"] >= ccf["timestamp"].min()
    table = table[covered].reset_index(drop=True)

    fresh = (table["ccf_close_age"] <= MAX_CCF_STALENESS_MINUTES) & (
        table["ccf_pre15_age"] <= MAX_CCF_STALENESS_MINUTES
    )
    same_ramp = table["ccf_close_month"] == table["ccf_pre15_month"]
    same_gap = table["ccf_close_month"] == table["ccf_day_month_first"]
    same_day = table["ccf_day_month_first"] == table["ccf_day_month_last"]

    table["ccf_ramp_ret"] = np.where(
        fresh & same_ramp,
        np.log(table["ccf_close_px"] / table["ccf_pre15_px"]),
        np.nan,
    )
    table["ccf_gap_ret"] = np.where(
        fresh & same_gap,
        np.log(table["ccf_day_open"] / table["ccf_close_px"]),
        np.nan,
    )
    table["ccf_day_ret"] = np.where(
        same_day, np.log(table["ccf_day_close"] / table["ccf_day_open"]), np.nan
    )
    table["week"] = table["date"].dt.to_period("W").astype(str)

    dropped = {
        "sessions": int(len(table)),
        "stale_ccf": int((~fresh).sum()),
        "roll_ramp": int((~same_ramp).sum()),
        "roll_gap": int((~same_gap).sum()),
        "roll_day": int((~same_day).sum()),
        "median_ccf_close_age_min": float(table["ccf_close_age"].median()),
    }
    return table, dropped


# --------------------------------------------------------------------------
# the spread the pair actually trades


def spread_windows(pair: str = "ccf_umc") -> pd.DataFrame:
    """Per US session: what the spread did in the ramp, and afterwards.

    Measured on the pair's own feature file, so this is the same series the
    engine takes signals from -- not a re-derivation that could differ from it.
    """
    path = paths.feature(pair, "spread_1m")
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], utc=True, format="mixed"
    ).dt.tz_convert(TAIPEI_TZ)
    frame["date"] = frame["timestamp"].dt.tz_convert("America/New_York").dt.date
    frame = frame.sort_values("timestamp")
    frame["from_end"] = frame.groupby("date").cumcount(ascending=False)

    def at(offset: int) -> pd.DataFrame:
        slice_ = frame[frame["from_end"] == offset]
        return slice_.set_index("date")[["spread", "timestamp"]]

    counts = frame.groupby("date").size()
    rows = pd.DataFrame(index=counts.index)
    rows["n_bars"] = counts
    for offset, name in ((0, "close"), (15, "pre15"), (30, "pre30"), (45, "pre45")):
        edge = at(offset)
        rows[f"spread_{name}"] = edge["spread"]
    # How old the TAIFEX price in the closing row is. The us_rth spread aligns
    # CCF as-of, so if CCF has not printed for minutes then the closing spread
    # is UMC moving against a frozen number, and part of any measured
    # "dislocation" is that staleness rather than a price anyone could hit.
    if "tw_staleness_minutes" in frame.columns:
        rows["stale_close"] = (
            frame[frame["from_end"] == 0].set_index("date")["tw_staleness_minutes"]
        )
        rows["stale_pre15"] = (
            frame[frame["from_end"] == 15].set_index("date")["tw_staleness_minutes"]
        )
        rows["stale_session"] = frame.groupby("date")["tw_staleness_minutes"].median()
    first = frame.groupby("date").first()
    rows["spread_open"] = first["spread"]
    # The close of the session's 15th bar, matching close_volume.session_table's
    # close_f15 -- cumcount is 0-based, so the 15th bar is 14.
    rows["spread_f15"] = frame[
        frame.groupby("date").cumcount() == 14
    ].set_index("date")["spread"]
    # Three-bar averages at each edge, as the bounce control. A single closing
    # print can land on the bid and the next session's first on the ask, which
    # would manufacture a negative beta from nothing but the tick. Averaging
    # three bars at each edge cannot do that, so if the reversal survives here
    # it is not the bounce.
    def mean_of(mask: pd.Series) -> pd.Series:
        return frame[mask].groupby("date")["spread"].mean()

    from_start = frame.groupby("date").cumcount()
    rows["spread_close3"] = mean_of(frame["from_end"] < 3)
    rows["spread_pre15_3"] = mean_of(frame["from_end"].between(15, 17))
    rows["spread_open3"] = mean_of(from_start < 3)

    rows = rows.reset_index()
    rows["date"] = pd.to_datetime(rows["date"])
    rows = rows.sort_values("date").reset_index(drop=True)

    # The ramp's own move, the two 15-minute windows before it as a control,
    # and what happens next: overnight to the following open, and that open's
    # own first 15 minutes.
    rows["d_ramp"] = rows["spread_close"] - rows["spread_pre15"]
    rows["d_pre1"] = rows["spread_pre15"] - rows["spread_pre30"]
    rows["d_pre2"] = rows["spread_pre30"] - rows["spread_pre45"]
    rows["d_gap"] = rows["spread_open"].shift(-1) - rows["spread_close"]
    rows["d_next_f15"] = rows["spread_f15"].shift(-1) - rows["spread_open"].shift(-1)
    rows["d_gap_plus_f15"] = rows["d_gap"] + rows["d_next_f15"]
    rows["d_ramp3"] = rows["spread_close3"] - rows["spread_pre15_3"]
    rows["d_gap3"] = rows["spread_open3"].shift(-1) - rows["spread_close3"]
    rows["week"] = rows["date"].dt.to_period("W").astype(str)
    return rows


def marking_the_close(full: pd.DataFrame) -> pd.DataFrame:
    """Does the ramp look like someone pushing the print, or like liquidity?

    Marking the close has a signature, and it is not "large volume at the
    close" -- it is a price pushed in the final minutes that comes BACK when
    the market reopens and the pressure is gone. So the test is the reversal,
    measured where the incentive to mark is strongest: on the biggest ramps,
    at month end when portfolios are valued, and on expiry when options settle.

    `reversal` is signed so that positive means "given back": the ramp went up
    and the next session opened lower, or the reverse. A manipulated close
    shows a positive median reversal of the same order as the ramp itself.
    """
    work = full.dropna(subset=["ramp_ret", "overnight_ret", "next_first15_ret"]).copy()
    work["reversal"] = -np.sign(work["ramp_ret"]) * (
        work["overnight_ret"] + work["next_first15_ret"]
    )
    work["abs_ramp"] = work["ramp_ret"].abs()
    big = work["abs_ramp"].quantile(0.9)

    cohorts = [
        ("all sessions", pd.Series(True, index=work.index)),
        ("biggest 10% of ramps", work["abs_ramp"] >= big),
        ("month end", work["is_month_end"]),
        ("triple witching", work["is_triple_witching"]),
        ("month end AND a big ramp", work["is_month_end"] & (work["abs_ramp"] >= big)),
    ]
    rows = []
    for label, mask in cohorts:
        part = work[mask]
        if len(part) < 10:
            continue
        row = {
            "cohort": label,
            "n": int(len(part)),
            "median_|ramp|_bp": float(part["abs_ramp"].median() * 1e4),
            "median_reversal_bp": float(part["reversal"].median() * 1e4),
            "share_given_back": float((part["reversal"] > 0).mean()),
            "ramp_up_share": float((part["ramp_ret"] > 0).mean()),
        }
        if len(part) >= 30:
            beta = ols(
                part["overnight_ret"].to_numpy(), [part["ramp_ret"].to_numpy()]
            )
            low, high, _ = block_bootstrap_beta(
                part["overnight_ret"].to_numpy(),
                [part["ramp_ret"].to_numpy()],
                part["week"].to_numpy(),
            )
            row |= {"beta_overnight": float(beta[1]), "ci_low": low, "ci_high": high}
        rows.append(row)
    return pd.DataFrame(rows)


def impact_per_share(full: pd.DataFrame) -> pd.DataFrame:
    """How much the price moves per unit of volume, ramp against the window
    before it.

    Five times the volume through the same book should move the price roughly
    the square root of five times as far if it is ordinary directional trading.
    Far less than that means the volume is being absorbed -- someone is
    standing there wanting the other side.
    """
    work = full.dropna(subset=["ramp_ret", "pre_ret", "vol_l15", "vol_l30"]).copy()
    # vol_l30 minus vol_l15 is the 15 minutes before the ramp.
    work["vol_pre"] = work["vol_l30"] - work["vol_l15"]
    work = work[work["vol_pre"] > 0]
    return pd.DataFrame(
        [
            {
                "window": "the ramp (last 15m)",
                "median_volume": float(work["vol_l15"].median()),
                "median_|return|_bp": float(work["ramp_ret"].abs().median() * 1e4),
            },
            {
                "window": "the 15m before it",
                "median_volume": float(work["vol_pre"].median()),
                "median_|return|_bp": float(work["pre_ret"].abs().median() * 1e4),
            },
        ]
    )


def economics(spread: pd.DataFrame, pair: str) -> pd.DataFrame:
    """Is the reversal bigger than the cost of capturing it?

    A statistically clean reversal that is smaller than a round trip is a fact
    about the market and not a trade. The registry's displacement is charged
    per side, so the bar is two of them.
    """
    regime = get_pair(pair).regimes[-1]
    one_way = regime.displacement
    round_trip = 2 * one_way
    clean = spread.dropna(subset=["d_ramp", "d_gap_plus_f15"])
    rows = []
    for label, threshold in (
        ("all sessions", 0.0),
        ("ramp > 1 round trip", round_trip),
        ("ramp > 1.5 round trips", 1.5 * round_trip),
        ("ramp > 2 round trips", 2 * round_trip),
    ):
        part = clean[clean["d_ramp"].abs() >= threshold]
        if part.empty:
            continue
        # What a trade taken against the ramp would have captured, split at the
        # line that decides whether it is a trade at all. ccf_umc signals at a
        # bar's close and fills at the NEXT TRADABLE bar's open -- and for this
        # pair the next tradable bar is the next session, because both legs are
        # shut in between. So `gap` is what happens while nobody can act and
        # `f15` is the part a close-window rule could actually reach.
        direction = -np.sign(part["d_ramp"])
        captured = direction * part["d_gap_plus_f15"]
        gap_part = direction * part["d_gap"]
        tradable = direction * part["d_next_f15"]
        rows.append(
            {
                "cohort": label,
                "sessions": int(len(part)),
                "median_|ramp|": float(part["d_ramp"].abs().median()),
                "median_captured": float(captured.median()),
                "median_in_the_gap": float(gap_part.median()),
                "median_tradable": float(tradable.median()),
                "share_positive": float((captured > 0).mean()),
                "share_tradable_positive": float((tradable > 0).mean()),
                "tradable_net_of_round_trip": float(
                    tradable.median() - round_trip
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.attrs["round_trip"] = round_trip
    return table


def trade_timing(run: str = "ccf_umc_best") -> pd.DataFrame:
    """Where in the session the tracked run's entries and exits actually are."""
    path = paths.run_dir(run) / "trades.csv"
    if not path.exists():
        return pd.DataFrame()
    trades = pd.read_csv(path)
    for column in ("entry_signal_ts", "exit_signal_ts"):
        trades[column] = pd.to_datetime(
            trades[column], utc=True, format="mixed"
        ).dt.tz_convert("America/New_York")
    trades["entry_min_to_close"] = (
        15 * 60 + 59 - (trades["entry_signal_ts"].dt.hour * 60
                        + trades["entry_signal_ts"].dt.minute)
    )
    trades["exit_min_to_close"] = (
        15 * 60 + 59 - (trades["exit_signal_ts"].dt.hour * 60
                        + trades["exit_signal_ts"].dt.minute)
    )
    return trades


# --------------------------------------------------------------------------


def self_test() -> None:
    """The regression plumbing, on data whose answer is known by construction."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    noise = rng.normal(size=400) * 0.1
    y = 2.0 - 0.5 * x + noise
    beta = ols(y, [x])
    assert np.isclose(beta[0], 2.0, atol=0.05), beta
    assert np.isclose(beta[1], -0.5, atol=0.05), beta
    assert r_squared(y, [x], beta) > 0.9
    weeks = np.repeat(np.arange(80), 5)
    low, high, p_negative = block_bootstrap_beta(y, [x], weeks, draws=300)
    assert low < -0.5 < high, (low, high)
    assert p_negative > 0.99

    # asof must take the last print at or before the instant, and age it.
    ccf = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-03-02 03:40", "2026-03-02 03:50"]
            ).tz_localize(TAIPEI_TZ),
            "close": [100.0, 101.0],
            "contract_month": ["202603", "202603"],
        }
    )
    wanted = pd.Series(
        pd.to_datetime(["2026-03-02 03:59"]).tz_localize(TAIPEI_TZ)
    )
    got = asof(ccf, wanted)
    assert float(got["ccf_close"].iloc[0]) == 101.0
    assert np.isclose(float(got["age_minutes"].iloc[0]), 9.0)

    volume = ccf_window_volume(
        ccf.assign(volume=[5.0, 7.0]),
        pd.Series(pd.to_datetime(["2026-03-02 03:45"]).tz_localize(TAIPEI_TZ)),
        pd.Series(pd.to_datetime(["2026-03-02 03:59"]).tz_localize(TAIPEI_TZ)),
    )
    assert volume[0] == 7.0, volume
    print("close_impact self-test: ok")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--symbol", default="UMC")
    p.add_argument("--pair", default="ccf_umc")
    p.add_argument("--run", default="ccf_umc_best")
    p.add_argument("--bars-dir", type=Path, default=BARS_DIR)
    p.add_argument("--ccf", type=Path, default=paths.CCF1_1M)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--self-test", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    args.out.mkdir(parents=True, exist_ok=True)

    umc = session_table(read_study_bars(args.symbol, args.bars_dir))
    umc["week"] = umc["date"].dt.to_period("W").astype(str)
    full = umc[umc["is_full"]].copy()
    full["share_q"] = pd.qcut(full["share_l15"], 4, labels=["q1", "q2", "q3", "q4"])

    # ---- A. UMC's own price ------------------------------------------------
    rows = [
        regression_row("overnight ~ ramp", full, "overnight_ret", ["ramp_ret"]),
        regression_row(
            "overnight ~ ramp + day", full, "overnight_ret", ["ramp_ret", "day_ret"]
        ),
        regression_row(
            "next first 15m ~ ramp", full, "next_first15_ret", ["ramp_ret"]
        ),
        regression_row(
            "overnight+first15 ~ ramp",
            full.assign(
                reversal=full["overnight_ret"] + full["next_first15_ret"]
            ),
            "reversal",
            ["ramp_ret"],
        ),
        regression_row("next close ~ ramp", full, "next_close_ret", ["ramp_ret"]),
        # Not a placebo -- the ramp happens after the day, so this asks whether
        # the closing flow continues the day's move or fades it. Rebalancing
        # into a benchmark buys what went up; a liquidity provider sells it.
        regression_row("ramp ~ the day before it", full, "ramp_ret", ["day_ret"]),
    ]
    for quartile in ("q1", "q2", "q3", "q4"):
        subset = full[full["share_q"] == quartile]
        rows.append(
            regression_row(
                f"overnight ~ ramp | share {quartile}",
                subset,
                "overnight_ret",
                ["ramp_ret"],
            )
        )
    own = pd.DataFrame(rows)
    own.to_csv(args.out / "impact_umc.csv", index=False)

    print("\n=== A. UMC's own price: does the ramp get given back? "
          f"({int(full['ramp_ret'].notna().sum())} full sessions, "
          f"{full['date'].min().date()} to {full['date'].max().date()})\n")
    print(own.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    # share_l15 is a RATIO, so a quiet day raises it without anything happening
    # at the close. The absolute close volume is the same question without that
    # artifact, and the same-day rows are printed so the artifact is visible
    # rather than argued about.
    with_volume = full.assign(
        next_log_volume=np.log(full["volume"].shift(-1)),
        log_vol_l15=np.log(full["vol_l15"]),
        log_volume=np.log(full["volume"]),
    )
    predict = pd.DataFrame(
        [
            regression_row("next range ~ share_l15", with_volume, "next_range",
                           ["share_l15"]),
            regression_row("range ~ share_l15 (same day)", with_volume, "range",
                           ["share_l15"]),
            regression_row("next volume ~ share_l15", with_volume,
                           "next_log_volume", ["share_l15"]),
            regression_row("next range ~ log close volume", with_volume,
                           "next_range", ["log_vol_l15"]),
            regression_row("next range ~ log close volume + log day volume",
                           with_volume, "next_range",
                           ["log_vol_l15", "log_volume"]),
        ]
    )
    predict.to_csv(args.out / "impact_umc_predict.csv", index=False)
    print("\n  and does a heavy close say anything about tomorrow?\n")
    print(predict.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    marking = marking_the_close(full)
    marking.to_csv(args.out / "marking_the_close.csv", index=False)
    per_share = impact_per_share(full)
    per_share.to_csv(args.out / "impact_per_share.csv", index=False)
    print("\n  is anyone pushing the print? (reversal signed so + means "
          "'given back')\n")
    print(marking.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print("\n  price moved per unit of volume:\n")
    print(per_share.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    # ---- B. CCF ------------------------------------------------------------
    ccf = read_ccf(args.ccf)
    joint, dropped = build_joint(umc, ccf)
    joint.to_csv(args.out / "joint_umc_ccf.csv", index=False)
    print("\n=== B. CCF: what reaches Taipei\n")
    print(f"  {dropped}")

    # The sharpest form of the transmission question: not "does CCF follow the
    # ramp" but "does CCF close the part of the ramp it did not follow".
    joint["ccf_shortfall"] = joint["ramp_ret"] - joint["ccf_ramp_ret"]
    ccf_rows = [
        regression_row("ccf ramp ~ umc ramp", joint, "ccf_ramp_ret", ["ramp_ret"]),
        regression_row(
            "ccf gap ~ what CCF did not follow", joint, "ccf_gap_ret",
            ["ccf_shortfall"],
        ),
        regression_row("ccf gap ~ umc ramp", joint, "ccf_gap_ret", ["ramp_ret"]),
        regression_row(
            "ccf gap ~ umc ramp + umc day", joint, "ccf_gap_ret",
            ["ramp_ret", "day_ret"],
        ),
        regression_row("ccf day ~ umc ramp", joint, "ccf_day_ret", ["ramp_ret"]),
        regression_row(
            "ccf day ~ umc ramp + umc day", joint, "ccf_day_ret",
            ["ramp_ret", "day_ret"],
        ),
        regression_row("ccf day ~ umc day", joint, "ccf_day_ret", ["day_ret"]),
        regression_row(
            "ccf day ~ ccf gap", joint, "ccf_day_ret", ["ccf_gap_ret"]
        ),
    ]
    ccf_table = pd.DataFrame(ccf_rows)
    ccf_table.to_csv(args.out / "impact_ccf.csv", index=False)
    print()
    print(ccf_table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    # Does CCF's own book surge in the same minutes?
    night = joint[joint["ccf_night_volume"] > 0]
    if not night.empty:
        of_night = night["ccf_ramp_volume"] / night["ccf_night_volume"]
        of_day = night["ccf_ramp_volume"] / night["ccf_day_volume"]
        print(
            f"\n  CCF in the same 15 minutes (n={len(night)}): median "
            f"{night['ccf_ramp_volume'].median():,.0f} contracts -- "
            f"{of_night.median():.2%} of its own night session against the "
            f"{15 / 695:.2%} an even night would put there, and "
            f"{of_day.median():.2%} of the day session that follows. "
            f"Night session median {night['ccf_night_volume'].median():,.0f} "
            f"vs day session {night['ccf_day_volume'].median():,.0f}."
        )

    # ---- C. the spread -----------------------------------------------------
    spread = spread_windows(args.pair)
    spread.to_csv(args.out / "spread_windows.csv", index=False)
    spread_rows = [
        regression_row("gap dspread ~ ramp dspread", spread, "d_gap", ["d_ramp"]),
        regression_row(
            "gap+first15 dspread ~ ramp dspread", spread, "d_gap_plus_f15",
            ["d_ramp"],
        ),
        # Is it the RAMP that reverts, or just any late move? The 15 minutes
        # before the ramp face the same overnight gap; if they predict it
        # equally, there is nothing special about the close.
        regression_row(
            "gap dspread ~ the 15m BEFORE the ramp", spread, "d_gap", ["d_pre1"]
        ),
        regression_row(
            "gap dspread ~ ramp + the 15m before it", spread, "d_gap",
            ["d_ramp", "d_pre1"],
        ),
        # Bounce control: three-bar averages at both edges.
        regression_row(
            "gap dspread ~ ramp, 3-bar edges", spread, "d_gap3", ["d_ramp3"]
        ),
        regression_row(
            "ramp dspread ~ previous 15m (control)", spread, "d_ramp", ["d_pre1"]
        ),
        regression_row(
            "previous 15m ~ the 15m before that (control)", spread, "d_pre1",
            ["d_pre2"],
        ),
    ]
    spread_table = pd.DataFrame(spread_rows)
    spread_table.to_csv(args.out / "impact_spread.csv", index=False)
    print(f"\n=== C. The spread the pair trades ({len(spread)} sessions, "
          f"{spread['date'].min().date()} to {spread['date'].max().date()}, "
          f"{int((spread['n_bars'] != 390).sum())} short)\n")
    print(spread_table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(
        "\n  spread move sizes (units, 1 ~= 1% of leg notional): "
        f"ramp |d| median {spread['d_ramp'].abs().median():.4f}, "
        f"previous 15m {spread['d_pre1'].abs().median():.4f}, "
        f"overnight gap {spread['d_gap'].abs().median():.4f}"
    )
    if "stale_close" in spread.columns:
        print(
            "  how old the CCF print in each row is (minutes, median): "
            f"closing row {spread['stale_close'].median():.1f}, "
            f"15-from-the-end row {spread['stale_pre15'].median():.1f}, "
            f"session {spread['stale_session'].median():.1f}"
        )
    print(economics(spread, args.pair).to_string(
        index=False, float_format=lambda v: f"{v:,.4f}"
    ))

    # ---- D. the tracked run ------------------------------------------------
    trades = trade_timing(args.run)
    if not trades.empty:
        in_ramp = trades["entry_min_to_close"] < 15
        exit_ramp = trades["exit_min_to_close"] < 15
        print(f"\n=== D. {args.run}: {len(trades)} trades")
        print(
            f"  entries signalled in the last 15 minutes: {int(in_ramp.sum())}; "
            f"exits: {int(exit_ramp.sum())}"
        )
        if in_ramp.any():
            print(
                f"  ramp entries median ticks {trades.loc[in_ramp, 'ticks'].median():.2f} "
                f"vs {trades.loc[~in_ramp, 'ticks'].median():.2f} for the rest"
            )
        trades.to_csv(args.out / "trade_timing.csv", index=False)

    print(f"\nWrote tables to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
