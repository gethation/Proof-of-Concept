"""What does it cost to fill a few seconds after the signal?

    python scripts/research/tmf_ewtperp_delay_cost.py --store <live_tmf_ewtperp_dryrun.sqlite3>

docs/tmf_ewtperp_realism.md. Read-only on the Lux store (sqlite mode=ro).
The dry-run fills at the quotes it decided on. A real order meets the book one to
three seconds later. Lux recorded both legs' bid and ask about once a second, so
the later price is read, not modelled: the first quotes recorded at least 1, 3 and
10 seconds after the deciding ones, with 60 beside them to compare with
tmf_ewtperp_dryrun_fit.py, which has only minutes.

1. The dry-run's own fills, 20 of them. At no delay the price must be Lux's own on
   every leg, or the run stops.
2. More signals: every bar on which a side's z, at its executable price, first
   passes a threshold. 0.5 is the exit's own; the entry's is 2.0, and lower ones
   buy a larger sample. One lot. Bars whose window straddles an ex-dividend are
   left out: their z is the dividend.
3. Random minutes and sides, where a delay should cost nothing.

Positive is worse for us. Both legs are taken from the same moment: an order that
fills one leg first carries a risk that is not in here. Standard errors take the
signals as independent.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import paths  # noqa: E402
from lib.pairs import get_pair  # noqa: E402
from lib.timeutil import TAIPEI_TZ  # noqa: E402
from tmf_ewtperp_dryrun_fit import FX_SYMBOL, PERP, PERP_SYMBOL  # noqa: E402
from tmf_ewtperp_realistic import CELL  # noqa: E402

OUT = paths.RUNS / "study_tmf_ewtperp_delay_cost"
DELAYS = (1, 3, 10, 60)
LATE = 2.5  # seconds past the delay a quote may still stand for it
THRESHOLDS = (0.5, 1.0, 1.5, 2.0)
RANDOM_MINUTES = 3000


def load(store: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True, timeout=30)
    # a decision is the minute's last quote; every delay lands in these seconds
    ticks = pd.read_sql(
        "SELECT observed_at, source, symbol, price, bid, ask FROM market_ticks "
        "WHERE substr(observed_at, 18, 2) < '15' OR substr(observed_at, 18, 2) >= '55'", db
    )
    bars = pd.read_sql(
        "SELECT row_index, timestamp, ccf_symbol, ccf_close_filled, umc_twd_fair, short_zscore, long_zscore "
        "FROM bars ORDER BY row_index", db
    )
    trades = pd.read_sql("SELECT trade_id, entry_idx, exit_idx, direction, umc_units FROM trades ORDER BY trade_id", db)
    legs = pd.read_sql("SELECT row_index, broker, price FROM execution_legs", db)
    db.close()
    polls = ticks[ticks["source"] == "fubon_ccf"].drop(columns=["source", "price"])
    polls = polls.rename(columns={"bid": "tmf_bid", "ask": "tmf_ask"})
    for source, symbol, columns in (
        ("binance", PERP_SYMBOL, {"bid": "perp_bid", "ask": "perp_ask"}),
        ("bitopro", FX_SYMBOL, {"price": "fx"}),  # Lux converts a fill at the FX mid
    ):
        leg = ticks[(ticks["source"] == source) & (ticks["symbol"] == symbol)].drop_duplicates("observed_at", keep="last")
        polls = polls.merge(leg[["observed_at", *columns]].rename(columns=columns), on="observed_at", how="left")
    polls = polls.dropna()
    polls["at"] = pd.to_datetime(polls["observed_at"], utc=True, format="ISO8601")
    polls = polls.sort_values("at", kind="stable").reset_index(drop=True)
    bars["ts"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(TAIPEI_TZ)
    return polls, bars, trades, legs


class Quotes:
    """The recorded quotes, asked for by a bar and a delay."""

    def __init__(self, polls: pd.DataFrame, bars: pd.DataFrame):
        self.seconds = (polls["at"] - polls["at"].iloc[0]).dt.total_seconds().to_numpy()
        self.symbol = polls["symbol"].to_numpy()
        self.sell = (polls["perp_bid"] * polls["fx"]).to_numpy(), polls["tmf_ask"].to_numpy()
        self.buy = (polls["perp_ask"] * polls["fx"]).to_numpy(), polls["tmf_bid"].to_numpy()
        minute = polls["observed_at"].str.slice(0, 16)
        last = polls.groupby([minute, "symbol"]).tail(1)
        at = pd.Series(last.index, index=pd.MultiIndex.from_arrays([minute[last.index], last["symbol"]]))
        found = at.reindex(pd.MultiIndex.from_arrays([bars["timestamp"].str.slice(0, 16), bars["ccf_symbol"]]))
        if found.isna().any():
            raise SystemExit("a bar without quotes in its own minute")
        self.decided = found.to_numpy(dtype=int)

    def after(self, bar: int, delay: float) -> int | None:
        """The first quotes of the bar's contract at least ``delay`` seconds after
        the ones it was decided on; None if the record stops there."""
        start = self.decided[bar]
        i = int(np.searchsorted(self.seconds, self.seconds[start] + delay - 1e-9))
        while i < len(self.seconds) and self.seconds[i] - self.seconds[start] <= delay + LATE:
            if self.symbol[i] == self.symbol[start]:
                return i
            i += 1
        return None

    def prices(self, i: int, sells: bool) -> tuple[float, float]:
        """(perp, TMF) in TWD. Selling the spread sells the perp and buys TMF."""
        perp, tmf = self.sell if sells else self.buy
        return perp[i], tmf[i]

    def cost(self, bar: int, sells: bool, units: float, multiplier: float) -> list[float]:
        """TWD lost by filling at each delay instead of on the deciding quotes."""
        perp0, tmf0 = self.prices(self.decided[bar], sells)
        out = []
        for delay in DELAYS:
            i = self.after(bar, delay)
            if i is None:
                out.append(np.nan)
                continue
            perp, tmf = self.prices(i, sells)
            worse = multiplier * (tmf - tmf0) - units * (perp - perp0)
            out.append(worse if sells else -worse)
        return out


def straddles_ex_dividend(bars: pd.DataFrame, events: tuple[str, ...], window: int) -> np.ndarray:
    """Bars from the event day's 08:45 until ``window`` bars after the event."""
    out = np.zeros(len(bars), dtype=bool)
    ts = pd.DatetimeIndex(bars["ts"])
    for text in events:
        event = pd.Timestamp(text, tz=TAIPEI_TZ)
        if ts[0] < event <= ts[-1]:
            first = ts.searchsorted(event.normalize() + pd.Timedelta(hours=8, minutes=45))
            out[first : ts.searchsorted(event) + window] = True
    return out


def crossings(bars: pd.DataFrame, threshold: float) -> list[tuple[int, bool]]:
    """(bar, sells the spread) wherever a side first passes the threshold."""
    follows = (bars["ts"].diff() == pd.Timedelta(minutes=1)).to_numpy()
    out = []
    for z, sells in ((bars["short_zscore"], True), (-bars["long_zscore"], False)):
        hot = z.to_numpy(dtype=float) > threshold
        before = np.concatenate([[False], hot[:-1]]) & follows
        out += [(int(i), sells) for i in np.flatnonzero(hot & ~before)]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    spec = get_pair("tmf_ewtperp")
    polls, bars, trades, legs = load(args.store)
    quotes = Quotes(polls, bars)
    names = [f"+{d}s" for d in DELAYS]

    # 1. the dry-run's fills
    position = pd.Series(bars.index, index=bars["row_index"])
    legs["leg"] = np.where(legs["broker"] == PERP, "perp", "tmf")
    filled = legs.set_index(["row_index", "leg"])["price"]
    rows = []
    for t in trades.itertuples():
        for leg, row in (("entry", t.entry_idx), ("exit", t.exit_idx)):
            sells = t.direction.startswith("short_umc") == (leg == "entry")
            bar = int(position[row])
            if not np.allclose(quotes.prices(quotes.decided[bar], sells), (filled[row, "perp"], filled[row, "tmf"]), rtol=1e-12, atol=0):
                raise SystemExit(f"trade {t.trade_id} {leg}: the deciding quotes are not the price Lux filled at")
            rows.append([t.trade_id, leg, f"{bars['ts'][bar]:%m-%d %H:%M}", "sell" if sells else "buy",
                         *quotes.cost(bar, sells, abs(t.umc_units), spec.multiplier)])
    fills = pd.DataFrame(rows, columns=["trade", "leg", "minute", "spread", *names])
    fills.to_csv(OUT / "fills.csv", index=False)
    by_trade = fills.groupby("trade")[names].sum(min_count=2)

    # 2. and 3. more signals, one lot: the EWT that hedge one TMF
    hedge = (spec.multiplier * bars["ccf_close_filled"] / (bars["umc_twd_fair"] * spec.share_ratio)).to_numpy(dtype=float)
    left_out = straddles_ex_dividend(bars, spec.ex_events, CELL[0])
    samples = {f"z passes {t:g}": [e for e in crossings(bars, t) if not left_out[e[0]]] for t in THRESHOLDS}
    draw = np.random.default_rng(1)
    minutes = draw.choice(np.flatnonzero(~left_out), RANDOM_MINUTES, replace=False)
    samples["random minutes"] = [(int(i), bool(draw.integers(2))) for i in minutes]
    costs = {name: np.array([quotes.cost(i, s, hedge[i], spec.multiplier) for i, s in events]) for name, events in samples.items()}
    rows = []
    for name, cost in costs.items():
        for k, delay in enumerate(names):
            c = cost[np.isfinite(cost[:, k]), k]
            rows.append({"signal": name, "delay": delay, "fills": len(c), "mean": c.mean(), "se": c.std() / np.sqrt(len(c)),
                         "median": np.median(c), "p90": np.quantile(c, 0.9)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "signals.csv", index=False)
    cell = table.set_index(["signal", "delay"])
    trips = pd.DataFrame(
        [{"round trip": f"entry at {entry:g}, exit at 0.5", **{
            d: f"{cell.loc[(f'z passes {entry:g}', d), 'mean'] + cell.loc[('z passes 0.5', d), 'mean']:.0f} "
               f"+-{np.hypot(cell.loc[(f'z passes {entry:g}', d), 'se'], cell.loc[('z passes 0.5', d), 'se']):.0f}"
            for d in names}} for entry in (1.5, 2.0)]
    )
    gap = np.diff(quotes.seconds)
    number = lambda v: f"{v:,.0f}"  # noqa: E731
    lines = [
        f"store {args.store.name}: {len(bars):,} bars {bars['timestamp'].iloc[0]} .. {bars['timestamp'].iloc[-1]}, "
        f"quotes {np.median(gap[gap < 8]):.2f} s apart",
        "TWD lost by filling later than the deciding quotes; negative is a better price",
        "",
        "1. the dry-run's own fills (at no delay every leg is Lux's price exactly)",
        fills.to_string(index=False, float_format=number),
        "",
        "by trade",
        by_trade.to_string(float_format=number),
        "all  " + "  ".join(f"{d} {v:,.0f}" for d, v in by_trade.sum().items()),
        "",
        f"2. and 3. every signal, per fill of one lot ({int(left_out.sum()):,} bars around an ex-dividend left out)",
        table.to_string(index=False, float_format=number),
        "",
        trips.to_string(index=False),
    ]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
