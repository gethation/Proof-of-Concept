# PAXG vs XAUT perpetuals on one venue

Branch `gold-perp`, 2026-11-20. Question: on a venue that lists both a PAXG
and an XAUT USDT perpetual, does a z-score on their spread make money after
costs? The user asked for cost to lead the analysis.

## Design (aligned with the user 2026-11-20)

- **Fees: taker on all four fills, VIP0.** Binance 5.0 bps/fill, Bybit 5.5,
  Bitget 6.0 (help-centre schedules), MEXC 4.0 PAXG / 2.0 XAUT (MEXC's
  contract API on 2026-11-20; the January 2026 zero-fee promotion on gold
  futures is no longer what the API reports). A round trip pays
  `2 x (fee_PAXG + fee_XAUT)` on one leg's notional: 20 / 22 / 24 / 12 bps.
- **Venues: Binance, Bybit, Bitget, MEXC.** Gate, HTX, KuCoin, BingX and
  others also list both (scan in the session log), not tested.
- **A standalone research script, not engine.py.** The engine is built
  around TAIFEX (TWD ticks, sessions, FX); the signal rule is restated
  exactly (see `scripts/research/gold_perp_grid.py` docstring).
- **24/7, weekends not separated.**

Leg size: $10k and $100k per leg, both run. Returns are on the gross notional
of both legs (unlevered).

## Cost is measured, not assumed

`scripts/research/gold_perp_books.py` sampled both books on every venue every
30 s for 24 h (2026-11-19 17:58 to 11-20 17:59 UTC, 2,888 snapshots per
venue) and records VWAP slippage from mid at $10k/$50k/$100k/$250k.
Per-side crossing for the pair (buy one leg + sell the other), median with
the 90th percentile in brackets:

| venue | $10k | $50k | $100k | $250k | top-of-book spread |
|---|---|---|---|---|---|
| Binance | 0.65 (1.2) | 2.0 (2.7) | 3.1 (3.9) | 5.3 (6.3)* | 1 tick (0.03 bps) both legs |
| Bybit | 2.1 (2.8) | 4.9 (6.0) | 6.6 (7.8) | 11.4 (13.4) | 1 tick |
| Bitget | 4.0 (5.1) | 10.2 (12.6) | 13.9 (17.0)* | 20.8 (26.9)* | 1 tick |
| MEXC | 0.57 (0.65) | 0.73 (5.0) | 4.2 (8.2) | 14.1 (17.7) | PAXG ~1 bps, XAUT 1 tick |

\* The levels fetched (100 on Binance and Bitget, the APIs' limit) did not
reach the size in 35% (Binance $250k), 55% (Bitget $100k) and 96% (Bitget
$250k) of snapshots. Those figures come only from the deeper snapshots and
are lower bounds.

The time of day barely matters: Binance $100k is 2.7 bps in US hours
(13-21 UTC) and 3.3 in Asia hours, Bybit 6.1-6.8. The first-draft numbers,
taken from the first 30 minutes of the sample, were lower on Binance,
Bybit and Bitget (at $100k: Binance 2.2, Bybit 5.5). MEXC's barely moved.
The first-draft grids on those three venues were therefore optimistic.

The sampler stamps each leg at its own fetch second. The two legs of a
snapshot are therefore paired by the nearest stamp within 10 s. Pairing on
the identical second had silently dropped about a quarter of the snapshots.

Funding is each leg's own history on the same venue (4-hour settlements on
all four). On Binance both legs average +1.47 bps/day, so a hedged position
nets almost nothing; funding is not the problem.

## How much spread is there?

`scripts/research/gold_perp_cost_check.py`. The spread (1e4 ln(PAXG/XAUT))
wanders in level -- Binance monthly means from +4 to +25 bps, overall mean
+14, sd 13, p1 -15, p99 +47 -- but its deviation from a rolling mean is small
against Binance's 26 bps round trip at $100k:

| Binance, 239 days | sd of deviation | share of minutes with abs(dev) > round trip |
|---|---|---|
| window 4 h | 2.6 | 0.00% |
| window 1 day | 4.8 | 0.18% |
| window 4 days | 7.4 | 0.45% |
| window 2 weeks | 11.1 | 1.7% |

Even a perfect exit at the mean only pays off on the rare minutes where the
deviation exceeds the whole round trip.

**Are the bar prints the real price?** Over the 24 h book sample, the bar
spread was compared with the spread of the two book mids at each snapshot,
using the last completed bar before the snapshot:

| venue | mean bar - mid | sd | abs(diff) p90 | abs(diff) p99 |
|---|---|---|---|---|
| Binance | -0.01 | 0.9 | 1.5 | 2.6 |
| Bybit | -0.01 | 1.7 | 2.7 | 5.4 |
| Bitget | -0.02 | 1.2 | 1.9 | 3.6 |
| MEXC | +0.07 | 1.8 | 2.8 | 6.2 |

All figures are in bps. Bars carry no bias against the books and add only
1-3 bps of noise per print. That noise is small against a 20-52 bps round
trip, so the grid's bar-based deviations are not a print artefact. The test
covers one quiet day only: the spread's sd that day was 2-3 bps on every
venue. It says nothing about stale prints in a dislocation like October
2025.

## Grid

Windows 60-20160 bars (1 min), entry z 1.5-5, exit z 0-1. Two entry gates:
`book` is the engine's rule (the z-score is shifted by the crossing only);
`fees` also counts the taker fees in the shift, so it only enters when the
executable deviation pays for the fees. Screen (the tick screen is
meaningless at 0.03 bps/tick): >= 15 trades, net > 0, median trade > 0, still
net > 0 with p90 crossing and fills one minute late, neighbours' mean Sharpe
>= grid median. `be_fee` = the per-fill fee at which a cell breaks even
(cells with >= 15 trades).

All runs below use the full 24 h crossing. The bars run to 2026-11-20
18:00 UTC.

| run | days | round trip | pass | net>0 | +1m>0 | +5m>0 | max be_fee | median be_fee |
|---|---|---|---|---|---|---|---|---|
| Binance book $100k | 239 | 26.1 | 0 | 0 | 0 | 0 | 2.5 | 0.8 |
| Binance fees $100k | 239 | 26.1 | 0 | 41 | 34 | 19 | -- | -- |
| Binance book $10k | 239 | 21.3 | 0 | 3 | 2 | 0 | 3.4 | 1.4 |
| Binance fees $10k | 239 | 21.3 | 0 | 53 | 41 | 24 | 4.1 | 3.6 |
| Bybit book $100k, full | 596 | 35.2 | 14 | 63 | 39 | 79 | 13.3 | 2.7 |
| Bybit book $100k, since 03-26 | 239 | 35.2 | 0 | 3 | 3 | 3 | 1.4 | 0.5 |
| Bybit fees $100k, full | 596 | 35.2 | 5 | 213 | 160 | 219 | 13.8 | 6.8 |
| Bybit fees $100k, since 03-26 | 239 | 35.2 | 0 | 36 | 34 | 42 | -- | -- |
| Bybit book $10k, full | 596 | 26.1 | 13 | 38 | 24 | 46 | 10.1 | 3.0 |
| Bybit book $10k, since 03-26 | 239 | 26.1 | 0 | 0 | 0 | 0 | 3.7 | 1.9 |
| Bybit fees $10k, full | 596 | 26.1 | 39 | 219 | 159 | 201 | 15.8 | 7.5 |
| Bybit fees $10k, since 03-26 | 239 | 26.1 | 0 | 67 | 58 | 49 | -- | -- |
| Bitget book $100k, full | 571 | 51.9* | 1 | 140 | 147 | 93 | 10.8 | 4.2 |
| Bitget book $100k, since 03-26 | 239 | 51.9* | 0 | 38 | 0 | 0 | -- | -- |
| Bitget fees $100k, full | 571 | 51.9* | 0 | 217 | 175 | 172 | -- | -- |
| Bitget fees $100k, since 03-26 | 239 | 51.9* | 0 | 34 | 0 | 0 | -- | -- |
| Bitget book $10k, full | 571 | 31.9 | 15 | 71 | 64 | 31 | 14.5 | 3.6 |
| Bitget book $10k, since 03-26 | 239 | 31.9 | 0 | 1 | 0 | 0 | 3.9 | 1.7 |
| Bitget fees $10k, full | 571 | 31.9 | 31 | 223 | 199 | 173 | 17.3 | 10.6 |
| Bitget fees $10k, since 03-26 | 239 | 31.9 | 0 | 140 | 6 | 7 | -- | -- |
| MEXC book $100k | 31 | 20.4 | 0 | 128 | 24 | 3 | 5.8 | 3.6 |
| MEXC fees $100k | 31 | 20.4 | 2 | 125 | 55 | 3 | 6.3 | 4.6 |
| MEXC book $10k | 31 | 13.1 | 21 | 145 | 48 | 7 | 8.3 | 3.8 |
| MEXC fees $10k | 31 | 13.1 | 39 | 160 | 122 | 23 | 7.8 | 5.5 |

\* Bitget's $100k crossing is a lower bound (see the crossing table), so its
real round trip is higher than shown.

A `--` means no cell in the run reached 15 trades. The fee gate since 03-26
is the clearest case: it is net > 0 in dozens of cells, but on 0-2 trades
per cell over eight months.

(`data/runs/gold_perp/summary.csv` has every run; 224 cells per run, 196 on
MEXC's month.)

### Binance: nothing

Zero passes at either size and either gate. The best cell with >= 15 trades
breaks even at 2.5 bps per fill at $100k and 3.4 at $10k, against a 5.0
taker. The median cell breaks even at about 1 bps. Even all-maker fills at
2 bps, before fill risk, clear only a minority of cells.

### Bybit: a 2025 regime that ended

The full 19.5 months pass 5-39 cells, depending on gate and size.

Example: `fees` $100k w720 e1.5 x1 has 32 trades and nets +$5,440 (2.7% on
$200k gross over 596 days), Sharpe 1.5. It is still positive with fills
1 minute and 5 minutes late. Per trade it grosses 50 bps against 35 of
fees and crossing.

The money is 2025, not now:

- By quarter, that cell made +$4,271 in 2025Q2-Q3 and lost money in
  2025Q4 and 2026Q1.
- Since Binance listed XAUT (2026-03-26) it has traded once. That trade was
  held six months, and most of its +152 bps came from funding received
  (143 bps).
- In the `book` gate, every passing cell loses since 03-26.
- The grid restricted to the months since 03-26 passes nothing.

The first draft's example, w10080 e2.5 x0, no longer passes the screen
under the full-day crossing. It nets +$5,648 on 17 trades, of which +$4,432
came in 2025Q4.

Bybit's spread was far wilder in 2025: sd 22 bps and p99 +85. Binance since
March has sd 13 and p99 +47.

### Bitget: the same 2025 regime, thinner book

1m bars from 2025-04-29 (Bitget serves ~570 days).

At $10k, 15-31 cells pass over the full sample. At $100k, a single cell
passes: `book` w10080 e2.5 x0.5. Its best trade is 104% of net, it made
+$3,048 in 2025Q4, and every quarter since 2026Q1 is negative. It also turns
negative with fills 5 minutes late.

Since 2026-03-26 there are 0 passes at either size or gate.

The book is the thinnest of the four: at least 14 bps per side at $100k,
and the 100 levels fetched usually cannot fill it. 27% of PAXG and 23% of
XAUT 1m bars have zero volume. Bitget serves funding only from 2026-08-22,
so earlier Bitget trades carry no funding charge.

### MEXC: a latency trade on a thin PAXG book, one month

Only a month of 1m bars exists (MEXC serves ~30 days). At $10k legs many
cells pass with 90%+ win rates, but with fills five minutes late they lose:
0 of 21 `book` passes and 1 of 39 `fees` passes stay positive, and about a
quarter of their net survives one minute late. The PAXG
book is 1 bps wide against 0.03 elsewhere: this looks like MEXC's PAXG
catching up with the market, which needs sub-minute execution on a book
that cannot take $100k (crossing jumps to 4.3 bps/side and the passes go).
It also leans on a 2 bps XAUT taker that is a venue decision away from
changing.

## Verdict

At taker VIP0 the PAXG-XAUT spread is not tradable on any of the four
venues in the current regime. The deviations are a few bps, while a round
trip is 21-52 bps. The only multi-month profits, on Bybit and Bitget, belong
to 2025: Bybit's mostly 2025Q2-Q3, Bitget's the October 2025 crash. They
stopped by the time XAUT liquidity arrived on Binance. Since 2026-03-26 no
venue passes a single cell. The full-day crossing only made this worse. It
cut the full-sample passes in Bybit's `fees` $100k run from 12 to 5 and in
Bitget's `book` $100k run from 11 to 1, and changed nothing since March.

**Audit.** Every trade of Bybit `fees` $100k w10080 e2.5 x0 was re-derived
from the raw bar and funding CSVs at its own fill timestamps. That run used
the first-draft crossing and had 19 trades; gross and funding matched to
the cent. Gross and funding do not depend on the crossing, so the audit
still holds. `gold_perp_grid.py --self-test` covers fill timing, fee and
crossing charges, the fee gate, funding sign and ownership, delay, and
untradable fill bars.

**What the evidence does not cover:**

- The crossing comes from a single quiet day; in a dislocation the books
  would be thinner.
- Bitget's $100k crossing is a lower bound.
- The MEXC month is a latency effect, not mean reversion.

What would change the verdict: a fee near zero on both legs with reliable
maker fills, or a return of 2025-sized dislocations.

## Files

- `scripts/research/gold_perp_bars.py` -- 1m bars + funding per venue
  (`data/bars/<venue>/{paxg,xaut}usdtp_1m.csv`, `data/funding/<venue>_*`).
- `scripts/research/gold_perp_books.py` -- book sampler
  (`data/raw/gold_perp/books.csv`).
- `scripts/research/gold_perp_grid.py` -- grid + `--self-test`.
- `scripts/research/gold_perp_cost_check.py` -- headroom, stale prints,
  bars vs book mids (24 h sample, legs paired within 10 s).
- `scripts/research/gold_perp_cells.py` -- trade-level breakdown of cells.
- `scripts/research/gold_perp_summary.py` -- the table above.
