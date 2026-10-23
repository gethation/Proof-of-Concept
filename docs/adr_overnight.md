# Three more ADR pairs in the overnight window: results

Branch `adr-overnight`, 2026-10-24. Plan written first:
[`adr_overnight_plan.md`](adr_overnight_plan.md) (committed c06b9d5, before
any grid ran). Script `scripts/research/adr_overnight.py` (`tw_book`,
`feasibility`, `grid`, `robust`, `posthoc`); outputs
`data/runs/study_adr_overnight/`. Futures bars 2026-01-02 .. 10-15 (the
repo's vintage); ADR overnight quotes fetched from IBKR 2026-10-24. Every
Sharpe is daily: on the `us_ovn` frame one session is one Taipei day.

## The answer in five lines

1. **CHT/DLF and IMOS/QUF cannot be traded in this window.** The ADRs'
   overnight books are standing quotes, not markets: 317 and 490 bps half
   wide, no prints. A round trip costs 6.7% and 9.9%. DLF prints in ~22
   minutes a day. dlf_cht trades in no cell; quf_imos trades at most 27 times
   and every cell with 15 or more trades loses.
2. **ASX/OZF is the only pair with two live legs, and every carry
   configuration in the grid makes money in the backtest** -- 32 of 32 cells,
   232k to 728k TWD on a 1M-TWD leg over 9.5 months, daily Sharpe 1.9 to
   5.0. The best cell (w600, e2.5/x0) is 48 trades, 561k, Sharpe 5.0, 9 of 10
   months positive, every leave-one-month-out Sharpe above 4.5, and a
   walk-forward selection holds out of sample (Sharpe 4.85 on 8 months).
3. **None of it passes the repo's screen.** 25% of the best cell's trades
   earn under one futures tick (the bar is 15%); the cells that clear the
   other three gates sit at 20-21%. By the screen's own rule that is the
   finding, and the plan's H2 is falsified.
4. **The money is made against the ADR's quote at the Taiwan open, and it
   is a race.** 38 of the best cell's 48 entries are in the window's first
   45 minutes (16 at 08:46, the first fill the window allows in summer time); they carry
   431k of the 561k, and their profit is the ADR leg's (+1.06M) not the
   futures' (-34k). The quote catches up to the futures within minutes: an
   ADR fill one minute later costs 104k, ten minutes later 305k, thirty
   minutes later the strategy loses money.
5. **The edge is shrinking.** All 32 carry cells earned less a month in
   August-October than in March-July (median cell 60-98k a month, then
   16-28k); the open's dislocation (p90 absolute deviation in the first 15
   bars) fell from 2.5-4.1 to 1.2-1.6 spread units as the overnight market
   grew.

Nothing here is a configuration. Whether ozf_asx is a strategy depends on a
number these bars cannot show: how many ASX shares the overnight book holds
at its quote in the first minutes after 08:45 Taipei.

## Phase 0 (`tw_book.json`, `feasibility.json`)

| | ozf_asx | vpf_asx | dlf_cht | quf_imos |
|---|---|---|---|---|
| frame days / futures days | 179 / 184 | 50 / 51 | 58 / 184 | 140 / 184 |
| ADR quoted half-spread, median | 14.0 c = 44 bps | 15.5 c = 39 bps | 143.5 c = 317 bps | 300 c = 490 bps |
| round trip, crossing, both legs | 1.05% | 0.93% | 6.70% | 9.94% |
| in the rolling sd (w900) | 1.6 | 2.1 | 19.8 | 5.6 |
| ADR window minutes with a print | 14% | 13% | 0% | ~0% |
| ADR window volume a day | 29k | 35k | 0 | 0 |
| futures minutes with a print a day (of ~300) | 216 | 217 | 22 | 182 |
| futures non-zero moves of one tick | 88% | 86% | 99% | 73% |

The implied ADS ratios are 2.002, 1.999, 9.969, 19.986. On ozf_asx the
ADR's book is widest at the open (70 bps half at 08:45-09:00, 40 after
11:00) and narrowed over the year (50-55 bps in February-April, 26 in
October); ASX's volume in the window grew from 6k ADRs a day in January to
57k in July; one leg is ~1,000 ADRs. The spread's deviation from its
rolling mean has a 7-11 bar half-life inside a window.

## The grid (`grid.csv`)

32 cells (w 300/600/900/1500, entry 1.5-3.0, exit 0/0.5), carry and flat.

| | cells passing | cells net > 0 | trades | best daily Sharpe (cell, trades, net) |
|---|---|---|---|---|
| ozf_asx carry | **0** | **32** | 14-140 | 5.04 (w600 e2.5/x0, 48, 561k) |
| ozf_asx flat | 0 | 16 | 18-157 | 2.67 (w600 e3/x0, 35, 223k) |
| vpf_asx carry | 0 | 30 | 5-48 | 4.76 (5 trades) |
| vpf_asx flat | 0 | 14 | 5-51 | 3.78 (5 trades) |
| dlf_cht carry / flat | 0 | 0 | **0** | -- |
| quf_imos carry | 0 | 24 | 1-21 | 2.01 (5 trades) |
| quf_imos flat | 0 | 16 | 1-27 | 1.46 (3 trades) |

On ozf_asx carry the binding gate is the sub-tick share: 28 cells have 15+
trades and a median of 2+ ticks (15 of them clear the neighbour gate too), but only 2 have 15% or fewer trades under
one tick (w1500 e2.5/x0, which fails the neighbour gate, and w1500 e3/x0,
with 14 trades). Every ozf carry cell's drawdown is 2.7-9.6%. Crossing is 96%
of fill costs, and fill costs are 60% of gross (median cell).

## The checks (`robust.csv`, `robust_monthly.csv`, `walk_forward.json`)

The plan sends each grid's best-Sharpe cell with 15+ trades through the
checks, passed or not.

| | ozf carry w600 e2.5/x0 | ozf flat w600 e3/x0 | quf carry w300 e1.5/x0.5 | quf flat w600 e1.5/x0.5 |
|---|---|---|---|---|
| trades, net | 48, 561k | 35, 223k | 20, -76k | 15, -238k |
| net at 1.5x / 2x book | 241k / 129k | -21k / -93k | -9k / 99k | -469k / -198k |
| months positive | 9 / 10 | 6 / 10 | 5 / 9 | 2 / 9 |
| leave-one-month-out Sharpe, min | 4.58 | 1.84 | -0.49 | -2.25 |
| Sharpe, first / second half | 5.29 / 4.80 | 2.46 / 2.86 | -0.15 / -0.04 | 0.84 / -3.33 |
| median fill / that day's window ADR volume | 2.3% | 2.3% | no prints | no prints |
| fills in a minute the ADR printed | 32% | 30% | 3% | 3% |

ozf_asx's month by month (carry, best cell, TWD): January 16k, February
none (12 frame days, no entry), March 78k, April 99k, May 123k, June 76k,
July 105k, August 24k, September 15k, October (to the 15th) 25k.

Walk-forward (choose the best-Sharpe cell with 10+ trades on every earlier
month, trade the next): ozf carry 8 months held out, Sharpe 4.85, net 538k;
from June on it picks the full-sample best cell every month. ozf flat 1.25,
128k. quf carry 0.34 on 4 months, quf flat -5.24.

## Verdicts

- **H1 -- holds.** dlf_cht trades in no cell. quf_imos passes no cell, and
  all 8 cells with 15+ trades are net negative; its positive cells have 13
  or fewer trades.
- **H2 -- falsified.** No ozf_asx carry cell passes the screen. The failure
  is the sub-tick share, not the edge's size: the best cell's median trade
  is 7.4 ticks, 127 bps net.
- **H3 -- the best ozf cell fails one of six.** Net stays positive at 2x
  book (129k), 9 of 10 months are positive, every leave-one-month-out
  Sharpe is above 4.5, the halves are 5.3 and 4.8, and the median fill is
  2.3% of the day's window volume. But net at 1.5x book is 43% of net at
  1x, against the plan's 50%: 58% of gross goes to fill costs, so
  the result is as sensitive to the fill as its cost share says.
- **H4 -- holds, for a reason the plan did not give.** Carry beats flat in
  32 of 32 cells. But the gap itself carries little: across the 32 cells the
  median share of gross earned across a gap (window close to next window's
  first bar) is 4.8%. Carry wins because flat closes at 13:45 at whatever
  the book is, and the reversion it forfeits happens the next morning,
  inside the next window.
- **H5 -- holds.** The walk-forward pipeline earns 538k and Sharpe 4.85 on
  held-out months. It is a weak test here, because every carry cell is
  positive and the pipeline settles on the full-sample best by June.
- **H6 -- falsified, and it names the mechanism.** Blocking entries in the
  first 45 minutes cuts the best cell from 48 trades to 14 and 561k to
  138k; on all 32 carry cells net falls, keeping a median 36% of it. The
  widest book is where the trades are.

## After the runs, not in the plan (`posthoc.json`, `posthoc_*.csv`)

**Whose price moves.** For the best cell's 38 open-45 entries, gross 1.02M
is the ADR leg's +1.06M against the futures leg's -34k. The futures price
the Taiwan open at 08:45; the ADR's overnight quote is still where it was,
and closes the gap over the next minutes. That is a stale quote, and the
backtest is filling against it.

**How long it is stale.** Re-pricing the ADR entry k bars later (futures
fill and costs unchanged): k = 1 costs 104k (net 457k), 2 costs 131k, 5
costs 195k, 10 costs 305k (net 256k), 30 costs 745k (net -184k). The edge
is mostly gone in ten minutes and fully in thirty.

**It is fading.** Median carry cell by month: 67k, 82k, 76k, 60k, 98k
(March-July), then 28k, 16k, 22k (August-October, October half a month). All
32 cells earned less a month in the later period. The open's dislocation
shrank with it: p90 absolute deviation over each window's first 15 bars
(w600) 2.5-4.1 in March-July, 1.2-1.6 in August-October, while the ADR's
half-spread at the open went from 0.6-1.4% to 0.5-0.6%.

## What it does not show, and the cost model's limits

- **Size at the stale quote.** IBKR's historical BID_ASK bars carry no
  size. A market maker quoting ASX overnight at 08:45 Taipei is the side
  being picked off; it may show 100 shares, or pull the quote, when the
  futures open. The backtest assumes ~1,000 ADRs at the minute's average
  quote plus its average half-spread.
- **The minute average.** Fills use the next minute's time-averaged quote.
  In a minute where the quote is moving toward the futures, an order sent
  at the minute's start does better and one sent late does worse; the lag
  test above says the difference between those is most of the edge.
- **The futures at 08:45.** OZF's first prints follow the opening auction;
  fills there pay half a tick (the book is one tick 88% of the time), and
  10% of moves are two ticks.
- **Sample.** 179 days, one refresh of ADR quotes; the volume regime changed
  ~9x within it (6k ADRs a day in January, 57k in July), and the best months are the earlier ones.
- **vpf_asx** is 50 days and its 16-contract leg pays 52.6k of fees on a
  333k gross in its best cell (OZF's one contract: 9.0k on 1.32M), at the
  repo's 88 TWD/contract convention.

## What to do with it

1. Nothing changes in the configuration; nothing here is adopted.
2. Drop CHT/DLF and IMOS/QUF for this window. They would need an ADR market
   overnight that does not exist (and DLF a futures market).
3. ozf_asx is worth one measurement before any more backtesting: ASX's
   overnight bid/ask **size** from 08:40 to 09:30 Taipei, for a week of
   sessions, alongside OZF's first prints. If the touch holds ~1,000 ADRs
   for the first few minutes, an order test of one OZF contract against
   1,000 ASX at the open is the next step; if it holds 100, the result above
   is not executable at this size and the study is done.
4. Judge it on August-October, not on the full sample: that is the market
   as it now is.
