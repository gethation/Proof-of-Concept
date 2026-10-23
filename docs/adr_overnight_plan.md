# Three more ADR pairs, traded in the overnight window: hypotheses, written before the runs

Recorded 2026-10-24 on branch `adr-overnight`, after
`scripts/research/adr_overnight.py tw_book` and `feasibility` and before
`grid`. The only backtests run so far are `validate.py`'s own (one cell per
pair, to prove the frames; their PnL was not read). The user's question: how
much can these three earn, traded while the US overnight session and TAIFEX's
day session are both open?

| pair | futures (TAIFEX) | ADR (IBKR OVERNIGHT) | ADS |
|---|---|---|---|
| `ozf_asx` | OZF, ASE Technology 3711, 2,000 sh | ASX (NYSE) | 1 = 2 sh |
| `vpf_asx` | VPF, ASE mini, 100 sh (listed 2026-08-03) | ASX | 1 = 2 sh |
| `dlf_cht` | DLF, Chunghwa Telecom 2412, 2,000 sh | CHT (NYSE) | 1 = 10 sh |
| `quf_imos` | QUF, ChipMOS 8150, 2,000 sh | IMOS (Nasdaq) | 1 = 20 sh |

## Why this window, and the only one

None of the four futures trades a night session (checked on every cached
zip), so the ccf_umc shape -- NYSE RTH against TAIFEX's night session -- does
not exist for them. The only hours both legs trade are TAIFEX's day session,
08:45-13:45 Taipei, while the ADR's overnight session (IBKR OVERNIGHT,
20:00-03:50 New York) is open: all of it in EDT, 09:00-13:45 in EST.

## The frame and the cost model

`us_ovn` (engine, default off): the overnight-window rows of `us_rth_ovn`
and nothing else, one session per Taipei day. ADR price = the 1-minute
time-averaged quote mid (IBKR BID_ASK); futures price = TAIFEX prints,
forward-filled where a minute has none (a fill there is labelled
close-basis, as everywhere). Every fill pays, per side, half the bar's quoted
ADR spread plus half the futures tick at the bar's price (TAIFEX's stock
tick schedule: 0.1 below 100 TWD, 0.5 to 500, 1.0 to 1,000); plus TAIFEX
88 TWD/contract/side, tax, IBKR's per-share ADR schedule. One leg is
1,000,000 TWD rounded to whole contracts. Bars: futures 2026-01-02 ..
10-15 (the repo's vintage), ADR quotes fetched 2026-10-24.

`validate.py` passes every check on `ozf_asx` (53,209 rows, raw quote mid and
half-width on every row, FX known-time, walk-forward invariance on 32 trades)
and every frame check on `dlf_cht` (its walk-forward check needs a trade, and
the cell validate.py runs trades none), `quf_imos` (walk-forward on 7 trades)
and `vpf_asx` (24).

## Phase 0 (`tw_book.json`, `feasibility.json`)

**The futures books** (day session, outright front month, consecutive
prints; CCF for reference):

| | prints / day | contracts / day | minutes with a print (of ~300) | non-zero moves of one tick | of > 2 ticks | Roll half-spread |
|---|---|---|---|---|---|---|
| OZF | 1,091 | 1,536 | 216 | 88.1% | 2.3% | 0.24 ticks |
| VPF | 949 | 1,526 | 217 | 86.2% | 2.8% | 0.30 |
| DLF | 52 | 111 | **22** | 98.7% | 0.1% | 0.18 |
| QUF | 980 | 1,686 | 182 | **73.0%** | **10.1%** | 0.33 |
| CCF | 7,134 | 24,148 | 284 | 97.5% | 0.2% | 0.19 |

OZF and VPF are one-tick books most of the time. QUF is often wider than one
tick, so its half-tick charge is an understatement. DLF barely trades.

**The pairs:**

| | ozf_asx | vpf_asx | dlf_cht | quf_imos |
|---|---|---|---|---|
| days in the frame / futures days | 179 / 184 | 50 / 51 | **58 / 184** | **140 / 184** |
| window rows a day, share quoted two-sided | 301, 100% | 301, 100% | 294, 100% | 301, 100% |
| implied ADS ratio (median) | 2.002 | 1.999 | 9.969 | 19.986 |
| ADR quoted half-spread, median | **14.0 c = 44 bps** | 15.5 c = 39 bps | **143.5 c = 317 bps** | **300 c = 490 bps** |
| round trip, crossing only, both legs | **1.05%** | 0.93% | **6.70%** | **9.94%** |
| futures half-tick share of it | 15% | 17% | -- | 2% |
| ADR window minutes with a print | 14% | 13% | **0%** | **~0%** (IBKR daily bars: prints on 63 nights in a year, 100-2,083 sh) |
| ADR window volume / day, median | 29k (6k Jan, 57k Jul) | 35k | **0** | **0** |
| ADRs per leg / that volume | 1,003 / 3.4% | 802 / 2.3% | 802 / -- | 568 / -- |
| rows with a native futures bar | 74% | 72% | **15%** | 61% |
| rolling sd of the spread, w900 | 0.70 | 0.42 | 0.40 | 2.42 |
| round trip in that sd | **1.60** | 2.07 | **19.8** | **5.6** |

dlf_cht keeps 58 of 184 days because the builder needs 30 futures bars in a
day session and DLF usually has fewer. CHT's overnight book is a standing
quote about 3% each side of mid with no prints (the one night it printed,
2026-10-22, is after the futures sample ends). IMOS's is wider still -- 3.00
USD half at a ~60 USD price, 3.2% (April) to 9.9% (September) by month --
and absent on most of January to March (11, 0 and 2 frame days); its mid has
outliers (the spread's minimum is -64%), which is what a stale one-sided
quote does to a mid. On both, the quoted ADR half is 98% of the round trip.
QUF's own book is the widest of the futures (73% one-tick moves) and its
tick jumps from 0.1 to 0.5 TWD above 100 (40-43 bps in July and October).

**ozf_asx in more detail.** The ADR book is widest at the open: 70 bps half
at 08:45-09:00, 58 at 09:00-09:30, 46 to 11:00, 40 after; by month it fell
from 50-55 bps (Feb-Apr) to 26 in October. The ADR's premium over the
futures was +1.2 to +2.3% in January-March and -0.6 to +0.3% from April on.
The spread's deviation from a rolling mean decays fast inside a window --
AR(1) half-life 7-11 bars at w300-1500 -- and of the deviation at a window's
open, 0.09 (w300) / 0.33 (w900) is left at its close. Of a deviation at a
window's close, 0.06 / 0.26 is left over the next window's first half hour
and about none (-0.18 / -0.01) by 11:00. The p90 absolute deviation at w900 is
1.41 round trips.

## The grid (preregistered, identical for every pair)

w in {300, 600, 900, 1500} bars (about 1, 2, 3, 5 window-days) x entry_z in
{1.5, 2.0, 2.5, 3.0} x exit_z in {0, 0.5}, level sigma (the repo default),
each cell twice: **carry** (a position may be held to a later window) and
**flat** (`session_flat`: closed at every window's last bar, so the ADR leg
is never held unhedged through US RTH). 32 x 2 cells a pair. The screen is
grid.py's, per (pair, carry/flat) grid: >= 15 trades, median >= 2 futures
ticks, <= 15% of trades under one tick, mean Sharpe of the one-step
neighbours >= the grid median. Sharpe is daily (one session a day on this
frame). **If nothing passes, that is the finding.**

`robust` then takes every passing cell, plus each grid's best-Sharpe cell
among those with >= 15 trades whether it passed or not, and reports: the
book at 1.5x and 2x (`displacement_scale`, which scales both halves), the
monthly record, leave-one-month-out, both halves of the sample, and fills
against the ADR's printed volume. A walk-forward pipeline (choose the
best-Sharpe cell with >= 10 trades on all months before a month, trade that
month) runs for every pair, carry and flat.

## Hypotheses and what would falsify each

**H1 -- dlf_cht and quf_imos cannot be traded.** dlf_cht: no cell reaches
15 trades, carry or flat; a round trip is ~20 sd of its spread, so the
displaced gate needs a raw deviation near 10 sd before an entry.
quf_imos: no cell passes the screen, and no cell with >= 15 trades is
net-positive; a round trip is 4.8-8.5 sd, so what trades is the tail of a
quote whose mid jumps. *Falsified* if a dlf_cht cell trades 15 times, or a
quf_imos cell passes, or a quf_imos cell with >= 15 trades nets > 0.

**H2 -- ozf_asx has a cell that passes the screen (carry).** The round trip
is 1.6 sd at w900 and the futures tick is ~16 bps, so the tick gates are not
the binding ones; the cost is. *Falsified* if no carry cell passes.

**H3 -- a passing ozf_asx cell is credible only if it survives its own
costs.** For each passing cell: net > 0 at 2x book, net at 1.5x >= half of
net at 1x, positive in >= 6 of 10 months, every leave-one-month-out Sharpe
> 0, Sharpe > 0 in both halves, and the median fill <= 10% of that day's
window ADR volume. Reported cell by cell; a passing cell that fails any of
these is fragile, and H2 alone does not make a strategy.

**H4 -- carry beats flat on ozf_asx.** A third of a window-open deviation
is still there at the close (w900) and a quarter of a close deviation is
still there at the next open; flat gives that up and pays an extra crossing
on every position that would have carried. *Predicts* carry net > flat net
in >= 24 of the 32 cells. *Falsified* if flat wins 16 or more.

**H5 -- the selection holds out of sample on ozf_asx.** The walk-forward
pipeline earns > 0 net and > 0 Sharpe on the stitched held-out months, carry.
*Falsified* if either is <= 0. Its held-out Sharpe is reported against the
in-sample best, the gap being the selection's optimism.

**H6 -- the open's book.** On the ozf_asx carry cells that `robust` takes,
blocking entries in each window's first 45 minutes (`open_minutes` 45,
`open_entry_z` 99), where the ADR half-spread is 58-70 bps against 40-46
later, raises median ticks and does not lower net. *Falsified* if net falls
on the majority of those cells.


## Not hypotheses

`vpf_asx` is 50 days and pays 16 contracts' fees a leg against OZF's one
(88 TWD each, the repo's convention for 100-share QFF too); it is run and
reported, nothing is concluded from it. No RTH baseline exists for any pair.

## What is reported regardless

Per cell: trades, net, gross, fill costs, crossing share, daily Sharpe,
drawdown, win rate, median ticks, share under one tick, median hold, the
share of close-basis futures fills, session-end exits (`grid.csv`); for the
cells `robust` takes, everything in H3 (`robust.csv`, `robust_monthly.csv`,
`trades_*.csv`); the walk-forward picks and held-out record
(`walk_forward.json`).
