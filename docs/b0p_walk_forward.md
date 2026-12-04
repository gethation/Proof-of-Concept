# B0 vs B0p with each choosing its own parameters, walk-forward: results

Branch `b0p-walk-forward` (cut from `umc-overnight` b844a95), 2026-10-26.
Plan, written before the runs: [`b0p_walk_forward_plan.md`](b0p_walk_forward_plan.md).
Script `scripts/research/b0p_walk_forward.py` (`grid` / `select` / `viz`);
outputs `data/runs/study_b0p_walk_forward/`. Chinese:
[`b0p_walk_forward.zh-TW.md`](b0p_walk_forward.zh-TW.md).

## The answer

**B0p beats B0, and not on a borrowed cell.** Each month, each frame picks its
cell from the 120 on the days before it; 2026-03-03 to 10-22 out of sample:

| version | return | net | daily Sharpe | max DD | months ahead |
|---|---|---|---|---|---|
| B0p walk-forward, by Sharpe | +23.1% | 462k | 4.97 | -1.8% | 6 / 8 |
| B0 walk-forward, by Sharpe | +12.0% | 240k | 3.18 | -2.7% | |
| B0p walk-forward, by net | +32.3% | 646k | 5.47 | -1.8% | 7 / 8 |
| B0 walk-forward, by net | +14.9% | 298k | 3.55 | -2.7% | |
| B0p fixed w1560 e1.5/x0.5 | +31.8% | 636k | 5.97 | -1.1% | |
| B0 fixed w1560 e1.5/x0.5 | +25.1% | 501k | 5.64 | -1.2% | |

Return is net PnL over the pair's 2M capital. H1 (Sharpe) and H2 (net) hold
under both rankings, H3 holds (B0's own walk-forward earns less than half its
fixed cell), H4 holds (6 and 7 of 8 months). By the plan's rule B0p is better.

**Why: B0's cell is a peak, B0p's is a plateau.** On the full sample, B0's
fixed cell w1560 e1.5/x0.5 is B0's single best of 120 (Sharpe 4.42); the
grid's median is 3.01. Its record has always been a hindsight pick, and
choosing on the past alone cannot find it. On B0p, 68 of 120 cells beat B0's
best cell, median 4.48: a cell picked a little wrong still has good
neighbours, so walk-forward costs B0p far less (fixed 636k -> 462-646k) than
B0 (501k -> 240-298k). Ranked by net, B0p chose w1560 e1.25/x0.5 every month
from July on.

## H3 added (2026-10-28)

At the user's request, H3 (the same overnight frame with no session limit)
joins the comparison: same bars, cells and selection, hypotheses added to the
plan's addendum before the run. Re-run in the same grid, B0's and B0p's ten
series come out identical.

| version | return | net | daily Sharpe | max DD | months ahead of B0p |
|---|---|---|---|---|---|
| H3 walk-forward, by Sharpe | +37.9% | 757k | 5.46 | -2.8% | 6 / 8 |
| H3 walk-forward, by net | +40.3% | 806k | 5.58 | -3.5% | 5 / 8 |
| H3 fixed w1560 e1.5/x0.5 | +41.4% | 828k | 5.94 | -1.3% | |

H5 holds: H3 out-earns B0p under both rankings (757k vs 462k; 806k vs 646k).
H6 is falsified: H3's Sharpe is above B0p's under both (5.46 vs 4.97; 5.58
vs 5.47, the latter by 0.11). On the grid H3's median Sharpe (4.35) is close
to B0p's (4.48) and its median net far above (829k vs 544k); 116 of its 120
cells out-earn B0's fixed cell. It draws down more (-2.8% / -3.5% vs -1.8%)
and has the worst single month of any version (March, -50k).

**H3's numbers are an upper bound.** They fill every overnight trade at the
quoted spread for ~1,700 ADRs a leg, a touch nobody has measured; in the
`umc-overnight` study a 1.5-2x book took H3's full-sample Sharpe to
3.55-4.32, and this walk-forward ran the quoted book only. B0p needs no
overnight liquidity, so until the touch is measured it stays the safer
candidate.

## The live overnight touch, from Project Lux (10-27, 10-28)

Project Lux's phase A records every minute of the window on IBKR OVERNIGHT
(`overnight_bars`): the minute's time-averaged half-spread and the touch at
the minute's end. `scripts/research/lux_overnight_touch.py` reads it
read-only into `data/runs/study_b0p_walk_forward/lux_touch.json`. Two
windows, 602 minutes so far.

**The spread is no wider than the backtest charges**: median half-spread 6.9c
(35.8 bps); 11.0 / 9.0 / 6.2c in 08:45-09:00 / 09:00-09:30 / later, against
14.0 / 9.9 / 7.9c in the last 60 days of the BID_ASK bars the backtest uses.

**The touch's size is the limit.** Median 4,000 ADRs bid and 2,100 offered,
but wide (the 10th percentile is 110-120). The needed side holds 400 ADRs (one
CCF) in 76% / 82% of minutes (bid / ask), ~1,700 (the backtest's leg) in 56% /
61%, 6,000 (15 CCF) in 2% / 3%. Matched to H3's own overnight fills (43-44% of
its fills, two sells of the ADR to each buy, 40% in 09:00-09:30), the touch
holds **64-65%** of them at the backtest's size (median fill ~1,600 ADRs),
83-84% at one CCF and ~5% at 15. The rest would walk the book past what the
backtest charges; deeper levels are not recorded.

So H3's edge is roughly available at small size only, and not at the 15 CCF
the capital-allocation study sized UMC to; B0p, filling in RTH, is not bound
by it. Quotes refresh slowly (book age median 24 s, p90 116 s), and both days
lost the two-sided book for 10-19 minutes around 12:08. Two days only; Lux
keeps recording.

## Data

Refreshed on this branch to the US session of 2026-10-22 (TAIFEX has no
session on 10-23 or 10-26); the 09-22..09-25 UMC hole filled from IBKR with
1,393 bars strictly inside the gap and with volume > 0, every tv bar left as
it was (`ibkr_umc.py` cannot merge into the file directly: the tv file carries
a `symbol` column it does not expect). `Daily_2026_10_27.zip` holds only the
10-22 night so far and was moved out of the cache. validate.py and the engine
self-tests pass on both frames; B0's fixed cell reproduces all 51 of the
`umc-overnight` study's trades before 09-22.

## What it does not show

- A switch at a month boundary inherits the new cell's open position at the
  mark; switching costs are not charged.
- March and April train on January-February only; few cells reach 10 trades.
  Without them B0p still leads (May-October net 446-630k against 261-319k).
- 9.5 months, 8 test months; CCF below 100 TWD until May, where the registry
  overcharges the tick for both frames alike.

## What to do with it

1. B0p (overnight quotes in the statistics, RTH execution only) is the next
   candidate configuration for ccf_umc: it is insensitive to its parameters
   where B0 is a single peak.
2. Freeze one B0p cell (e.g. w1560 e1.25/x0.5) and judge it on the months
   that follow before going live.
