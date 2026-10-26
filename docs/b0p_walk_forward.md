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
