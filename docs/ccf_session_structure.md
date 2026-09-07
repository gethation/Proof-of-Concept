# ccf_umc session structure: the full round

Run 2026-09-07 on branch `ccf-signal-variants` (worktree
`.claude/worktrees/ccf-signal-variants`, cut from `main` d1f792c). The six
hypotheses and the observation that would falsify each were written first, in
[ccf_session_structure_plan.md](ccf_session_structure_plan.md), and committed
before any of them ran. Scripts: `scripts/research/ccf_session_structure.py`
(H1–H5, 210 backtests) and `scripts/research/ccf_close_addon.py` (H6, 24).
Machine output under `data/runs/study_ccf_session_structure/` and
`data/runs/study_ccf_close_addon/`; `report.txt` in each is the console record.

**Result: all six fail. The base cells stand unchanged.**

## Why this round exists

The sigma question was already closed for this pair, twice and independently.
`ccf-sigma-transfer` and `codex/ccf-sigma-diagnostics` both found that the
deviation EWMA adopted for qff_tsm loses here, and agreed on the mechanism:
the estimator changes *which entries are taken*, and its gain on qff_tsm is a
patience premium — it waits out an inflated scale and re-enters the same
episode at twice the edge. ccf_umc's deviation has left before the wait is
over (68-bar half-life, 60% reverted by the close, only 4 of 15 flagged
episodes re-entered), so the raised bar abandons trades that never come back.
`sigma_kind` is a per-pair choice and ccf_umc keeps the level std.

That closed the scale but not the question behind it. If this pair's
deviation lives on a session clock — created at the open, decaying intraday,
resolving across the gap — then the lever is not how the deviation is
measured but *when* it is traded. Neither branch had touched the phase of the
session or the anchoring of the level. This round does.

## The sample and the base cells

2026-01-06 → 2026-09-05: 60,682 minute bars, 156 NYSE RTH sessions. Two base
cells, both from the tracked grid:

| | window | entry | exit | trades | net TWD | return | Sharpe | max DD | median ticks | under 1 tick |
|---|---|---|---|---|---|---|---|---|---|---|
| **B1** | 1560 | 1.5 | 0.5 | 48 | 467,716 | 23.4% | 4.67 | −2.24% | 2.33 | 25% |
| **B2** | 2500 | 1.0 | 0.5 | 40 | 370,437 | 18.5% | 4.22 | −2.60% | 2.53 | 33% |

B1 is the grid's screened best; B2 is the other usable region (a longer mean
with a lower nominal threshold — the "let the displacement do the filtering"
shape from the old research log). Both hold a median of one session and about
two days: median hold 47h (B1) and 60h (B2). Costs are 42–44% of gross and
crossing is 78% of costs — one CCF tick, 1,000 TWD a contract, is what every
entry rule is spending.

The month distribution matters for reading everything below: January and
February are 30 sessions but only 4 trades on B1, and September is 4 sessions
and 3 trades. Any statistic computed on those blocks is thin by construction.

## What the deviation does inside a session

Measured on the whole sample against the baseline's own rolling mean and
sigma (`deviation` = spread − mean; `sigma` median 0.72 points):

| | |
|---|---|
| median absolute step at the open | **0.81 points** |
| median absolute intra-session move | 0.55 points |
| median intra-session range | 1.63 points |
| overnight change regressed on the previous close's deviation | slope **−0.43** (corr −0.37, n=152) |
| intra-session change regressed on the deviation at the open | slope **−0.30** (corr −0.37) |
| close deviation on the previous close deviation | slope +0.28 |

So the open is where the deviation is made, and the gap is where most of it
is resolved. Conditioning on a large deviation sharpens it: of the 45
sessions opening at more than 1.5 sigma, the median intra-session move
recovers 28% of it; of the 36 sessions *closing* at more than 1.5 sigma, the
next overnight move recovers **75%**.

The baseline's own trades agree. By entry phase (minutes after the open):

| phase | n | net | per trade | win | median ticks | capture | of which overnight | intraday |
|---|---|---|---|---|---|---|---|---|
| ≤15 | 21 | 201,879 | 9,613 | 76% | 2.03 | 33.84 | 15.97 | 17.87 |
| 15–60 | 8 | 110,547 | 13,818 | 88% | 4.21 | 13.34 | 4.02 | 9.32 |
| 60–180 | 10 | 65,344 | 6,534 | 80% | **1.44** | 11.17 | 0.63 | 10.53 |
| 180–330 | 6 | 47,485 | 7,914 | 100% | 1.62 | 10.10 | 4.33 | 5.77 |
| last 60 | 3 | 42,462 | 14,154 | 100% | 3.28 | 6.62 | 3.83 | 2.79 |

The first hour carries the record (29 of 48 trades, 313k of 468k); the
60–180 minute cohort is the weak one (1.44 median ticks, the only cohort whose
capture is almost entirely intraday); the last hour is the best per trade and
almost never traded, because by then a position is usually already open — the
engine holds one at a time. Signal bars confirm the asymmetry: the share of
bars above 1.5 sigma falls from 22% at the open to 11% in the last hour, but
the last hour's signals have the **largest** median forward move to the next
open (0.60 points, against 0.42–0.46 mid-session).

Those five facts are exactly what H1–H6 were written to exploit.

## Protocol

Every variant is scored against its own base cell, never against the best
cell of its own family:

- **14 held-out blocks** — 5 bi-monthly and 9 monthly — each scored on its own
  sessions off one full-sample equity curve (the validated walk-forward
  invariance makes that equivalent to running on prefixes);
- **leave-one-month-out**, 9 folds: recompute the Sharpe gap with one calendar
  month deleted, which is the test `codex/ccf-sigma-diagnostics` showed this
  pair needs — January alone was 86% of the variance difference in that study;
- **forward-only selection**: at each month end pick the best variant of the
  family on everything seen so far and trade the next month, so the future
  never votes;
- **the cohort split**: which entries the variant shares with the base, which
  it adds and which it removes, each with count, net, median ticks and win
  rate. An entry rule can only work by changing which deviations get bought,
  so this is where a mechanism has to show up.

*One honesty note on the thresholds.* The plan set its bars against 12 blocks
and 8 leave-one-out folds ("≥ 8 of 12", "≥ 7 of 12", "≥ 6 of 8"). The sample
crossed into September while the study was being written, so there are 14
blocks and 9 folds, and the script applied the plan's raw numbers rather than
the scaled ones (9–10 of 14, 7 of 9). That makes the test **laxer** than
preregistered, not stricter. It changes nothing: one variant clears the lax
bar and none clears the scaled one.

## H1 — raise the mid-session bar

Signals 60–330 minutes after the open take the base threshold + 0.25 / 0.5 /
1.0, while the first and last hour keep it. Predicted: fewer trades, higher
median ticks, ahead in most blocks.

| variant | trades | net | Sharpe | gap | blocks | LOMO | added (n / net / ticks / win) | removed |
|---|---|---|---|---|---|---|---|---|
| B1 mid +0.25 | 44 | 458,960 | 4.66 | −0.01 | 3/14 | 4/9 | 12 / +89,904 / 1.55 / 83% | 16 / **+98,660** / 1.44 / **81%** |
| B1 mid +0.5 | 43 | 453,056 | 4.59 | −0.09 | 2/14 | 3/9 | 11 / +84,000 / 1.96 / 82% | 16 / +98,660 / 1.44 / 81% |
| B1 mid +1.0 | 41 | 424,342 | 4.36 | −0.32 | 2/14 | 0/9 | 10 / +61,595 / 1.30 / 80% | 17 / +104,969 / 1.43 / 82% |
| B2 mid +0.25…+1.0 | 35 | 330–335k | 3.82–3.89 | −0.33…−0.40 | 5–6/14 | 0/9 | 8–10 / +59–66k / 1.6 / 78–88% | 13–15 / +97–105k / 1.4–1.7 / 93–100% |

**Rejected.** The premise held — the mid-session cohort really does earn the
fewest ticks per trade — and the conclusion still failed, because thin is not
the same as unprofitable: the removed trades were net **+99k at 81% win** on
B1 and +97–105k at 93–100% win on B2. Raising the bar does not replace them
with better trades; it replaces them with slightly later entries in the same
episodes (added 1.3–2.0 ticks, no better than what was removed). This is the
sixth time an entry filter has died this way across the two pairs.

## H2 — lower the last-hour bar

A deviation still open in the last 30 or 60 minutes reverts 75% across the
gap for the same crossing cost, so it should be bought at a lower threshold.

| variant | trades | net | Sharpe | gap | blocks | LOMO | added | removed |
|---|---|---|---|---|---|---|---|---|
| B1 close30 z1.25 | 49 | 454,688 | 4.02 | −0.65 | 6/14 | 0/9 | 3 / +7,741 / **0.17** / 67% | 2 / +20,769 / 2.60 / 100% |
| B1 close30 z1.0 | 51 | 457,063 | 3.98 | −0.69 | 4/14 | 0/9 | 7 / +50,433 / 1.45 / 86% | 4 / +61,086 / 3.38 / 100% |
| B1 close60 z1.25 | 50 | 460,970 | 4.11 | −0.56 | 6/14 | 1/9 | 6 / +26,705 / **0.48** / 67% | 4 / +33,451 / 2.60 / 75% |
| B1 close60 z1.0 | 52 | 412,831 | 3.68 | −0.99 | 5/14 | 0/9 | 12 / +61,441 / 1.06 / 75% | 8 / +116,326 / 3.38 / 88% |
| **B2 close30 z0.5** | 44 | 390,551 | 4.43 | **+0.21** | 7/14 | **9/9** | 5 / +27,262 / 1.14 / 100% | 1 / +7,147 / 1.02 / 100% |
| B2 close30/60 z0.75 | 40 | 375k | 4.28–4.29 | +0.06/+0.07 | 6/14 | 8/9 | 1 / +12k / 1.7–1.8 / 100% | 1 / +7,147 |
| B2 close60 z0.5 | 46 | 346,402 | 3.99 | −0.23 | 3/14 | 1/9 | 8 / +19,007 / **0.52** / 50% | 2 / +43,041 / 4.10 / 100% |

**Rejected**, with the round's only near-miss. On B1 every variant loses, and
the reason is visible in one column: the trades a lower close threshold adds
earn 0.17–1.45 median ticks against a tick that costs one. It buys the
deviations the base already declined, and it declines them for a reason — a
lower bar also *removes* trades (an earlier, shallower entry pre-empts the
deeper one the base would have taken later), and the removed ones were worth
2.6–3.4 ticks. On B2 `close30 z0.5` is ahead by +0.21 in every
leave-one-month-out fold but only half the blocks; under the plan's scaled
threshold (9 of 14) it fails, it does not replicate on B1, and its five added
trades are 1.14 median ticks. That profile — a small full-sample edge, ahead
in every fold, ahead in only half the blocks — is what a tiny effect looks
like, not a mechanism.

## H3 — the open window

Two readings compete, so this was written as a null with either direction as
the finding: raise the open threshold (the step is unsettled, do not chase) or
lower it (the step is the edge).

| variant | trades | net | Sharpe | gap | blocks | LOMO | added | removed |
|---|---|---|---|---|---|---|---|---|
| B1 open15 z1.0 | 49 | 425,015 | 4.18 | −0.49 | 0/14 | 0/9 | 20 / +153,304 / 2.60 / 80% | 19 / +196,006 / **3.48** / 89% |
| B1 open15 z1.25 | 48 | 429,086 | 4.34 | −0.33 | 3/14 | 0/9 | 13 / +115,981 / 2.63 / 92% | 13 / +154,610 / 3.53 / 92% |
| **B1 open15 z2.0** | 46 | 468,874 | 4.78 | **+0.11** | 7/14 | **9/9** | 12 / +92,754 / 1.72 / 75% | 14 / +91,596 / 1.25 / 71% |
| B1 open15 z2.5 | 46 | 458,387 | 4.72 | +0.05 | 7/14 | 6/9 | 13 / +102,794 / 2.00 / 77% | 15 / +112,123 / 1.41 / 73% |
| B1 open60 z1.0 | 56 | 431,209 | 4.18 | −0.49 | 2/14 | 0/9 | 35 / +219,512 / 1.46 / 77% | 27 / +256,018 / 2.90 / 85% |
| B2 open15/60 z0.5–0.75 | 45–48 | 340–385k | 3.88–4.16 | −0.06…−0.34 | 8/14 | 0–2/9 | 15–30 / 0.8–1.4 ticks | 10–22 / 1.5–3.2 ticks |
| B2 open15/60 z1.5–2.0 | 36–38 | 317–337k | 3.91–4.02 | −0.20…−0.31 | 4–5/14 | 0/9 | 8–15 / 2.4–3.2 ticks | 10–19 / 3.0–3.5 ticks |

**Null, as predicted**, and the losing direction is the interesting one.
Lowering the open bar loses on both cells, and the cohorts say why: it buys
*earlier in the same episode* (20 added at 2.60 ticks) and thereby forfeits
the deeper entry the base would have taken later in that episode (19 removed
at 3.48 ticks). On this pair the open step is not finished at the open — the
patience the deviation EWMA could not buy on ccf is already priced into the
base threshold.

## H4 — a session-anchored mean

The rolling 1560-bar mean carries about a quarter of the current session's
bars, so after the open step it chases the price: the deviation is diluted
and the exit target drifts toward the entry. Replace it with a level fixed
for the whole session at the average of the previous K completed sessions —
their closes (`session_close`) or all their bars (`session_mean`).

Drop-in at B1:

| level | trades | net | Sharpe | gap | blocks | LOMO | median ticks | under 1 tick |
|---|---|---|---|---|---|---|---|---|
| session_close K=2 | 53 | 270,958 | 2.26 | −2.41 | 1/14 | 0/9 | **0.49** | 55% |
| session_close K=4 | 43 | 366,135 | 3.29 | −1.38 | 2/14 | 0/9 | 2.48 | 40% |
| session_close K=6 | 36 | 330,476 | 3.50 | −1.17 | 5/14 | 0/9 | 2.47 | 33% |
| session_close K=10 | 17 | 175,566 | 2.52 | −2.15 | 4/13 | 0/9 | 2.00 | 24% |
| session_mean K=2 | 55 | 334,985 | 2.82 | −1.85 | 2/14 | 0/9 | 1.60 | 45% |
| **session_mean K=4** | 46 | 422,876 | 4.32 | −0.35 | 4/14 | 0/9 | 2.23 | 30% |
| session_mean K=6 | 36 | 318,922 | 3.44 | −1.23 | 6/14 | 0/9 | 2.23 | 28% |
| session_mean K=10 | 18 | 196,129 | 2.79 | −1.88 | 6/13 | 0/9 | 2.00 | 28% |

Across all 16 cells (2 windows × 4 entries × 2 exits), by kind and K:

| kind | K | cells ahead | mean gap | cells ≥ 7/14 blocks | trades vs sma |
|---|---|---|---|---|---|
| session_close | 2 | 0/16 | −1.51 | 0 | 1.18× |
| session_close | 4 | 6/16 | −0.17 | 5 | 1.01× |
| session_close | 6 | 6/16 | −0.15 | 7 | 0.92× |
| session_close | 10 | 1/16 | −0.85 | 3 | 0.50× |
| session_mean | 2 | 0/16 | −1.36 | 0 | 1.18× |
| session_mean | 4 | 7/16 | −0.09 | 5 | 1.02× |
| session_mean | 6 | 5/16 | −0.21 | 8 | 0.89× |
| session_mean | 10 | 3/16 | −0.59 | 6 | 0.52× |

**Rejected, and the most decisively of the six**: `0 of 9` leave-one-month-out
at both drop-in cells, for every K and both kinds. The shape of the failure is
symmetric and diagnostic. A short anchor (K=2) is a noisy level: 18% more
trades at 0.49–1.60 median ticks, half of them inside one tick — it is
manufacturing deviations out of the previous two sessions' noise. A long
anchor (K=10) is a stale level: half the trades, and the ones it keeps are
measured against a mean the market has moved away from. In between, K=4–6
tracks sma closely enough to be within a few percent on trade count, and still
never wins a fold.

This is the qff_tsm frozen-mean lesson arriving at the second pair. The
adaptive mean chasing the price is not a defect to be engineered away — it is
the loss-limiting mechanism. When a dislocation turns out to be a permanent
level shift, the rolling mean re-anchors and the z-exit closes the position at
partial reversion to the *new* level; a level held still for the session
leaves a target that is never reached.

## H5 — combine the winners

Moot: no phase variant and no mean variant passed at the same base cell, so
there was nothing to combine. The script says so rather than reaching for the
best-looking pair.

## H6 — a second tranche at the close

The last hour's signals have the largest forward move and are almost never
traded, because a position is already open. So let the scaled engine add the
next tranche on a bar inside the last N minutes while the entry condition is
still on for the position's side — a session-phase rung rather than a
frozen-delta one. Predicted: rung fills earn at least the first tranche's
per-contract edge, and the ladder is ahead in most blocks.

B1 (first tranche earns 2,441 TWD per contract):

| ladder | positions | rung fills | of which close | close net | close per contract | close win | Sharpe | gap | blocks | LOMO |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | 48 | 0 | 0 | — | — | — | 4.67 | — | — | — |
| close30 z=entry | 48 | 12 | 12 | +42,464 | 1,318 | 83% | 4.21 | −0.47 | 7/14 | 0/9 |
| close30 z1.0 | 48 | 30 | 30 | +98,136 | 1,720 | 90% | 4.44 | −0.23 | 5/14 | 0/9 |
| close30 z2.0 | 48 | 3 | 3 | +7,957 | 1,280 | 67% | 4.64 | −0.04 | 5/14 | 3/9 |
| close60 z=entry | 48 | 17 | 17 | +75,786 | 1,690 | 82% | 4.43 | −0.24 | 6/14 | 0/9 |
| close60 z1.0 | 48 | 32 | 32 | +110,391 | 1,825 | 84% | 4.35 | −0.32 | 4/14 | 0/9 |
| add-on close60 (2× exposure) | 48 | 17 | 17 | +157,376 | 1,690 | 82% | 4.30 | −0.37 | 6/14 | 0/9 |

B2 (first tranche 2,197 per contract): `close30 z2` fires 5 times at 2,134
per contract (100% win) for −0.01 Sharpe and 10/14 blocks, 5/9 LOMO;
`close60 z2` fires 6 times at **2,411** per contract — above the first
tranche — for −0.04 and 8/14, 2/9; the frequently-firing `close30/60 z1`
fire 23–27 times at 1,559–1,806 per contract for −0.22…−0.29 and 0/9 LOMO.

**Rejected, and the two halves fail differently, which is the point.** The
close rung's *fills* are genuinely good trades — 82–100% win rate on every
variant, exactly as the forward-move statistic predicted. But there are two
regimes. A permissive threshold fires often (23–32 fills) and each fill earns
1,300–1,800 per contract against the first tranche's 2,200–2,400: the extra
trades are real but dilutive. A strict threshold fires rarely (3–6 fills) and
those fills do match or beat the first tranche's edge — and cannot move a
14-block record. On top of that, `split` sizing withholds half the position at
the signal to fund a rung that fills in a quarter to two thirds of positions,
which costs more than the rung earns; the `addon` form avoids that by doubling
exposure instead, and loses anyway (−0.37) because it doubles into the same
diluted trades. The forward-move statistic was right about the bars and wrong
about the money — the same bar-level-versus-trade-level trap the old research
log names twice.

## The one thing that did not fail

Not a hypothesis, and not adopted: the plain frozen-delta split
`split50_r0.25` — half the size at the signal, the other half if the spread
moves 0.25 sigma further against the entry — had never been tried on this
pair.

| cell | positions | rung fills | net | vs plain net | Sharpe | gap | blocks | LOMO | rung per contract vs tranche 1 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | 48 | 33 | 424,373 | −9.3% | 4.76 | +0.09 | 11/14 | 8/9 | 2,642 vs 2,441 |
| B2 | 40 | 26 | 335,378 | −9.5% | 4.26 | +0.04 | 9/14 | 7/9 | 2,510 vs 2,197 |

Ahead in most blocks and most folds, its second tranche out-earns its first
per contract, and it costs about a tenth of net because the second half fills
in only 65–69% of positions. That is the qff_tsm night-split shape exactly: a
consistent small Sharpe gain paid for in net, which is a candidate for the
out-of-sample months and not a change to make on the sample that found it.

Also measured and null: the CCF leg is forward-filled on about half of all
bars, and it makes no difference to entries — close-basis entries are 8
trades at 100% win and 2.37 median ticks, open-basis 40 at 80% and 2.33.

## What the cohorts say

Read across all six, one pattern accounts for every failure. On this pair an
entry rule can only change *which deviations get bought*, and the baseline is
already buying the right ones:

- raise a bar anywhere and the removed cohort turns out to have been winning
  (H1: +99k at 81%);
- lower a bar anywhere and the added trades sit at the cost floor (H2: 0.17–1.45
  ticks against a tick that costs 1,000 TWD);
- lower it early in an episode and you forfeit the deeper entry later in the
  same episode (H3: added 2.60 ticks, removed 3.48);
- freeze the level and you lose the adaptation that limits losses (H4: 0/9
  folds, every K);
- add size to a good late signal and either dilute the per-contract edge or
  fire too rarely to matter (H6).

The single number underneath all of it: crossing is 78% of costs and one CCF
tick is 1,000 TWD a contract, against a median trade of 2.3–2.5 ticks. There
is not enough room between the edge and the book for a rule that trades more,
and the trades a rule would remove are not the losers.

## Engine work, and how the defaults were pinned

Three capabilities were added, all default-off, because a variant branch's
content should be parameters and a conclusion rather than new core code:

- **phase entry thresholds** — `Params.open_minutes / open_entry_z` and
  `close_minutes / close_entry_z`, layered on top of the night rule where both
  apply. `engine.entry_thresholds()` builds the per-bar threshold and
  `scaled.py` now calls it instead of carrying its own copy;
- **session-anchored means** — `mean_kind` `session_close` / `session_mean`
  over `mean_sessions` completed sessions. This one changed a shared
  mechanism: `signal_stats` now returns *the earliest bar each bar's
  statistics reach back to* instead of a scalar footprint, and the data-hole
  rule reads that array. On the default path it is the same integer arithmetic
  as before;
- **the close rung** — `Ladder.close_rung_minutes / close_rung_z` in the
  scaled engine, firing the next tranche in the last minutes of a session
  while the entry condition is still on, whatever the frozen delta.

Every new summary key is written only when the knob is in use, so tracked runs
keep their `summary.json` byte for byte. Validation: 29 engine self-tests and
10 scaled-engine self-tests pass (three and one of them new, each checking a
default-path identity and an independent-loop reference for the new
arithmetic); `ccf_umc_best` and `qff_tsm_recommended` reproduce trade for
trade with identical params blocks; `reproduce.py` is clean on `ccf_umc_best`
and `study_scaled_r2_w2340`.

## Limitations

- **48 and 40 trades.** Every gap in this report is a small-sample statistic,
  and the block counts are uneven: January–February hold 4 trades between them
  and September holds 3. The +10 Sharpe gaps that appear in the forward-only
  tables for September are four sessions of noise and should be read as such.
- **The thresholds applied were the plan's raw numbers against a larger block
  count**, i.e. laxer than preregistered (see Protocol). Nothing passed the
  scaled bar; one variant passed the lax one.
- **This is the same sample the base cells were selected on.** A variant that
  merely fails to beat a cell chosen on this data has not been shown to be
  bad in general — it has been shown not to be an improvement here.
- The displacement is the live-measured CCF book width at one reference price;
  the counterfactual scale knob exists but was not swept in this round.
- No fill-side realism beyond the displacement charge: all of this assumes
  crossing, and the whole cost structure would change if the CCF leg could be
  worked passively.

## What this closes, and what is left

With `ccf-sigma-transfer` and `codex/ccf-sigma-diagnostics`, ccf_umc's signal
has now been attacked on four axes — the scale, the level, the phase and the
sizing — and the base cell survived all four. The honest conclusion is not
that these ideas were bad but that this pair's entry rule is already efficient
against its own cost floor, and further signal-side search on this sample is
spending degrees of freedom for nothing.

What is left is not signal-side:

1. **The Monday reopen window.** TAIFEX opens 08:45 Taipei, NYSE at 21:30, so
   a position held over a weekend has its CCF leg moving alone for about ten
   hours with the strategy unable to act. The old research log measured CCF
   moves of up to 12.9% in that window against margin that the backtest cannot
   see. ccf_umc carries no weekend rule; this is the same class of unmodelled
   risk as qff_tsm's perpetual margin path.
2. **Execution on the CCF leg.** One tick is 78% of all costs. Whether limit
   orders fill is the only thing that would change the cost structure, and it
   cannot be answered from bars — it needs the live system's fill record.
3. **The two pairs together.** Daily returns correlate about 0.08; the blend
   has scored above either pair alone every time it has been measured. That,
   rather than standalone return, is the case for running both.
