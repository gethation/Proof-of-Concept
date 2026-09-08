# ccf_umc below 100 TWD, stage two: how to earn there — hypotheses, written before the runs

Recorded 2026-09-08 on branch `ccf-low-price`, after the stage-one
diagnosis ([ccf_low_price.md](ccf_low_price.md)) and before
`scripts/research/ccf_low_price_stage2.py` was run. The user's instruction
for this stage: *ignore liquidity* — size and participation are out of
scope, and every number below is optimistic by exactly the amount stage one
measured (250% participation at 8 contracts).

## What stage one established, and what it constrains

All of it on the tiered schedule (`ccf_umc_tiered`), which is the only cost
model a low-region rule may be judged under. The base is **B1t = w1560
e1.5/x0.5 on ccf_umc_tiered**: low region (2026-01-06 → 05-08, 75
sessions, four blocks Jan / Feb / Mar / Apr–May 8) Sharpe 1.81, net
103,400, 25 trades, 68% win, 4,136 TWD per trade; high region 8.11,
425,576, 34 trades.

- The low region's cost is now the cheaper region's (52 bps a round trip
  against 57). The gap is edge: 95 bps gross per trade against 177.
- The deviation is small (|dev| 0.56 against 0.71 spread points), barely
  moves inside a session (half-life 156 bars against 38; a third reverted
  by the close against 60%), and resolves across the gap (79% of a > 1.5σ
  close deviation gone by the next open, against 36%).
- The registry's accidental 2.2σ gate chose better trades than the
  corrected 1.7σ one: the same 14 fills at the right cost were +125k at 93%
  win, against the corrected run's +103k over 25 trades. In the 18-cell
  grid, entry 2.0 raised the low region's Sharpe (2.6–2.8 at w1560) without
  raising its net; the long window (w2500) was the best low-region cell
  under both schedules.
- February–March is a dead zone under every cell: 8 trades, +10.6k, and
  the thinnest months. A rule that does nothing there has not solved it.

Three levers follow, and they are the three families below: **which
deviations to buy** (the threshold), **what to measure them against** (the
window / level), and **which leg of the reversion to hold for** (the gap).
Sizing is excluded by instruction.

## Protocol — the same for every variant

- Scored on the tiered schedule, on the **low region's own four blocks**,
  against B1t. The high region is scored too, so a rule that helps below
  100 and hurts above it is seen for what it is: a price-conditional rule,
  not an improvement.
- **Leave-one-month-out** over the four low blocks: the low-region Sharpe
  gap recomputed with each block deleted.
- **Forward-only selection** inside each family: at the end of each low
  block, pick the family's best variant on the low blocks seen so far and
  trade the next block; three decisions, stitched. With 25 trades in the
  base and one contiguous period, this is a direction check, not a
  confidence interval.
- **The cohort split** against B1t: entries shared, added, removed — count,
  net, win rate, per-contract edge — because an entry rule can only work by
  changing which deviations are bought, and an exit rule by changing what
  is collected from the same ones.
- **A variant is a candidate** if it is ahead of B1t in Sharpe in ≥ 3 of 4
  low blocks **and** ≥ 3 of 4 leave-one-out folds **and** its low-region net
  is at least 0.8 × B1t's (the goal is to earn, not to trade less) **and**
  the cohort split shows the mechanism it was written for. Passing all
  four is a candidate, not an adoption: the low region is one four-month
  period.
- Nothing is re-fitted per block. Every grid below is fixed here.

## Hypotheses and what would falsify each

**H1 — the low region wants a higher bar and a fuller exit.** The
registry's accidental 2.2σ gate earned 165 bps gross per trade; the
corrected 1.7σ gate earns 95. Family: entry {1.5, 2.0, 2.5} × exit {0, 0.25,
0.5} at w1560. *Predicts:* entry 2.0 is ahead in ≥ 3 of 4 blocks with net
within 0.8× of B1t; entry 2.5 raises Sharpe further but loses net (too few
deviations that large). Exit 0.25 beats 0.5 because the slow reversion
seldom overshoots. *Falsified* if no entry above 1.5 keeps 0.8× net, or if
the added/removed cohorts show the higher bar removing winners rather than
losers.

**H2 — a slower mean for a slower deviation.** With a 156-bar half-life, a
1560-bar mean (four sessions) chases the level it is meant to measure
against. Family: window {1560, 2500, 3120, 3900} × entry {1.5, 2.0} × exit
{0.25, 0.5}. *Predicts:* w2500–3120 ahead of w1560 in ≥ 3 of 4 blocks at the
same thresholds, with more trades and higher net; w3900 warms up too late
to be scored fairly and is reported, not judged. *Falsified* if the long
windows are ahead only in the block that contains the April rally (the one
month where the level trends) — i.e. ahead in ≤ 2 of 4.

**H3 — hold for the gap, not the session.** The intraday leg barely moves
and the overnight leg resolves 79% of a large deviation. Three sub-rules,
each a default-off engine capability or an existing one:
- (a) *time stop at the next open*: `max_hold_sessions` = 1 (close at the
  first bar of the session after entry, at its open, unless the signal exit
  fired first) and = 2, at entry {1.5, 2.0} × exit {0.25, 0.5};
- (b) *late entry*: the existing close-phase threshold — signals in the last
  {60, 120} minutes take entry {1.0, 1.5} while the rest of the session
  keeps 1.5 — alone and combined with (a) at 1 session, which is the
  "gap-only" rule: buy the deviation still open at the close, sell it at
  the next open;
- (c) *open block*: signals in the first {30, 60} minutes take entry {2.5,
  3.0}, on the reading that an entry at the open sits through the slow leg
  for nothing.
*Predicts:* (a) shortens the median hold from 48h toward one gap, keeps
≥ 0.8× net and is ahead in ≥ 3 of 4 blocks because the losers it cuts are
the ones that never reverted; (b)'s added cohort — late entries — has
≥ 70% win at the 0.1 tick, and the gap-only combination is ahead in ≥ 3 of
4 with median ticks above B1t's; (c) removes a losing cohort. *Falsified*
per sub-rule: (a) if the time stop cuts winners (removed net > 0 at ≥ 60%
win) or loses ≥ 2 of 4 blocks; (b) if the late cohort is sub-tick or wins
< 60%; (c) if the open cohort it removes was net-positive — which is how
every open filter has died on this pair so far.

**H4 — a session-anchored level.** Stage one of the session-structure study
rejected `session_mean` on the whole sample; the low region is a different
regime and gets one retest, not a search: `session_mean` and
`session_close` with K = {4, 6} at e1.5/x0.5. *Predicts:* not ahead in ≥ 3 of
4 (the prior result stands). If it is, that is the finding.

**H5 — the passing pieces combine.** The best passing variant of each of
H1, H2, H3 is combined pairwise and all together (at most six runs). A
combination has to beat the better of its parts in ≥ 3 of 4 blocks and
keep 0.8× its net; a combination that only matches its best part adds
nothing and is not carried. Moot where fewer than two families pass.

**H6 — the rule is the low region's, not the pair's.** Whatever passes is
scored on the high region's four blocks. *Predicts:* the threshold and
window rules (H1, H2) are neutral-to-negative above 100 — the high region
already has the fast intraday leg B1 is shaped for — and the gap rules
(H3) hurt there, since 60% of a high-region deviation reverts inside the
session and a time stop at the next open forfeits nothing but pays the
crossing again on the way out. If a rule helps both regions it is a B1
improvement, not a low-price rule, and belongs to a whole-sample
walk-forward, not to this study.

## What each outcome means

- One family passes cleanly: a price-conditional configuration (the rule
  below 100 TWD, B1 above) is the stage-three proposal, to be held until
  the next low-price period arrives — this sample has one.
- H3(b) passes alone: the low region is a gap trade, and the stage-three
  design is the late-entry / next-open structure sized to the close's
  volume (which brings liquidity back in).
- Nothing passes: the low region's edge, at the correct cost and with the
  levers the diagnosis pointed at, is what B1t already collects — about
  15% annualised, a quarter of the high region's — and the answer to "how
  to earn there" is "the way B1t does, and less than elsewhere".

## What the engine gains

`Params.max_hold_sessions` (None by default, the previous engine bit for
bit): a position is closed at the open of the first bar of the session
`max_hold_sessions` after the one it was opened in, with `exit_reason`
"time", unless a signal exit has already fired. The audit treats a time
exit as an open-basis fill. Pinned by a self-test; `scaled.py` refuses the
knob rather than ignoring it.
