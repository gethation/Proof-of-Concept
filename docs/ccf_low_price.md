# ccf_umc below 100 TWD: why the baseline does not earn there

Run 2026-09-08 on branch `ccf-low-price` (worktree
`.claude/worktrees/ccf-low-price`, cut from `main` c1e4b41), on bars to
2026-09-05. The six hypotheses and what would falsify each were written first,
in [ccf_low_price_plan.md](ccf_low_price_plan.md), and committed before any
of them ran. Script: `scripts/research/ccf_low_price.py` (about 60
backtests plus one pass over 160 days of TAIFEX time & sales). Machine
output under `data/runs/study_ccf_low_price/`; `report.txt` there is the
console record and every table below is read from it. 中文版：
[ccf_low_price.zh-TW.md](ccf_low_price.zh-TW.md).

This is stage one of the user's question — *why* the region fails. A
strategy for it is stage two and is not designed here; the last section
says what the diagnosis leaves for it.

## The answer in one paragraph

The low region fails for three reasons, and they are not the same size.
**The calendar is the largest.** At matched cost — the same book width
charged in both regions, at six widths from half the market's to three
times it — the low region's Sharpe is 5 to 6 below the high region's at
every width; its deviation reverts four times slower inside a session
(half-life 156 bars against 38) and only a third of it is gone by the close
(against 60%); the gross edge per trade is half. Nothing about the price
does that: raising the low region's prices 2.2× in a counterfactual, which
removes its cost and contract-count handicap, moves its Sharpe by +0.02.
**The tick is the second, and it is a modelling error, not a market fact.**
100 TWD is a TAIFEX tick boundary — 0.1 TWD below, 0.5 above — and the
registry charges the 0.5-tier book on every bar, three times the market's
half-width for the whole first half of the sample. Corrected, the region's
net goes 42k → 103k and its Sharpe 1.0 → 1.8, ahead in 18 of 18 grid cells
and 3 of 4 monthly blocks; the baseline's own 14 low-region fills,
re-priced and nothing else moved, go from 64% winners to 93%. **The size is
the third**, and it bounds the second: the strategy's notional target buys 8
contracts at 60 TWD in a market that trades 3 contracts per minute, a
participation of 250% against 39% in the high region, so even the corrected
number assumes fills the book did not have.

## What "low price" is here

| | sessions | dates | CCF median | min–max | spread std | TW bars forward-filled |
|---|---|---|---|---|---|---|
| low (session opens below 100) | 75 | 2026-01-06 → 05-08 | 61.8 | 49.2–99.2 | 1.34 | 63% |
| high | 81 | 2026-05-11 → 09-04 | 128.5 | 97.6–185.0 | 1.54 | 40% |

The two regions are two calendar halves. No slice of this data can tell the
price channel from the calendar, so every causal claim below comes from a
counterfactual that moves one and not the other.

The line at 100 is TAIFEX's. Single stock futures inherit the underlying's
tick — 0.05 TWD from 10 to 50, 0.1 from 50 to 100, 0.5 from 100 to 500 —
and CCF's prints show it: **100.0% of native closes in [50, 100) sit on the
0.1 grid and 20.5% on the 0.5 grid** (one in five is chance); above 100,
100% on 0.5. The registry (`lib/pairs.py`) carries one regime for all
dates: tick 0.5, displacement 0.2317 spread units at 121.50, measured in
June–August from live quotes. Rescaled per bar as `0.2317 × 121.5 / price`
that is exactly right inside the 0.5 tier and, at 60 TWD, charges a
half-width of 0.28 TWD per share where the tick was 0.1.

That shows up in the entry gate before it shows up in the ledger. The gate
is shifted by `displacement / sigma`:

| B1 = w1560 e1.5/x0.5 | median displacement (spread units) | median gap_z | effective entry z |
|---|---|---|---|
| registry, low region | 0.453 | 0.704 | 2.20 |
| registry, high region | 0.219 | 0.261 | 1.76 |
| tiered, low region | 0.131 | 0.204 | 1.70 |
| tiered, high region | 0.217 | 0.261 | 1.76 |

Under the registry the low region needed a 2.2-sigma deviation to trade
where the high region needed 1.8, and took 14 trades in 75 sessions against
34 in 81.

## The book below 100, from time & sales (S1)

Front-month CCF trades inside the RTH minutes the frame trades, 230,117 of
them; a *tick* below is the tier's own tick.

| | ≥ 100 | < 100 |
|---|---|---|
| trades | 173,958 | 56,159 |
| consecutive trades at the same price | 91.9% | 78.7% |
| non-zero changes of exactly one tick | **99.2%** | **93.5%** |
| two ticks | 0.3% | 5.2% |
| three or more | 0.5% | 1.2% |
| Roll half-spread, in ticks | 0.15 | **0.17** |
| RTH minutes with any trade | 56.2% | **36.8%** |
| contracts per RTH minute | 14.7 | **3.2** |
| median contracts in a traded minute | 8 | 3 |
| 90th percentile | 72 | 20 |

The book below 100 is one tick wide most of the time and two ticks some of
the time; the Roll estimate of the effective half-spread is a sixth of a
tick, the same as above 100. The plan's rule for the tier's half-width —
`max(tick / 2, Roll half-spread)` — therefore picks the half-tick, 0.05
TWD, plus the ADR's half-cent (0.0315 TWD per share, the part of the
measured 0.2317 that is not the CCF half-tick): 0.082 TWD per share against
the registry's 0.282. The preregistered premise bar was "≥ 95% one-tick and
Roll ≤ 1 tick"; the second holds, the first is missed by 1.5 points (a
two-tick print between consecutive trades minutes apart is a book that
moved, not a book two ticks wide — but the sensitivity below charges the
whole tick anyway).

By month the low region thins toward March: 24% of RTH minutes traded, 1.1
contracts per minute, a 90th-percentile minute of 10 contracts. March is
also the one block the corrected run still loses.

## What the baseline recorded, and the same fills re-priced (S2, S3)

B1 as recorded, by region (medians per trade; bps of entry notional):

| | n | net | win | price | contracts | gross bps | cost bps | net bps | net / contract | "ticks" at 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| low | 14 | 42,140 | 64% | 64.7 | 8 | 165 | **111** | 48 | 560 | 0.56 |
| high | 34 | 425,576 | 91% | 127.0 | 4 | 177 | 57 | 123 | 3,506 | 3.51 |

The crossing charge is 78% of cost in both regions; the low region's round
trip is twice the high region's because the charge scales as 1/price and
the tick was assumed the same. The recorded gross per trade is *not* lower
in the low region (165 against 177 bps) — but that is the registry's gate
selecting the region's 14 largest deviations; see S5 for what the region
earns when the gate is right.

Re-pricing those 14 fills at the tier-correct cost, with nothing else moved
(`repriced_low_trades.csv`):

| | as recorded | re-priced |
|---|---|---|
| net | 42,140 | **125,340** |
| winners | 9 of 14 | **13 of 14** |
| median net per contract | 560 | 1,360 TWD = 6.8 ticks of 0.1 |
| median round trip | 111 bps | **49 bps** (high region as recorded: 57) |
| cost shares: crossing / TAIFEX fee / IBKR / tax | 78 / 12 / 9 / 0 % | **51 / 28 / 21 / 1 %** |

**H2 holds**: the trades themselves were fine; at the market's tick the
cohort is profitable at 93% win. **H3 fails its bar**: the flat fees are 48%
of the corrected cost, not under 25% — once the crossing charge is a fifth
of what it was, TAIFEX's 88 TWD per contract at 8–9 contracts and IBKR's
$0.005 per share at 4,000 shares are half of what a low-price round trip
costs. In bps of notional the low region is now the *cheaper* region (49
against 57), so the fees do not decide the sign; but they are the part of
the low-price handicap that no tick correction removes, and S7 puts a
number on it.

## B1 on the tiered schedule (S4)

`ccf_umc_tiered` is `ccf_umc` under TAIFEX's tick schedule: the ≥ 100 tier
is the measured book verbatim, every other tier the same rule at its own
tick. Above 100 the two runs are identical trade for trade (34 trades,
425,576 TWD, checked), so everything that moves is below it.

| | trades | net | Sharpe | max DD | median ticks | under 1 tick |
|---|---|---|---|---|---|---|
| registry | 48 | 467,716 | 4.67 | −2.24% | 2.33 | 25% |
| **tiered** | 59 | **528,975** | 4.54 | −3.03% | 3.53 | 22% |
| tiered, two-tick book below 100 | 54 | 477,011 | 3.86 | −3.39% | 3.38 | 22% |

By block (Sharpe / net / trades):

| block | sessions | registry | tiered | two-tick |
|---|---|---|---|---|
| Jan | 18 | −0.62 / −7,490 / 2 | **1.59 / +32,938 / 8** | −0.54 / −16,311 |
| Feb | 12 | −0.03 / −595 / 2 | **1.02 / +6,748 / 2** | 0.74 / +4,732 |
| Mar | 21 | −1.70 / −13,253 / 2 | **−0.33 / −4,304 / 6** | −0.70 / −5,934 |
| Apr–May 8 | 24 | 4.68 / +63,478 / 8 | 4.56 / +68,017 / 9 | 4.67 / +68,949 |
| low region | 75 | 1.03 / 42,140 / 14 | **1.81 / 103,400 / 25** | 0.86 / 51,436 / 20 |
| high region | 81 | 8.11 / 425,576 / 34 | 8.11 / 425,576 / 34 | 8.11 / 425,576 / 34 |

**H1's outcome bar is met**: ahead in 3 of 4 low blocks, net 42k → 103k.
The whole-sample Sharpe still falls (4.67 → 4.54, drawdown −2.2% → −3.0%),
because the 11 trades the correction adds in the low region carry that
region's variance, and the region is the weaker one however it is priced.

The entry cohorts say how the correction works. The two schedules share
only 3 of the low region's entries: the lower gate fires earlier in the
same episodes, so the registry's 11 later entries (net +38,961, 73% win,
728 per contract) are replaced by 22 earlier ones (+85,838, 73% win, 758
per contract). **H5 holds**: the wrong tick gated entries out, and the
entries it let in are as good as the ones it kept.

**Across cells** (windows 780/1560/2500 × entry 1.0/1.5/2.0 × exit
0.25/0.5, low-region Sharpe): tiered ahead of registry in **18 of 18**;
positive in 16 tiered cells against 12; median 1.93 against 0.68 — and
against 6.45 for the same cells in the high region. The short window loses
in the low region under either schedule (w780 e1.0: −2.3 and −0.4); the
long one does best (w2500 e1.5–2.0/x0.5: 2.6 tiered). So the correction is
not a property of the base cell, and neither is the gap it leaves.

**The two-tick sensitivity is the honest bound.** Charging a whole 0.1 TWD
per side below 100 — a book two ticks wide — keeps 3 of 4 blocks ahead but
loses the aggregate: low-region Sharpe 0.86 against the registry's 1.03,
net +9k rather than +61k. Roll says the book is a sixth of a tick wide and
93.5% of prints move one tick, so the one-tick number is the better
estimate; but the correction's value lies between +9k and +61k depending on
a book nobody has quoted.

## The two regions at matched cost (S5)

The displacement-scale sweep on the tiered schedule, each region scored on
its own sessions, so both are charged the same width at each row:

| scale | low: Sharpe / net / trades / round trip / gross bps / win | high: the same | high − low |
|---|---|---|---|
| 0.5 | 2.81 / 158,907 / 28 / 39 / 91 / 89% | 8.17 / 457,937 / 37 / 35 / 150 / 92% | 5.4 |
| 0.75 | 1.98 / 113,920 / 25 / 46 / 85 / 76% | 8.00 / 435,923 / 34 / 46 / 160 / 94% | 6.0 |
| 1.0 | 1.81 / 103,400 / 25 / 52 / 95 / 68% | 8.11 / 425,576 / 34 / 57 / 177 / 91% | 6.3 |
| 1.5 | 0.72 / 43,084 / 21 / 65 / 96 / 57% | 6.38 / 296,540 / 24 / 81 / 204 / 88% | 5.7 |
| 2.0 | 0.59 / 35,016 / 19 / 77 / 104 / 58% | 5.47 / 217,836 / 20 / 101 / 222 / 85% | 4.9 |
| 3.0 | 1.28 / 52,807 / 16 / 102 / 158 / 75% | 3.26 / 118,262 / 14 / 136 / 278 / 79% | 2.0 |

**H4a holds at every width**: the gap is 5–6 Sharpe from half the market's
book to twice it, and still 2 at three times it. The gross edge per trade is
the tell — 85–105 bps in the low region against 150–222 in the high, at the
same cost. The low region does not have a cost problem it can be relieved
of; it has half the edge.

## What the deviation does in each region (S6)

Measured against B1's own rolling mean and sigma:

| | low | high |
|---|---|---|
| sessions with a defined deviation | 71 | 81 |
| AR(1) coefficient on consecutive bars | 0.996 | 0.982 |
| **half-life inside the session, bars** | **156** | **38** |
| median sigma / median \|deviation\| | 0.63 / 0.56 | 0.78 / 0.71 |
| median \|deviation\| / sigma | 0.83 | 0.94 |
| open step, median \|Δ\| | 0.71 | 0.84 |
| intra-session change on the open deviation, slope | −0.41 | −0.56 |
| of sessions opening beyond 1.5σ, share reverted by the close (median) | **0.34** (n 21) | **0.60** (n 24) |
| overnight change on the close deviation, slope / corr | −0.48 / −0.48 | −0.34 / −0.25 |
| of sessions closing beyond 1.5σ, share reverted over the gap (median) | **0.79** (n 19) | 0.36 (n 13) |

**H4b holds in the half-life and not in the overnight slope**, and the
disagreement is the finding. The low region's deviation is *more*
persistent within a session (four times the half-life, a third reverted by
the close instead of 60%) and *more* resolved across the gap (79% of a
large close deviation is gone by the next open, against 36%). The high
region's mechanism — a step at the open that decays over the session — is
the one B1's exit rule is shaped for; in the low region the intraday leg
barely moves and the resolution arrives overnight. This is a different
regime, and a specific one, not merely a worse one.

## The price channels moved on their own (S7)

The high region with every price divided by 2.2 (128 → 58 TWD, CCF rounded
to the 0.1 grid, the ADR to the cent, the tier schedule then charging the
0.1-tier book and the notional target buying 9 contracts instead of 4), and
the low region with every price multiplied by 2.2:

| case | Sharpe | net | trades | entry price | contracts | round trip bps | gross bps | win | blocks |
|---|---|---|---|---|---|---|---|---|---|
| high, actual | 8.11 | 425,576 | 34 | 127 | 4 | 57 | 177 | 91% | 8.5 / 8.1 / 6.4 / 15.8 |
| **high at 1/2.2 price** | **6.76** | 374,572 | 35 | 58 | 9 | 55 | 158 | 91% | 7.8 / 7.0 / 4.7 / 8.4 |
| low, actual | 1.81 | 103,400 | 25 | 61 | 8 | 52 | 95 | 68% | 1.6 / 1.0 / −0.3 / 4.6 |
| **low at 2.2× price** | **1.84** | 111,028 | 23 | 135 | 4 | 54 | 105 | 70% | 1.1 / 0.2 / 0.2 / 4.8 |

**H4c is missed by its own bar and confirmed in substance.** The plan
predicted the degraded high region would stay within ±0.5 Sharpe of itself;
it loses 1.36 (8.11 → 6.76, −12% net) — the price channels are worth about
that much: the round trip is unchanged in bps, but the contract count
doubles the flat fees and the finer signal changes which entries fire. That
is a real, permanent cost of a low price, and it is a quarter of the 6.3
gap between the two regions. The rest is the calendar, and the reverse
counterfactual says so directly: the low region at 2.2× its price — 4
contracts, the 0.5-tier book, the cost handicap gone — is +0.02 Sharpe
better than it was. (The raise cannot un-quantise a series that printed on
a 0.1 grid, so it tests cost and size only; that is the test wanted here.)

## The verdicts against the preregistered bars

| | bar | measured | verdict |
|---|---|---|---|
| H1 premise: the 0.1-tier book is one tick wide | ≥ 95% one-tick, Roll ≤ 1 tick, not ≥ 5 ticks | 93.5%, 0.17 ticks, no | held on Roll, missed by 1.5 points on the one-tick share; the two-tick bound is reported |
| H1 outcome: the tiered re-run | ahead ≥ 3 of 4 low blocks, net clearly positive | 3 of 4; 42k → 103k; 18 of 18 cells | **held** |
| H2: the fills, re-priced | net > 0, median > 1 tick of 0.1 | +125k, 6.8 ticks, 13 of 14 winners | **held** |
| H3: flat fees a minority | < 25% of corrected cost | 48% | **failed** — the fees are half the corrected cost, though they do not decide the sign |
| H4a: matched-cost gap | > 1.0 Sharpe at every scale | 5.4 / 6.0 / 6.3 / 5.7 / 4.9 / 2.0 | **held** |
| H4b: life cycle | longer half-life, weaker overnight slope | 156 vs 38 bars; −0.48 vs −0.34 | half held: persistence yes, overnight the opposite — the low region resolves over the gap |
| H4c: degraded high region | within ±0.5 of itself | −1.36 | missed: the price channels cost ~1.4 Sharpe, a quarter of the gap; the raised low region moves +0.02 |
| H5: gating | gap_z ≥ 1.5× under the registry; added cohort net > 0, win ≥ 60% | 2.7×; +85,838, 73% | **held** |
| H6: liquidity | participation > 100% | 250% (high region: 39%) | **held** — and the high region is over the old 30% line too |

## What the engine gained, and what was checked

`PairSpec.price_tiers`, a schedule of `PriceTier(price_floor, tick_size_twd,
displacement, displacement_ref_price)`, empty by default. When given, the
tier holding each bar's own TW close decides that bar's tick and
displacement in `resolve_regimes`, which now takes the per-bar price; the
audit re-derives the tick from the spec's own `tick_size_at`. The date path
never reads the price and is the previous engine bit for bit: a self-test
that a one-tier schedule equal to the date regime reproduces signals,
trades and audit exactly; a second that a tape stepping from 60 to 120 TWD
changes gate, charge, reported tick value and audit at the step and that a
schedule beside two date regimes is refused; `reproduce.py` 3 of 3 byte for
byte; 31 engine and 10 scaled self-tests pass. `ccf_umc_tiered` is
registered beside `ccf_umc`, not in its place, so `ccf_umc_best` has not
moved.

## Limitations

- The tiers below 100 are derived (half-tick plus the ADR's half-cent), not
  measured from quotes; the only evidence for the 0.1-tier book is trade
  prints. The two-tick run is the bound.
- 25 low-region trades under the corrected schedule, 14 under the
  registry, and one contiguous calendar period. "The low region" and
  "January to early May" cannot be separated by anything but the
  counterfactuals in S5 and S7, which move price and cost and nothing
  else; what the calendar itself was — the pair's co-movement, the ADR's
  premium, the news that took UMC from 50 to 150 — is not identified here.
- The participation figure compares contracts per trade with contracts
  traded per RTH minute; it says the fill is not there, not what a patient
  fill would have cost.
- The ≥ 100 tier's book was measured live at 121.50 in June–August;
  September trades at 125–134 and is 4 sessions.

## What this leaves for stage two

The user's goal is a strategy that earns in the low region. The diagnosis
narrows what that can mean:

1. **The tick schedule is a registry fact to adopt, not a strategy.** It is
   worth +61k (or +9k under a two-tick book) in the region and changes
   `ccf_umc_best`, so it has to be a deliberate configuration change on
   `main`. Nothing in stage two should be evaluated against the registry's
   cost model below 100.
2. **Size is the binding constraint, not the threshold.** At 250%
   participation the corrected result is optimistic by construction; a
   low-price rule has to be sized to the minute's volume (the notional
   target could cap contracts at a share of recent volume) before its
   edge is measured. Even the high region sits at 39%.
3. **The edge that exists is across the gap.** Inside a low-region session
   the deviation barely moves (half-life 156 bars, a third reverted by the
   close); 79% of a large close deviation is gone by the next open. The
   candidates that follow from that — a late-session entry that holds to
   the next open, an exit rule that does not close intraday, the longer
   window (w2500 was the best low-region cell under both schedules) — are
   hypotheses for stage two, each to be preregistered and walked forward on
   the low region's own blocks. What would falsify the family: if the
   gap-resolution figure (79%) does not survive leave-one-month-out, or if
   the late-session cohort is sub-tick at the 0.1 tick.
4. **March is the floor.** The thinnest month (1.1 contracts per minute)
   loses under every schedule and every cell; a stage-two rule that cannot
   sit out a month like it has not solved the region.
