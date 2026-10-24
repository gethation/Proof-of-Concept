# ccf_umc and ozf_asx on one pool of capital: rounds, written before each runs

Branch `adr-umc-portfolio`, cut from `adr-overnight` (64baaee). Script
`scripts/research/adr_umc_portfolio.py`; outputs
`data/runs/study_adr_umc_portfolio/`. Bars to 2026-10-15.

## What the user asked (2026-10-24), and how it was narrowed with them

Research a strategy that runs the ASX pair and the UMC pair at the same time,
to make the most money. Agreed before any run:

- **Scope:** the two existing strategies, each on its own signals, sharing one
  pool of capital. No new trading windows, no cross-pair signals, no spread
  between the two premiums.
- **Objective:** the most net profit at a fixed capital, drawn as a frontier
  over capital levels.
- **ASX's fills:** as backtested, but the expectation is August-October (the
  edge shrank there). UMC is judged on the same months, and both are also
  shown on the full sample.
- **Process:** up to three rounds, run back to back; each round's schemes and
  hypotheses are written here and committed before it runs.

The strategies: **U** = `ccf_umc_best` (w1560, e1.5/x0.5, NYSE RTH), the
tracked configuration; **A** = ozf_asx's best carry cell (w600, e2.5/x0,
overnight window), from study `adr-overnight`. Project Lux's live ccf_umc
parameters (w2500, e1.0/x0.25) are a sensitivity, **U_live**.

## How capital is counted

One unit is one futures contract and the ADRs that hedge it (U: 1 CCF + ~400
UMC; A: 1 OZF + ~1,000 ASX), priced bar by bar from each pair's frame. The
futures sit at a TAIFEX broker and the ADRs at IBKR, so each leg's loss is
funded in its own account. At every bar a position needs both legs' initial
margin (TAIFEX stock futures 13.5%, IBKR ADR 50% Reg T -- assumptions) plus
each leg's own unrealised loss, less realised profit to date. A sizing's
required capital is the worst of that over the whole sample, both
strategies' needs added at the same bar. Money moves between accounts only
while flat.

## Phase 0 (`phase0.json`)

| | U (ccf_umc_best) | A (ozf_asx) | U_live |
|---|---|---|---|
| trades | 53 | 48 | 51 |
| net per contract, full sample | 120,037 | 528,000 | 83,822 |
| net per contract per month, Aug-Oct | 12,530 (19 trades) | 25,658 (14) | 9,329 (20) |
| required capital, one contract | 257,814 | 872,241 | 272,620 |
| Aug-Oct net a month per 1M of required capital | **48,600** | 29,417 | 34,218 |
| full-sample net a month per 1M of required capital | 50,392 | 64,379 | 33,278 |

The two strategies' daily PnL is uncorrelated (0.01 full sample, -0.01
August-October). U held a position on 117 of 184 days, A on 68, both on 44.
One contract of each needs 1.00M from one pool against 1.13M in two.

Capacity, the most contracts before a fill takes too much of its market:
A, a median fill at most 10% of ASX's printed volume in that day's window --
**4 OZF contracts** (4,000 ADRs against a median 44k). U, a median fill at
most 25% of CCF's volume in the five minutes around it -- **15 contracts**
(median 63.5 contracts in those five minutes in August-October, 122 over the
sample; 18.5 in the fill minute itself). The looser rule used for A (10% of
the session's volume) would allow 337 CCF contracts; it is a sensitivity, not
a market-impact estimate.

## Round 1 -- five ways to split the capital

At C = 0.5, 1, 2, 3, 5, 10 and 20 million TWD:

- **S0a UMC only** -- the most U contracts the capital and U's cap allow.
- **S0b ASX only** -- the same for A.
- **S1 two halves** -- C/2 each, each sized on its own requirement and cap.
- **S2 one pool, equal capital** -- contract counts in the ratio 1/required
  per contract, scaled up until the joint requirement reaches C; a capped
  strategy stops and the other keeps scaling.
- **S3 one pool, optimised** -- every integer pair (k_U, k_A) within the caps
  whose joint requirement fits C; the one with the most August-October
  profit a month (ties: most full-sample net).

Every allocation is reported with its expected profit a month
(August-October), full-sample net, maximum drawdown as a share of C, daily
Sharpe over the sample and over August-October, required capital and the
contract counts. The same five are rerun under four sensitivities: the
full-sample expectation instead of August-October, TAIFEX margin at 20.25%
(its third tier), U's loose session cap, and U_live in place of U.

### Hypotheses

**H1 -- UMC is the better use of capital.** S0a's expected profit is at
least S0b's at every capital level (48.6k vs 29.4k a month per million; A's
first contract needs 0.87M, so at 0.5M A cannot trade at all). *Falsified*
at any level where S0b is ahead.

**H2 -- the optimum fills UMC first.** At every C, S3's k_U is U's affordable
maximum or U's cap (within one contract, for integer leftovers), and k_A
takes what is left. *Falsified* if S3 holds A contracts while k_U is two or
more below both its affordable maximum and its cap.

**H3 -- one pool beats two halves by the overlap.** S2 and S3 are at least
S1 at every C, and at S1's own contract counts the joint requirement is 5-15%
below the two halves' (phase 0: 11.5% for one each). *Falsified* if S1 is
ahead of S2 at more than one capital level, or the saving is outside 5-15%.

**H4 -- past UMC's cap, ASX is the next money.** Once C exceeds what 15 U
contracts need, S3 adds A and beats S0a; past the cost of 15 U plus 4 A, no
scheme can use more capital. *Falsified* if S3 does not add A above U's cap.

**H5 -- on the full-sample expectation the order flips.** With each
strategy's full-sample monthly rate, A earns more per million of required
capital (64k vs 50k) and S3 fills A first, to its cap of 4. *Falsified* if
U still comes first.

**H6 -- margin is not what decides it.** With TAIFEX margin at 20.25%, S3's
ordering and the ranking of the five schemes are unchanged at every C.
*Falsified* if either moves.

What round 1 cannot answer, and what a later round may take up depending on
its results: whether capital U leaves idle while flat (it is flat on 36% of
days) can carry A without raising the requirement, which needs a rule for
which strategy waits when both want the same money; and whether a parameter
choice inside each strategy (a shorter hold frees capital sooner) earns more
per million than the configurations as they stand.

## Round 1 -- what came back (`round1.csv`, commit d8ef484)

H1 holds (UMC beats ASX at every level), H2 holds (fill UMC first), H3 half
(one pool beats two halves everywhere, but saves 24-29% of capital, not
5-15%), H4 holds (past UMC's cap ASX is next; above 5.4M nothing more is
used), H5 partly (on full-sample rates ASX comes first at 1M and reaches its
cap at 5M, 2-3M stay mixed), H6 holds (margin stress moves a contract or
two). Best at August-October rates: 1M 3U 37.6k a month; 2M 7U+1A 113k;
3M 12U+1A 176k; 5M 15U+3A 265k; 5.4M+ 15U+4A 291k. Combined daily Sharpe
6.3-6.8, drawdown 3-6%.

**What round 1 got wrong.** Its requirement credits realised profit toward
later needs and prices each contract at the sample's own prices (CCF 49 in
January, 137.5 at the end; OZF 294 then, 673 now). For someone starting now,
neither holds. Measured before round 2 (the worst over each trade of margin
plus each leg's loss, as a share of that trade's entry notional, times the
last price's notional): U 1.072 x 275,000 = **295k a contract** (round 1:
258k); A 1.025 x 1,346,000 = **1.38M a contract** (round 1: 872k). The
median trade's worst is 0.67 / 0.65 of notional, the 90th percentile 0.80 /
0.73. August-October net per trade per contract: U 1,649, A 4,582.

## Round 2 -- capital as it is today, and two ways to use it better

**The capital model changes for every round-2 scheme**: at each bar a
position needs its need fraction (margin plus each leg's loss, over its entry
notional) times one contract's notional at the last price, with no credit
for profit made earlier. A sizing's requirement is the worst of the joint
need over the sample.

- **F3 one pool, optimised, forward capital** -- round 1's S3 under this
  model; the benchmark for the rest.
- **D1 dynamic, first come** -- no fixed counts. Each trade, as it opens,
  takes as many contracts as the free capital allows, up to its strategy's
  cap, reserving per contract its strategy's worst observed need fraction
  times today's notional (U 295k, A 1.38M). Free capital is C less the open
  trades' reservations; an exit releases its reservation. A trade that gets
  no contract is skipped. Built from each strategy's own trade list, so a
  skipped trade is simply absent (the engine, flat, might have entered again
  later; the list cannot say).
- **D2 dynamic, lighter reservation** -- D1 with the 90th-percentile need
  fraction as the reservation (U 0.80, A 0.73 of notional). More contracts,
  and the actual need can then exceed C; every bar where it does is counted.
- **V ASX in mini contracts** -- F3 with ASX in units of one VPF (100
  shares, a twentieth of OZF), priced off OZF's trades at a twentieth, plus
  VPF's own fees: 88 TWD a contract a side, so 167 TWD more a VPF round trip
  than a twentieth of OZF's (3,344 per OZF-equivalent). VPF's own prints
  cover 50 days only; its book is taken as OZF's.

Same capital levels, same caps (U 15, A 4 OZF-equivalents), August-October
expectation, and every scheme reports expected profit a month, full-sample
net, drawdown, Sharpe, requirement, contracts, and for D1/D2 the skipped
trades and bars over C.

### Hypotheses

**H7 -- today's capital makes ASX dearer, not UMC.** The per-contract
requirement rises 14% for U and 58% for A; F3 holds no more A than round 1's
S3 at any C, and at least one fewer at some C. *Falsified* if F3 holds more
A anywhere, or the same A everywhere.

**H8 -- dynamic sizing uses the idle capital.** U is flat on 36% of days and
A on 63%, so first-come sizing puts capital to work that fixed counts leave
idle. *Predicts* D1's expected profit at least 10% above F3's at 2M and 3M.
*Falsified* if D1 is at or below F3 at both.

**H9 -- the lighter reservation is a risk choice, not a free gain.** D2
earns more than D1, and its actual need exceeds C on at least one bar at
every level where it holds more contracts than D1. *Falsified* if D2 gains
without ever exceeding C (then the worst-case reservation was simply too
cautious).

**H10 -- mini contracts are not worth their fees.** V's expected profit is
within 5% of F3's at every C: a VPF round trip pays 167 TWD of extra fees
against ~229 TWD of edge (a twentieth of OZF's 4,582). *Falsified* if V
gains 5% or more anywhere.

## Round 2 -- what came back (`round2.csv`, commit 53ba703)

A bug came first, found in round 2's own output: carrying a closed trade's
need from its exit bar through the other strategy's session. Fixed in both
rounds' code; round 1 re-run with no row changed. Then: H7 holds (today's
capital makes ASX dearer: F3 holds 0 A at 2M and 1 at 5M; profit tops out at
291k a month only from 8.1M). H8 falsified: first-come sizing adds ~6% at
2-3M, not 10%, and loses at 5M, where ASX takes capital UMC uses better. H9
holds: the 90th-percentile reservation's large gain (+60% at 2M) comes with
the need exceeding capital on 1-7 days. H10 falsified: mini contracts add
5-11% at 2M and below by using leftover capital, and lose at 5M+ to fees.

## Round 3 -- the combined rule, judged out of sample and under stress

Measured before round 3: at 31 July, the trailing three months (May-July)
gave U 27,657 a month per contract and A 101,177, against a requirement at
July prices of 264,868 and 1,164,467 -- 104k vs 87k a month per million,
so the same order as now. Both then fell: August-October is 12,530 and
25,658.

- **R recommended** -- one pool, forward capital: UMC first up to its cap,
  then whole OZF contracts, then VPF minis for what is left (ASX in all at
  most 4 OZF-equivalents). The search tries each OZF count, the few largest
  UMC counts that fit with it, and the most minis that fit with both.
- **W chosen in July** -- R's rule run on 31 July's information only:
  May-July rates and the requirement from trades closed before August at
  July-end prices. Its counts are then scored on August-October: profit,
  and whether the capital they actually needed at August-October prices
  (margin plus each leg's loss, no profit credit) stayed under C.
- **S stress** -- R's counts held fixed, the book rescaled
  (`displacement_scale`): ASX x1.5, ASX x2, UMC x1.5, both x1.5. Scored on
  August-October.

### Hypotheses

**H11 -- the combined rule is the best of round 2's.** R is at least F3 and
V at every C; it beats F3 by 5% or more at C <= 2M (minis use the leftover)
and by under 3% at C >= 5M. *Falsified* if R trails either anywhere, or the
gains fall outside those bands.

**H12 -- the decision would have been made the same way in July.** W ranks
UMC first and earns at least 80% of R's August-October profit at every C >=
1M. But both strategies' prices rose after July, so at some C W's counts
need more than C at August-October prices. *Falsified* if W earns under 80%
anywhere at C >= 1M, or never exceeds C.

**H13 -- ASX's share depends on its book; UMC's does not.** With ASX's book
doubled, ASX's August-October contribution is <= 0; with UMC's at 1.5x, UMC's
stays positive; R's total stays positive in every stress. *Falsified* if ASX
x2 still contributes, UMC x1.5 does not, or any stress turns R negative.

After round 3 the study stops (the agreed maximum).

## Round 3 -- what came back (`round3.csv`, `round3_stress.csv`)

H11 holds: R beats round 2's fixed optimum by 11.1 / 5.5 / 5.5 / 3.7 / 1.9 /
0 / 0% (0.5M to 20M) and is never behind V. H12 holds: the rule run on 31
July ranks UMC first and earns 2.5-16% more than R in August-October, but
at 1, 2, 3 and 5M its counts needed more than the capital at
August-October prices -- the extra profit is the leverage July's lower
prices allowed. H13 half falsified: ASX's book doubled still leaves it a
positive, smaller contribution (24.5k a month at 10M against 102.6k); UMC at
1.5x stays positive; no stress turns the total negative. The study stops
here (three rounds, as agreed); the write-up is
[`adr_umc_portfolio.md`](adr_umc_portfolio.md) and its zh-TW twin.
