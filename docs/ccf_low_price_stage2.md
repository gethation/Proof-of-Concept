# ccf_umc below 100 TWD, stage two: how to earn there

Run 2026-09-08 on branch `ccf-low-price`, bars to 2026-09-05, after the
stage-one diagnosis ([ccf_low_price.md](ccf_low_price.md)). The five
hypotheses and their falsification conditions were written first, in
[ccf_low_price_stage2_plan.md](ccf_low_price_stage2_plan.md), and
committed before any of them ran. Script:
`scripts/research/ccf_low_price_stage2.py` (52 preregistered variants plus
three post-hoc runs); output under `data/runs/study_ccf_low_price_stage2/`,
`report.txt` there is the console record. 中文版：
[ccf_low_price_stage2.zh-TW.md](ccf_low_price_stage2.zh-TW.md).

The user's instruction for this stage: *ignore liquidity.* Every number
below assumes fills the low region's book did not have — stage one measured
250% participation at the strategy's 8 contracts — and is optimistic by
that amount.

## The answer in one paragraph

Thirteen of 52 variants clear the preregistered bar; none changes what the
region is. **The exit is the one lever that raises net.** Closing at 0.25σ
instead of 0.5σ keeps the same 25 entries, collects the same from them, is
flat a day sooner (median hold 48h → 24h) and takes four more trades, all
winners: net +20% (103k → 124k), Sharpe 1.81 → 2.33, ahead in 3 of 4
blocks and 3 of 4 leave-one-out folds, and the forward-only selection
inside its family stitches 90k against the base's 70k. Its block record is
thin — three of the four blocks move by less than 0.3 Sharpe and the gain
sits in February, where one week-long hold becomes four one-day trades.
**The higher bar buys quality, not money**: entry 2.0–2.5 earns the same
net on half the trades at 1,200 TWD per contract instead of 758, 85–100%
win, Sharpe 2.6–2.8 — and January goes flat. **The gap rules fail
outright.** A time stop at the next open turns the base's shared entries
from +97k to +6k; the late-entry rules add a losing cohort. The low
region's trades need two sessions, not one gap, which overturns stage one's
reading of its own overnight-reversion figure. Everything that passes hurts
the high region, so each is a price-conditional rule measured on one
four-month period with 25 base trades. Under this signal family the low
region is an 18% annualised business at best, against the high region's
66%.

## The base and the bar

B1t = w1560 e1.5/x0.5 on `ccf_umc_tiered`. Low region (2026-01-06 → 05-08,
75 sessions, blocks Jan / Feb / Mar / Apr–May 8): Sharpe 1.81, net 103,400,
25 trades, 68% win, annualised 15.3%; block Sharpes 1.59 / 1.02 / −0.33 /
4.56. High region: 8.11, 425,576, 34 trades; blocks 8.54 / 8.09 / 6.40 /
15.84.

A candidate: ahead of B1t in ≥ 3 of 4 low blocks, ≥ 3 of 4 leave-one-out
folds, low-region net ≥ 0.8 × B1t's (82,720), and a cohort split that shows
the mechanism it was written for. Every table below is the low region
unless it says otherwise; *blocks* are the four block Sharpes; *high* is the
same variant on the high region's four blocks.

## H1 — the bar and the exit (5 candidates of 9)

| variant | Sharpe | net | trades | win | median ticks | hold h | blocks | ahead / LOMO | net × | high Sharpe (8.11) / blocks ahead |
|---|---|---|---|---|---|---|---|---|---|---|
| e1.5/x0.5 (B1t) | 1.81 | 103,400 | 25 | 68% | 3.58 | 48 | 1.59 / 1.02 / −0.33 / 4.56 | — | 1.00 | 8.11 |
| **e1.5/x0.25** | **2.33** | **124,248** | 29 | 83% | 3.95 | 24 | 1.63 / 8.52 / −0.04 / 4.46 | 3 / 3 | **1.20** | 7.42 / 0 |
| **e1.5/x0** | 2.38 | 121,848 | 33 | 82% | 2.80 | 18 | 1.22 / 10.43 / 0.65 / 4.67 | 3 / 3 | 1.18 | 7.75 / 1 |
| e2.0/x0.25 | 2.77 | 98,054 | 17 | 82% | 4.78 | 48 | 0.30 / 5.57 / −0.69 / 6.12 | 2 / 3 | 0.95 | 5.73 / 0 |
| **e2.0/x0.5** | 2.64 | 103,616 | 16 | 81% | 4.60 | 48 | 0.26 / 1.47 / −0.05 / 6.37 | 3 / 3 | 1.00 | 6.12 / 0 |
| **e2.5/x0** | 2.80 | 92,576 | 13 | 85% | 5.12 | 24 | −0.21 / 7.75 / −0.05 / 6.00 | 3 / 4 | 0.90 | 3.25 / 0 |
| e2.5/x0.25 | 3.08 | 103,804 | 13 | 92% | 5.12 | 30 | 0.32 / 7.86 / −0.40 / 6.36 | 2 / 4 | 1.00 | 3.17 / 0 |
| **e2.5/x0.5** | 2.76 | 103,916 | 12 | 83% | 5.54 | 46 | 0.28 / 2.61 / 0.10 / 6.19 | 3 / 3 | 1.00 | 3.36 / 0 |

Two different mechanisms, and the cohorts separate them.

*The exit.* e1.5/x0.25 shares all 25 of B1t's entries and collects 102k
from them against B1t's 103k — the same trades, closed a quarter-sigma
earlier for the same money — and adds 4 entries (+22k, 4 of 4 winners)
that exist only because the book is flat sooner. e1.5/x0 collects less
from the shared 25 (82k) and adds 8 (+40k, 8 of 8). By month:

| net by entry month | Jan | Feb | Mar | Apr–May 8 | low region |
|---|---|---|---|---|---|
| B1t | 40,693 (9) | −1,007 (1) | 11,654 (7) | 52,060 (8) | 103,400 (25) |
| e1.5/x0.25 | 41,924 (9) | 24,485 (4) | 14,380 (7) | 43,459 (9) | 124,248 (29) |
| e1.5/x0 | 31,421 (9) | 25,920 (5) | 21,515 (9) | 42,993 (10) | 121,848 (33) |

February is the whole Sharpe story. B1t holds one long from 02-05 to 02-12
for −1k; x0.25 trades the same week as four longs (02-04, 02-05, 02-06,
02-11), each closed within a day or two, for +24.5k. January and April are
within 2k and 9k of the base. The forward-only selection inside H1 picks
x0.25 for February and March and x0 for April: stitched net 90,353 against
the base's 70,461 on the same three blocks. So the exit's gain is real
inside the sample and rests on one month's turnover; that is what
"3 of 4 blocks" means here.

*The bar.* e2.0 and e2.5 share only 3 of B1t's entries. They remove 22
(+85.8k, 73% win, 758 per contract) and add 13 (e2.0/x0.5: +86.1k, 92% win,
1,248 per contract) or 9–10 (e2.5: +75–86k, 90–100%, 1,062–1,214 per
contract): the same net from half as many, better trades. That is what the
plan predicted and it is not more money. January turns flat under every
higher bar (0.26 / −0.21 / 0.28 against 1.59), because January's edge was
in the smaller deviations the higher bar declines.

*The high region.* Every H1 candidate is behind B1t there in 0–1 of 4
blocks: x0.25 costs it 0.7 Sharpe and 42k, entry 2.5 halves it. None is a
B1 improvement; each is a rule for below 100 only (H6).

## H2 — a slower mean (4 candidates of 16, two of them H1's)

| variant | Sharpe | net | trades | blocks | ahead / LOMO | net × | high |
|---|---|---|---|---|---|---|---|
| w2500 e1.5/x0.5 | 2.60 | 106,826 | 13 | 1.08 / 1.29 / −0.35 / 6.77 | 2 / 3 | 1.03 | 5.46 |
| w2500 e2.0/x0.5 | 2.57 | 105,142 | 11 | 1.08 / 1.68 / −1.25 / 6.24 | 2 / 3 | 1.02 | 4.64 |
| **w3120 e1.5/x0.25** | 2.52 | 87,846 | 10 | 3.74 / 1.39 / −1.20 / 6.02 | 3 / 3 | 0.85 | 5.74 |
| **w3120 e1.5/x0.5** | 2.70 | 92,431 | 9 | 3.74 / 1.26 / −0.49 / 5.77 | 3 / 3 | 0.89 | 3.64 |
| w3900 e1.5/x0.5 | 3.00 | 78,860 | 8 | nan / 1.00 / 2.91 / 6.39 | 2 / 4 | 0.76 | 2.86 |
| w3900 e2.0/x0.5 | 3.93 | 68,420 | 6 | nan / nan / 2.68 / 6.99 | 2 / 4 | 0.66 | 3.72 |

**H2's prediction — more trades and higher net from the long window — is
falsified.** w2500 is ahead in only 2 of 4 (March is worse) and w3120
passes the bar with 9–10 trades and 85–89% of the net: a cleaner curve
from fewer trades, not more money. w3900's warm-up burns January (no
scored trades until February), so its 3.0–3.9 Sharpe is three blocks and
6–8 trades and is not judged. The slower mean raises quality the way the
higher bar does, and pays for it the same way.

## H3 — hold for the gap (0 candidates of 20)

**(a) The time stop.** A one-session stop is the worst thing in this study:

| variant | Sharpe | net | trades | time exits | hold h | blocks | shared entries: net (B1t on the same) |
|---|---|---|---|---|---|---|---|
| e1.5/x0.25 hold 1 | 0.63 | 26,714 | 40 | 28 | 24 | 1.85 / 5.14 / −2.21 / 0.48 | 23: **+5,765** (+96,846) |
| e1.5/x0.5 hold 1 | 0.02 | −790 | 40 | 30 | 24 | 1.91 / −1.31 / −2.44 / 0.81 | 23: **−10,650** (+96,846) |
| e2.0/x0.5 hold 1 | 1.13 | 45,378 | 22 | 17 | 24 | −0.12 / 1.87 / −0.36 / 2.62 | — |
| e1.5/x0.25 hold 2 | 1.56 | 81,577 | 33 | 12 | 24 | 0.39 / 8.39 / −1.07 / 3.39 | 25: 21,952 (103,400) |
| e2.0/x0.5 hold 2 | 2.41 | 94,830 | 19 | 8 | 48 | 0.73 / 5.72 / −1.38 / 4.72 | — |

Cutting at the next open takes the base's own 23 entries from +96.8k to
+5.8k (x0.25) or −10.7k (x0.5); the added entries the freed book takes are
53% winners at 265 per contract. A two-session stop is milder and still
behind (1–2 of 4 blocks, 0.8–0.9× net). **Falsified on its own terms**:
the plan said the stop would fail if it cut winners, and it cuts almost
all of them.

**(b) The late entry.** A lower bar in the last 60 or 120 minutes (entry
1.0) adds 4 trades (+15k, 75% win) and removes 3 (+27k) because the late
entry occupies the slot a better one would have taken: 2 of 4 blocks,
0.88× net. With the one-session stop on top — the "gap-only" rule — it is
−56k on 45 trades, 49% win, a median of −0.16 ticks. The late cohort is
sub-tick; **falsified**.

**(c) The open block.** Signals in the first 30 minutes needing 2.5σ:
Sharpe 1.97 (+0.16), net 113,455 (1.10×), 3 of 4 blocks, 4 of 4 folds,
same 25 trades. It removes 9 entries worth +9.3k at 56% win and 97 per
contract — the first open filter on this pair whose removed cohort was
close to nothing rather than a winner — and the freed slots take 9 others
worth +19.3k. A candidate by the bar, by 0.16 Sharpe, neutral forward-only
(76k against 70k), and mixed above 100 (2 of 4 blocks).

What (a) and (b) say together is the stage-two finding that matters most.
Stage one measured that 79% of a large close deviation is gone by the next
open, and read it as "the edge is across the gap". The figure is right and
the reading was wrong: B1t's entries are mostly not those deviations (they
fire at whatever time the z-score crosses, at 1.7σ, not at the close at
1.5σ), and the trades that pay are held two sessions — the median hold is
48 hours and the one-day stop forfeits the second leg. The low region's
reversion is slow, not overnight.

## H4 — a session-anchored level (1 candidate of 4)

`session_mean` over 4 sessions: Sharpe 1.93 (+0.12), net 115,692 (1.12×),
3 of 4 blocks (Jan 2.23 / Feb 0.01 / Mar −0.24 / Apr 4.78), 3 of 4 folds;
shares 18 entries, adds 7 (+51k, 86%), removes 7 (+44k, 86%). The other
three (6 sessions, or the closes) are behind. Forward-only 71k against
70k — the retest the plan allowed, and it comes out where the
whole-sample study left it: not distinguishable from the base.

## H5 — combinations

The plan combined each family's best candidate *by Sharpe*: H1 e2.5/x0,
H2 w3120 e1.5/x0.5, H3 open30z2.5. Entry 2.5 with the open block is entry
2.5 (an open bar of 2.5 changes nothing at 2.5); w3120 with entry 2.5 is 5
trades. Only w3120 with the open block beats its better part (4 of 4
blocks, 0.98× its net): Sharpe 2.66 on 9 trades, net 90,557 — carried by
the rule, and still 0.88× the base's net.

**Post hoc, not preregistered, and kept out of the verdicts:** the plan's
"best by Sharpe" never combined the net-best exit with the two weak
passes. Three runs, as a look:

| variant | Sharpe | net | trades | blocks | ahead / LOMO | net × | high |
|---|---|---|---|---|---|---|---|
| e1.5/x0.25 + open30z2.5 | 2.36 | **128,216** | 28 | 1.74 / 6.11 / 0.16 / 4.85 | 4 / 4 | 1.24 | 7.06 / 0 |
| e1.5/x0.25 + session_mean4 | 1.76 | 99,275 | 27 | 1.91 / 1.26 / −0.86 / 4.32 | 2 / 2 | 0.96 | 7.35 |
| all three | 1.93 | 108,494 | 27 | 1.92 / 1.26 / −0.55 / 4.64 | 3 / 3 | 1.05 | 6.77 |

The exit with the open block is the best net of anything here and is 4k
and 0.03 Sharpe over the exit alone; the four-session mean subtracts from
it. A look, not a result.

## H6 — the same rules above 100

Every candidate is behind B1t on the high region in 2 of 4 blocks or
fewer: the exit costs it 0.4–0.7 Sharpe, the higher bars 2–5, the long
window 2.4–4.5, the time stop 5.5. Nothing here is a B1 improvement. Each
is a rule for below 100 TWD only, which means a price-conditional
configuration — and the only evidence for it is the one low-price period
this sample has.

## The verdicts against the preregistered bars

| | bar | measured | verdict |
|---|---|---|---|
| H1 bar | entry 2.0 ahead ≥ 3 of 4 at ≥ 0.8× net; 2.5 more Sharpe, less net; exit 0.25 beats 0.5 | e2.0/x0.5 3 of 4 at 1.00×; e2.5 Sharpe 2.8 at 0.90–1.00×; x0.25 and x0 the only net gains | **held**, with the correction that the higher bar earns the same, not more |
| H2 window | w2500–3120 ahead ≥ 3 of 4 with more trades and net | w2500 2 of 4; w3120 3 of 4 with 9 trades and 0.85–0.89× | **falsified** on trades and net; w3120 is a quality trade-off |
| H3a time stop | shorter hold, ≥ 0.8× net, ≥ 3 of 4; fails if it cuts winners | hold 1: 0.26× net, shared entries +97k → +6k | **falsified** |
| H3b late entry | late cohort ≥ 70% win, gap-only ahead ≥ 3 of 4 | late cohort 75% on 4 trades but 3 better ones displaced; gap-only −56k | **falsified** |
| H3c open block | removes a losing cohort | removes +9.3k at 56% (97 per contract); +0.16 Sharpe | held, weakly |
| H4 session level | not ahead ≥ 3 of 4 | session_mean4 3 of 4, +0.12 Sharpe, forward-only neutral | the null survives in substance; one variant clears the bar by a hair |
| H5 combine | a combination beats its better part in ≥ 3 of 4 at 0.8× net | w3120 + open block only | one carried; none exceeds the exit alone |
| H6 price-conditional | passes are neutral-to-negative above 100 | all behind in 2 of 4 or fewer | **held** |

## What the engine gained, and what was checked

`Params.max_hold_sessions`, None by default: a position closes at the open
of the first bar of the session that many sessions after its entry
session, labelled `time`, unless a signal exit fired first; the audit
treats a time exit as an open-basis fill, `scaled.py` refuses the knob.
Self-test on two synthetic sessions (stop at the next open; a two-session
stop past the tape reproduces the no-stop run exactly; a signal exit
inside the entry session wins); 32 engine and 10 scaled self-tests pass;
`reproduce.py` 5 of 5 byte for byte, and it now reconstructs the phase,
session-mean and time-stop knobs from a summary, and knows the two study
directories.

## Limitations

- One low-price period, 25 base trades, four blocks of 12–24 sessions.
  "3 of 4 blocks" is a direction, and the February block is one week's
  turnover. The candidate bar was preregistered; it is not a confidence
  interval.
- Liquidity was excluded by instruction. The exit rule doubles turnover in
  the region where the book is thinnest; the trades it adds are the ones
  most exposed to the 250% participation stage one measured.
- The high-region comparison uses the same thresholds; a price-conditional
  configuration would keep B1 above 100, so "hurts the high region" is a
  statement about the rule's mechanism, not a cost of adopting it.
- w3900 is unjudged (warm-up), and H5 combined by Sharpe where the user's
  question was net; the post-hoc section shows what that missed and is
  labelled as post hoc.

## What this means for the user's question

*How to earn in the low region, liquidity aside:* close earlier. The exit
at 0.25σ is the one change that adds money — a fifth more net, from the
same entries, by being flat a day sooner — and it survives the tests this
sample allows. The higher bar and the longer window are ways to take the
same money with a better curve. The gap is not a trade. And all of it
together is 18% annualised against 66% above 100: the low region's edge
is what it is, and the question that decides whether any of this is worth
running is the one this stage was told to ignore.
