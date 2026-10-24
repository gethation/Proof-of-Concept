# ccf_umc and ozf_asx on one pool of capital: results

Branch `adr-umc-portfolio`, 2026-10-24. Plan, written round by round before
each ran: [`adr_umc_portfolio_plan.md`](adr_umc_portfolio_plan.md). Script
`scripts/research/adr_umc_portfolio.py` (`phase0`, `round1`, `round2`,
`round3`); outputs `data/runs/study_adr_umc_portfolio/`. Bars to 2026-10-15.

Scope agreed with the user first: the two existing strategies on their own
signals (U = `ccf_umc_best`, A = ozf_asx's best carry cell), one pool of
capital, the most net profit at a fixed capital as a frontier, ASX judged on
August-October, up to three rounds.

## The answer

At today's prices, with each leg's margin and losses funded where they land
and no credit for profit already made, the most profit a month (judged on
August-October) is:

| capital | UMC (CCF) | ASX (OZF) | ASX (VPF mini) | expected a month | full-sample net | max drawdown | daily Sharpe |
|---|---|---|---|---|---|---|---|
| 0.5M | 1 | 0 | 4 | 13.9k | 194k | -3.8% | 6.0 |
| 1M | 3 | 0 | 6 | 39.7k | 470k | -4.9% | 5.9 |
| 2M | 6 | 0 | 12 | 79.3k | 941k | -4.9% | 5.9 |
| 3M | 10 | 0 | 15 | 130.5k | 1,476k | -5.3% | 5.8 |
| 5M | 15 | 1 | 12 | 217.8k | 2,549k | -4.8% | 6.3 |
| 8.1M and up | 15 | 4 | 0 | 290.6k | 3,913k | -2.9% | 6.7 |

The rule: **UMC first, up to its capacity; then whole OZF contracts; then
VPF minis for what is left.** UMC earns 42.5k a month per million of capital
it needs today, ASX 18.6k; a contract needs 295k and 1.38M. ASX is worth
holding because it rarely needs capital at the same time UMC does (daily PnL
correlation 0.01; one pool needs 24-29% less than two accounts for the same
contracts), and because it is the only place money goes once UMC hits its
capacity. Above 8.1M, nothing in scope can use more capital.

Three things decide how much of this is real:

1. **Capacity.** UMC's cap of 15 CCF contracts is an estimate (a median fill
   at most 25% of CCF's volume in the five minutes around it). ASX's cap of 4
   OZF is 10% of ASX's printed overnight-window volume, and its touch size is
   still unmeasured.
2. **The rates are falling.** August-October is 45% of May-July for UMC
   (12.5k vs 27.7k a month per contract) and 25% for ASX (25.7k vs 101k).
3. **Size must follow price.** A fixed number of contracts needs more capital
   as the stocks rise: the same rule run on 31 July would have bought more
   contracts than August-October prices allowed at 1, 2, 3 and 5M.

## Round by round

**Round 1** -- five ways to split the capital (UMC only, ASX only, two
halves, one pool at equal capital, one pool optimised). UMC beat ASX at every
level (H1), the optimum filled UMC first (H2), one pool beat two halves
everywhere and saved 24-29% of capital, far more than the 5-15% predicted
(H3 half), past UMC's cap ASX was the next money (H4), the full-sample rates
put ASX first only at 1M and mixed at 2-3M (H5 partly), margin stress moved
nothing that matters (H6). Its capital model was then found optimistic: it
credited realised profit and priced contracts at the sample's own, lower
prices.

**Round 2** -- capital as it is today (U 295k, A 1.38M a contract) and three
ways to use it better. A bug in lining the two strategies' bars up (a closed
trade's need carried through the other's session) was found and fixed in
both rounds; round 1 did not move. Today's capital made ASX dearer (H7
holds: 0 OZF at 2M, 1 at 5M). First-come dynamic sizing added ~6% at 2-3M
and lost at 5M (H8 falsified). A lighter, 90th-percentile reservation earned
much more but needed more than the capital on 1-7 days (H9 holds: a margin
call, not an edge). VPF minis added 5-11% at 2M and below (H10 falsified),
and cost money above 5M where whole OZF fits.

**Round 3** -- the combined rule (R) above, the same rule run with July's
information (W), and R under rescaled books.

| capital | R vs round 2's fixed optimum | W (chosen 31 July) vs R, August-October | W's counts' need at Aug-Oct prices |
|---|---|---|---|
| 0.5M | +11.1% | +2.5% | 0.44M (fits) |
| 1M | +5.5% | +2.6% | 1.03M (over) |
| 2M | +5.5% | +16.2% | 2.05M (over) |
| 3M | +3.7% | +16.2% | 3.07M (over) |
| 5M | +1.9% | +10.7% | 5.14M (over) |
| 10M+ | 0 | 0 | 6.80M (fits) |

H11 holds. H12 holds: July's information gives the same order, and its extra
profit is exactly the leverage that July's lower prices allowed and October's
did not. H13 half falsified: doubling ASX's book still leaves it a positive,
smaller contribution (24.5k a month at 10M against 102.6k); UMC at 1.5x stays
positive (137k at its cap against 188k); every stress keeps the total
positive. A rescaled book changes the trades, not only their cost, because
the engine gates entries on it too -- which is why ASX at 1.5x is, at small
sizes, slightly ahead of 1x.

| stress (R's counts held) | 1M | 3M | 5M | 10M |
|---|---|---|---|---|
| none | 39.7k | 130.5k | 217.8k | 290.6k |
| ASX book x1.5 | 40.5k | 132.5k | 212.6k | 263.7k |
| ASX book x2 | 38.0k | 126.4k | 194.9k | 212.5k |
| UMC book x1.5 | 29.5k | 96.7k | 167.1k | 239.9k |
| both x1.5 | 30.3k | 98.7k | 162.0k | 213.0k |

## Also seen

- Project Lux's live ccf_umc parameters (w2500, e1.0/x0.25) earn 34.2k a
  month per million of required capital in August-October, against
  ccf_umc_best's 48.6k (round 1's capital model; U_live sensitivity in
  `round1.csv`). On these bars the tracked configuration is the better use of
  the same money.
- The combined book's drawdown is 3-6% of capital at every level; its daily
  Sharpe is 5.8-6.8 against ~5.0 for UMC alone.

## What it does not show

- Margin is assumed (TAIFEX stock futures 13.5%, IBKR 50% Reg T); at 20.25%
  TAIFEX nothing in the ordering moves.
- Capital moves between the TAIFEX broker and IBKR only while flat; the
  sums assume that, which in practice means planned transfers.
- Each leg's loss inside the other market's session is unobserved (the
  frames have no bars there), so the requirement is understated by however
  far a leg moved while its pair was shut.
- VPF minis are priced off OZF's trades at a twentieth, with VPF's fee; VPF
  itself has 50 days of prints.
- Skipped trades in the dynamic schemes are simply absent; the engine, flat,
  might have entered again.

## What to do with it

1. To deploy now at a given capital, use the table above, re-sizing as prices
   move: the requirement is a multiple of each contract's current notional.
2. Expect August-October rates, not the full sample's, and watch them: both
   strategies have been falling for three months.
3. Before putting more than one OZF contract to work, measure ASX's
   overnight touch size at the Taiwan open; before more than ~15 CCF
   contracts, measure CCF's book at those hours.
