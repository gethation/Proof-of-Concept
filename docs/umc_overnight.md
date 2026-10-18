# UMC overnight as a second window for ccf_umc: results

Branch `umc-overnight`, 2026-10-18. Plan written first:
[`umc_overnight_plan.md`](umc_overnight_plan.md) (committed before any
backtest ran). Script `scripts/research/umc_overnight.py` (`feasibility`,
`backtests`, `posthoc`); outputs `data/runs/study_umc_overnight/`. Bars to
2026-10-15: 178 RTH sessions (68,534 bars), 179 overnight windows (53,327
rows). Every Sharpe below is daily, on one day index for every frame.

## The answer in four lines

1. **Feasible to measure, not yet shown feasible to trade.** The venue and
   its history exist and are clean (validate.py passes on every overnight
   row), but the book is wide -- a round trip costs 1.50% of notional against
   0.48% in RTH -- only 15% of the window's minutes print, and the bars carry
   no quote size, so whether 1,700 ADRs fill at the touch is unknown.
2. **Trading the window adds money, not quality.** Entries there are thin
   (median 1.2-1.7 ticks, 38-47% under one tick); exits there under the
   engine's own rule help a little (+0.2 Sharpe) and do not survive a 1.5-2x
   wider book. An exit rule that takes the reversion to the mean loses at
   every setting.
3. **The largest gain is not trading the window but measuring it.** The same
   RTH-only strategy, with the overnight quotes inside its rolling mean and
   sd, is +0.28 Sharpe and +33% net, ahead in 7 of 10 months and 9 of 10
   leave-one-month-out -- and it is not a shorter clock in disguise. It was
   not a hypothesis, so it is a candidate, not a result.
4. **Nothing in the configuration changes.** `ccf_umc_best` stays as it is.

## Phase 0 (`feasibility.json`)

| | RTH | overnight window |
|---|---|---|
| bars / day | 385 | 301 |
| ADR half-spread | ~0.5 c (in the measured 0.2317) | median 7.4 c, 48 bps; p25 4.9, p75 11.7, p90 17.4 |
| widest phase | -- | 08:45-09:00 15.9 c, 09:00-09:30 10.1 c, later 6.5-7.3 c |
| round trip, both legs | **0.48%** | **1.50%** (CCF half-tick 35% of it) |
| minutes with a print | ~all | 15% |
| ADR volume in the window | -- | median 47k/day (3k March, 129k June, 24k October) |

The window sits 0.17-0.21 spread units above the RTH sessions around it and
its spread is noisier inside a window (sd 0.49 vs 0.30). And it sees the gap:
of a deviation at an RTH close, 1.15 is left at the window's open, **0.16 at
its middle**, 0.17 at its close, and **0.56 at the next RTH open** (173 days;
on the 37 large days 1.07 / 0.40 / 0.24 / 0.40). The reversion the earlier
studies could not reach happens in Taiwan hours, against an overnight quote,
and is partly undone when New York opens.

## The preregistered runs (`variants.csv`, `cohorts.csv`, `monthly_*.csv`)

B0 = ccf_umc_best's cell on its own frame; B0p = the same cell on the
overnight frame with entries and exits held to RTH (the window changes only
the statistics); H1 = entries RTH, exits anywhere; H2 = H1 plus an overnight
exit threshold; H3 = entries and exits anywhere.

| variant | trades | net | Sharpe | months > B0 | LOMO > B0 | overnight exits |
|---|---|---|---|---|---|---|
| **B0** | 53 | 476k | 4.37 | -- | -- | -- |
| B0p w1560 | 69 | 632k | 4.65 | 7/10 | 9/10 | -- |
| H1 w1560 | 80 | 649k | **4.87** | 7/10 | 10/10 | 42 (53%) |
| H2 w1560 ox 0 / -0.5 / -1 | 86 / 95 / 95 | 543k / 372k / 130k | 4.30 / 3.33 / 1.46 | 7 / 3 / 2 | 5 / 0 / 0 | 57 / 74 / 74 |
| H3 w1560 | 109 | **916k** | 4.62 | 6/10 | 8/10 | 56 |
| B0p w2730 | 47 | 525k | 4.52 | 7/10 | 7/10 | -- |
| H1 w2730 | 55 | 591k | 4.76 | 7/10 | 10/10 | 33 (60%) |
| H2 w2730 ox 0 / -0.5 / -1 | 62 / 65 / 74 | 504k / 409k / 235k | 4.33 / 3.63 / 2.15 | 7 / 7 / 3 | 5 / 1 / 0 | 45 / 53 / 65 |
| H3 w2730 | 75 | 802k | 4.14 | 7/10 | 3/10 | 40 |

With every quoted ADR half-spread scaled (H4):

| | x1 | x1.5 | x2 |
|---|---|---|---|
| H1 w1560 | 4.87 / 649k | 4.44 / 627k | 4.34 / 609k |
| H1 w2730 | 4.76 / 591k | 4.68 / 585k | 3.88 / 599k |
| H3 w1560 | 4.62 / 916k | 3.93 / 829k | 4.32 / 862k |
| H3 w2730 | 4.14 / 802k | 4.01 / 833k | 3.55 / 861k |

Entries made in the window (H3), against the RTH-entered ones in the same run:

| | window-entered | RTH-entered |
|---|---|---|
| w1560 | 43 trades, 392k, **1.21 ticks**, 47% under one tick, 77% win | 66, 524k, 1.93, 32%, 88% |
| w2730 | 34 trades, 370k, **1.68 ticks**, 38% under one tick, 76% win | 41, 432k, 2.69, 22%, 98% |

## Verdicts

- **H1 -- half wrong.** The mechanism it predicted is wrong: the window is not
  a rare exit, it is where 53-60% of positions close, because the overnight
  quote overshoots often enough to clear the 3x wider gate. The size it
  predicted holds: +0.21 / +0.24 Sharpe on B0p, inside the +/-0.3 bound. The
  gain is cost-fragile -- at 1.5x the book it is -0.21 at w1560, at 2x -0.31
  and -0.64.
- **H2 -- rejected, cleanly.** Taking the reversion at the mean costs more
  than it captures, monotonically: every lower threshold, both windows, all
  three books. The 13-15 entries shared with B0 lose 11-74% of their net. The
  0.16-vs-0.56 gap path is real, but the quoted book eats it.
- **H3 -- holds as written.** The window-entered cohort is under 2 median
  ticks at both windows, with 38-47% of trades under one tick. It is
  net-positive in aggregate (+370-392k), which is why the variant's net nearly
  doubles B0's; but that is many thin trades, and Sharpe does not move
  (+0.24 at w1560, -0.23 at w2730).
- **H4.** H3's net gain over B0 survives 1.5x and 2x (802-916k against 476k);
  its Sharpe does not (3.55-4.32). H1 is marginal (above).
- **H5 -- passes the bar it set, which is not the binding one.** The median
  overnight fill is 1.3-2.1% of its day's window volume, well under 10%. The
  binding unknown is the size at the touch, which these bars cannot show.
- **H6 -- unresolved for H3.** w1560 and w2730 agree on H1 and H2; on H3 they
  agree on net and disagree on Sharpe.

## After the runs, not in the plan (`posthoc.csv`)

**The open is not the source.** Half to two thirds of the base runs' overnight
fills land in 08:45-09:30 (32-84% across all variants), the widest book. Opening the window at 09:30 instead: B0p 4.65 / 4.60, H1
4.81 / 4.81, H3 4.97 / 4.53 (w1560 / w2730), H3 net 1.02M / 880k. Nothing
depends on the first 45 minutes.

**The statistics effect is information, not a shorter clock.** The mixed
w1560 spans ~2.3 days; an RTH-only window of that span is ~890 bars. On the
RTH frame, w780 / 890 / 1170 / 1950 score 2.64 / 3.17 / 3.25 / 3.75 against
w1560's 4.37 -- the RTH-only optimum is where it always was. And B0p at w2730,
the same clock as RTH w1560, is still ahead (+0.15, 7/10 months, 7/10 LOMO).
B0p shares only 12-13 of B0's 53 entries and holds half as long (24h vs 47h).
Its months: Jan-Mar (the low-price region, where the earlier study found the
deviation resolving over the gap) +0.9 to +4.9 Sharpe, April, May and August
behind.

**Drawdowns.** On every bar, the overnight frames draw down 5.8-8.5% against
B0's 2.2%. That is mark-to-market at a bad quote: B0p's worst point is
2026-02-05 09:00, the TWSE open, one minute. On RTH bars only: 2.4-4.1%,
still above B0. B0's own equity has no bars in Taiwan hours at all, so its
drawdown there is unobserved, not absent.

## What it does not show, and the cost model's limits

- **Fills.** The overnight ADR fills at the next minute's time-averaged mid
  plus its time-averaged half-spread. A fill against size the book did not
  hold, or against a quote that moved inside the minute, is not modelled; the
  1.5x / 2x runs are a stand-in, not a measurement.
- **Size.** 1,700 ADRs a leg. Top-of-book size is not in IBKR's historical
  bars. A week of live snapshots in Taiwan hours would settle it.
- **CCF.** Charged one 0.5 tick throughout, as ccf_umc is (below 100 TWD the
  real tick is 0.1; see `ccf-low-price`). The same overcharge sits in every
  variant, and the low-price months are where B0p gains most.
- **Sample.** Nine and a half months, one refresh of overnight quotes
  (fetched 2026-10-18). Overnight ADR volume rose ~10x between March and
  June; the early months are a thinner market than the late ones.

## What to do with it

1. Keep `ccf_umc_best` as configured.
2. The candidate is B0p: overnight quotes in the statistics, execution in RTH
   only. It needs overnight data, not overnight liquidity, which makes it the
   only result here that does not depend on the unmeasured book. It needs its
   own preregistered study -- which statistic carries it (mean or sd), whether
   the +0.2 level offset matters, and forward months it has not seen.
3. Before any overnight execution, measure the touch: bid/ask size on
   OVERNIGHT through Taiwan hours for a week. H1 and H3 are worth revisiting
   only if the touch holds ~1,700 ADRs at the quoted spread.
