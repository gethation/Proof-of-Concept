# ccf_umc below 100 TWD: hypotheses, written before the runs

Recorded 2026-09-08 on branch `ccf-low-price` (worktree
`.claude/worktrees/ccf-low-price`, cut from `main` c1e4b41), before
`scripts/research/ccf_low_price.py` was run. The question is the user's:
*why does the baseline not make money while CCF trades in its low price
region, and what would?* This round is the first stage — the diagnosis. A
strategy for the region is the second stage and is not designed here.

## What "low price" is on this sample

The spread frame runs 2026-01-06 → 2026-09-05, 156 NYSE RTH sessions. CCF
opened the year near 50 TWD, held 53–82 through April, and crossed 100 TWD
for good on 2026-05-13 00:58 Taipei (three brief dips back below 100 on
05-11 and 05-13, none longer than a few minutes). The first 76 sessions are
therefore the low region and the last 80 the high one, and on this sample
*low price* and *January–mid-May* are the same set of bars. No slice of the
data can tell the price channel from the calendar; only a counterfactual
that moves one and not the other can, and the design below is built around
that.

The line is not arbitrary: **100 TWD is a TAIFEX tick boundary.** Single
stock futures inherit the underlying's tick schedule — 0.05 TWD from 10 to
50, 0.1 from 50 to 100, 0.5 from 100 to 500 — and CCF's own prints confirm
it: 99.9% of 1-minute closes in [50, 100) sit on the 0.1 grid and 20.5% on
the 0.5 grid (one in five is chance), against 99.8% on the 0.5 grid at or
above 100. Two thirds of non-zero 1-minute changes below 100 are exactly
0.1 TWD; above 100 they are 0.5.

The registry (`lib/pairs.py`) carries one CCF regime for all dates: tick
0.5 TWD and a displacement of 0.2317 spread units measured at 121.50 —
measured in June–August, in the 0.5 tier, from live quotes, and validated
against live fills to ~1%. The engine rescales it per bar as
`0.2317 × 121.5 / price`, which is exactly right *within* the 0.5 tier and
wrong below it: at 60 TWD it charges a half-width of 0.28 TWD per share
where the market's tick was 0.1. That is the first thing to test, not the
last, because everything the baseline recorded about the low region — its
13 trades, +33k net, three losing months of four, its 25% share of trades
under one "tick" — was measured under that cost model.

The baseline's low-region record, as recorded: Jan 3 trades / −2.9k, Feb
1 / −5.1k, Mar 3 / +4.1k, Apr 6 / +37.4k; median gross 63–171 bps of notional
against a median round-trip cost of 93–125 bps. The high region: May–Sep 35
trades, +434k, median gross 131–238 bps against 51–66 bps of cost.

## Hypotheses and what would falsify each

The base cell is B1 = w1560 e1.5/x0.5 (`ccf_umc_best`). The low region is
scored on four blocks — January, February, March, April-to-May-13 — and the
high region on four — May-13-to-June, July, August, September. Every claim
about the low region is a claim about those four blocks, not about the
full-sample number.

**H1 — the low region is priced against the wrong tick.** *Premise test:*
in the 0.1 tier the CCF book is about one tick wide, as it is in the 0.5
tier (where 99.1% of non-zero trade-to-trade changes were one tick and the
live book was one tick 98.2% of the time): on the front-month time & sales
inside the RTH window, ≥ 95% of non-zero consecutive-trade price changes are
one tick and the Roll half-spread is ≤ one tick. *Consequence test:* re-run
B1 with a price-tiered schedule — tick and displacement chosen per bar by
the CCF price tier — where each tier's half-width is
`max(tick / 2, Roll half-spread in that tier) + the ADR's half-cent`
(0.0316 TWD per share, the part of the registered 0.2317 that is not the
CCF half-tick; the ≥ 100 tier reproduces the registry exactly, so the high
region is unchanged bit for bit). *Predicts:* the low region's Sharpe is
ahead in ≥ 3 of its 4 blocks and its net turns clearly positive, with the
same or more trades. *Falsified* if the low-tier book is ≥ 5 ticks wide (then
0.5 TWD was right by accident), or the tiered re-run is ahead in fewer than
3 of 4 low blocks.

**H2 — it is the cost, not the trades.** The baseline's own low-region fills,
re-priced at the tier-correct cost with nothing else changed, are a
profitable cohort. *Predicts:* the re-priced cohort's net is positive and its
median per-contract edge is above one 0.1 tick (200 TWD). *Falsified* if the
re-priced cohort's net stays ≤ 0 — then the low region's trades are bad
trades, not over-charged ones, and H4 is the live hypothesis.

**H3 — the flat fees are a minority.** Notional targeting buys 8–9 contracts
at 60 TWD against 3–4 at 140, so TAIFEX's 88 TWD per contract and IBKR's
$0.005 per share roughly double in bps of notional. *Predicts:* under the
tier-correct model the two flat fees together are < 25% of the low region's
round-trip cost — a real, permanent handicap of the low price, but not the
one that decides the sign. *Falsified* if they exceed crossing in the low
tier.

**H4 — the low region is a different regime, not a different price.** Even at
equal cost the January–April deviation reverts less: the pair earned less
gross per trade there under the recorded model (median 63–171 bps against
131–238). Three tests, each of which moves cost without moving the calendar:
(a) the displacement-scale sweep on the tiered schedule (×0.5 … ×3), each
region scored on its own sessions, so the two regions are compared at
matched round-trip bps; (b) the deviation's life cycle by region — AR(1)
half-life within the session, the overnight change regressed on the
previous close's deviation, the size of the open step, the share of the
deviation reverted by the close — against the baseline's own mean and sigma;
(c) the high region degraded to the low region's price: every price in the
frame divided by 2.2 (140 → 64 TWD), CCF rounded to the 0.1 grid and the ADR
to the cent, the tiered schedule then charging the 0.1-tier book and the
contract count rising with it — the price channels moved together, the
calendar not at all. *Predicts (if H4 is true):* at matched cost the low
region's Sharpe is below the high region's by more than 1.0 at every scale;
the half-life is longer and the overnight recovery slope weaker in the low
region; and the degraded high region keeps within ±0.5 Sharpe of its actual
self, so the price channels do not reproduce the low region's record.
*Falsified* if at matched cost the two regions are within ±1.0 Sharpe or
their ordering flips across scales.

**H5 — the wrong tick gates the entries.** The entry gate is shifted by
`displacement / sigma`; with the half-width overstated 3× below 100, the
low region needs a deviation of roughly 2.1 sigma to trade where the high
region needs 1.8, and took 13 trades in 76 sessions against 35 in 80.
*Predicts:* median `gap_z` in the low region is ≥ 1.5× the high region's
under the registry and comparable under the tiered schedule; the tiered
re-run adds entries in the low region, and the added cohort is net positive
with win rate ≥ 60%. *Falsified* if the added cohort's net is ≤ 0.

**H6 — the low region's book is too thin for the size.** The RTH minutes with
no CCF trade at all are 61–76% of the frame in January–April against 29–32%
in June–July, and the strategy's notional target buys 8–9 contracts there.
*Predicts:* the strategy's contracts per trade exceed the median CCF volume
per RTH minute in that month — participation over 100% — so a one-tick book
is not available at the strategy's size, and even the tier-correct result is
optimistic. This is a bound on H1's answer, not a test of it. The
falsification of "liquidity is not the problem" is participation below 30%
(the old research log's threshold).

## What each outcome means for the second stage

- H1 and H2 hold, H4 fails: the low region did not fail, the cost model did.
  The second stage is (i) the tier schedule into the registry, which changes
  `ccf_umc_best` and has to be a deliberate configuration change, and (ii)
  sizing against the thin book (H6), which is the real constraint at low
  prices.
- H1 holds but H4 also holds: the tick correction is necessary and not
  sufficient; the second stage needs a regime-aware rule, and the life-cycle
  numbers in H4(b) say which lever.
- H1's premise fails (the low-tier book is several ticks wide): the registry
  is wrong in the other direction and the measured Roll half-spread is the
  number to carry, not the half-tick; H2–H5 are re-read with that
  displacement.
- H2 fails: the trades themselves lose at any cost; the second stage is
  about the signal, and H4(b) is the place to start.

## Protocol

- Everything is measured on the tiered schedule *and* on the registry, side
  by side, so the reader can see exactly what the tick correction moved.
- The time & sales measurement (H1 premise, H6) is made on the front-month
  contract only, inside the RTH minutes the spread frame trades, per tier
  and per month.
- A tiered ccf_umc is registered as its own pair (`ccf_umc_tiered`) rather
  than by editing `ccf_umc`: `main`'s tracked run must not move until the
  registry change is made on purpose. The engine capability (a price-tier
  schedule on `PairSpec`, resolved per bar) is default-off and pinned
  bit-identical by a self-test.
- Robustness of the H1 consequence across cells: windows {780, 1560, 2500}
  × entry {1.0, 1.5, 2.0} × exit {0.25, 0.5}, low-region Sharpe tiered
  against registry, so the answer is not a property of one cell.
- No parameter is re-fitted for the low region. The second stage, if it
  designs a rule, will need its own walk-forward.
