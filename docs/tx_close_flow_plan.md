# TX closing and settlement flow: hypotheses, written before the runs

Recorded 2026-11-28 on branch `tx-close-flow`, before any TX close-window
number was computed. The user's question: is idea #3 of
`reports/跨市場配對標的與策略發想.md` (mechanical end-of-day flow in TAIEX
futures: leveraged-ETF rebalancing and the settlement averaging window) a
feasible, profitable trade after costs?

## Mechanisms

1. **Leveraged/inverse ETF rebalancing.** A daily-reset fund with leverage L
   must trade `AUM * L * (L - 1) * r` after a day's index return r, in the
   direction of r (00631L, L = 2; 00632R, L = -1, also buys on up days).
   00631L grew from roughly NT$40bn (assumed, see Data) to NT$318.5bn on
   2026-11-11, so the flow per 1% index move grew from ~NT$0.8bn to ~NT$6.4bn,
   about 800 TX contracts at TX ~40,000. Where it is executed is not public;
   the cash close is the 13:25-13:30 call auction and TX trades to 13:45.
   Prediction: the TX return after the signal time has the sign of the day's
   return, and the effect grows with AUM over 2026.
2. **Settlement averaging.** TX and TXO (monthly, Wednesday and Friday
   weeklies) settle on the arithmetic mean of TAIEX over 13:00-13:30 (samples
   after 13:00 to 13:25 plus the closing index). Holders of expiring
   positions and option dealers trade the window; pressure inside it may
   reverse after 13:30. Prediction: on settlement days the 13:00-13:30 move
   partly reverses over 13:30-13:45, more than on other days.

Why it might not work: both are widely known in Taiwan (00631L's size is in
the press weekly), TX is the deepest book in Taiwan, and the flow may be
executed inside the call auction (no futures footprint) or spread over the
afternoon.

## Data (stage 0)

- TX and MTX day session 08:45-13:45, outright trades only (calendar-spread
  legs excluded), from the cached TAIFEX time-and-sales zips in the main
  checkout (`data/raw/taifex_time_sales`, 213 trade dates
  2026-01-02..11-27). 1m bars per contract month, minute = trade time
  floored. Builder: `scripts/research/tx_close_flow_bars.py`.
- Traded contract per day: the front month, except on its last trading day
  (it stops at 13:30) when the next month is used for the whole day. Returns
  across days are taken within one contract, so no roll jump enters r.
- Zips are checked for the partial-zip trap (no rows on their own trade date)
  and the 2026-07-01..07-06 hole is excluded if present.
- 00631L AUM (secondary analysis only): log-linear interpolation of
  2026-04-16 NT$101.6bn, 2026-05-31 NT$150bn, 2026-06-12 NT$200bn,
  2026-07-03 NT$254.0bn, 2026-08-05 NT$272.7bn, 2026-11-11 NT$318.5bn
  (press and issuer pages), with **2026-01-02 NT$40bn assumed** (beneficiaries
  rose from ~40k at the start of the year to 130k+ by May; no AUM figure
  found). Flat after 11-11.

## Clock

Bar t is labelled by its start minute; P(t) = close of bar t. "13:30" is the
close of the 13:29 bar (last trade before the cash close). Fills: +0 = close
of the signal bar, +1 = close of the next bar, +5 = close five bars later.
Exit = close of the 13:44 bar (last trades of the day session).

## H1: rebalancing momentum (primary)

- Signal `r_d = ln P_d(13:29) - ln P_{d-1}(13:29)`, same contract.
- Primary window A: enter at 13:29 (+0) / 13:30 (+1) / 13:34 (+5), exit 13:44.
  Outcome `y_d` = log return of the window, in bps.
- Secondary windows (descriptive, not used for kill rules): B = 13:24 -> 13:29
  (auction window), C = 12:59 -> 13:29 (signal measured at 12:59 for C).
- Rule: long if `r_d >= k`, short if `r_d <= -k`, flat otherwise. Primary
  k = 0.5%; k = 0 and 1% reported.
- Mechanism check M1: slope of y on the AUM-scaled flow `F_d = 2 * AUM_d * r_d`,
  and the slope of y on r in 2026-01..06 vs 2026-07..11. The mechanism
  predicts the second half's slope is larger.

## H2: settlement reversal

- Day sets: M = TX monthly last trading days (from the data); W = other
  Wednesdays and Fridays (weekly TXO expiries); N = Mon/Tue/Thu not in M.
- `y1 = ln P(13:29) - ln P(12:59)`, `y2 = ln P(13:44) - ln P(13:29)` (fills as
  above for y2).
- Rule R2: at 13:29 (+0/+1/+5) take `-sign(y1)`, exit 13:44, on every day;
  compare M+W against N.
- Joint regression reported: `y2 = a + b*r + c*y1 + d*S*y1`, S = 1 on M+W.

## Costs (per side, sized on MTX)

Half a 1-point tick + 0.002% tax + NT$88 fee per contract at multiplier 50
(the tx-ewt convention). At TX 40,000 that is ~0.85 bps per side, ~1.7 bps a
round trip. The 13:30-13:45 book may be wider than one tick and is not
measured (trades only), hence the 2x stress is the deciding cost.

## Kill rules (stage 0 stops if any fails)

- K1: window A at +1, OLS slope of y on r has t >= 2.
- K2: rule A (k = 0.5%) at +1 fill and 2x cost has mean net > 0 bps per trade.
- K3: not carried by a few days: dropping the 5 largest |r| days keeps the
  slope's sign with t >= 1.5, and both halves (01..06, 07..11) have the same
  sign of mean net at +1, 1x cost.
- K4 (H2 only): R2 on M+W at +1 and 2x cost has mean net > 0 with t >= 2,
  and the M+W minus N difference has t >= 2; otherwise there is no
  settlement-specific effect (a generic close reversal is reported under H1).

H1 and H2 are judged separately; one may pass while the other is killed.
Only the primary cells decide; every other number is descriptive, and with
three windows, three thresholds and three delays the descriptive cells are
expected to throw up a t > 2 by chance.

## If stage 0 passes

Stage 1 would need quotes, not trades, for the 13:30-13:45 book (Lux records
Fubon's five-level CCF book; the same pipeline would have to record MTX/TX),
a TXO-expiry calendar check for holiday-shifted expiries, and a walk-forward
on 2025 data, which the cache does not hold.

## Results, 2026-11-28

Run: `scripts/research/tx_close_flow_bars.py` (213 zips, none partial, 291,201
bars) then `scripts/research/tx_close_flow_stage0.py`; outputs in
`data/runs/study_tx_close_flow/stage0_{report.txt,cells.csv,days.csv}`.
213 day sessions 2026-01-02..11-27 (the July hole is a missing-zip gap, no
partial file). Liquidity is not the issue: TX prints in 99.5-100% of the
window minutes and trades a median 3,915 times between 13:30 and 13:44 (MTX
3,779). Cost at 1x is 1.46 bps a round trip (median).

**Verdict: both hypotheses killed.**

- H1, window A at +1: slope 0.77 bps per 1% of r, t 1.23 (K1 FAIL). Rule
  k = 0.5% at 2x cost: -0.68 bps over 159 trades (K2 FAIL). Without the 5
  largest |r| days t 1.23; halves +3.61 bps (89 trades) vs -2.65 (70)
  (K3 FAIL). At +5 every cell is negative.
- M1 contradicts the mechanism: slope on AUM-scaled flow t 0.14; slope on r
  3.21 (t 3.76) in 01..06 at median AUM ~NT$94bn, -0.82 (t -0.91) in 07..11
  at ~NT$291bn.
- H2: fading 13:00-13:29 on M+W at +1, 2x: -2.56 bps (t -1.27); M+W minus N
  gross +2.30 bps (t 0.82) (K4 FAIL). Monthly expiries alone (12 days) fade
  +6.88 bps at 1x (t 1.30): too few days to mean anything.
- Placebo P (12:30-12:44, same rule): slope 1.95 (t 2.90), larger than
  window A's, rule net ~0. The day's return predicts the next 15 minutes at an
  arbitrary afternoon time as well as at the close: generic intraday
  momentum, not a close-specific flow.

Post-hoc checks (`scripts/research/tx_close_flow_stage0_checks.py`,
`stage0_checks.txt`, not preregistered):

- Window A's monthly slope rose with AUM through June (Jan -0.4, Apr +3.9,
  Jun +5.7 at NT$207bn), then fell (Jul +0.5, Sep +1.4, Oct +0.7, Nov -2.3).
  The 07..11 loss is not the crash days: without |r| > 3% days 07..11 has
  slope +0.65 (t 0.35); Spearman over the half -0.017 (01..06 +0.251).
- In 07..11 the slope shows up earlier instead: C (13:00-13:29) +3.73
  (t 2.74, rule +6.25 bps at 2x, t 1.84), B (13:25-13:29) +0.83 (t 2.08),
  but the placebo also rose (+2.50, t 2.43). Consistent with the flow being
  executed or front-run before the cash close as the fund grew, and equally
  with a trending second half; one of many post-hoc cells, not a candidate.
- Best case, 01..06 at 2x cost: +2.31 bps a trade (t 1.87), about NT$400 per
  MTX contract per trade at TX 35,000. It did not survive into 07..11.

Not checked: the 13:30-13:45 book (trades only, so the 2x stress stands in
for a wider spread), 2025 data (not in the cache), holiday-shifted weekly
expiries, 00631L's actual execution times and any change in them during 2026.
