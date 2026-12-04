# SRF basket spread: hypotheses, written before the runs

Recorded 2026-11-28 on branch `srf-basket`, before any SRF-basket number was
computed. The user's question: is idea #4 of
`reports/跨市場配對標的與策略發想.md` (TAIFEX 0050 ETF futures against a TX +
QFF hedge, the same z-score reversion as ccf_umc) a feasible, profitable
trade?

## Why it might work, and why it might not

ccf_umc earns because one leg (CCF at night) is a retail-driven book with few
arbitrageurs. SRF, the mini 0050 futures (1,000 units, launched for retail),
has grown into such a book at night: 636 trades on 2026-01-15, ~21k on
11-25. At night there is no 0050 cash market to arbitrage it against, only
TX and QFF, which together span 0050 (TAIEX plus extra TSMC weight).

Against it: the tick. SRF and NYF quote in the ETF tick, 0.05 TWD at 0050's
66-107 TWD in 2026, i.e. 5-7.5 bps a tick, against 0.3 bps for TX. TX-vs-EWT
(stage 0 on branch `tx-ewt`) showed that a spread between two deep Taiwan
index instruments is a one-minute latency trade; SRF is only worth more if
its retail book wanders further and for longer than that. The basket is also
not a twin: Taiwan 50 vs TAIEX weights drift, so the residual may trend.

## Data (stage 0)

- SRF, NYF (0050 futures, 10,000 units), TX, QFF and CDF from the 213 cached
  TAIFEX tick zips in the main checkout (`data/raw/taifex_time_sales`,
  2026-01-02..11-27), outright trades only, 1m bars per contract month,
  both sessions. Builder: `scripts/research/srf_basket_bars.py`.
- Zip D holds D's night session (D-1 17:25 .. D 05:00) and D's day session;
  both belong to trade date D.
- Contract per product and trade date: the front month, except on its last
  trading day (from the data), when the next month is used for that whole
  trade date. All five products expire on the same day.
- Dividends: TAIFEX adjusts these contracts by equity (the holder is paid the
  cash dividend), so prices are forward-adjusted by the cumulative dividend
  from the ex-date's trade date on: SRF/NYF +1.0 from 2026-01-22, +0.6 more
  from 07-21 (0050); QFF/CDF +6 from 03-17, +6 from 06-11, +7 from 09-16
  (TSMC). TX is not adjusted (it prices dividends in).
- Frame: every minute of 17:25-04:59 and 08:45-13:44 in which TX printed,
  the other legs forward-filled within the session (trade date + session)
  from their last print in it; a spread starts in a session at its legs'
  first prints. Whether the thin leg printed in a fill minute is recorded.
- Segments: a new segment starts at the first bar of each monthly expiry
  trade date (all legs roll together) and after any calendar gap over 3.3
  days (Lunar New Year, the July hole). Rolling windows do not span segments
  and positions are closed at a segment's last bar (stage 0 does not model a
  roll).

## Spreads

Betas: OLS without intercept of 5-minute log returns of the thin leg on TX
(and QFF) over the previous 5 trade dates, refitted each trade date and
applied to that date's whole rolling window (only earlier dates feed it).

- **S1**: `ln SRF - b * ln TX`.
- **S2**: `ln SRF - b1 * ln TX - b2 * ln QFF`.
- **N2**: `ln NYF - b1 * ln TX - b2 * ln QFF` (NYF as the thin leg).
- Descriptive only (M1/M2, no kill rule): **D1** `ln SRF - ln NYF` and
  **D2** `ln QFF - ln CDF`, the same underlying at two sizes.

## Costs (per side, bps of the thin leg's notional; hedges weighted by |b|)

- SRF: half the ETF tick (0.05 at >= 50 TWD, 0.01 below) + 0.002% tax +
  NT$88 fee per contract at 1,000 units. NYF: the same at 10,000 units.
- TX hedge sized on MTX: half a 1-point tick + 0.002% + NT$88 at x50.
- QFF: half its stock-futures tick + 0.002% + NT$88 at x100.
- NT$88 is the repo's stock-futures convention, not a quote. On SRF it is
  9-13 bps of notional, more than the tick, so SRF is also reported at a
  NT$30 fee; that column is descriptive and does not decide.

## Positive control

The toy below, on ccf_umc (CCF vs UMC, the main checkout's bars), w1560 e1.5
at k = 0, must reproduce the engine's `ccf_umc_best` (trades within 20%, mean
gross bps within 25%; engine numbers read from its `trades.csv`) before any
SRF number is read. Same rule as tx-ewt's amendment 2.

## Stage-0 metrics

- **M0**: median rolling sd of the spread over the median round-trip cost.
- **M1**: median |s - mean| at the bar where |z| first crosses 1.5, over the
  median round-trip cost.
- **M2**: median share of that deviation left 1, 5, 30 and 995 minutes later.
- **M3 toy trade** (the engine's rule): w = 995 and 1990 bars (one and two
  trading days); short when `z - d/sd > e`, cover when `z + d/sd < -0.5`
  (mirrored for longs), d = the per-side crossing cost; e = 1.5 and 2.0;
  fills at the close k = 0, 1 or 5 bars after the signal; net bps per trade
  at 1x, 1.5x and 2x cost; sub-tick share = trades whose gross capture is
  below one thin-leg tick; share of fills where the thin leg printed; entries
  by session.

## Kill rules (stage 0)

The idea is dropped if S1, S2 and N2 all fail the same rule:

- **K0**: M0 below 1.5.
- **K1**: M1 below 2.
- **K2**: net per trade at k = 5 and 1x cost not positive in any of the 4
  cells (2 windows x 2 thresholds).
- **K3**: M2 at 5 minutes below 0.5 (a latency trade).
- **K4**: every cell that passes K2 has a sub-tick share above 15%.

Everything else (k = 0/1, cost multiples, NT$30 fee, sessions, months, D1,
D2) is descriptive.

## Amendment, 2026-11-28, forced by the positive control, before any SRF number

The first run stopped at the control: 63 trades, gross 168.9 bps against the
engine's 80 / 134.5 (outside both tolerances). The toy had dropped a trade
still open when the sample ends, where tx-ewt's calibrated toy marks it to
the last bar. Restored that; the control then gives 64 trades, gross 167.9
bps, held 46.9 h (engine 46.9 h) and passes, at the edge of both tolerances
as it did for tx-ewt. Nothing else changed.

## Stage 1, only if stage 0 survives

The spread as a registered pair through the engine and `validate.py`; quotes
for the SRF night book (Lux's Fubon pipeline records CCF's five levels; SRF
would have to be added); the real Fubon fee for SRF and NYF; walk-forward,
leave-one-month-out, +1/+5 fills, 1.5-2x cost, sub-tick share <= 15%.

## Stage 0 result, 2026-11-28

Run: `scripts/research/srf_basket_bars.py` (213 zips, none partial, 1,358,725
bars) then `scripts/research/srf_basket_stage0.py`; outputs in
`data/runs/study_srf_basket/stage0_*` and `run.log`. Frame 209,456 TX
minutes, 213 trade dates, 11 monthly expiries (all five products agree), 17
segments. At night SRF printed in 62.9% of minutes (53.1% in 01..06, 74.8%
in 07..11), NYF 54.7%, QFF 70.0%. SRF median 98.85 TWD: the 0.05 tick is
5.06 bps, the NT$88 fee 8.90 bps of SRF and 0.89 of NYF. Betas: S2 b_TX
0.744, b_QFF 0.105 (medians).

**Verdict: killed.** S1, S2 and N2 all fail K0, K1, K2 and K4; only K3 passes.

| spread | M0 sd / cost | M1 dev / cost | best net at +5, 1x | net at +0, 1x |
|---|---|---|---|---|
| S1 | 0.61-0.88 | 0.93-1.28 | -24.4 bps | -6.3 to -9.4 |
| S2 | 0.41-0.59 | 0.65-0.88 | -28.6 | -9.3 to -13.1 |
| N2 | 0.92-1.30 | 1.42-1.95 | -9.9 | +1.1 to +3.4 (t <= 0.8) |

The spread's whole one-day sd (12-21 bps) is about one round trip (13 bps
with NYF, 24-30 with SRF). Gross per trade is 15-22 bps at the signal bar's
close, 5-10 at +1 and -2 to +4 at +5: most of the "deviation" is gone a
minute later, the thin leg's bounce inside a 5-bps tick. Sub-tick share is
21-46% in every cell. The NT$30-fee column does not rescue SRF (+0 at best
+6 bps, +1 negative everywhere). M2 persistence (0.86-0.92 at 5 minutes)
passes only because the forward-filled thin leg often has not printed again.

D1 (SRF vs NYF) and D2 (QFF vs CDF): sd 4.6 and 12.2 bps, persistence 0.06-
0.11 at 5 minutes. Same underlying at two sizes is held within a tick.

After the run, not preregistered, pooled over cells: night entries are where
the money would be (N2 night gross +6.5 bps at +5, day -1.8; S1 night +5.6,
day -3.8), as the retail-night-leg story says, but still below cost (N2
night net -6.9 at +5, -1.5 at +1, +8.3 at +0). It is a fill-within-a-minute
trade, like TX vs EWT.

Not checked: real SRF/NYF quotes (trades only; the bounce reading is an
inference from the +0 to +1 collapse), Fubon's actual fee, 2025.
