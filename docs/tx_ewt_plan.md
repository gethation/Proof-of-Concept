# TX night session vs EWT: hypotheses, written before the runs

Recorded 2026-11-28 on branch `tx-ewt`, before any TX-vs-EWT number was
computed. The user's question: is the spread between TAIFEX's TAIEX futures
in the night session and EWT (iShares MSCI Taiwan, NYSE Arca) a feasible,
profitable trade in the ccf_umc mould?

## Why it might work, and why it might not

During US regular hours Taiwan's cash market is shut. Two live prices carry
the same Taiwan equity risk: TX in the TAIFEX night session (388 of 390 US
minutes print, 11-03..11-25) and EWT, whose NAV is stale and whose market
makers quote it off futures and TSM. ccf_umc earns because one leg (CCF at
night) is a retail-driven book with few arbitrageurs. Here both legs are deep,
and EWT's market makers hedge with exactly these futures, so the residual may
be quote noise inside a tick. The two indices also differ: EWT tracks MSCI
Taiwan 25/50 (TSMC capped), TX tracks TAIEX (TSMC uncapped), so the naive
spread carries TSMC's performance against the rest of the market, which
trends rather than reverts.

## Data (stage 0)

- TX: front month (third-Wednesday roll, weeklies and spreads excluded), 1m
  bars built from the cached TAIFEX time-and-sales zips 2026-01-02..11-27
  (`data/bars/taifex/tx1_1m_ticks2026.csv`). Same builder for QFF.
- EWT and TSM: tvdatafeed anonymous 1m TRADES, which reaches back only to
  2026-11-09 (~14 US sessions). Stage 0 therefore runs on 11-09..11-27.
- USDTWD: FX_IDC splice, known-time as-of (`lib/fx.py`).
- Frame: US RTH minutes where TX, EWT and FX all exist (QFF too for S2).

## Spreads (only these)

- **S1 naive**: `log(TX) - log(EWT * USDTWD)`, one-for-one notional.
- **S2 TSMC-neutral**: `log(EWT * USDTWD) - b1*log(TX) - b2*log(QFF)`, where
  b1, b2 come from an OLS of 5-minute log returns of EWT*FX on TX and QFF over
  the previous 5 overlap sessions, refitted each session and applied to the
  whole rolling window (no hindsight: a session's betas use only earlier
  sessions). Stage 0 has 14 sessions, so S2 starts on the 6th.

## Costs (per side, bps of each leg's notional, sized on MTX)

- MTX: half a 1-point tick + 0.002% tax + NT$88 fee per contract.
- EWT: half a 1-cent tick (no quotes at stage 0) + IBKR tiered fee
  (`lib/ibkr_fees.py`).
- QFF (S2 only, weighted by |b2|): half its tick + tax + NT$88 per contract.
- Round trip = 2 x the sum over legs. FX conversion is not charged (the
  project's default notional-FX book).

## Positive control

The same metrics are computed for ccf_umc (CCF vs UMC, the repo's bars) on the
same dates. A working pair must look different from a dead one on these
numbers; if ccf_umc fails them too, the metric is wrong, not the idea.

## Stage-0 metrics

- **M1 size**: median |s - mean| at the bar where |z| first crosses 1.5, in
  bps, against the round-trip cost.
- **M2 persistence**: the share of that deviation still present 1, 5, 30 and
  390 minutes later (median of deviation(t+k) / deviation(t) at crossings).
- **M3 toy trade**: rolling mean and sd over w = 390 and 780 overlap bars;
  enter at |z| >= 1.5 or 2.0, exit at |z| <= 0.5; fill at the close k = 1 or
  5 bars after the signal; net bps per trade after round-trip cost at 1x, 1.5x
  and 2x; and the share of trades whose gross capture is below the round-trip
  cost.

## Kill rules (stage 0)

The idea is dropped, and stage 1 not started, if any of these holds for both
S1 and S2:

- **K1**: median entry deviation (M1) below 2x the round-trip cost.
- **K2**: net per trade at k = 5 fills and 1x cost is not positive in any of
  the 4 cells (2 windows x 2 entry thresholds).
- **K3**: median persistence at 5 minutes (M2) below 0.5, i.e. most of the
  deviation is gone before a 5-minute-late fill: a latency trade.

## Amendment, 2026-11-28, still before any TX-vs-EWT number

The user opened the IBKR API mid-session, so the IBKR series replaces the
tvdatafeed one before stage 0 runs:

- EWT TRADES and BID_ASK and TSM TRADES 1m RTH bars for 2026-01..11
  (`scripts/research/tx_ewt_fetch_ibkr.py`, `data/bars/ibkr/`). Stage 0 runs
  on the whole TX sample (2026-01-02..11-27) instead of 11-09..11-27.
- EWT cost per side = that bar's quoted half-spread ((avg_ask - avg_bid) / 2)
  instead of the 1-cent assumption, plus the IBKR fee.
- Metrics, spreads, windows, thresholds and kill rules are unchanged. The
  14-day tvdatafeed series is used only to cross-check the IBKR trades on the
  overlap.
- Months are reported separately, and sessions whose rolling window spans the
  2026-07-01..07-06 TAIFEX hole or Lunar New Year are not traded.

Note to amendment 1: IBKR refused EWT BID_ASK, MIDPOINT and BID (error 162,
no NYSE Arca quote permission on the account); TRADES came through (92,070
bars from 2025-12-18). The EWT cost therefore stays the original plan's
1-cent spread (half a cent per side), stressed by the 1.5x and 2x columns.

## Amendment 2, 2026-11-28, forced by the positive control, still before any TX-vs-EWT number

The first toy-trade code failed the positive control: on ccf_umc it lost
money (w1560 e1.5: 88 trades, gross 67 bps, net +12 bps at the signal fill,
-5 at +5 bars) where the engine's `ccf_umc_best` makes 80 trades at gross 134
/ net 82 bps, holding 47 h. The toy, not the pair, was wrong: it exited at
|z| <= 0.5, while the project's engine exits a short on `z + d/sd < -x`
(through the mean to the far side) and enters on `z - d/sd > e`, with d the
crossing cost (half the TW tick + the overseas half-spread) in spread units;
and its frame keeps every overseas RTH minute with the TW leg forward-filled
within the session, where the toy kept only minutes in which both printed.
The toy now follows the engine on all three, adds k = 0 (fill at the signal
bar's close, the engine's next-open fill) for calibration, and must reproduce
`ccf_umc_best` (trades within 20%, gross bps within 25%) before any TX-vs-EWT
number is read. Kill rules are unchanged and still judged at k = 5.

## Stage 1, only if stage 0 survives

EWT TRADES + BID_ASK and TSM 1m for 2026-01..11 from IBKR (needs the Gateway,
asked of the user first, run outside US hours so Project Lux is not
throttled); quoted EWT half-spread instead of the 1-cent assumption; S1 as a
registered pair through the engine and `validate.py`; walk-forward,
leave-one-month-out, +1/+5 minute fills, 1.5-2x cost, sub-tick share <= 15%,
excluding the 2026-07-01..07-06 TAIFEX hole.

## Stage 0 result, 2026-11-28

Run: `scripts/research/tx_ewt_stage0.py` (the first full run hung in an
infinite loop when the sample's last bar signalled with no exit; fixed by
stopping at an open-at-end trade, which changes no rule), outputs in
`data/runs/study_tx_ewt/stage0_*`. 208 sessions 2026-01-02..11-26, EWT at a
1-cent spread, TX printed natively in 99.2% of EWT minutes. Positive control
passes (toy 64 trades / gross 168 bps vs engine 80 / 134).

Kill rules: neither S1 nor S2 fails K1, K2 or K3. Entry deviation is 3.3-7.2x
the round-trip cost (control 1.3-2.0x), 91-97% of it is still there 5 minutes
later, and net per trade at +5 is positive in all eight cells. By the
preregistered rules stage 0 survives.

Diagnostics added after the run, not preregistered
(`scripts/research/tx_ewt_stage0_checks.py`, `stage0_checks*.csv`). The toy
counts two moves of the spread series that an FX-neutral position does not
earn: the USDTWD term (2-7 bps of S1's per-trade gross, under 3 bps of S2's)
and the TX front-month roll jump (3-8 trades per cell). With the FX term
removed and roll trades' gross zeroed (`net_real`), per trade:

| cell | +0 | +1 | +5 | +5 ex-November |
|---|---|---|---|---|
| S2 w390 e2.0 | 11.6 (t 3.4) | 6.9 (t 2.3) | 3.4 (t 1.2) | 2.6 (t 0.9) |
| S2 w390 e1.5 | 9.5 (t 3.3) | 5.6 (t 2.1) | 2.3 (t 0.9) | 2.2 (t 0.8) |
| S1 w390 e2.0 | 7.9 (t 2.6) | 6.7 (t 1.9) | 3.0 (t 0.9) | 2.4 (t 0.8) |
| S2 w780 e2.0 | 20.5 (t 2.4) | 12.9 (t 1.7) | 8.3 (t 1.2) | 3.5 (t 0.5) |

The edge halves by +1 minute and is not distinguishable from zero by +5. The
w780 cells lean on November's crash (TX 44,769 on 11-11 to 33,919 on 11-21
and 40,324 on 11-23, matched by EWT in both feeds): 50-100% of their net.
Trades held across US-open gaps of more than 60 bps in the spread (20-26 per
cell) carry more than the whole +5 net. S2's QFF beta is about zero (median
-0.008), so S2 is S1 with a 1.06 TX hedge ratio, not a TSMC-neutral spread.

Reading: the rules say go on; the corrected numbers say the money, if any, is
in a fill within about a minute of the signal. Stage 1 waits for the user's
call. If it runs, the engine must book the pair FX-neutrally, roll TX at the
calendar spread, and report +0, +1 and +5 fills side by side.
