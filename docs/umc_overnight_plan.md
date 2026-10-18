# UMC overnight as a second window for ccf_umc: hypotheses, written before the runs

Recorded 2026-10-18 on branch `umc-overnight`, after
`scripts/research/umc_overnight.py feasibility` and before `backtests`. The
user's question: can ccf_umc also trade while its ADR leg's US market is shut,
and is that feasible and profitable?

## What exists to trade

UMC trades on IBKR's OVERNIGHT venue 20:00-03:50 New York -- 08:00-15:50
Taipei in EDT, 09:00-16:50 in EST -- which covers TAIFEX's day session
(08:45-13:45) except 08:45-09:00 in winter. That is the only ADR price that
exists while CCF trades its main session (median 28,748 contracts a day
session against 3,874 at night). IBKR serves it as separate 1-minute TRADES
and BID_ASK bars (`scripts/ingest/ibkr_umc_overnight.py`, fetched 2026-10-18
from 2025-12-29: 86,280 and 95,625 bars).

The frame `ccf_umc_ovn` is ccf_umc's RTH rows verbatim (checked row for row)
plus 53,327 overnight rows on 179 days (median 301 minutes a day). Overnight
ADR price = quote mid; overnight cost = half a CCF tick + that bar's quoted
ADR half-spread, per side. `validate.py --pair ccf_umc_ovn` passes every
check, including walk-forward invariance (67 trades) and re-deriving every
overnight row from the raw quotes.

## The phase-0 facts (bars to 2026-10-15)

- **Cost.** Quoted ADR half-spread median 7.4 cents (p25 4.9, p75 11.7, p90
  17.4), 48 bps; widest at 08:45-09:00 (15.9 c) and 09:00-09:30 (10.1 c),
  6.5-7.3 c after. Round trip, both legs: **1.50% of notional overnight vs
  0.48% in RTH (3.1x)**; the CCF half-tick is 35% of the overnight figure. It
  has narrowed in bps over the year (46 in January, 34 in October) but not in
  cents (4.5 -> 7.9, the price rose).
- **Liquidity.** 15% of window minutes print at all. Window volume median
  47k ADRs a day, by month 3k (March) to 129k (June), 24k in October. The
  position is ~1,700 ADRs a leg, 3.6% of a median day's window volume -- but
  the historical bars carry no quote size, so whether the top of book holds
  1,700 shares is not observable here.
- **Level.** The window sits +0.17 to +0.21 spread units above the RTH
  sessions either side (0.3 of the rolling 1560 sd, 0.70). Within a window the
  spread's sd is 0.49 against 0.30 inside an RTH session: the quote mid is
  noisier than RTH prints.
- **The gap, now visible.** Regressing the deviation (vs the 1560-bar RTH
  mean) at points after an RTH close on the deviation at that close (173
  days): slope **1.15 at the window's open, 0.16 at its middle, 0.17 at its
  close, 0.56 at the next RTH open**. On the 37 days the close deviation
  exceeded 1.5 sd, the median remaining share is 1.07 / 0.40 / 0.24 / 0.40.
  The deviation is still whole when the window opens, mostly gone by
  mid-morning Taipei, and partly back when New York opens. That is the
  "untradable gap" of the close-volume and session-structure studies, and
  the reversion that closes it happens in Taiwan hours against an ADR quote.

Two readings compete for that last fact. (a) The quoted mid converges
because the overnight liquidity providers anchor it on Taiwan's price, and
the deviation reappears at the open because US flow re-establishes the
premium. Then the window is where a position carried from RTH can be closed
near its target, if the quote is firm. (b) The quote converges and nothing
can trade there, because the book is wide and thin. The backtest prices (a);
only live quotes with size can rule out (b).

## Baselines

B0 = ccf_umc_best's cell (w1560, e1.5/x0.5, level sigma) on the ccf_umc
frame -- the configuration as it stands, run on the same bars. B0' = the same
cell on the ccf_umc_ovn frame with entries and exits restricted to RTH: the
overnight bars change only the rolling mean and sd. B0' separates "the
statistics see the window" from "the window trades".

Every variant is judged against B0 on: daily Sharpe (one day key for both
frames -- the engine's per-session Sharpe is not comparable across them),
net, the 10 monthly blocks (Jan-Oct 2026; October is half a month),
leave-one-month-out (10), and the cohort split (shared / added / removed
entries by signal time). Window choice is reported at both w1560 (bar-equal)
and w2730 (time-equal: 1560 x 673/385 bars per day key, rounded to 10).

## Hypotheses and what would falsify each

**H1 -- under the engine's own exit rule, the window is rarely an exit.**
Entries RTH only, exits anywhere, exit_z 0.5. An exit on an overnight bar
needs the displaced z past -0.5 - d/sd, and d is three times wider there
(~0.75 vs ~0.24 spread units), so an exit needs an overshoot of about 1.6 sd
where the deviation only reverts to ~0.16 of itself. *Predicts:* overnight
exits in at most 15% of trades and |delta daily Sharpe| < 0.3 against B0'.
*Falsified* if overnight exits are common, or the result moves by more.

**H2 -- the convergence is worth its quoted cost.** Same entries, plus an
overnight exit threshold that takes the reversion to the mean rather than
an overshoot: `ovn_exit_z` in {0, -0.5, -1.0} (an exit fires on an overnight
bar when the displaced z is past -ovn_exit_z; at -1.0 that is roughly "back
at the mean, net of the overnight book"). *Predicts:* the shared entries
earn more than they did in B0 (shorter holds, the 0.16 vs 0.56 gap path
paying for ~0.33 spread units of extra exit cost); the best value is ahead
of B0 in >= 6 of 10 blocks and >= 6 of 10 LOMO; net >= B0. *Falsified* if the
shared cohort's net falls at every value -- the quoted book costs more than
the reversion it captures ahead of the next RTH open.

**H3 -- entries in the window do not pay.** Entries anywhere at the base
thresholds. The overnight gate needs raw z above ~2.6 sd, and the mid is
noisier. *Predicts:* the window-entered cohort is under 2 median ticks or
net-negative. *Falsified* (a positive finding) if it has >= 15 trades at
>= 2 median ticks and the variant is ahead of B0 in >= 6 of 10 blocks.

**H4 -- cost robustness.** Anything that passes H2 or H3 must keep a net
gain over B0 with every quoted ADR half-spread scaled by 1.5, and keep its
sign at 2.0 -- a stand-in for fills against size the bars cannot show, and
for the 1-minute time-average flattering the fill.

**H5 -- liquidity.** For any passing variant, the median overnight fill's
ADR quantity must be at most 10% of the ADR volume printed in that day's
window, and the share of overnight fills in 08:45-09:30 (the widest book)
is reported. *Falsified* as tradable -- whatever the PnL -- if the median
fill is larger than 10% of its day's window volume.

**H6 -- window length is a null.** w1560 and w2730 agree in direction on
H1-H3. If they disagree, the window is chosen by nothing here and the
finding is reported as unresolved.

## What is reported regardless

Per variant: trades, net, gross, daily Sharpe, drawdown, win rate, median
ticks, share under one tick, crossing share of costs, median hold; trades by
entry x exit window with their net; monthly Sharpe and net; LOMO; cohorts.
For the frame: the phase-0 table above (`feasibility.json`, `gap_path.csv`).
