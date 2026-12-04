# B0 vs B0p under walk-forward selection: plan

Branch `b0p-walk-forward`, cut from `umc-overnight` (b844a95), 2026-10-26.
Written before any run of `scripts/research/b0p_walk_forward.py`.

## Why

The `umc-overnight` study found, after its preregistered runs, that feeding the
overnight quotes into ccf_umc's rolling statistics while trading RTH only
(B0p) beat the configuration (B0): daily Sharpe 4.65 vs 4.37, net +33%. But
both ran ccf_umc_best's cell, w1560 e1.5/x0.5, which was chosen on RTH bars:
B0 had a cell picked for it, B0p borrowed one. Picking each frame's best cell
on the full sample would flatter both. This study lets each pick its own cell
using only the past, month by month, and compares what that would have earned.

## Data

Refreshed in this branch on 2026-10-26 (`update_data.py --only taifex tv`,
`ibkr_umc_overnight.py --since 2026-10-14`), and the 09-22..09-25 US-session
hole in `data/bars/nyse/umc_1m.csv` filled from IBKR (`ibkr_umc.py
--duration-weeks 6` to a side file; only bars strictly inside the gap and with
volume > 0 added; every other tv bar left as it was). Spreads rebuilt for
`ccf_umc` and `ccf_umc_ovn`; validate.py and the engine self-tests pass on
both. Both frames now end at the US session of 2026-10-22 (TAIFEX has no
session on 10-23 or 10-26). The half zip `Daily_2026_10_27.zip` (night of
10-22 only) was moved out of the cache so the next refresh fetches it whole.

## Design (agreed with the user)

- Frames: **B0** = `ccf_umc` (RTH rows only). **B0p** = `ccf_umc_ovn` with
  `entry_sessions="rth"`, `exit_sessions="rth"`.
- Grid, the same for both: window {780, 1170, 1560, 1950, 2340, 2730, 3120,
  3900} bars x entry z {1.0, 1.25, 1.5, 2.0, 2.5} x exit z {0, 0.25, 0.5} =
  120 cells per frame. A window counts bars, and B0p has ~1.8x the bars a day,
  so the range is wide enough to cover both frames' time spans.
- Every cell runs once on the full frame; months are read off its daily
  equity (day key as in `umc_overnight`, equity at each day's RTH close).
- Selection: at the start of each test month, rank the cells on **all days
  before it** (expanding window); a cell needs at least 10 trades exited in
  training to qualify. Two rankings, both run: **daily Sharpe** and **net
  PnL**. The chosen cell's PnL over the month is the out-of-sample record.
- Test months: March through October (to 10-22). January-February is the
  first training period.
- References, not walk-forward: each frame's fixed w1560 e1.5/x0.5 over the
  same months, and each frame's full-sample best cell (in-sample ceiling).

## Hypotheses

- **H1.** B0p's walk-forward record beats B0's on daily Sharpe, under both
  rankings.
- **H2.** B0p's walk-forward record beats B0's on net, under both rankings.
- **H3.** Walk-forward selection earns less than the fixed w1560 cell for B0
  (that cell was chosen with hindsight on these bars).
- **H4.** B0p's walk-forward record leads B0's in at least 5 of the 8 test
  months under both rankings.

B0p is called better only if H1, H2 and H4 all hold under both rankings.

## Addendum, 2026-10-28: H3 joins the comparison

Written after the B0/B0p results (commit 80ef21b) and before any H3 run, at
the user's request. **H3** = the `ccf_umc_ovn` frame with no session limit:
entries and exits in RTH and in the overnight window, the overnight leg
charged half a CCF tick plus each bar's quoted ADR half-spread. Same data
(bars as of commit 5cfe1f2), same 120 cells, same selection; B0 and B0p are
re-run in the same grid and must come out unchanged.

The `umc-overnight` study's priors: H3 at w1560 nearly doubled B0's net
(916k vs 476k) without moving Sharpe, its window-entered trades thin (median
1.2-1.7 ticks), and its fills rest on a touch size nobody has measured.

- **H5.** H3's walk-forward earns more net than B0p's, under both rankings.
- **H6.** H3's walk-forward daily Sharpe is not above B0p's, under both
  rankings.

Whatever H5 says, H3's numbers assume every overnight fill at the quoted
spread for ~1,700 ADRs a leg; they are an upper bound until the touch is
measured.

## Limits known in advance

- A cell switch at a month boundary inherits the new cell's open position
  (marked to market at the boundary); the cost of switching is not charged.
- Nine and a half months of bars; eight test months; one price regime change
  (CCF below 100 TWD until May, where the registry overcharges the tick).
