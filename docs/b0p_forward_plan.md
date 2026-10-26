# B0p on one frozen cell, on bars it has not seen: plan

Branch `b0p-forward`, cut from `b0p-walk-forward` (80ef21b), 2026-10-26.
Written and committed on its own, before either frame has a row after
2026-10-23 03:59 Taipei (the last minute of the 10-22 US session; both
`spread_1m.csv` files, rebuilt on `b0p-walk-forward`, end there). The bar files
already run a little further -- CCF to the 10-22 night session's 10-23 04:59,
NYSE:UMC to the 10-23 US session (10-24 03:59 Taipei), the overnight quotes to
2026-10-26 14:47 -- but TAIFEX had no session on 10-23 or 10-26, so none of
those minutes is in `ccf_umc` or `ccf_umc_ovn`, and no frozen run has seen a
forward row. This commit's timestamp is the registration -- the walk-forward
plan could not show that, because it was committed with its results.

## Why

`b0p_walk_forward.md` found B0p ahead of B0 when each frame picks its own cell
on the past only (2026-03-03 to 10-22: +23-32% against +12-15%, daily Sharpe
4.97-5.47 against 3.18-3.55), and why: B0p's grid is a plateau where B0's best
cell is a single peak. Its recommendation 2 was to freeze one B0p cell and
judge it on the months that follow before it trades. The operator chose the
cell on 2026-10-26 (Project Lux `docs/UMC_OVERNIGHT_STATS_PLAN.md`, D7/D8).
This study is that judgement and nothing else: no grid, no selection.

## What is frozen

Every run is `run_variant(frame, pair, Params(window=w, entry_z=e, exit_z=x),
**over)` as `b0p_walk_forward.py` calls it, every other parameter at its
default.

| name | frame | sessions | cell | role |
|---|---|---|---|---|
| **B0p** | `ccf_umc_ovn` | entry and exit `rth` | w1560 e1.25/x0.5 | the candidate |
| **C1** | `ccf_umc` | -- | w2500 e1.0/x0.25 | the configuration Project Lux trades today; the only comparator in the decision |
| C2 | `ccf_umc` | -- | w1560 e1.25/x0.5 | B0 on the candidate's cell, reported |
| C3 | `ccf_umc` | -- | w1560 e1.5/x0.5 | `ccf_umc_best`, reported |

No cell changes while this runs, and no other cell is run on the forward bars
under this plan. A cell that looks better on them is a hindsight pick, which is
what the walk-forward showed B0 had been living on.

## Data and the forward span

- Each refresh: `update_data.py --only taifex tv`, `ibkr_umc_overnight.py
  --since <last fetched day>`, `spread.py` for both frames, `validate.py` and
  the engine self-tests on both. One commit per refresh; results are appended,
  never rewritten.
- Before a refresh is used, every row this commit holds in `data/bars/` must
  still be there unchanged: a refresh only adds rows (`git diff` against this
  commit shows additions only). A changed or vanished row is reported and the
  refresh is not used until it is explained.
- **Forward = day keys after 2026-10-22** (day key = timestamp - 5h, as in
  `umc_overnight.py`). TAIFEX has no session on 10-23 or 10-26, so the first
  forward bars are the 2026-10-27 overnight window and day session. The base is
  each run's equity at the last bar of the 2026-10-22 day key; a position open
  there is carried and marked, as the walk-forward did.
- Every run covers each frame from its first bar, so the statistics are warm
  as they would be in a continuous run; the forward numbers are read off its
  daily equity. A trade belongs to the forward span if it exits on a forward
  day key.

## The decision

Judged at the first refresh whose bars reach the day key 2026-12-28 or later
**and** hold at least 15 B0p trades exited in the forward span. With fewer,
refresh at each month's end until there are 15 or the bars reach 2027-02-26;
still fewer then, the result is reported as insufficient, which is not a pass.

- **F1.** B0p's forward net PnL > 0.
- **F2.** B0p's forward net PnL >= C1's forward net PnL.

Both hold: pass. Either fails: fail, reported as it stands. Interim refreshes
are reported and decide nothing, in either direction.

Reported regardless, not judged: forward daily Sharpe, return on the 2M
capital, max drawdown, trades, win rate, median ticks, net by month, the C2
and C3 lines, and -- on the whole sample and the forward span -- three
diagnostics the earlier studies left open: overnight bars in the mean only, in
the sd only, and with their level offset against the surrounding RTH sessions
removed before they enter.

## Not judged here

Project Lux registers its own check (its D8(c)): that B0p computed from the
live loop's recorded bars agrees with this repository's B0p no worse than B0
already does. That needs the live recording and lives in that repository.

## Limits known in advance

- Two months is about 19 trades at this cell's 9-10 a month. A pass says the
  edge did not vanish on new bars; it does not measure its size.
- The forward bars price CCF near 120 TWD, above the region where the
  registry overcharges the tick, so the forward span is cleaner than the
  January-May part of the sample, not comparable to it month for month.
- Overnight ADR volume fell from a median 129k a day in June to 24k in
  October. The statistics use the quote mid, not prints, but thinner books
  quote less, and fewer quoted minutes means fewer overnight bars.
- FX here is FX_IDC; Project Lux uses Twelve Data. That difference is the live
  check's to measure, not this one's.
