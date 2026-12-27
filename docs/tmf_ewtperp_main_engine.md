# TMF / EWT perp on the engine of 2026-12-22

2026-12-27, branch `tmf-ewtperp`, off `main` at `b8c54c7`. The pair was studied on
`tx-ewt`, whose engine is that of 2026-12-05 ([the plan and its result](tmf_ewtperp_plan.md);
`git show 18ae11a:docs/tmf_ewtperp_realism.md` for the comparison with the live
system's dry-run). `main` rewrote the engine after that. This is the same pair,
the same bars and the same costs on the new one. Bars: 2026-06-01 .. 11-27, 179 days.

## What changed in the numbers

Cell w2000, entry 2.0, exit 0.5; funding charged; one TMF, capital 900,000 TWD;
not annualised.

| book | filled | trades | net TWD | was | return | max drawdown |
|---|---|---|---|---|---|---|
| registered: 12 bps, fee 5 | next open | 110 | 243,342 | 247,001 | 27.0% | -1.2% |
| | 1 minute late | 110 | 197,219 | 199,880 | 21.9% | -1.3% |
| | 5 minutes late | 110 | 120,838 | 121,592 | 13.4% | -1.8% |
| the dry-run's book, fee 4 | next open | 99 | 218,374 | 221,996 | 24.3% | -1.5% |
| | 1 minute late | 99 | 169,057 | 173,866 | 18.8% | -1.7% |
| | 5 minutes late | 99 | 97,299 | 98,501 | 10.8% | -2.3% |

The new engine takes 0.6 to 2.8% off this cell. Over the 18 cells it takes 4,300
TWD off on average at the next open and 4,800 at five minutes late, 9,900 at the
worst. The order at the top hardly moves: w2000 e2.0 x0.5 and w2000 e1.5 x0.5
change places at five minutes late.

**Kill rule: survives**, 12 of 18 cells positive at five minutes late and base cost;
it was 13. The one that went is w1000 e1.5 x0.0, +5,679 to -604. The other five
are window 300, as before.

## Where the difference comes from

`scripts/research/tmf_ewtperp_engine_change.py`. Three of `main`'s rules can move this
pair. **With all three undone, the 54 runs of the old grid (18 cells, three moments
of filling) come back to the cent**, so the bars, the costs and the pair came over
unchanged and these rules are the whole difference:

| one rule at a time, net TWD | trades | next open | 5 minutes late |
|---|---|---|---|
| the old engine | 108 | 247,001 | 121,592 |
| flat at the contract roll | 107 | 238,507 | 117,985 |
| nothing fills on the 13:45 and 05:00 rows | 107 | 246,346 | 122,134 |
| a hole is a missing session, not a gap over 3.3 days | 111 | 250,450 | 124,887 |
| all three | 110 | 243,342 | 120,838 |

- The roll: six in the sample, a position open at two of them. The old engine held
  it across and booked the step between two contracts as profit or loss.
- The hole rule gives entries back: the old one took the long weekends before
  2026-09-29 and 10-27 for missing data and stayed out for a whole window after each.
- Sharpe is not comparable. It is now sampled once a trading day: the old engine's
  own trades read 6.12 by the old definition and 9.57 by the new.

**Still not modelled at a roll.** The position is closed, but the window after the
roll goes on averaging the old contract's level; Lux leaves one business day early
and starts a window of the new contract. The level jumped by more than the 90th
percentile of ordinary days (0.63) once, on 07-15 (-0.75). Trades entered before a
window had turned over are 17 of 110 and 11% of the net at the next open (9% at five
minutes late), on 10% of the bars: the result does not rest on them.

## The checks, again

`scripts/research/tmf_ewtperp_checks.py`, five minutes late:

- Choosing each month's cell on the months before: +82,382 over July-November, only
  August negative (-5,375). It was +77,700.
- Leaving one month out: +82,593, five of six months positive. It was +93,000.
- Positive in every month: one cell, w1000 e2.5 x0.5. It was two.

## Against the dry-run

`scripts/research/tmf_ewtperp_dryrun_fit.py`, on the live system's record of
2026-11-30 .. 12-24 (17,928 bars, 10 trades). Every figure is the one the old engine
gave, the trades table byte for byte: fed the record, the engine takes the same ten
trades on the same minutes, the worst 12 TWD off, +4,372 in all against +4,398. The
record holds one contract at a time and no missing session, so none of the three
rules has anything to do there.

What it says is unchanged too: ten trades are too few to say what the strategy
earns, a fill one minute late turns these ten into -5,849, and the largest loss
(-11,735) is the false entry of the ex-dividend of 12-15.

## What the engine gained

Both off by default. 430 cases against the pinned engine (`tests/parity.py`) come back
bit for bit, the ccf and qff spread files byte for byte.

- `--ex-settle-minutes 60` (Lux's setting): when the perp goes ex-dividend the
  statistics move to the new base and entries wait. No ex-dividend falls inside
  2026-06 .. 11, so it changes nothing in the history above; it rests on one event
  and was written after seeing it.
- `--fill-at signal`: fills at the signal bar's close, as the dry-run does. For that
  comparison only.
- A dividend is charged on the last close before the event, and a funding past the
  venue's ordinary cap at a time `PairSpec.ex_events` does not list is refused.

## Left on `tx-ewt`

The study on three sessions' books and the cost of a few seconds' delay
(`tmf_ewtperp_realistic.py`, `tmf_ewtperp_delay_cost.py`), the first dry-run check,
and the pair on other venues. The first needs book samples that are not in the
repository; the dry-run's own 18 sessions replace it here.

## Not known

No real order has been sent: how late it fills, and whether both legs do, is not in
any number here. The bars end 2026-11-27, and nothing updates the TMF and EWT files
yet (`update_data.py` only rebuilds the spread). Six months of data.

## Re-running

    python scripts/features/spread.py --pair tmf_ewtperp
    python scripts/report/validate.py --pair tmf_ewtperp
    python scripts/research/tmf_ewtperp_engine_change.py    # needs the commit 18ae11a, on tx-ewt
    python scripts/research/tmf_ewtperp_grid.py
    python scripts/research/tmf_ewtperp_checks.py
    python scripts/research/tmf_ewtperp_dryrun_fit.py --store <...>/live_tmf_ewtperp_dryrun.sqlite3
