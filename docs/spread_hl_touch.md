# Intrabar touch on the leg-by-leg spread bar

Branch `spread-hl-touch`, bars to 2026-10-15. Script
`scripts/research/hl_touch.py`; output in `data/runs/study_hl_touch/`.

## The question

Build the spread's OHLC leg by leg: apply the spread formula to the same field
of both legs -- O-O, H-H, L-L, C-C. Then let an entry or exit fire as soon as
the bar's high or low **touches** the threshold, instead of waiting for the
close to cross it. Fill either at the touched extreme (the H for a short
entry) or at that bar's close.

## What was built (all default-off)

- `spread.py` writes `tw_high`, `tw_low` (only on minutes where the futures leg
  traded, NaN elsewhere -- the same rule as `tw_open`), `overseas_high`, and
  `overseas_low`. Every existing column is byte-identical to the previous
  file. `validate.py` checks the new columns against the raw bars.
- `engine.py`: `Params.trigger` (`close` | `hl`) and `Params.fill`
  (`next_open` | `close` | `extreme`), with `--trigger` / `--fill` on the CLI.
  `audit_trades` re-derives every fill mode from the frame. There are 11 new
  self-tests (47/47 pass), and the three tracked runs reproduce byte for byte.

**The bar's high is the max of the four combinations, not H-H.** H-H is the
spread's highest point only if both legs reach their highs together. When the
futures leg's range is wider in percent than the overseas leg's, H-H is
*below* L-L. That happens on 26% of qff_tsm bars (32% of the bars where QFF
traded) and 10% of ccf_umc bars. So the spread bar's high and low are the max
and min over C-C, O-O, H-H, L-L, and the close always lies inside the bar.

Two rules apply because a minute's high and low come in an unknown order:
- A same-bar fill never exits on its entry bar and never re-enters on its exit
  bar.
- A bar that touches both entry thresholds takes no entry. This never
  happened in any run.

## Five variants, everything else fixed

| | trigger | fill | what it isolates |
|---|---|---|---|
| A | close | next open | the engine as it is |
| B | close | same bar's close | zero latency: the control for D |
| C | high/low | next open | the touch, at the engine's own fill |
| D | high/low | same bar's close | the touch, filled at its bar's close (the "C" fill asked for) |
| E | high/low | same bar's extreme | the touch, filled at the touched high/low (the "H" fill asked for) |

C − A and D − B measure the trigger, because the fill is held fixed. B − A
measures latency alone. E − D measures what knowing the bar's extreme is
worth.

## Results at the measured book

| config | | trades | net TWD | Sharpe | max DD | median ticks | < 1 tick |
|---|---|---:|---:|---:|---:|---:|---:|
| qff_tsm_recommended | A | 58 | 281,052 | 2.63 | -3.4% | 4.22 | 26% |
| | B | 58 | 336,682 | 3.10 | -3.2% | 4.95 | 22% |
| | C | 68 | 295,595 | 2.74 | -2.9% | 3.36 | 27% |
| | D | 68 | 336,293 | 3.08 | -2.5% | 4.09 | 24% |
| | E | 68 | 501,956 | 4.19 | -1.8% | 5.21 | 19% |
| qff_tsm_best | A | 98 | 262,416 | 2.00 | -3.0% | 3.38 | 32% |
| | B | 98 | 346,952 | 2.59 | -2.7% | 3.70 | 28% |
| | C | 110 | 226,972 | 1.77 | -3.1% | 2.75 | 33% |
| | D | 110 | 282,934 | 2.18 | -3.0% | 2.68 | 31% |
| | E | 110 | 523,530 | 3.60 | -2.6% | 3.93 | 24% |
| ccf_umc_best | A | 53 | 476,380 | 4.41 | -2.2% | 2.09 | 28% |
| | B | 54 | 568,695 | 4.95 | -2.2% | 2.28 | 24% |
| | C | 64 | 402,988 | 3.70 | -3.5% | 1.48 | 36% |
| | D | 65 | 445,012 | 3.99 | -3.2% | 1.66 | 39% |
| | E | 65 | 903,775 | 5.96 | -2.1% | 3.05 | 20% |

The A rows are the tracked runs; the script asserts this before using them.
All nine touch runs pass `validate.py`'s walk-forward invariance (trades
completed inside a 70% prefix are identical with and without the rest), its
trade invariants and ledger, and the independent trade audit.

## The trigger, with the fill held fixed

Sharpe difference at each configuration's own cell. The neighbourhood is
entry z at +0, +0.5, +1.0 and exit z at 0, 0.25, 0.5 (9 cells); no cell is
chosen.

| | qff_tsm_recommended | qff_tsm_best | ccf_umc_best |
|---|---:|---:|---:|
| **C − A** at the cell | +0.11 | −0.23 | −0.71 |
| neighbourhood, C beats A | 4/9 (median −0.05) | 3/9 (−0.23) | 0/9 (−0.65) |
| months, C beats A | 4/8 | 3/8 | 2/10 |
| **D − B** at the cell | −0.02 | −0.42 | −0.96 |
| neighbourhood, D beats B | 2/9 (−0.14) | 1/9 (−0.32) | 2/9 (−0.65) |
| months, D beats B | 3/8 | 2/8 | 1/10 |
| 1.5x book: C beats A / D beats B | 1/9 / 1/9 | 2/9 / 0/9 | 1/9 / 1/9 |
| 2x book: C beats A / D beats B | 5/9 / 5/9 | 2/9 / 2/9 | 1/9 / 1/9 |

**The touch trigger is rejected at both fills, on all three configurations.**
One cell looks good: qff_tsm_recommended's own, where C beats A at 1.5x and
2x the book (1.95 vs 1.66, 1.39 vs 0.80). That edge does not survive
outside the cell. At 1.5x the touch wins 1 of 9 neighbouring cells, with a
median of −0.35.

Why it loses. About half the touch entries (53% / 40% / 48%) come from bars
whose close never crossed the threshold: a print that stuck out inside the
minute and was gone by the close. The trade then fills at a spread less
extreme than the one that fired it. The same happens on exit: 36% / 40% /
48% of signal exits fire on a touch alone, so positions close early. Holds
shorten from 980 to 817 minutes, 842 to 762, and 2,820 to 1,468 (ccf_umc
halves). The touch adds 10 to 12 trades and lowers the median from 4.22 to
3.36 ticks, 3.38 to 2.75, and 2.09 to 1.48.

## Where the better-looking variants get their gain

Two variants beat the baseline:
- D beats A on qff_tsm (+0.45, +0.18), but not on ccf_umc (−0.42).
- E beats everything: Sharpe 4.19 / 3.60 / 5.96, with net 1.8 to 2.0 times
  the baseline.

Neither gain comes from the trigger.

**D's gain is B's, which is the same-bar fill, not the touch.** B uses the
close trigger at the same zero-latency fill and beats D on all three
configurations. B beats A in 9 of 9 cells on every configuration and in
8/8, 8/8 and 9/10 months. Splitting the gross by leg shows where that comes
from:

| gross, TWD | futures leg | overseas leg |
|---|---:|---:|
| B − A, qff_tsm_recommended | +42,600 | +13,023 |
| B − A, qff_tsm_best | +64,100 | +20,426 |
| B − A, ccf_umc_best | +143,600 | −41,205 |
| E − D, qff_tsm_recommended | +102,700 | +64,100 |
| E − D, qff_tsm_best | +96,600 | +148,212 |
| E − D, ccf_umc_best | +130,400 | +328,376 |

The futures leg's own closing print is 76% / 76% / all of the zero-latency
gain (on ccf_umc the overseas leg loses).
That is the leg whose thin book makes the close extreme in the first place.
A fill at the print that made the signal is likely the bounce the engine's
next-open rule exists to avoid. If the print was a seller hitting the bid,
buying there is a price the strategy would have had to cross to the ask to
get, and the engine charges only half a book on top of it. So B's ~0.5
Sharpe is an upper bound on what executing inside the signal minute could be
worth, not an estimate of it. Pinning it down needs bid/ask data, not prints.

**E is a ceiling, not a result.** It sells the minute's high, and the high is
known only once the minute has closed. Its edge over D is +166k / +241k /
+459k on the same trades, in 8/8, 8/8 and 9/10 months. That measures how far
the touched extreme sits from the close. No order could have collected it.

## The bars themselves

| | qff_tsm | ccf_umc |
|---|---:|---:|
| bar high above the close, median / p90, in books | 0.04 / 1.11 | 0.00 / 0.64 |
| bars whose close is their high | 46% | 52% |
| bar high made by C-C / O-O / H-H / L-L | 46 / 28 / 18 / 8% | 52 / 25 / 21 / 2% |
| H-H below L-L | 26% | 10% |

A "book" here is the displacement: half the round-trip width, the cost
charged on every fill. On a typical bar the high sits a few percent of a
book above the close. Only about one bar in ten reaches past it by a book or
more, and those transient prints are what the touch trigger acts on.

## What follows

- The touch trigger does not go into any configuration.
- The capability (the four leg columns, `--trigger`, `--fill`) is default-off
  and changes no result. It can go to `main` like every other switch, or stay
  in this branch's tag.
- Open lead, not a finding: the next-open rule costs about 0.5 Sharpe against
  a same-bar close, mostly through the futures leg. Measuring how much of that
  is bounce needs quote data.

Reproduce:

```
python scripts/features/spread.py --pair qff_tsm
python scripts/features/spread.py --pair ccf_umc
python scripts/research/hl_touch.py
python scripts/backtest/engine.py --pair ccf_umc --window 1560 --entry-z 1.5 --exit-z 0.5 --trigger hl --fill close
```
