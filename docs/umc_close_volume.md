# UMC's close-of-session volume surge

**The observation.** UMC's traded volume climbs steeply into the end of the
NYSE session — the minutes the user sees at 04:00 Taipei. Three questions
follow: how long has it been happening, what does it do to prices (UMC's own,
and CCF's the next Taiwan day), and why.

This file is the preregistration. It was written before any of the three
questions was measured on real bars, and the results are appended below it
under **Findings** without editing anything above.

## What was already known when the hypotheses were written

Enough to motivate them, not enough to answer them. A profile of the
*canonical* `data/bars/nyse/umc_1m.csv` (one year, a tvdatafeed/IBKR splice
whose volume column the repo already distrusts) put the median share of session
volume in the last 15 minutes between 18% and 33% in every month from 2025-08
to 2026-09. So the surge is not in doubt; its age, its cause and its
consequences are. Nothing below should be read as discovering that the surge
exists.

## Three data facts that bound every claim here

1. **The closing cross is not in the data.** A minute bar labelled 15:59 covers
   `[15:59, 16:00)` and the NYSE closing auction prints at 16:00:00.
   `reqHistoricalTicks` over 15:58–16:05 ET on 2026-09-15 returned 673 prints,
   the last at 15:59:59, and **zero size at or after 16:00:00**. Everything
   measured here is therefore the **ramp into the auction**, never the auction.
   That makes the question more interesting, not less: the auction is a
   mechanical fact of US equities, while the ramp is discretionary trading.

2. **The denominator is IB's intraday tape, not the consolidated tape.** UMC's
   daily bar carries 1.8–2.5× the sum of that session's minute bars (2,741,294
   vs 1,507,493 on 2026-09-15). The 1m and 30m bars agree with each other
   exactly, so the intraday series is internally consistent — shares are
   comparable across days, symbols and years — but they are not the numbers an
   exchange statistics page would publish. **The comparison is the claim; the
   level is not.**

3. **The clock is the exchange's.** 04:00 Taipei is 16:00 New York only from
   March to November; in US winter the same event is at 05:00 Taipei. Every
   window here is *the last k bars of the session*, so DST cannot smear it and a
   half day is measured against its own session.

## Preregistered hypotheses

`share_l15` = volume in the last 15 bars ÷ that session's volume. A flat
session would put 15/390 = **3.85%** there.

### Q1 — how old is it?

| | hypothesis | test | what would reject it |
|---|---|---|---|
| **H1.1** | The surge is present in every month of the deepest IBKR history (~5 years), not a recent development | monthly median `share_l15` vs 3.85% | any month within noise of uniform |
| **H1.2** | It has a trend | Kendall tau of monthly medians against month order; break scan over all split points with a permutation p | tau p > 0.05 and break p > 0.05 → no trend, no break: structural and flat |
| **H1.3** | It is not UMC's alone | same statistic for SPY (market baseline), TSM and ASX (the other two liquid Taiwan ADRs) | UMC's level far above all three → UMC-specific |

### Q2 — what does it do?

`ramp_ret` = log return over the last 15 bars. `day_ret` = open → the bar 15
from the end.

| | hypothesis | test | what would reject it |
|---|---|---|---|
| **H2.1** | The ramp is transient impact and reverses | `overnight_ret ~ a + β·ramp_ret`, and `(overnight + next first 15m) ~ ramp` | β ≥ 0: the ramp is price discovery, not impact |
| **H2.2** | A heavy close says something about tomorrow | `next_range ~ share_l15`, `log next volume ~ share_l15` | β ≈ 0 |
| **H2.3** | Taipei discounts the ramp | CCF's `ramp` / `gap` / `day` returns on `ramp_ret`, controlling for `day_ret` | the ramp's β into the Taiwan day session equals `day_ret`'s → Taipei treats it as ordinary information |
| **H2.4** | The ramp dislocates **the spread**, and the dislocation reverses | on `data/features/ccf_umc/spread_1m.csv`: `d_gap ~ d_ramp`, against two earlier 15-minute windows as controls | β ≈ 0, or the controls reverse just as strongly (then it is the spread's ordinary mean reversion, not a close effect) |

H2.4 is the only one with money attached. If the spread's ramp move reverses
*more* than an ordinary 15-minute move does, a close-window entry rule is a
candidate — and `engine.py` already carries `close_minutes` / `close_entry_z`
to express it, default-off, from `study/ccf-session-structure`.

### Q3 — why?

Each mechanism predicts a different footprint, so they can be separated:

| mechanism | predicts |
|---|---|
| **M1 closing-auction gravity** (index funds, ETFs and benchmarked money must trade at the official close; the ramp is the hedging that front-runs it) | SPY and the other ADRs show the same shape; the surge is old and flat |
| **M2 ADR hedge unwinding** (Taipei is shut, so a market maker's UMC risk cannot be laid off in the underlying until 08:45 the next morning) | Taiwan ADRs above SPY; Friday — with Taipei shut for 2½ days — the heaviest close |
| **M3 index events** | the tail sits on triple witching, month ends and review months |
| **M4 reactive rebalancing** | `share_l15` rises with \|`day_ret`\| |
| **M5 cross-market arbitrage** | CCF's own book surges in the same 15 minutes |

## Findings

Measured on 1,222 complete UMC sessions, 2021-09-28 to 2026-09-15 (484,113
IBKR minute bars), with SPY, TSM and ASX over the same five years; the
CCF-facing parts on the 165 sessions the TAIFEX archive covers, and the book
on 8,856 minutes of Project Lux quotes over 25 sessions. Curves are in
[umc_close_volume.html](umc_close_volume.html); tables in
`data/runs/study_umc_close/`.

### The short version

The surge is real, old, and market-wide in *level* but not in *trend*. It is
liquidity arriving, not price being pushed — the book gets three times deeper
at an unchanged spread and the price moves less per share than it does an hour
earlier. It does dislocate the pair's spread, uniquely in the last 15 minutes,
and the dislocation is repaired almost entirely in the overnight gap the pair
cannot trade. **No rule change follows from any of it.**

### Q1 — how old? Five years, every month, with one step up

| | H1.1 present throughout | H1.2 trend | H1.3 not UMC's alone |
|---|---|---|---|
| verdict | **held** | **held, as a step not a slope** | **held for the level, rejected for the rise** |

`share_l15` is 22.0% at the median — **5.7× the 3.85% a flat session would
put there** — with 14.9% in the last five minutes and **8.4% in the last
minute alone**. All 61 months sit above twice uniform; the weakest is 14.2%.

It stepped up once. Kendall tau on monthly medians is +0.316 (p = 0.0003) and
a permutation break scan lands on **2024-04** (p = 0.020), but on the most
recent 25 months alone tau is +0.04 (p = 0.80). The half-year medians say it
plainly: 20.0 / 20.2 / 19.6 / 19.5 / 21.0 / 21.6 / 22.4 / 22.5 / 25.9 / 23.0 /
23.6. A level shift around the turn of 2024, flat since.

The controls split the question in two:

| | share_l15 | ×uniform | last 1 min | tau | p | break |
|---|---|---|---|---|---|---|
| **UMC** | 22.0% | 5.7 | 8.4% | +0.316 | 0.0003 | 2024-04 |
| **ASX** | 19.3% | 5.0 | 7.8% | +0.461 | 0.0000 | 2023-11 |
| TSM | 17.1% | 4.5 | 5.9% | −0.079 | 0.370 | — |
| SPY | 16.8% | 4.4 | 4.9% | −0.022 | 0.803 | — |

**The level is everyone's** — even SPY puts a sixth of its day in the last 15
minutes. **The rise is not**: UMC and ASX both stepped up in late 2023/early
2024 and stayed; TSM and SPY are flat to slightly down over the same months,
so "closing auctions keep growing" does not explain this window. And the
dividing line is not *Taiwan ADR* — TSM is one and sits with SPY — it is
**size**. Daily co-movement agrees: UMC–ASX 0.393 against UMC–SPY 0.118 and
UMC–TSM 0.113, the top pair by a factor of three.

Two details worth keeping. UMC's closing minutes carry 22.0% of the volume but
only 18.1% of the *prints*, so the orders are larger, not merely more numerous.
And TSM's day is front-loaded — 23.7% of its volume in the first 15 minutes
against SPY's 9.9% — a reminder that a share is a ratio and the mega-cap's own
continuous interest dilutes its close.

### Q2 — what it does

**H2.1 rejected. UMC's own price does not give the ramp back.** Over 1,221
sessions the overnight return on the ramp return is β = **−0.19, CI
[−0.50, +0.14], R² = 0.001**, and the next open's first 15 minutes, the next
close, and every quartile of close share all say the same nothing. The ramp is
price discovery in the ADR.

**H2.2 rejected, and it was an artifact.** `share_l15` looks predictive of a
calmer next day — until you notice it is a ratio. Against absolute close
volume the sign flips (β = +0.0055, CI [+0.0039, +0.0071]: a heavier close
means a *wider* next-day range), and controlling for the day's own volume
leaves the share at −0.003. A heavy close says nothing beyond how busy the day
was.

**H2.3 held, quantitatively.** CCF is open during the US close — TAIFEX's
after-hours session covers it — and follows **0.46** of the ramp live
(CI [0.35, 0.56], R² 0.38). Of the shortfall, it closes about **two thirds**
at its next day-session open (β = 0.68, P(β>0) = 0.96, CI wide at n = 144). So
roughly 82% of a UMC closing move is in CCF by 08:45. The Taiwan day session
itself then has no memory of the US day at all (β = −0.02 on `day_ret`).

**H2.4 held and then died on cost — the one with money attached.**

| | β | CI | R² |
|---|---|---|---|
| overnight spread change on the ramp's | **−0.87** | [−1.48, −0.30] | 0.069 |
| …to the next open's 15th minute | **−1.00** | [−1.49, −0.56] | 0.098 |
| …with three-bar averaged edges (bounce control) | **−1.03** | [−1.60, −0.50] | 0.073 |
| **the 15 minutes *before* the ramp, same gap** | **+0.07** | [−0.56, +0.70] | **0.0002** |

The reversal belongs to the last 15 minutes and not to lateness: the window
immediately before it, facing the same overnight gap, predicts nothing. The
spread also moves further in the ramp (|Δ| 0.243 units against 0.150).

And it is not tradable. ccf_umc signals at a close and fills at the next
**tradable** bar's open, which for this pair is the next session — both legs
are shut in between. Of 0.470 units of median reversal, **0.330 happens inside
that gap** and 0.051 is left, against a round trip of 0.463:

| cohort | n | median \|ramp\| | in the gap | left over | net of round trip |
|---|---|---|---|---|---|
| all | 155 | 0.243 | 0.330 | 0.051 | **−0.413** |
| ramp > 1 round trip | 33 | 0.587 | 0.326 | 0.105 | −0.358 |
| ramp > 1.5 round trips | 10 | 0.748 | 0.450 | 0.296 | −0.167 |

This is the same fact `study/ccf-sigma-transfer` reported from the other end —
"ccf's reversion happens across the overnight gap, outside the frame's bars" —
with the closing ramp identified as one of the things doing the reverting.

### Q3 — why

**M1 (closing-auction gravity) is the base case and it is confirmed**: every
symbol, including SPY, concentrates 4.4–5.7× uniform at the close.

**M2 (ADR hedge unwinding) rejected.** If the driver were an ADR market maker
unable to lay risk off in a shut Taipei, Friday — with Taipei gone for 2½ days
— would be the heaviest close. It is not: Friday +0.014 and Wednesday +0.015,
Monday/Tuesday/Thursday all negative.

**M3 (index events) supported.** Month end (n = 58) trades **28.5% more volume
in the closing 15 minutes on a day whose total volume is normal** (1.00×) —
the cleanest rebalancing footprint in the study. Triple witching (n = 18) runs
+4.1pp of share on a slightly *quieter* day (0.93×).

**M4 (reactive rebalancing) rejected.** On the top quartile of |day move| the
close trades 1.37× the volume while the day trades 1.41× — proportional, no
extra. And the ramp's direction is unrelated to the day's: β = +0.015, CI
[−0.0015, +0.031].

**M5 (cross-market arbitrage) rejected, twice.** CCF trades **1.03% of its own
night session** in those 15 minutes against the 2.16% an even night would put
there — it is *quieter* than usual — and its touch thins from 66.5 contracts
an hour out to 43.5 in the last minute while UMC's triples.

### Is anyone marking the close?

The evidence says no, and says it three ways. Marking a print means the price
comes back when the pressure lifts, it has a side, and it costs more price per
share because it consumes the book.

| | all | biggest 10% of ramps | month end | triple witching |
|---|---|---|---|---|
| n | 1,221 | 123 | 58 | 18 |
| median \|ramp\| | 23.1 bp | 83.0 bp | 30.7 bp | 19.7 bp |
| median given back | 5.9 bp | 8.2 bp | 13.0 bp | **18.0 bp** |
| share giving anything back | 51.2% | 54.5% | 55.2% | **61.1%** |
| ramps that are up | 50.6% | 52.0% | 50.0% | 44.4% |

No reversal, no side — and the biggest ramps stick hardest (β = −0.02,
CI [−0.41, +0.45]). Price per share points the same way: the ramp trades
**269,761 shares against 57,231** in the preceding 15 minutes — 4.7× — and
moves the price **23.0 bp against 12.9** — 1.78×. A square-root impact rule
would have predicted 2.17×. Volume at the close is absorbed at roughly a third
of the price impact it carries an hour earlier, which is what standing on the
bid looks like, not what sweeping it looks like. The quotes agree: same
spread, three times the depth.

One cohort does not fit and is named rather than buried. **Triple witching
gives back 18.0 bp of a 19.7 bp ramp, 61% of the time** — on the one day a
quarter when settling options create the incentive. That is n = 18 with no
usable interval. A hypothesis for a longer sample and for option open-interest
data this repo does not have; not a finding.

A five-year average also cannot clear any individual day. What it rules out is
marking as the *explanation for the pattern*.

### The book, as a by-product

8,856 minutes of live two-leg quotes say the cost of crossing does not move
across the session: UMC's half-spread 0.0257–0.0258 spread units from the open
to the last minute, CCF's 0.1996–0.2033, the one-way total 0.2258 an hour out
against 0.2255 in the final minute. What changes is depth — UMC's touch 4,750
→ 9,100 → 14,100 shares, CCF's 66.5 → 51 → 43.5 contracts.

The same measurement independently validates the registry: observed
displacement is **1.002×** `lib/pairs.py`'s constant in every window. That
number was measured on 2,618 CCF quote bars; this is 25 sessions of live
two-leg quotes agreeing with it to 0.2%.

### What changes

Nothing. No parameter, no rule, no engine capability. The close-window entry
that H2.4 seemed to point at loses to its own round trip in every cohort with
more than two sessions in it, and `engine.py` already carries `close_minutes` /
`close_entry_z` from `study/ccf-session-structure` if a later sample ever
revives the idea.

Three things are worth carrying forward as knowledge rather than code:
the displacement constant is confirmed live to 0.2%; the overnight gap is
where ccf_umc's reversion lives, now with a named contributor; and if the
triple-witching cohort is ever worth chasing, it needs option open interest
and a decade, not this sample.
