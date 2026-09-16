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

*(appended after measurement)*
