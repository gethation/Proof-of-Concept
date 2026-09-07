# ccf_umc session structure: hypotheses, written before the runs

Recorded 2026-09-07 on branch `ccf-signal-variants`, before
`scripts/research/ccf_session_structure.py` was run. The sigma question is
closed for this pair (`ccf-sigma-transfer`, `codex/ccf-sigma-diagnostics`:
the level std stays). What those studies established, and what the phase-0
probe on the 2026-01-06 → 09-05 data (156 sessions, baseline w1560 e1.5/x0.5,
48 trades, Sharpe 4.67) added, is a life cycle for the deviation:

- the session open is a step (median 0.81 spread points, ten times the
  intra-session move); 30% of the deviation present at the open decays
  inside the session (slope −0.30), and a deviation still open at the close
  reverts 43% across the next gap (slope −0.43) — 75% (median) when it is
  larger than 1.5 sigma;
- entries in the first hour carry the trade record (29 of 48 trades, 313k of
  468k); entries 60–180 minutes after the open are the weak cohort (10
  trades, 1.4 median ticks, held two sessions); the three last-hour entries
  all won; signal bars in the last hour have the largest forward move to the
  next open (0.60 points vs 0.42–0.46 mid-session) but are rarely traded
  because a position is usually already open;
- every entry pays the same crossing (one CCF tick, 78% of all costs), so the
  only signal-side lever left is which deviations get bought, not how the
  scale is estimated.

Two engine capabilities were added for this (both default-off, both pinned
bit-identical by self-tests and by reproducing `ccf_umc_best` and
`qff_tsm_recommended` trade for trade): an entry threshold per session phase
(`open_minutes` / `open_entry_z`, `close_minutes` / `close_entry_z`), and two
session-anchored means (`mean_kind` `session_close` / `session_mean` over
`mean_sessions` completed sessions, held still within a session).

## Hypotheses and what would falsify each

The base cells are B1 = w1560 e1.5/x0.5 (the grid best) and B2 = w2500
e1.0/x0.5 (the other usable region of the grid). Every variant is judged
against its own base cell: the same 12 held-out blocks (4 bi-monthly, 8
monthly), leave-one-month-out (8), and forward-only monthly selection
within its family. The full-sample best is reported but is never the verdict.

**H1 — mid-session entries are the weak cohort.** Raising the entry threshold
for signals 60–330 minutes after the open (mid phase) by +0.25 / +0.5 / +1.0
while the first and last hour keep the base threshold removes trades with
less reversion per crossing. *Predicts:* 15–30% fewer trades, higher median
ticks, Sharpe ahead in ≥ 8 of 12 blocks and ≥ 6 of 8 leave-one-month-out.
*Falsified* if Sharpe falls or the removed cohort was net-positive at scale
(the QFF graveyard's usual way for an entry filter to die).

**H2 — the last hour deserves a lower bar.** A deviation still open in the
last 30 or 60 minutes reverts 75% across the gap for the same crossing cost,
so a lower close threshold (base −0.25, base −0.5) adds trades with
above-average edge. *Predicts:* the added trades have median ticks ≥ 2 and
win rate ≥ 75%; Sharpe ahead in ≥ 7 of 12 blocks. *Falsified* if the added
trades are sub-tick or Sharpe falls.

**H3 — the open window is a null.** Two readings compete: (a) entries in the
first minutes chase an unsettled step, so a higher open threshold helps;
(b) the step is the edge, so a lower one helps. The open cohort's record is
average (21 trades, 2.0 ticks, 76% win). *Predicts:* no open threshold moves
Sharpe in ≥ 8 of 12 blocks. If (a) or (b) does, that is the finding.

**H4 — a session-anchored mean gives a cleaner deviation.** The rolling 1560
mean carries 25% of the current session's bars, so after the open step it
chases the price: the open deviation is diluted and the exit target drifts
toward the entry. A level fixed at the average of the previous K sessions
(closes, or all bars) does not. *Predicts:* at the drop-in cell (B1),
`session_mean` with K = 4 (the same span as 1560 bars) keeps the trade count
within ±20% and is ahead in ≥ 7 of 12 blocks; `session_close` is the noisier
level and adds sub-tick trades. *Falsified* if every K loses at the drop-in
cell or none reaches 6 of 12 blocks.

**H5 — the winners combine.** If an H1/H2 variant and an H4 variant each pass,
they act on different things (which deviations are bought vs the level they
are measured from), so their combination is not worse than the better single
in ≥ 8 of 12 blocks. Moot if neither passes.

**H6 — the close-hour signal is worth a second tranche** (the scaled engine,
run after H1–H5). A signal in the last hour while a position of the same
side is already open marks a deviation that failed to revert intraday but
has the gap ahead; adding a tranche then earns the gap on double size.
*Predicts:* rung fills earn at least the first tranche's per-contract edge;
Sharpe ahead in ≥ 7 of 12 blocks. *Falsified* if rung fills are net-negative
(deviations that did not revert intraday keep going).

## What is reported regardless

Per variant: trades, net, Sharpe, drawdown, median ticks, share under one
tick; the cohort split against the base (shared / added / removed entries,
each with count, net, median ticks, win rate); per-block Sharpe gaps; the
leave-one-month-out gaps; forward-only selection. For the baseline: PnL by
entry phase (the probe's decomposition with the overnight sign corrected)
and by fill basis (the CCF leg is forward-filled on 51% of bars).
