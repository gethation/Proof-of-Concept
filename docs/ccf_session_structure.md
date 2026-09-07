# ccf_umc session structure: what the six hypotheses returned

Run 2026-09-07 on branch `ccf-signal-variants`, against the plan in
[ccf_session_structure_plan.md](ccf_session_structure_plan.md), which was
written first. Data 2026-01-06 → 09-05 (156 sessions). Scripts:
`scripts/research/ccf_session_structure.py` (H1–H5, 210 runs) and
`scripts/research/ccf_close_addon.py` (H6, 24 runs); outputs under
`data/runs/study_ccf_session_structure/` and `data/runs/study_ccf_close_addon/`
(`report.txt` is the console record in each).

**All six fail.** The base cells stand: B1 = w1560 e1.5/x0.5 (48 trades,
net 468k, Sharpe 4.67) and B2 = w2500 e1.0/x0.5 (40, 370k, 4.22). The
sample runs to September, so the held-out blocks are 14 (5 bi-monthly, 9
monthly) and leave-one-month-out is 9; the plan's 8/12, 7/12 and 6/8
thresholds scale to 10/14, 9/14 and 7/9.

| hypothesis | best variant | gap | blocks | LOMO | why it fails |
|---|---|---|---|---|---|
| H1 raise the mid-session bar | B1 mid +0.25 | −0.01 | 3/14 | 4/9 | the 16 removed mid entries were net +99k at 81% win — the usual death of an entry filter |
| H2 lower the last-hour bar | B2 close30 z0.5 | +0.21 | 7/14 | 9/9 | adds 5 trades at 1.1 ticks; on B1 every variant loses (added trades 0.2–1.5 ticks) |
| H3 the open window | B1 open15 z2.0 | +0.11 | 7/14 | 9/9 | a null, as predicted; lowering the open bar loses 0.3–0.5 on both cells |
| H4 session-anchored mean | B1 session_mean K=4 | −0.35 | 4/14 | 0/9 | every K, both kinds, LOMO 0/9 at both drop-in cells; K=2 and K=10 lose 1–2.4 |
| H5 combine | — | — | — | — | moot |
| H6 close-hour second tranche | B2 close30 z2 | −0.01 | 10/14 | 5/9 | the close fills win 82–100% but earn 1.3–2.4k per contract against the first tranche's 2.2–2.4k, and the split withholds half the size for a rung that fills in a quarter to a half of positions |

What the cohorts say, which is the finding: on this pair every entry rule
works by changing which deviations get bought, and the deviations the
baseline already buys are the good ones. Lowering the open threshold on B1
adds 20 entries earlier in the same episodes (2.6 ticks) and removes 19
later, deeper ones (3.5 ticks). Raising the mid threshold removes a cohort
that wins 81%. Lowering the close threshold adds sub-tick trades. A level
held still within the session — the H4 means — removes the rolling mean's
adaptation, the same thing that killed the frozen mean on qff_tsm; K=4
`session_mean` is the least bad (−0.35, trades within 4%) and still 0/9
leave-one-month-out. The forward-only selections confirm it: within the
phase family the pick loses on B1 four months of five; among the means it
either picks `sma` or loses.

Two observations that are not hypotheses and not adopted: the frozen-delta
split `split50_r0.25` (half the size at the signal, half at +0.25 sigma
of adverse move), never tried on this pair before, is ahead of plain in
11/14 and 9/14 blocks and 8/9 and 7/9 leave-one-month-out on B1 and B2, at
+0.09 and +0.04 Sharpe — and costs 9–10% of net because the second half
fills in only 26–33 of 40–48 positions. That is the qff night-split
pattern again: a candidate for the out-of-sample months, not a change.
And the CCF fill basis makes no difference (close-basis entries 8 trades,
100% win, 2.37 ticks; open-basis 40, 80%, 2.33), so the forward-filled leg
is not a signal problem.

What this closes: after `ccf-sigma-transfer`, `codex/ccf-sigma-diagnostics`
and this round, ccf_umc's signal has been attacked on the scale, the level,
the phase and the sizing, and the base cell survived all of it. The
remaining levers for this pair are not signal-side: the Monday reopen
window (TAIFEX opens 08:45, NYSE 21:30, so the CCF leg moves alone for ten
hours after every weekend held), execution on the CCF leg (one tick is 78%
of all costs), and the pair's diversification value against qff_tsm.
