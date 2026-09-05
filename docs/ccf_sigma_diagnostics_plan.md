# CCF/UMC deviation-sigma diagnosis: experiment plan

Recorded 2026-09-05, before running this study or reading the existing CCF
transfer study's outputs. Base commit: `1ff9087`. Branch:
`codex/ccf-sigma-diagnostics`.

## Prior information and scope

The September 3 study already reported that deviation EWMA RMS improves QFF
but hurts CCF at its selected historical cell. The existing, concurrently
developed `ccf-sigma-transfer` script's hypotheses were read as context, but
its numerical outputs have not yet been read for this study. This is a
mechanism diagnosis on an already researched historical sample, not an
unseen out-of-sample strategy discovery. No live trading changes.

Primary CCF control: SMA mean and sample standard deviation, mean window
1560, entry 1.5, exit 0.5. Primary treatment: same mean and thresholds,
deviation EWMA RMS span 390 (one CCF trading day). Also test the literal QFF
span 995. QFF positive control: mean window 2340, day entry 1.5, night entry
2.5, exit 0.25, deviation span 995. Do not optimize these thresholds.

## Hypotheses and falsifiable predictions

1. **Entry selection rather than exit timing (H1).** A 2 x 2 intervention
   independently assigns old/new sigma to entry and exit. If entry selection
   drives the loss, new-entry/old-exit retains most of it; old-entry/new-exit
   is near the control. Reverse outcomes support an exit mechanism. Attribute
   net PnL with the average of both intervention orders (Shapley); report the
   interaction separately. Do not add Sharpe differences as PnL shares.
2. **Scale mismatch rather than adaptive information (H2).** The residual
   RMS can systematically exceed the rolling level standard deviation.
   Measure their ratio. Fix a multiplicative normalization from Jan-Apr CCF
   bars only; evaluate May-Aug with a flat start, existing history for warmup,
   and no retuning. A recovery after scale matching supports a units/threshold
   calibration explanation; persistent loss argues against scale alone.
3. **Wrong horizon (H3).** Test CCF spans 195, 390, 780, 995, 1560, 3120 on a
   shared validity mask for the horizon comparison. Report all cells and
   monthly effects, not just the best. A broad recovery with slower spans
   supports a timescale problem; one isolated winner is inconclusive.
4. **Opening jumps contaminate the scale (H4).** Measure both squared spread
   increments and squared deviation shares in the first 15 bars of each CCF
   session. Recompute deviation EWMA while skipping only these observations
   (retain all price bars and trading opportunities). Recovery is needed to
   support the claim that opening observations cause the strategy failure.
5. **The same filter selects different economic opportunities (H5).** At the
   SAME baseline trade entries, record new_sigma/old_sigma and relate it to
   subsequent baseline outcome, including monthly and same-window QFF cuts.
   Report common, lost and added entry signals with exact PnL reconciliation.
   These are descriptive cohorts, not independent randomized trades.
6. **Trading-book costs amplify the failure (H6).** Compare both estimators
   at 0.5x, 1x and 1.5x displacement. Scale the entry/exit gates AND fill
   charges together through PairSpec regimes. Keep other fees unchanged.
   If the relative loss remains at low costs, book cost alone cannot explain
   it; do not interpret hypothetical cost changes as achievable fills.

## Validation and reporting rules

- Rebuild feature files from this worktree's pinned raw bars; audit duplicate
  timestamps, ordering, finite source columns, periods and data gaps.
- Reproduce recorded CCF and QFF native controls before attribution.
- The mixed-sigma runner must reproduce the production runner with identical
  entry/exit signals (both old and new); all runs must pass independent trade
  cost/PnL audits and the equity ledger identity.
- Use an identical validity mask within each comparison; quantify native vs
  common-mask differences. Different warmup/hole footprints cannot be called
  estimator skill.
- Verify prefix invariance for modified signals and completed trades.
- Measure uncertainty using paired weekly blocks, and concentration using
  leave-one-calendar-month-out session returns. Blocks overlap in economic
  information; do not describe them as independent prospective experiments.
- Save exact parameters, data/code hashes, session returns, trades, tables,
  and command provenance. A compact notebook will inspect saved evidence;
  the reusable Python script owns expensive experiments.
- Do not adopt a replacement strategy from this diagnosis. Distinguish
  observed backtest mechanisms, plausible interpretations, and unsupported
  hypotheses in the technical report.
