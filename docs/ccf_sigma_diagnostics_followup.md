# Follow-up after the first 38 runs

Recorded after the preregistered run finished at 2026-09-05 09:28 UTC.
This is explicitly a post-result diagnostic follow-up, not preregistration.

The shared-mask CCF comparison raises net PnL by 3,807 TWD but reduces
session Sharpe by 0.535. Removing January reverses the Sharpe gap. January
accounts for approximately 86% of the increase in the sum of centered
squared session returns. The entry-only intervention retains the adverse
January return; the exit-only intervention does not create it.

Next checks are accounting/attribution, not a search for new trading rules:

- Reconcile monthly and session contributions to the increased return
  variance; compare all four interventions' mean and standard deviation.
- Trace the January 17 long-spread position and January 20 marking loss to
  its recorded leg prices, next-bar fills and costs. Report within-trade
  adverse excursion separately from final realized loss.
- Quantify how many entry bars and recorded trades the additional estimator
  footprint suppresses, and retain both native and common-mask comparisons.
- Verify opening-observation intervention prefix invariance and add an
  independent loop check for its ignore-na EWMA arithmetic.

No date filter, replacement span, entry floor, or exit rule will be adopted
from this historical diagnosis. The existing Claude CCF transfer report was
read only AFTER the first 38-run result. It independently reproduces the
native runs and weak open-skipping effect; its shared-entry cohort alone
cannot isolate exit causation because changing entries also changes which
future trades are available. This study's 2 x 2 intervention addresses that.
