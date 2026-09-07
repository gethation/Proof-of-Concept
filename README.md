# Proof of Concept — pair-spread backtest, minimum viable rebuild

A from-scratch rebuild of the Concept-Proof backtest engine, per
`Concept-Proof/docs/backtest_rebuild_handoff.md`. The **data updaters were
ported** from Concept-Proof (reviewed first); the **feature builder, engine,
grid and screen were rewritten** from the handoff's reasoning, not the old
code.

Two pairs, one strategy: the same equity listed in two places, hedged leg
against leg, trading mean reversion of the price gap — while refusing to
believe any edge smaller than the cost of crossing two order books.

| | Taiwan leg | Overseas leg | FX | Sessions |
|---|---|---|---|---|
| `ccf_umc` | TAIFEX CCF (2,000 sh/contract) | NYSE:UMC ADR (=5 sh) | FX_IDC USDTWD splice | NYSE RTH |
| `qff_tsm` | TAIFEX QFF (100 sh/contract) | OKX TSM-USDT perp (=5 sh) | BitoPro USDT/TWD 1m | TAIFEX clock |

## Branches

`main` carries the engine and everything every variant needs: the pair
registry, the ingest and feature pipeline, the engine and its scaled-entry
sibling, the reports, and the research tools (`walk_forward.py` above all --
no strategy claim in this repo should be made without it). Every knob added
here defaults to the previous behaviour and is pinned by a self-test that
proves the default path is bit-identical, so `main` can absorb capability
without changing any result. Fixes and core work land here.

A strategy variant gets its own branch off `main`. What makes it an
experiment is the parameters it runs and the conclusion it reaches, not new
core code; if it needs an engine capability, that capability belongs on
`main` behind a default-off switch and the branch merely turns it on.

## Running

Everything runs in the `ConceptProof` conda env (see `requirements.txt`). A
clone is complete and needs no extra tooling.

Two directories are deliberately absent from a clone and are rebuilt, not
recovered — see the comments in `.gitignore`:

```
conda run -n ConceptProof python scripts/features/spread.py --pair qff_tsm   # data/features
conda run -n ConceptProof python scripts/features/spread.py --pair ccf_umc
```

Per-run `equity.csv` and the EV study's `bars.csv` come back by re-running
the run or study that made them; every `summary.json` beside them is
tracked, so the numbers are checkable without rebuilding anything.

```
conda run -n ConceptProof python scripts/backtest/engine.py --self-test
conda run -n ConceptProof python scripts/backtest/engine.py --pair ccf_umc --window 1950 --entry-z 2 --exit-z 0.25
conda run -n ConceptProof python scripts/report/grid.py --pair qff_tsm
conda run -n ConceptProof python scripts/update_data.py            # refresh bars + rebuild spreads
```

Single runs and grids write to `data/runs/<tag>/` (trades.csv, equity.csv,
summary.json / grid.csv, survivors.csv).

## Layout

```
scripts/
  lib/        paths, Taipei time, bar IO, FX splice, IBKR fee schedule,
              pairs.py  <- THE registry: contract terms, tick & displacement
                           schedules, fees, session model, weekend policy
  ingest/     taifex_ticks/taifex_1m (time & sales -> 1m, cumulative merge)
              ccxt_ohlcv (OKX perp, BitoPro FX)   tv_bars (UMC 1m, FX_IDC)
              ibkr_umc (optional deep UMC backfill; needs IB Gateway)
  features/   spread.py -> data/features/<pair>/spread_1m.csv
  backtest/   engine.py (signals, fills, costs, audit, self-tests; the mean
              and sigma behind the z-score are pluggable -- Params.mean_kind,
              sigma_kind, sigma_window, plus the session-anchored means over
              mean_sessions -- and the entry threshold can depend on the
              session phase (open_minutes / open_entry_z, close_minutes /
              close_entry_z); every default is the original engine bit for bit)
              scaled.py (1-3 tranches on the frozen entry frame; day/night
              rung lists; split vs add-on sizing; a close rung that adds the
              next tranche in the last minutes of a session while the signal
              is still on; no-rung run is bit-identical to engine.py -- gated
              on real data before every study)
  report/     grid.py (parameter sweep + tick-based screen)
              equity_chart.py / equity_compare.py (one run, or several runs
              overlaid on one interactive chart)
  research/   ev_table.py (second-tranche expected value by frozen-frame
              state: what one more contract nets, added at each point of a
              baseline trade; the pre-check for any scaled-entry rule)
              session_params.py (day x night threshold sweep: does each
              session want its own entry / exit z? diagonal = ordinary grid)
              scaled_sweep.py (ladders vs the plain engine on the same
              thresholds: Sharpe, drawdown, monthly record, 70/30 time split)
              ccf_session_structure.py / ccf_close_addon.py (ccf_umc's six
              preregistered session-structure hypotheses -- phase thresholds,
              session-anchored means, a close-hour tranche -- judged per
              block, leave-one-month-out and forward-only; docs/ccf_session_
              structure*.md)
  update_data.py  runs the updaters in dependency order, then the spreads
data/
  raw/        TAIFEX daily time-&-sales zips, byte-for-byte      tracked
  bars/       canonical 1m series per venue, append-merged        tracked
  features/   spread files (pure function of bars)                rebuilt
  runs/       trades, fills, summaries, grids, reports            tracked
              equity.csv and the EV study's bars.csv              rebuilt
```

Tracked or not follows one question: can this be got back? `data/raw` and
`data/bars` cannot — TAIFEX publishes 30 trading days, tvdatafeed's
anonymous endpoint about 19, OKX not much more — so they are source, and
history exists only because the updaters run on a schedule and append-merge.
Everything under `data/features`, plus the two per-bar dumps in `data/runs`,
is a pure function of the above and of parameters that are themselves
recorded, so it is rebuilt on demand.

Ordinary Git holds all of it; Git LFS was tried and reverted. The bar series
are the case LFS is worst at: an append-merge rewrites the whole file, but
the new bytes are all at the end, so Git's delta compression stores a day's
refresh of all eight files in about 11 KiB per file, while LFS keeps a
complete copy of every version. Measured on `qff1_1m.csv`: 7.6 MB on disk,
858 KiB packed, 11 KiB per appended version — against 8.4 MB per version in
LFS, a factor of ~780. Extrapolated over a year of daily refreshes that is
~32 MB versus ~23 GB, and the free LFS tier stops at 1 GiB. LFS earns its
keep on large files that do not compress and do not append; a text time
series is neither.

## The rules that keep the numbers honest

- **Displacement in two places at once.** Half the round-trip book width (in
  spread units) both shifts the entry/exit thresholds (`z_short = z - d/σ`,
  `z_long = z + d/σ`; closing flips the side) *and* is charged on every fill
  (`notional × d / 100` per side). Both live in `engine.py` a few lines apart.
  It scales 1/price and follows a per-date schedule (QFF's tick cut
  2026-07-05: 5 → 1 TWD), resolved per bar; the guard checks the **resolved**
  value.
- **Signal at close, fill at next tradable bar's open.** Entries cancel after
  15 minutes unfilled; exits always fill. A leg with no native open at the
  fill bar fills at the last close and is **labelled** `close` — never
  silently substituted (`tw_entry_basis` / `tw_exit_basis` on every trade).
- **Ticks, at the entry-time tick.** `ticks = net / contracts / tick_value`,
  with the tick in force at ENTRY. The grid screen requires ≥15 trades,
  median ≥2 ticks, ≤15% of trades under 1 tick, and neighbour cells' mean
  Sharpe ≥ the grid median. **If nothing passes, that is the finding** — there
  is deliberately no fallback to the unscreened best.
- **Windows count bars, not time.** A rolling window spanning a data hole
  wider than the widest legitimate weekend (3.3 days) takes no entries.
- **The weekend rule belongs to qff_tsm only**, and is implemented as "the
  next session starts >24h from now": the perp trades through TAIFEX's halt,
  so holding is a naked perp position. It also fires before single-leg
  holidays — same failure, different calendar. ccf_umc has no such rule (both
  legs halt together; adding it cost 19.7% of net in the old system).
- **Masks are derived by the engine from `lib/pairs.py`,** never read from
  data files. The old file-carried masks are exactly how the wrong weekend
  rule reached ccf_umc.
- **Independent audit after every run** (`audit_trades`): every fill price,
  basis label, cost and PnL is re-derived from the input frame at the trade's
  own timestamps and compared to what the run recorded — not from the trade's
  own fields, which is how the old self-certifying validator passed its own
  bug.
- **First-principles validation** (`scripts/report/validate.py`), deliberately
  independent of the old system — its results are the thing under doubt, so
  agreement with them proves nothing. Per pair: every spread row re-derived
  straight from the raw bar CSVs (exact-minute matches, forward-fill
  provenance, session membership, and proof that each FX close had already
  become *known* by the row's close time); **walk-forward invariance** (trades
  completed inside a 70% prefix must be bit-identical with and without the
  future 30% — any lookahead anywhere breaks this); trade invariants (fills
  strictly after signals, inside the delay budget, no position across a halt);
  and the ledger (final equity − capital = Σ trade PnL). The ledger check
  caught a real bug on first run: entry costs evaporated from the equity curve
  at position close.
- **Costs**: crossing, TAIFEX fee 88 TWD/contract/side, TAIFEX tax
  `round(price × mult × 2e-5)`, IBKR per-share schedule (ccf_umc) or 5 bps
  (qff_tsm). Crossing must dominate (observed here: ~78% ccf_umc, ~61%
  qff_tsm); if it does not, suspect the displacement is not reaching the
  fills.

## Current qff_tsm configuration (adopted 2026-09-03; the 2026-09-02 configuration is the reference)

```
conda run -n ConceptProof python scripts/backtest/engine.py --pair qff_tsm \
    --window 2340 --entry-z 1.5 --exit-z 0.25 --night-entry-z 2.5 --night-exit-z 0.25 \
    --sigma-kind dev_ewm --sigma-window 995 --tag qff_tsm_recommended
```

The original single-threshold configuration (w2340, 1.5 / 0.25) plus two
learned changes. First, a night-session signal needs 2.5 sigma: the only
part of the day x night study that held its direction on held-out blocks
(`scripts/research/walk_forward.py`); the window choice, a session-specific
exit, the time-fallback rung and the deeper ladders did not, and the
selection pipeline as a whole scored below the fixed original out of
sample. Second, the z-score's sigma is an EWMA RMS of the deviation from
the rolling mean, span one TAIFEX trading day (995 bars), instead of the
sample std of the spread over the window. The search that found it and the
second round that tried to break it are an experiment and live on the
`qff-signal-variants` branch (`sigma_estimators.py`, `sigma_validation.py`,
and the `study_sigma_*` runs); what belongs here is the conclusion and the
configuration it changed. Against the 2026-09-02 configuration at the same
thresholds
(`data/runs/qff_tsm_recommended_2026-09-02`): Sharpe 3.91 vs 2.85, net 344k
vs 277k, drawdown -2.1% vs -2.7%, 49 trades vs 60 (11 night vs 19), 20% under
one tick vs 28%; ahead in all 8 held-out blocks (three two-month, five
monthly; minimum +0.41); ahead 4 of 4 months when the span is chosen
forward-only on the data seen so far; ahead across spans 650-1170, mean
windows 1950-3120, exits 0-0.5 and entries 1.5-2.0 with the night rule on,
and at 1.5x-2x displacement; a weekly-block bootstrap puts P(gain > 0) at
0.91, against the 0.65 the night rule scored when it was adopted. (Those two
figures are from the 2026-09-06 data; on the sample the adoption was made on
they were 0.92 and 0.67, and the point gap has eased from 1.06 to 0.95 as
nine more sessions came in.) The mechanism: the
scale widens after a persistent dislocation, so the entry stops chasing a
drift, and narrows when the spread has hugged its mean, so a fresh
departure is caught early; night entries halve and earn twice as much each.

What it is not. It does not transfer to ccf_umc (worse at that pair's best
cell at every span -- that pair's reversion happens across the overnight
gap, outside the frame's bars). It loses at entry 3.0: the deviation sigma
runs ~1.2x the level std, so deep nominal thresholds under-trade. It adds
nothing without the night rule. The night-only two-tranche split
(`backtest/scaled.py`) must NOT be stacked on it (-0.13, 3 of 8 blocks); it
stays a rejected candidate. And it is 49 trades on the same six months the
thresholds were chosen on, with the net gain concentrated in one April
episode (the Sharpe gain is not). Expect about 2.5 to 3 forward, judge it
against the 2026-09-02 configuration on the September-October sessions --
which no part of this search has seen -- and re-measure OKX's book before
trading it.

The halt/weekend rule stays on. `scripts/research/weekend_rule.py` measures
what it costs: turning it off is worth about +32k net and +0.4 Sharpe on the
2026-09-02 configuration, consistently across every block. Re-measured on the
adopted sigma it is smaller -- about +12k and +0.31 -- because the deviation
scale already declines most of the trades the rule would have blocked; that
re-measurement is on the `qff-signal-variants` branch. Either way it is among
the steadiest improvements anyone has found here. It is still not taken,
because
the frame has **no bars inside a halt**: the run holding through gaps of up
to 100 hours cannot see what happened in them, so its drawdown is
understated by construction, and the perp leg -- margined on its own
account, with the futures leg's offsetting gain unreachable until the next
weekday transfer -- moved up to 3.1% across the halts in this sample with
only 24 of them observed. Buy that trade only after modelling the margin
path, not on the backtest number.

## ccf_umc stays on the level sigma, and why that is a pair fact

`sigma_kind` is a per-pair choice, not a repo-wide one. qff_tsm runs the
deviation EWMA; ccf_umc runs the sample std of the level, and moving it loses
0.7 to 1.5 Sharpe at that pair's own best cell.

Two studies asked why, independently and with different methods --
`ccf-sigma-transfer` (five hypotheses written down first, both pairs side by
side) and `codex/ccf-sigma-diagnostics` (six preregistered hypotheses, 38
controlled interventions). **They agree on the mechanism.** Both locate it at
entry selection rather than exits: the two configurations share only 11 of 43
ccf entries, and a 2x2 that assigns old and new sigma to entry and exit
separately puts +26,673 TWD on the entry side against -22,866 on the exit.
Both reject the obvious explanations -- skipping the session-open bars buys
+0.04 Sharpe one way and +0.04 the other, no span from a quarter-session to
twelve days beats the level std, and matching the two estimators' scale does
not recover the gap.

**They disagree on how firmly to say it.** The transfer study explains the
gain as a patience premium the pair cannot pay: flooring sigma at the slow
std keeps +0.77 of qff's +1.06, so the value is in waiting out an inflated
scale, and qff can wait (0.86 of the deviation carries across the overnight
gap) while ccf cannot (68-bar half-life, 60% gone by the close, 4 of 15
flagged episodes ever re-entered). The diagnosis answers that "permanently
unsuitable" overstates the evidence: January alone is 86.3% of the variance
increase, dropping it flips the Sharpe gap from -0.535 to +0.105, and a
33-week paired bootstrap spans [-1.443, +0.512].

Both are right about what to do -- ccf_umc keeps the level sigma -- and the
disagreement is about what would change it. Treat the transfer study's two
measurements as the portable test for any new pair: **what share of the
deviation has reverted by the session close, and what fraction of flagged
episodes get re-entered.** Treat the diagnosis's January decomposition as the
reason not to close the question: the loss is concentrated, not diffuse, so
new months can still move it. Neither study is superseded by the other.

## Known caveats

- **qff_tsm displacement is inherited, not observed**: measured on Binance's
  book, applied to OKX data (thinner). Costs are probably understated until
  re-measured; every report carries this note.
- The spread files' credibility rests on `validate.py`'s raw-bar re-derivation,
  not on agreement with the old repo. (For the record, a one-off diff at
  rebuild time found qff_tsm identical and ccf_umc differing only where
  intended: the 2026-03-02 session dropped by the FX-staleness filter the old
  1m config defined but never applied, plus 201 bars of upstream FX
  revisions.)
- tvdatafeed's anonymous endpoint serves ~19 days of UMC 1m; TAIFEX publishes
  30 trading days of time & sales. **History exists only because the
  updaters run on a schedule and append-merge.** `data/raw/` holds every
  TAIFEX zip ever captured; bars can be rebuilt from it with
  `taifex_1m.py --from-cache`.
- Raw period returns are reported unannualised, deliberately.
