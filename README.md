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

## Branches and tags

`main` carries the core and nothing beyond it: the pair registry, the ingest
and feature pipeline, the engine and its scaled-entry sibling, the reports,
and `walk_forward.py` -- no strategy claim in this repo should be made
without it. Every knob added here defaults to the previous behaviour and is
pinned by a self-test that proves the default path is bit-identical, so
`main` can absorb capability without changing any result.

The only runs tracked here are the three that are configuration:

| run | pair | what it is |
|---|---|---|
| `qff_tsm_recommended` | qff_tsm | the adopted configuration: w2340, 1.5 / 0.25, night 2.5, deviation-EWMA sigma at span 995 |
| `qff_tsm_best` | qff_tsm | the baseline -- the same shape as ccf_umc's (one threshold pair, level sigma, no night rule) at qff's own parameters |
| `ccf_umc_best` | ccf_umc | ccf_umc's configuration (w1560, 1.5 / 0.5), unchanged since it was first found and still the best measured; costed on TAIFEX's price-tiered tick since 2026-11-21 |

`docs/strategy_report.html` draws all three and puts their numbers in one
table — trades, net, return, drawdown, Sharpe, win rate, median ticks, the
share under one tick, and the share of cost that is crossing. It is tracked,
and `scripts/report/strategy_report.py` rebuilds it from the runs after any
change that moves them. The pairs get separate panels because their trading
clocks are different and a shared x-axis would be a lie.

A strategy variant gets its own branch off `main`. What makes it an
experiment is the parameters it runs and the conclusion it reaches, not new
core code; if it needs an engine capability, that capability belongs on
`main` behind a default-off switch and the branch merely turns it on.

When the experiment reaches its answer, the answer comes back here -- as
configuration, or as a row in `docs/index.md` -- and the branch is frozen as
an annotated tag and deleted. The tag's message says what was asked, what was
answered, and which data vintage it was measured on, because a study's number
is only comparable to the bars it ran on:

```
git tag -n99 -l 'study/*'      # what each study asked, and what it answered
git show study/qff-signal-sigma:scripts/research/sigma_estimators.py
```

`archive/main-2026-09-08` is `main` as it stood before it was trimmed to this
shape: every grid, sweep and study run that used to be tracked here, each at
its original path.

## Running

Everything runs in the `ConceptProof` conda env (see `requirements.txt`). A
clone is complete and needs no extra tooling.

Two directories are deliberately absent from a clone and are rebuilt, not
recovered — see the comments in `.gitignore`:

```
conda run -n ConceptProof python scripts/features/spread.py --pair qff_tsm   # data/features
conda run -n ConceptProof python scripts/features/spread.py --pair ccf_umc
```

Per-run `equity.csv` comes back by re-running the run that made it; every
`summary.json` beside it is tracked, so the numbers are checkable without
rebuilding anything.

```
conda run -n ConceptProof python tests/run.py                      # after every edit: ~3 s, needs no data
conda run -n ConceptProof python tests/run.py --full               # before a commit: ~8 s, everything below included
conda run -n ConceptProof python scripts/report/validate.py --pair qff_tsm
conda run -n ConceptProof python scripts/report/reproduce.py --check   # do the three tracked runs still reproduce?
conda run -n ConceptProof python scripts/report/grid.py --pair qff_tsm
conda run -n ConceptProof python scripts/backtest/engine.py --profile live --pair ccf_umc   # what the live system trades
conda run -n ConceptProof python scripts/report/grid.py --profile live --pair ccf_umc       # the grid around it
conda run -n ConceptProof python scripts/report/live_parity.py --pair ccf_umc               # this engine against the live record
conda run -n ConceptProof python scripts/report/strategy_report.py # -> docs/strategy_report.html
conda run -n ConceptProof python scripts/update_data.py            # refresh bars + rebuild spreads
```

Single runs and grids write to `data/runs/<tag>/` (trades.csv, equity.csv,
summary.json / grid.csv, survivors.csv). `reproduce.py --list` prints the
exact command behind each tracked run, read back out of the run's own output
rather than from a hand-written table. A summary's `params` block holds every
knob the run's results depend on, and the script passes every one of them
back or refuses the run by name: `reproduce.py --self-test` sets each field
of `Params` in turn and requires the recorded run to parse back to it, so a
new knob cannot be added without being recorded and forwarded.

### Changing the engine

`tests/run.py` is every self-test in one process. `--full` adds what needs the
four pairs' spread files: `tests/parity.py`, which holds this tree to a pinned
commit's engine bit for bit; the tracked runs, compared in memory; and
`validate.py`.

- **A change that must not move a number** is done when `--full` passes.
  `parity.py --show <case>` prints the first difference of a case that fails.
- **A change that is meant to move results** makes parity fail on the cases it
  touches. Read those, then set `REF` in `tests/parity.py` to the commit that
  made the change.
- **A new rule in the bar loop** needs its bars in the lists under "the bars
  that can matter" in `run_backtest`: the loop steps only on those.
  `tests/test_events.py` compares that with stepping on every bar, so a rule
  whose bars were forgotten fails there. `tests/test_loop.py` is where a rule
  gets a tape worked out by hand.
- **A new field of `Params`** is part of the signal cache's key until it is
  named in `NOT_IN_SIGNALS`, and the tests ask for a second value of it.
- **A sweep** builds one `Prepared` and one `Auditor` and passes them to every
  run, as `grid.py` does: 96 cells of qff_tsm take about 2 s, audit included.

## Layout

```
scripts/
  lib/        paths, Taipei time, bar IO, FX splice, IBKR fee schedule,
              pairs.py  <- THE registry: contract terms, tick & displacement
                           schedules, fees, session model, weekend policy,
                           the night session's opening minute and the
                           contract rolls (night_start_minute, roll_breaks),
                           fixed-lot sizing (tw_lots)
              profiles.py  named command lines: `live` = what Project Lux
                           trades, per pair (engine.py / grid.py --profile)
  ingest/     taifex_ticks/taifex_1m (time & sales -> 1m, cumulative merge)
              ccxt_ohlcv (OKX perp, BitoPro FX)   tv_bars (UMC 1m, FX_IDC)
              ibkr_umc (optional deep UMC backfill; needs IB Gateway)
              ibkr_overnight (a US stock's quotes and prints on IBKR's
              OVERNIGHT venue -- Taipei 08:00-15:50; needs IB Gateway)
  features/   spread.py -> data/features/<pair>/spread_1m.csv
  backtest/   engine.py (signals, fills, costs, audit; the mean
              and sigma behind the z-score are pluggable -- Params.mean_kind,
              sigma_kind, sigma_window, plus the session-anchored means over
              mean_sessions -- and the entry threshold can depend on the
              session phase (open_minutes / open_entry_z, close_minutes /
              close_entry_z), and FX can be booked per cash account instead
              of on the notional (fx_accounting, usd_capital_twd, fx_sweep,
              fx_cost_bps), and a pair's TW tick and book can follow a price
              schedule instead of a date one (PairSpec.price_tiers), and a
              pair can be declared on session model us_rth_ovn, which adds
              the overseas leg's overnight window, 08:45-13:45 Taipei, to its
              NYSE hours (ccf_umc_ovn; entry_sessions / exit_sessions pick
              which of the two may trade, ovn_exit_z gives the window its own
              exit) or us_ovn, the window alone, for a futures leg with no
              night session (no pair here is declared on it), and
              session_flat closes whatever is open at the end of every
              session, and book_cost="frame" reads the book width from the
              spread file, bar by bar and side by side (disp_sell /
              disp_buy), instead of from the registry; every default is the
              original engine bit for bit)
              scaled.py (1-3 tranches on the frozen entry frame; day/night
              rung lists; split vs add-on sizing; a close rung that adds the
              next tranche in the last minutes of a session while the signal
              is still on; no-rung run is bit-identical to engine.py -- gated
              on real data before every study)
  report/     grid.py (parameter sweep + tick-based screen)
              equity_chart.py / equity_compare.py (one run, or several runs
              overlaid on one interactive chart)
              live_parity.py (this engine against Project Lux's live record,
              opened read-only: statistics, decisions, fills, history ->
              reports/live_parity_<pair>.md, not tracked)
  research/   walk_forward.py (block walk-forward over a whole selection
              pipeline -- choose on one block, score on the next -- so a rule
              that only fits its sample says so. The study tools that used to
              sit beside it went with their studies; see docs/index.md)
  update_data.py  runs the updaters in dependency order, then the spreads
tests/        run.py (all of them; --full adds the real data)
              test_engine / test_loop / test_events / test_scaled / test_timeutil
              parity.py (this engine against a pinned commit's, bit for bit)
              synthetic.py, tapes.py (hand-made and random frames)
data/
  raw/        TAIFEX daily time-&-sales zips, byte-for-byte      tracked
  bars/       canonical 1m series per venue, append-merged        tracked
  features/   spread files (pure function of bars)                rebuilt
  runs/       the three configuration runs above                 tracked
              their equity.csv                                    rebuilt
```

Tracked or not follows one question: can this be got back? `data/raw` and
`data/bars` cannot — TAIFEX publishes 30 trading days, tvdatafeed's
anonymous endpoint about 19, OKX not much more — so they are source, and
history exists only because the updaters run on a schedule and append-merge.
Everything under `data/features`, plus each run's `equity.csv`, is a pure
function of the above and of parameters that are themselves recorded, so it
is rebuilt on demand.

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
  2026-07-05: 5 → 1 TWD) or, where the pair carries one, a per-price tier
  schedule (ccf_umc: TAIFEX's stock-futures tick is 0.1 TWD from 50 to 100
  and 0.5 from 100 to 500). The signal gate reads the tier holding the bar's
  own CCF close; a fill reads the tier holding its own fill price, so a bar
  that opens at 99.9 and closes at 100.0 fills in the 0.1 tier. Resolved per
  bar; the guard checks the **resolved** value.
- **An overnight bar is a quote, and says so.** On `us_rth_ovn` the overseas
  leg of an overnight bar is the mean bid/ask mid of that minute on IBKR's
  OVERNIGHT venue, the Taiwan leg the futures print carried at most 15
  minutes, and the book charged on it is half a futures tick plus the ADR's
  own quoted half-spread of that minute -- not the registry's figure. The
  window's last row, 13:45, is the day session's close: it feeds the
  statistics and takes no fill. `ccf_umc_ovn` is `ccf_umc` with the window
  added and nothing else changed (same tiers, same fees), so the two differ
  only by what the window does; run with `--entry-sessions rth
  --exit-sessions rth` the window feeds the mean and sigma and trades
  nothing. Its Sharpe is sampled once a day, at each NYSE close, so it reads
  on `ccf_umc`'s scale, and `max_drawdown_rth` reports the drawdown over NYSE
  bars alone -- the overnight quote is sometimes several percent wide and
  marking a position at its mid moves equity by a move that never traded.
- **A measured book is named by what was measured.** `--book-cost frame`
  gates and charges each side on the spread file's own `disp_sell` /
  `disp_buy` -- selling the overseas leg and buying it are two different
  widths on a real book -- and replaces the whole registry width, tier and
  overnight quote included. Such a run's `displacement_provenance` describes
  the frame's columns (medians and a fingerprint of their bytes), never the
  registry line it did not read, and the fingerprint is in its default tag,
  so two measurements of one pair cannot land in one directory. No pair's
  default frame carries the columns; a study builds its own.
- **A roll is closed on a print.** A pair that marks its contract rolls
  (`PairSpec.roll_breaks`, the first bar on each new front contract) is flat
  before every one: the engine closes at the last bar on which the old
  contract actually traded, labelled `roll`, takes no signal and no fill
  from there to the break, and cancels an order still pending from the old
  contract. The bar just before the break is the wrong place on a grid that
  forward-fills -- on TAIFEX's Nasdaq future the September 2026 roll's last
  print was 13:44 and the break 15:11, and closing at 15:10 would have
  booked 86 minutes of the overseas leg's move against a price that had
  stopped. No pair here marks a roll: CCF and QFF switch at expiry, where
  the two contracts have converged.
- **Flat means flat where a fill can happen.** `session_flat` closes at the
  close of each session's last bar that can take a fill -- 13:44 in an
  overnight window, the session's own last bar elsewhere -- labelled
  `session_end`, and that bar takes no entry: one filled at its open would
  be closed at its close, two books for one minute. The halt rule's forced
  close obeys the same 13:44 on an overnight window.
- **Signal at close, fill at next tradable bar's open.** Entries cancel after
  15 minutes unfilled; exits always fill. A leg with no native open at the
  fill bar fills at the last close and is **labelled** `close` — never
  silently substituted (`tw_entry_basis` / `tw_exit_basis` on every trade).
- **Ticks, at the entry-time tick.** `ticks = net / contracts / tick_value`,
  with the tick in force at ENTRY (by date, or by the tier holding the entry
  fill's own price). The grid screen requires ≥15 trades,
  median ≥2 ticks, ≤15% of trades under 1 tick, and neighbour cells' mean
  Sharpe ≥ the grid median. **If nothing passes, that is the finding** — there
  is deliberately no fallback to the unscreened best.
- **Windows count bars, not time.** A rolling window spanning a data hole
  wider than the widest legitimate weekend (3.3 days) takes no entries.
- **A profile is a command line, not a default.** `--profile live` expands to
  the flags in `scripts/lib/profiles.py` -- what Project Lux trades: its cell,
  the population sigma its running sums keep (`--sigma-ddof 0`), no hole rule
  (`--no-hole-guard`), fixed lots (`--tw-lots 1`), the account FX book, and
  per pair the overnight-fed statistics traded in RTH only (ccf_umc) or the
  Binance leg at its own fee with funding (qff_tsm). Flags typed beside it
  win. The run records every knob the usual way, so it reproduces from its
  own record and a profile edited later cannot change what an old run
  directory says it ran. The engine prints what live does that no flag
  reproduces on history (the T-5 contract switch with re-seeded statistics,
  decisions on live quotes, same-minute fills, uptime); those gaps are
  measured, not assumed, by `scripts/report/live_parity.py`. The registry,
  the defaults and the three tracked runs do not move.
- **Parity with live is measured in layers, never as one total.**
  `scripts/report/live_parity.py` opens Project Lux's store read-only and
  reports four things apart: (A) live's sigma recomputed from its own bars,
  (B) this engine's rule on live's bars, statistics and quotes -- bar by bar
  against live's own position, then replayed through `run_backtest` -- (C)
  each live fill against the quote it was decided on and the bill against the
  fee model, (D) the same weeks on this repo's history. Every difference is
  listed with what the store says happened in that minute; what it cannot
  explain is printed as unexplained. On the record to 2026-12-05 (ccf_umc, 33
  closed trades): `--sigma-ddof 0` is live's estimator exactly wherever no
  restart sits in the window; the rule is live's (32 trades on the same bar,
  2 displaced by an operator pause and a missing bar, 1 live failed to
  execute; every differing bar has an event in the store); live's crossing
  cost is 9% above this repo's book and its fees within 1%; and on this
  repo's own history z is within 0.25 of live's on only 37% of minutes --
  because the history's futures price is the last trade and live's is the
  quote's middle, half a tick apart. The gap between a backtest and live is
  in the bars, not in the engine. The report and its tables are not tracked:
  they hold live account results.
- **Statistics can be somebody else's.** `--stats-source frame` reads the mean
  and sigma from the spread file's `stat_mean` / `stat_std` instead of
  computing them -- a live system's own record, re-seeded at restarts and
  contract switches, which the bars alone cannot rebuild. Fed its own
  statistics back, the engine is bit for bit itself (self-test); a bar with
  no statistic takes no signal, and the run is named by the statistics'
  fingerprint.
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
  (qff_tsm). Crossing must dominate (observed here, bars to 2026-12-19: ~67%
  ccf_umc, ~56% qff_tsm); if it does not, suspect the displacement is not
  reaching the fills.
- **FX is booked on the notional by default, and that makes every trade
  FX-neutral.** The overseas leg is marked as price × FX on its whole entry
  notional -- the same as converting TWD to USD at every entry and back at
  every exit, for free. A live book does neither: the overseas leg's PnL stays
  in USD, the USD principal sits at the venue, and USD becomes TWD only when
  it is sent home. `--fx-accounting accounts` books that instead -- a TWD and
  a USD cash account, `--usd-capital-twd` converted once at the first bar,
  conversions at the last bar (or monthly with `--fx-sweep monthly`), each
  charged `--fx-cost-bps` -- and the account ledger (final equity − capital =
  Σ trade net + FX revaluation − conversion cost) is checked after every run.
  Each trade then records `os_pnl_usd` and `fx_term_twd`, the FX on its
  notional that the default book would have added.

## Current qff_tsm configuration (adopted 2026-09-03)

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
second round that tried to break it are an experiment and are frozen in the
tag `study/qff-signal-sigma` (`sigma_estimators.py`, `sigma_validation.py`,
and the `study_sigma_*` runs); what belongs here is the conclusion and the
configuration it changed. The 2026-09-02 configuration is the same command
with `--sigma-kind` left at its default, so the comparison is one run away;
the run directory it was measured in is kept at
`archive/main-2026-09-08:data/runs/qff_tsm_recommended_2026-09-02`. Against
it at the same thresholds: Sharpe 3.91 vs 2.85, net 344k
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

The halt/weekend rule stays on. `weekend_rule.py`, in the tag
`study/qff-signal-sigma`, measures what it costs: turning it off is worth
about +32k net and +0.4 Sharpe on the 2026-09-02 configuration, consistently
across every block. Re-measured on the adopted sigma it is smaller --
+11,993 and +0.29 on the 2026-09-06 data -- because the deviation scale
already declines most of the trades the rule would have blocked, and the
rule-off run carries a position through 5 halts rather than 11. Either way it is among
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
`study/ccf-sigma-transfer` (five hypotheses written down first, both pairs
side by side) and `study/ccf-sigma-diagnostics` (six preregistered
hypotheses, 38 controlled interventions). **They agree on the mechanism.** Both locate it at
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
