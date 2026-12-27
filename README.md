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

The code on `main` is the core and nothing beyond it: the pair registry, the
ingest and feature pipeline, the engine, the reports,
and `walk_forward.py` -- no strategy claim in this repo should be made
without it. Every knob here defaults to the behaviour without it and is
pinned by a self-test that proves the default path is bit-identical. A knob
whose study says no leaves `main` when the study's tag is cut: the tag keeps
it working, and `main` keeps only what something runs on.

Three of the runs tracked here are configuration:

| run | pair | what it is |
|---|---|---|
| `qff_tsm_recommended` | qff_tsm | the adopted configuration: w2340, 1.5 / 0.25, night 2.5, deviation-EWMA sigma at span 995 |
| `qff_tsm_best` | qff_tsm | the baseline -- the same shape as ccf_umc's (one threshold pair, level sigma, no night rule) at qff's own parameters |
| `ccf_umc_best` | ccf_umc | ccf_umc's configuration (w1560, 1.5 / 0.5), unchanged since it was first found: the highest net on its grid, but not the highest Sharpe (w3900, 2.0 / 0) and too many trades under one tick for the screen; costed on TAIFEX's price-tiered tick since 2026-11-21 |

`docs/strategy_report.html` draws these three and puts their numbers in one
table — trades, net, return, drawdown, Sharpe, win rate, median ticks, the
share under one tick, and the share of cost that is crossing. It is tracked,
and `scripts/report/chart.py --report` rebuilds it from the runs after any
change that moves them. The pairs get separate panels because their trading
clocks are different and a shared x-axis would be a lie.

Beside them `data/runs` holds a record that is not configuration. A number in
it belongs to the bars and the engine it ran on:

| in `data/runs` | what it is |
|---|---|
| `ccf_umc_best_20261208`, `_20261219`, `_20261223` | the `ccf_umc_best` cell as it came out on those dates |
| `qff_tsm_best_20261219`, `qff_tsm_recommended_20261219`, `_20261223` | the same for the two qff_tsm cells |
| `live_ccf_umc_20261208` | a backtest, not the live record: `ccf_umc_ovn` at w1560, 1.25 / 0.5, trading NYSE hours only, one lot, the account FX book, `--sigma-ddof 0 --no-hole-guard`; bars to 2026-10-29 |
| `live_params` | a backtest as well: `ccf_umc` at w2500, 1.0 / 0.25; bars to 2026-09-19 |
| `grid_qff_tsm_weekend_on_off` | qff_tsm with the halt/weekend rule on and off, and the script that ran it |
| twelve `*.html` pages | analyses, dated 2026-11-19 to 2026-12-23 but for one, most of them in Chinese; three cover TMF against the EWT perpetual and are of the branch `tx-ewt`; the pair as this engine runs it is `tmf_ewtperp`, below |
| `study_tmf_ewtperp`, `study_tmf_ewtperp_dryrun_fit` | `tmf_ewtperp` on this engine: the grid and its checks, and the backtest beside the live system's dry-run; bars to 2026-11-27. [docs/tmf_ewtperp_main_engine.md](docs/tmf_ewtperp_main_engine.md) |

The two `_20261223` runs are today's engine's. The other dated runs and the two
`live_*` ones predate its rules of 2026-12-22 and carry the older
`sharpe_session`, so they do not compare with the three above.

A strategy variant gets its own branch off `main`. What makes it an
experiment is the parameters it runs and the conclusion it reaches, not new
core code; if it needs an engine capability, the branch adds it as a default-off
switch, and the switch comes to `main` only with a conclusion that uses it.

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

`data/features` is deliberately absent from a clone and is rebuilt, not
recovered:

```
conda run -n ConceptProof python scripts/features/spread.py --pair qff_tsm   # data/features
conda run -n ConceptProof python scripts/features/spread.py --pair ccf_umc
conda run -n ConceptProof python scripts/features/spread.py --pair qff_tsm_binance   # what --profile live reads,
conda run -n ConceptProof python scripts/features/spread.py --pair ccf_umc_ovn       # and tests/run.py --full
```

Every run's `summary.json` is tracked, so the numbers are checkable without
rebuilding anything, and so is the `equity.csv` of the eleven single runs. Those
were added past the rule in `.gitignore`, which still leaves out a new run's.

```
conda run -n ConceptProof python tests/run.py                      # after every edit: ~3 s, needs no data
conda run -n ConceptProof python tests/run.py --full               # before a commit: ~8 s, everything below included
conda run -n ConceptProof python scripts/report/validate.py --pair qff_tsm
conda run -n ConceptProof python scripts/report/reproduce.py       # does every tracked run still reproduce? (not today: see below)
conda run -n ConceptProof python scripts/report/grid.py --pair qff_tsm
conda run -n ConceptProof python scripts/research/walk_forward.py --pair ccf_umc   # does picking on the past pay on the month after?
conda run -n ConceptProof python scripts/backtest/engine.py --profile live --pair ccf_umc   # what the live system trades
conda run -n ConceptProof python scripts/report/grid.py --profile live --pair ccf_umc       # the grid around it
conda run -n ConceptProof python scripts/report/live_parity.py --pair ccf_umc               # this engine against the live record
conda run -n ConceptProof python scripts/report/chart.py --report  # -> docs/strategy_report.html
conda run -n ConceptProof python scripts/update_data.py            # refresh bars + rebuild spreads
```

Single runs and grids write to `data/runs/<tag>/` (trades.csv, equity.csv,
summary.json / grid.csv, survivors.csv). `reproduce.py --list` prints the
exact command behind each tracked run, read back out of the run's own output
rather than from a hand-written table.

A setting is declared once, as a field of `Params` in `backtest/params.py`:
its default, its flag, its help and its suffix in a run's name. The command
line, the record in `summary.json` and the way back from a record to a
command line are read off that declaration (`backtest/cli.py`), and
`tests/test_cli.py` requires every field to survive the round trip and no two
settings to share a default directory.

### Changing the engine

`tests/run.py` is every self-test in one process. `--full` adds what needs the
four pairs' spread files: `tests/parity.py`, which holds this tree to a pinned
commit's engine bit for bit; the tracked runs, compared in memory; and
`validate.py`.

**`--full` does not pass as `main` stands, on `reproduce.py` alone.** That script
takes every tracked name under `data/runs` for a run, and 2 of 24 come back
byte for byte, the two `_20261223` ones. The three configuration runs were
written on bars to 2026-12-19 and the bars now reach 2026-12-23; the older
dated and `live_*` runs came from an older engine; the pages and the grid are
not runs. The self-tests, parity and `validate.py` all pass, so read a change
off those. Do not run `reproduce.py --write` meanwhile: it would overwrite the
dated runs with today's results, and `--only` matches by substring, so
`ccf_umc_best` cannot be picked without its dated copies.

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
                           the night session's opening minute
                           (night_start_minute), fixed-lot sizing (tw_lots)
              profiles.py  named command lines: `live` = what Project Lux
                           trades, per pair (engine.py / grid.py --profile)
              sessions.py  the TAIFEX and NYSE clocks and the masks a run
                           trades under
              calendars.py the days and half days NYSE is open
  ingest/     taifex_ticks/taifex_1m (time & sales -> 1m, cumulative merge)
              ccxt_ohlcv (OKX and Binance perps, BitoPro FX), funding
              tv_bars (UMC 1m, FX_IDC; warns of the sessions it lacks)
              ibkr_umc (optional deep UMC backfill; needs IB Gateway)
              ibkr_overnight (a US stock's quotes and prints on IBKR's
              OVERNIGHT venue -- Taipei 08:00-15:50; needs IB Gateway)
  features/   spread.py -> data/features/<pair>/spread_1m.csv
  backtest/   engine.py (signals, the event loop, summary), book.py (book
              width, fees, fills, funding), audit.py (every trade again, by
              its own formulas), params.py + cli.py (the settings, and a
              run's command line both ways). Switches that are off by
              default, each leaving the default path bit for bit: a second
              sigma estimator (sigma_kind, sigma_window), night thresholds,
              FX per cash account (fx_accounting, usd_capital_twd), a book
              width or statistics read from the spread file (book_cost,
              stats_source), what the live system does differently
              (sigma_ddof, hole_guard, fill_at), and the statistics on the
              new base after the overseas leg's ex-dividend
              (ex_settle_minutes, PairSpec.ex_events). A pair may follow a price-tier tick
              schedule (PairSpec.price_tiers) or be declared on us_rth_ovn,
              which adds the overseas leg's overnight window, 08:45-13:45
              Taipei, to its NYSE hours (ccf_umc_ovn; entry_sessions /
              exit_sessions pick whether the window may trade)
  report/     grid.py (parameter sweep + tick-based screen)
              chart.py (one run, several overlaid on one interactive chart,
              or the page over the three configuration runs)
              validate.py, reproduce.py (first principles; do the tracked
              runs come back byte for byte?)
              live_parity.py (this engine against Project Lux's live record,
              opened read-only: statistics, decisions, fills, history ->
              reports/live_parity_<pair>.md, not tracked)
  research/   walk_forward.py (pick the thresholds on everything before a
              month, score the pick on that month, for every month of either
              pair -- so a cell that only fits its sample says so. The study
              tools that used to sit beside it went with their studies; see
              docs/index.md)
  update_data.py  runs the updaters in dependency order, then the spreads
tests/        run.py (all of them; --full adds the real data)
              test_engine / test_loop / test_events / test_dividend / test_cli /
              test_features / test_walk_forward / test_chart / test_ingest /
              test_timeutil
              parity.py (this engine against a pinned commit's, bit for bit)
              synthetic.py, tapes.py (hand-made and random frames)
data/
  raw/        TAIFEX daily time-&-sales zips, byte-for-byte      tracked
  bars/       canonical 1m series per venue, append-merged        tracked
  features/   spread files (pure function of bars)                rebuilt
  runs/       the three configuration runs, and the dated runs,
              grid and pages listed above                         tracked
              a new run's equity.csv                              ignored
```

Tracked or not follows one question: can this be got back? `data/raw` and
`data/bars` cannot — TAIFEX publishes 30 trading days, tvdatafeed's
anonymous endpoint about 19, OKX not much more — so they are source, and
history exists only because the updaters run on a schedule and append-merge.
Everything under `data/features` is a pure function of the above and is rebuilt
on demand. A run's `equity.csv` is one too, of the bars, the engine and the
parameters it records, which is why new ones stay ignored. The eleven tracked
ones are the exception, and 62 of the 66 MB under `data/runs`; today's engine
does not give back those of the older dated runs.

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
  (`notional × d / 100` per side). The gate is `compute_signals`, the charge
  `backtest/book.py`; both read the one resolved width.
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
  own quoted half-spread of that minute -- not the registry's figure.
  `ccf_umc_ovn` is `ccf_umc` with the window
  added and nothing else changed (same tiers, same fees), so the two differ
  only by what the window does; run with `--entry-sessions rth
  --exit-sessions rth` the window feeds the mean and sigma and trades
  nothing. Its Sharpe is sampled at each NYSE close, so it reads on
  `ccf_umc`'s scale, and `max_drawdown_rth` reports the drawdown over NYSE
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
- **A roll is closed on a print.** Every spread file names the contract
  behind each row's futures price (`tw_contract`), and the book is flat where
  it changes: the engine closes at the last bar on which the old contract
  actually traded and an exit is allowed, labelled `roll`, takes no signal and no fill from there to
  the new contract's first bar, and cancels an order still pending from the
  old one. The next month was dearer on every roll of 2026, CCF by 0.03% to
  1.8% and QFF by 0.3% to 1.0%, so a position carried across books a calendar
  step it could not have earned. The bar just before the change is the wrong
  place on a grid that forward-fills -- on TAIFEX's Nasdaq future the
  September 2026 roll's last print was 13:44 and the new contract's first
  15:11, and closing at 15:10 would have booked 86 minutes of the overseas
  leg's move against a price that had stopped. **Still open:** the rolling
  mean and sigma mix the two contracts for a whole window after each roll. On
  bars to 2026-12-19 that is 21% of ccf_umc's bars and 13% of qff_tsm's, and
  20 of ccf_umc_best's 108 trades (174k of its 744k net) were opened there.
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
- **Windows count bars, not time.** A rolling window that reaches across a
  session the data lacks takes no entries. The spread file counts them
  (`sessions_missed`): a session is missing if any TAIFEX product we hold
  printed on its date, New York was open too on the NYSE clock, and the frame
  has no row of it -- or, on that clock, rows that stop before New York's close:
  UMC's bars for 2026-09-24 end at noon, which costs ccf_umc_best three trades
  and 14k. A long weekend or Lunar New Year is a gap with nothing missing, and
  so is a night TAIFEX shut one product for news on its stock
  (`PairSpec.halted_nights`; UMC's on 2026-12-16). `taifex_1m.py` warns when a
  product lacks a night the others have, and names the page that settles it.
- **Nothing fills after the close.** The clock runs to 13:45 and 05:00
  inclusive, so those minutes feed the statistics and mark the book, but
  TAIFEX stops at the first second of either. An order signalled a minute
  earlier waits for the next session, where an entry is too late and is
  cancelled; a halt closes at 13:44 or 04:59.
- **Sharpe is sampled once a trading day** (`sharpe_daily`) and annualised by
  252, on every clock. Until 2026-12-22 the TAIFEX clock was sampled at each
  day and each night session, which understated qff_tsm by about 1.44 times;
  figures quoted from studies before that date are on the old scale.
- **A profile is a command line, not a default.** `--profile live` expands to
  the flags in `scripts/lib/profiles.py` -- what Project Lux trades: its cell,
  the population sigma its running sums keep (`--sigma-ddof 0`), no hole rule
  (`--no-hole-guard`), fixed lots (`--tw-lots 1`), the account FX book, and
  per pair the overnight-fed statistics traded in RTH only (ccf_umc) or the
  Binance leg at its own fee with funding (qff_tsm). Flags typed beside it
  win, but a flag with no opposite, such as `--funding`, cannot be taken
  back. The run records every knob the usual way, so it reproduces from its
  own record and a profile edited later cannot change what an old run
  directory says it ran. The engine prints what live does that no flag
  reproduces on history (the T-5 contract switch with re-seeded statistics,
  decisions on live quotes, same-minute fills, uptime); those gaps are
  measured, not assumed, by `scripts/report/live_parity.py`. The registry,
  the defaults and the three configuration runs do not move.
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
  provenance, session membership, no minute missing inside a session, the
  contract month, the count of lost sessions, and every FX price from a bar
  already *known* at the row's time; it cannot see a minute missing from an
  overnight window, where quotes do lapse); **walk-forward invariance** (trades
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
  the balance converted back at the last bar -- and the account ledger (final
  equity − capital = Σ trade net + FX revaluation) is checked after every run.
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
it at the same thresholds: Sharpe 3.91 vs 2.85 (sampled twice a day, as every figure in this section
was), net 344k vs 277k, drawdown -2.1% vs -2.7%, 49 trades vs 60 (11 night vs 19), 20% under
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
cell at every span in the September studies -- that pair's reversion happens across the overnight
gap, outside the frame's bars). It loses at entry 3.0: the deviation sigma
runs ~1.2x the level std, so deep nominal thresholds under-trade. It adds
nothing without the night rule. The night-only two-tranche split
(`archive/main-2026-12-22:scripts/backtest/scaled.py`) must NOT be stacked on it (-0.13, 3 of 8 blocks); it
stays a rejected candidate. And it is 49 trades on the same six months the
thresholds were chosen on, with the net gain concentrated in one April
episode (the Sharpe gain is not). On bars to 2026-12-19 and today's engine,
which has the rules above: 89 trades vs 112, net 500k vs 457k, `sharpe_daily`
4.82 vs 4.06. Expect about 2.5 to 3 forward on the old scale, about 3.6 to
4.3 on `sharpe_daily`; judge it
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
deviation EWMA; ccf_umc runs the sample std of the level, and in the September
studies moving it lost 0.7 to 1.5 Sharpe at that pair's own best cell. On bars
to 2026-12-19 and the price-tiered tick that gap is there only at long spans:
one NYSE session (390 bars) reads 4.71 against the level sigma's 4.55, 780 bars
4.21, 1,560 bars 3.61. One span out of five ahead by 0.16 is no reason to move,
and no longer a reason to call the question closed.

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
  TAIFEX zip still in hand, and `taifex_1m.py --from-cache --max-gap-days 12`
  folds them back into the bar files. The default limit of 5 days refuses,
  because the cache has two wider gaps: Lunar New Year (Feb 11 to 23) and a
  hole in the captures (Jun 30 to Jul 8). Run it onto the tracked files, never
  from nothing: 3,577 CCF minutes from 2026-06-30 17:25 to 2026-07-07 13:44 are
  in no zip and exist only in `ccf1_1m.csv`.
- **ADR borrow is not charged.** A short UMC ADR pays a lending fee that
  ccf_umc's costs leave out. The study that priced it put it at 1.54% of net,
  with days in two years when the fee ran far higher (`docs/index.md`).
- Raw period returns are reported unannualised, deliberately.
