# Experiments

`main` carries the core and the three runs that are configuration. Every
experiment that has reached an answer is frozen as an annotated tag and its
branch is gone. This is the map — one line of question, one of answer, and
the tag to read the rest from.

What the three configurations themselves do — curves and figures on one page
— is [strategy_report.html](strategy_report.html), rebuilt by
`scripts/report/chart.py --report`. This file is about the questions that
were asked around them.

Two experiments are still open and live on branches, not tags: `b0p-forward`
(B0p on one frozen cell, forward; judged at the first refresh reaching
2026-12-28) and TAIFEX TMF against the EWT ETF perpetual: `tx-ewt`, on the
engine of 2026-12-05, and `tmf-ewtperp`, the same pair on today's
([tmf_ewtperp_main_engine.md](tmf_ewtperp_main_engine.md)).

A study's numbers belong to the bars it ran on, so each row names them.
`main` moves forward with every data refresh; a figure measured on older bars
is not comparable to a current run byte for byte, and the ones below were
measured before the refresh that follows them.

| experiment | tag | bars | question | answer |
|---|---|---|---|---|
| **Signal sigma** | `study/qff-signal-sigma` | to 2026-09-05 | Which mean and sigma should the z-score use? | An EWMA RMS of the deviation, span one trading day (995 bars). Adopted for qff_tsm 2026-09-03. Ahead in 8 of 8 held-out blocks, 4 of 4 forward-only months, bootstrap P=0.907. |
| **Sigma transfer** | `study/ccf-sigma-transfer` | to 2026-08-31 | Why does that sigma fail on ccf_umc? | A patience premium ccf cannot pay: its deviation is 60% gone by the close, so the raised bar abandons trades that never come back. `sigma_kind` is per-pair. |
| **Sigma diagnosis** | `study/ccf-sigma-diagnostics` | to 2026-08-31 | Same question, preregistered and independently. | Entry selection, not exits. But "permanently unsuitable" overstates it — January is 86.3% of the variance increase and the bootstrap spans zero. |
| **Perpetual funding** | `study/perp-funding` | to 2026-08-31 | What does the perp's funding cost, and does it change the halt-rule decision? | Weak on the spread's level, deterministic on its side: every long-spread trade paid, 35 of 35. The apparent Binance cost is one settlement. Charged by `--funding`, off by default. |
| **CCF price crossover** | `study/ccf-price-crossover` | to 2026-09-05 | At what CCF price does ccf_umc's return pass qff_tsm's? | About 68 TWD against the frozen configuration, 78 against the adopted one; observed median is 118. The curve is a knee, not a slope — it saturates above ~120. |
| **CCF session structure** | `study/ccf-session-structure` | to 2026-09-05 | Does ccf_umc's signal want a phase-dependent threshold, a session-anchored level, or a second tranche at the close? | No, no and no: six preregistered hypotheses, all rejected on 14 blocks and leave-one-month-out. Every entry rule removes a cohort that was winning or adds sub-tick trades; frozen levels lose the rolling mean's adaptation. The three capabilities left `main` on 2026-12-22; they are in the tag `archive/main-2026-12-22`. |
| **FX accounting** | `study/fx-accounts` | to 2026-10-15 | Does booking FX the way a live account does — USD principal at the venue, the overseas leg's PnL kept in USD — change the results? | Not their quality: Sharpe moves 0.02–0.07 and no ranking moves; account PnL +7.0% / −5.0% / −0.9% (ccf / qff best / qff recommended) at the live accounts' principal. The gain is a long-USD position — principal plus profit piling up overseas — that paid only because TWD weakened ~2%. On `main` as `--fx-accounting accounts`, default off. |
| **CCF low price** | `study/ccf-low-price` | to 2026-09-05 | Why does ccf_umc not earn while CCF trades below 100 TWD, and what would? | Three layers. The calendar: the low region's deviation reverts four times slower. The tick: 100 TWD is a TAIFEX tick boundary and the registry charged three times the market's book — corrected on `main` as price tiers, which ccf_umc adopted 2026-11-21. The size: 8 contracts are 250% of the region's volume per minute. Liquidity aside, only an earlier exit (0.25σ) adds net, and thinly; the gap and next-open rules fail. |
| **UMC close volume** | `study/umc-close-volume` | UMC to 2026-09-15 | UMC's volume surges at the US close: how old is it, what does it do, and why? | Five years old, market-wide in level, and it does nothing to UMC's own price. CCF follows about half of the ramp at night and most of the rest at its open; what the pair can still trade is 0.05 against a 0.463 round trip. Closing-auction gravity, not marking the close. Not a trade. |
| **UMC as a CFD** | `study/umc-cfd-costs` | to 2026-09-19 | Does the overseas leg as an IBKR share CFD make more than the ADR? | +0.12% of net: nothing. Found on the way: the cost model charged nothing to hold a short ADR (stock-loan fee, 1.54% of net, with a two-year tail to 189% a year), and the number that would decide the question — the CFD's quoted spread — has not been measured. `--carry` stays in the tag. |
| **Intrabar touch** | `study/spread-hl-touch` | to 2026-10-15 | Should a signal fire when the spread bar's high or low touches the threshold, rather than on the close? | No. Against the same fill the touch trigger loses on most configurations. What looks like a gain is the same-bar close fill, and three quarters or more of that is the futures leg's own closing print. |
| **UMC overnight** | `study/umc-overnight` | to 2026-10-15 | Does IBKR's overnight venue give ccf_umc a second window? | Trading it adds money, not quality: thin entries and a 1.50% round trip against 0.48% in RTH. The larger gain is measuring it — the RTH-only strategy with the overnight quotes in its statistics ("B0p") is +0.28 Sharpe. A candidate there, tested in the next row. |
| **B0 vs B0p walk-forward** | `study/b0p-walk-forward` | to 2026-10-22 | Does B0p survive choosing its own cell each month? | Yes, under both rankings: walk-forward costs B0p far less than B0, whose w1560 is a lone in-sample peak. The variant with no session limit earns more only at fills the overnight touch, as recorded live, holds 64–65% of the time. B0p's cell is `--profile live --pair ccf_umc`; the registry does not move. |
| **ADR overnight trio** | `study/adr-overnight` | to 2026-10-15 | Do ASE, Chunghwa and ChipMOS trade like ccf_umc in the overnight window? | Chunghwa and ChipMOS cannot be traded there: the books are 317 and 490 bps half wide. ASX/OZF earns in all 32 cells and passes no screen — the money is the ADR's stale quote at the Taiwan open, gone within minutes, and shrinking. |
| **ADR + UMC sizing** | `study/adr-umc-portfolio` | to 2026-10-15 | One pool of capital for ccf_umc and ozf_asx: how should it be split? | UMC first to its capacity (about 15 CCF), then whole OZF contracts, then VPF minis; nothing in scope uses more than 8.1M TWD. A sizing table on estimated capacities, not a configuration. |
| **Stock perpetuals** | `study/umc-perp` | to 2026-11-21 | Can a UMC, TSMC or ASE perpetual replace the ADR, or the future, as a leg? | Not as they trade now. Every engine profit is a fill at a price nobody was quoting: the grids lose most of it five minutes later, the books are thin or empty outside US hours, and on several venues a kline's open is the previous close. |
| **US index perps** | `study/us-index-perp` | 2026-04-07 to 11-16 | TAIFEX UNF / SPF against Binance's QQQ / SPY perpetuals? | No. +40% and +27% only at the futures' stale last print; at real futures prices 0 of 144 cells are positive on UNF and SPF's best is under 1%. |
| **Gold token perps** | `study/gold-perp` | to 2026-11-21 | PAXG against XAUT perpetuals on one venue, after costs? | No. A round trip is 21–52 bps at taker fees against deviations of a few bps; nothing passes on any of four venues since 2026-03-26. |
| **TX close flow** | `study/tx-close-flow` | 2026-01-02 to 11-27 | Do leveraged-ETF rebalancing and the settlement average leave a tradable move in TX? | No, both killed by preregistered rules. The momentum slope vanished July–November while the ETF's assets were largest, and a placebo window shows the same generic intraday momentum. |
| **0050 futures basket** | `study/srf-basket` | 2026-01-02 to 11-27 | The mini 0050 futures against a TX + QFF hedge? | No, killed at stage 0: the spread's one-day standard deviation is about one round trip, and the gross edge is gone a minute after the signal. |
| **Scaled entry** | `archive/main-2026-09-08` | to 2026-09-05 | Does splitting the entry into tranches beat one? | Only the night-only two-tranche split, and its gain reverses in August. A candidate, not part of the configuration. |
| **Session thresholds** | `archive/main-2026-09-08` | to 2026-09-05 | Does each session want its own entry/exit z? | Only the night entry rule (2.5) held its direction out of sample. The rest of the pipeline scored below the fixed original. |
| **Halt/weekend rule** | `archive/main-2026-09-08` | to 2026-09-05 | What does the rule cost, and what does dropping it hide? | +11,993 net and +0.29 Sharpe to drop it on the adopted sigma — but the frame has no bars inside a halt, so the rule-off drawdown is understated by construction. Stays on. |

## Where a report lives

Inside its tag. The narrative is in the commit message that produced it —
that is the repo's habit and the commit messages are written for it — longer
write-ups sit in that tree's own `docs/`, and the machine output is under
`data/runs/study_*/`.

```
git tag -n99 -l 'study/*'                                    # every question and answer
git log --oneline main..study/ccf-session-structure          # what that study did
git show study/ccf-session-structure:docs/ccf_session_structure.md
git show archive/main-2026-09-08:data/runs/study_weekend_rule/comparison.csv
```

The two conclusions that are configuration rather than experiment — the
adopted sigma, and ccf_umc keeping the level sigma — are in the README,
because that is where a reader looks for what is in force.

## What `archive/main-2026-09-08` holds

`main` was trimmed to the core on 2026-09-08: from 31 tracked run directories
to the three that are configuration, and from five research scripts to
`walk_forward.py` alone. Nothing was lost — that tag is `main` as it stood
the moment before, so every grid, sweep and study run is still at its
original path. `git show archive/main-2026-09-08:<path>` retrieves any of
them, and the tag's own message lists what it holds.

Two directories in it were already known not to reproduce, and were retired
there rather than carried forward:

- **`qff_tsm_final_nightladder`** — its `summary.json` records results but no
  invocation, and its shape matches no script that ever existed here.
- **`study_price_vs_edge`** — no `summary.json`, and no script in the repo
  produced it. The finding it supported, that crossing cost scales as
  1/price, was later shown to be confounded with the calendar and is
  superseded by `study/ccf-price-crossover`.

Neither is a current result. They are history, not record.
