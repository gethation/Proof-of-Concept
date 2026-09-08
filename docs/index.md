# Experiments

`main` carries the core and the three runs that are configuration. Every
experiment that has reached an answer is frozen as an annotated tag and its
branch is gone. This is the map — one line of question, one of answer, and
the tag to read the rest from.

What the three configurations themselves do — curves and figures on one page
— is [strategy_report.html](strategy_report.html), rebuilt by
`scripts/report/strategy_report.py`. This file is about the questions that
were asked around them.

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
| **CCF session structure** | `study/ccf-session-structure` | to 2026-09-05 | Does ccf_umc's signal want a phase-dependent threshold, a session-anchored level, or a second tranche at the close? | No, no and no: six preregistered hypotheses, all rejected on 14 blocks and leave-one-month-out. Every entry rule removes a cohort that was winning or adds sub-tick trades; frozen levels lose the rolling mean's adaptation. The engine kept the three capabilities, all default-off. |
| **CCF low price** | branch `ccf-low-price` | to 2026-09-05 | Why does the baseline not earn while CCF trades below 100 TWD (2026-01-06 → 05-08, 75 of 156 sessions)? | Three layers, in this order of size. The calendar: at matched cost the low region's Sharpe is 5–6 below the high region's at every book width, its deviation reverts four times slower inside the session (half-life 156 bars vs 38) and only a third of it by the close. The tick: 100 TWD is a TAIFEX tick boundary (0.1 below, 0.5 above) and the registry charged the 0.5-tier book throughout — three times the market's; corrected, the region's net goes 42k → 103k and its Sharpe is ahead in 18 of 18 cells, but only to 1.8 against the high region's 8.1. The size: the strategy's 8 contracts are 250% of the low region's CCF volume per minute. Read [ccf_low_price.md](ccf_low_price.md) (中文版 [ccf_low_price.zh-TW.md](ccf_low_price.zh-TW.md)); the plan it was held to is [ccf_low_price_plan.md](ccf_low_price_plan.md). |
| **CCF low price, stage two** | branch `ccf-low-price` | to 2026-09-05 | Liquidity aside, how does the low region earn? | Close earlier. Exit 0.25σ keeps the same 25 entries, is flat a day sooner and takes four more winners: net +20%, Sharpe 1.8 → 2.3, forward-only 90k vs 70k — thin, and resting on one February's turnover. A higher bar (2.0–2.5) earns the same on half the trades; a longer window trades net for Sharpe; the gap rules fail outright (a next-open stop takes the shared entries from +97k to +6k — the region's trades need two sessions). Every pass hurts the high region: price-conditional rules on one four-month period. Best case 18% annualised against 66% above 100. [ccf_low_price_stage2.md](ccf_low_price_stage2.md) (中文版 [ccf_low_price_stage2.zh-TW.md](ccf_low_price_stage2.zh-TW.md)); plan [ccf_low_price_stage2_plan.md](ccf_low_price_stage2_plan.md). |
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
