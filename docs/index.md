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
| **FX accounting** | `study/fx-accounts` | to 2026-10-15 | Does booking FX the way a live account does — USD principal at the venue, the overseas leg's PnL kept in USD — change the results? | Not their quality: Sharpe moves 0.02–0.07 and no ranking moves; account PnL +7.0% / −5.0% / −0.9% (ccf / qff best / qff recommended) at the live accounts' principal. The gain is a long-USD position — principal plus profit piling up overseas — that paid only because TWD weakened ~2%. On `main` as `--fx-accounting accounts`, default off. |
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
