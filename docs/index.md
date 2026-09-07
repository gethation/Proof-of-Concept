# Experiments

`main` carries the engine, the registry, the ingest and the current
configuration. Every experiment is a branch: what makes it one is the
parameters it runs and the conclusion it reaches, not new core code. This is
the map — one line of question, one of answer, and where to read the rest.

Reproduce any run on any branch with `scripts/report/reproduce.py`, which
re-runs it and lets `git status data/runs/` say whether anything moved.

| experiment | branch | question | answer |
|---|---|---|---|
| **Signal sigma** | `qff-signal-variants` | Which mean and sigma should the z-score use? | An EWMA RMS of the deviation, span one trading day (995 bars). Adopted for qff_tsm 2026-09-03. Ahead in 8 of 8 held-out blocks, 4 of 4 forward-only months, bootstrap P=0.92. |
| **Sigma transfer** | `ccf-sigma-transfer` | Why does that sigma fail on ccf_umc? | A patience premium ccf cannot pay: its deviation is 60% gone by the close, so the raised bar abandons trades that never come back. `sigma_kind` is per-pair. |
| **Sigma diagnosis** | `codex/ccf-sigma-diagnostics` | Same question, preregistered and independently. | Entry selection, not exits. But "permanently unsuitable" overstates it — January is 86.3% of the variance increase and the bootstrap spans zero. |
| **Perpetual funding** | `worktree-perp-funding` | What does the perp's funding cost, and does it change the halt-rule decision? | Weak on the spread's level, deterministic on its side: every long-spread trade paid, 35 of 35. The apparent Binance cost is one settlement. Charged by `--funding`, off by default. |
| **CCF price crossover** | `ccf-price-crossover` | At what CCF price does ccf_umc's return pass qff_tsm's? | About 68 TWD against the frozen configuration, 78 against the adopted one; observed median is 118. The curve is a knee, not a slope — it saturates above ~120. |
| **CCF session structure** | `ccf-signal-variants` | Does ccf_umc's signal want a phase-dependent threshold, a session-anchored level, or a second tranche at the close? ([plan](ccf_session_structure_plan.md), [full report](ccf_session_structure.md)) | No, no and no: six preregistered hypotheses, all rejected on 14 blocks and leave-one-month-out. Every entry rule removes a cohort that was winning or adds sub-tick trades; frozen levels lose the rolling mean's adaptation. The base cell (w1560 e1.5/x0.5) is efficient. Engine gained phase thresholds, session means and a close rung, all default-off. |
| **Scaled entry** | on `main` | Does splitting the entry into tranches beat one? | Only the night-only two-tranche split, and its gain reverses in August. A candidate, not part of the configuration. |
| **Session thresholds** | on `main` | Does each session want its own entry/exit z? | Only the night entry rule (2.5) held its direction out of sample. The rest of the pipeline scored below the fixed original. |

## Where a report lives

The narrative is in the commit message that produced it — that is the repo's
habit and the commit messages are written for it. Longer write-ups sit in the
branch's own `docs/`, and the machine output is always under
`data/runs/study_*/`: `report.txt` where a study prints one, otherwise the
csv and json beside it.

The two conclusions that are configuration rather than experiment — the
adopted sigma, and ccf_umc keeping the level sigma — are in the README,
because that is where a reader looks for what is in force.

## Two runs that cannot be reproduced

`reproduce.py` re-runs 29 of the 31 tracked run directories byte for byte.
The other two are recorded here rather than left to be rediscovered:

- **`qff_tsm_final_nightladder`** — its `summary.json` records results but no
  invocation, and its shape matches no current script.
- **`study_price_vs_edge`** — no `summary.json`, and no script in the repo
  produces it (`git grep price_vs_edge -- scripts/` finds nothing). The
  finding it supported, that crossing cost scales as 1/price, was later shown
  to be confounded with the calendar and is superseded by the price-crossover
  study above.

Neither should be trusted as a current result. They need either a
reconstructed invocation or deletion; until then they are history, not record.
