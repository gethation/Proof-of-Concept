# Running the UMC leg as a CFD: what it costs

**Asked**: if the overseas leg were an IBKR share CFD instead of the NYSE ADR,
does the strategy make more or less money?

**Answered**: **+552 TWD over 51 trades — +0.12% of net.** Nothing. And that
answer is worth less than the two things the exercise turned up on the way:
the cost model was missing the cost of *holding* the leg entirely, and the one
input that would actually decide this has never been measured.

Measured on the 2026-09-19 data vintage, `ccf_umc` w1560 / 1.5 / 0.5,
2026-01-06 → 2026-09-19, 165 sessions, 51 trades, leg notional 1,000,000 TWD.

---

## 1. The cost model had a hole, and it was directionally asymmetric

The engine charged nothing to hold a position. For the perp leg that was known
and `--funding` fixes it. For the ADR it hid behind a true statement — "an NYSE
ADR pays no funding" — that answers a different question. **A short ADR pays
stock-loan fee every day it is open**, and 24 of these 51 trades are short the
overseas leg.

So the omission flattered exactly one side of the book. `--carry` closes it:

| | ADR long | ADR short |
| --- | --- | --- |
| what is financed | the Reg T loan, half the notional | nothing |
| what is paid | (benchmark + 1.5%) x 0.5 = **2.69%** p.a. | the day's **borrow rate** |

Charging it costs **7,281 TWD, 1.54% of net** — small, and it was silently
absent.

The rate is not a constant and that is the whole reason it is a series rather
than a number. IBKR's own FEE_RATE for UMC, two years to 2026-09-18:

| | in-sample (177 d) | two years (500 d) |
| --- | --- | --- |
| median | 0.97% | 1.81% |
| p90 | 1.76% | **19.53%** |
| max | 31.16% | **188.86%** |

Ingest: `scripts/ingest/ibkr_borrow.py`. **Units**: IBKR returns FEE_RATE as a
FRACTION. Cross-checked against names whose borrow is known — AAPL 0.0025, T
0.0025–0.0041, GME 0.0031–0.0048 — and 0.0025 is IBKR's general-collateral
floor of 0.25%. Read as percent, AAPL would borrow at a quarter of a basis
point, which no lender charges.

## 2. What the CFD changes, exactly

Same 51 trades, same gross PnL to the digit, so the difference is **exact, not
an estimate** — there is no sampling noise in a paired comparison.

| | ADR | CFD | CFD better by |
| --- | ---: | ---: | ---: |
| overseas fees | 33,028 | 31,089 | **+1,939** |
| carry | 7,281 | 8,668 | **−1,388** |
| **net PnL** | **465,164** | **465,716** | **+552 (+0.12%)** |

**Where the +1,939 comes from**: a CFD is not a security, so there is no SEC
fee and no FINRA TAF. Those are levied on the seller of a security and there
is no seller of one. 38.0 TWD per overseas sell, against 36.6 TWD hand-built
on the mean trade (SEC 27.5 + TAF 9.1). The commission itself is the same
$0.005/share either way.

**Where the −1,388 comes from**, and it is the interesting half:

| | ADR | CFD |
| --- | ---: | ---: |
| long, 71 day-holds | 5,527 (2.81% p.a.) | 11,055 (5.62% p.a.) |
| short, 63 day-holds | 1,754 (1.02% p.a.) | **−2,386 (−1.38% p.a.)** |

**The CFD flips the sign of the directional asymmetry.** A CFD finances the
whole notional because the client posted margin rather than cash, so the long
side pays benchmark + 1.5% on 100% of the position instead of on the Reg T
half. The short side is the mirror: it is *credited* benchmark − 1.5% on the
whole notional, against an ADR short that is credited nothing at this account
size. Under the ADR the short side pays and the long side pays a little; under
the CFD the long side pays double and the short side gets paid.

Both implied rates read 4.46% above their headline — identically, because
carry is charged on the notional marked at each session boundary rather than at
entry, and the sample's positions appreciated. The same factor on both rows is
what says it is the marking and not a rate bug.

## 3. The number that would actually decide this has not been measured

The overseas book. The ADR's is about 2 bps of half-spread — a penny on a $24.61
share — which is why the previous model folded it into noise against a TAIFEX
book measured at 23 bps. A CFD is quoted by IBKR, not by the NBBO, and nobody
has looked:

| overseas half-spread | net | vs CFD at 0 bps |
| --- | ---: | ---: |
| 0 bps | 465,716 | — |
| 2 bps | 445,288 | −20,428 |
| 4 bps | 424,861 | −40,855 |
| 8 bps | 384,005 | −81,711 |

Exactly linear (ratio 1.0116 against a hand-build at all three widths; the 1.2%
is the exit fill's own notional).

**Every 2 bps costs 20,428 TWD — 4.3% of net, and 37 times the entire CFD
advantage.** If the CFD quotes 2 bps wider than the ADR's NBBO it loses by
19,876. The honest reading of §2 is therefore: *the two instruments cost the
same, and which is cheaper is decided entirely by a spread nobody has
measured.*

Measuring it costs one US session: quote the CFD and the stock side by side
during RTH and compare. Until then this row is the study's largest uncertainty
by a factor of thirty.

## 4. The in-sample borrow never touched the tail

Carry is exactly linear in the borrow rate and the trade list does not move, so
the short leg's cost at other borrow levels is arithmetic, not a re-run:

| borrow | ADR short | CFD short | % of net (ADR) |
| --- | ---: | ---: | ---: |
| in-sample median 1.0% | 1,675 | −2,435 | 0.4% |
| two-year median 1.8% | 3,134 | −976 | 0.7% |
| two-year p90 19.5% | 33,723 | 29,613 | **7.2%** |
| two-year max 188.9% | 326,148 | 322,038 | **70.1%** |

The 31.16% spike of 2026-07-08 fell outside every short position's holding
window; the three costliest carry days in the whole run are *long* trades at
about 3% p.a. So the sample is benign, not representative.

**And it moves the §2 conclusion.** The CFD short is credited benchmark − 1.5%
= 2.38%, so it is a net credit only while the borrow is below that. In-sample
that is true on 98.3% of days. Over two years it is true on **56.6%** — the
borrow was above 2.38% on 43.4% of days. The CFD's short-side credit is a
property of these nine months, not of the instrument.

## 5. What this backtest structurally cannot tell you

**Leverage.** The engine has no margin model: `contracts = round(leg_notional /
(multiplier x price))` and `period_return = net / capital_twd`. Doubling the
size doubles every number linearly. So the CFD's real case — that IBKR charges
48.3% initial on the ADR and about 20% on a CFD, which is one lot against two —
is settled by margin arithmetic and not by anything in here. See
`Project-Lux/docs/IBKR_LEVERAGE_RESEARCH.md`.

This study's job was the other half: check that the CFD does not cost more
before betting on it being able to carry more. It does not, by 0.12%.

**Entry gating.** Costs do not feed the entry gate — only the TAIFEX book width
does — and the trade list is identical across all seven runs. A real system
facing a wider overseas book would skip its marginal trades, so the §3 rows are
a conservative upper bound on the damage.

## 6. Runs

```
python scripts/ingest/ibkr_borrow.py

python scripts/backtest/engine.py --pair ccf_umc --window 1560 --entry-z 1.5 --exit-z 0.5 \
    --overseas-fee ibkr --tag cfd_study_adr
python scripts/backtest/engine.py --pair ccf_umc --window 1560 --entry-z 1.5 --exit-z 0.5 \
    --overseas-fee ibkr --carry ibkr_adr --tag cfd_study_adr_carry
python scripts/backtest/engine.py --pair ccf_umc --window 1560 --entry-z 1.5 --exit-z 0.5 \
    --overseas-fee cfd  --carry ibkr_cfd --tag cfd_study_cfd
# and --overseas-crossing-bps 2 | 4 | 8 for the sensitivity
```

| run | net | vs baseline |
| --- | ---: | ---: |
| `cfd_study_adr` (baseline, no carry) | 472,445 | — |
| `cfd_study_adr_carry` | 465,164 | −7,281 |
| `cfd_study_cfd` | 465,716 | −6,729 |
| `cfd_study_adr_carry_oxb2` | 444,737 | −27,709 |
| `cfd_study_cfd_oxb2` | 445,288 | −27,157 |
| `cfd_study_cfd_oxb4` | 424,861 | −47,585 |
| `cfd_study_cfd_oxb8` | 384,005 | −88,440 |

Every run's independent trade audit passes, and it re-derives carry from the
session boundaries rather than from the field the run recorded.

## 7. Capability added, and how it defaults

Per the repo's rule, the engine capability is default-off and pinned:

* `--carry {none,ibkr_adr,ibkr_cfd}` — default `none`, the previous engine.
* `--overseas-fee cfd` — the per-share commission with no SEC and no TAF.
* `--overseas-crossing-bps` / `PairSpec.overseas_crossing_bps` — default 0.
* `PairSpec.borrow_bars` — default `None`; `--carry` on a pair without one is
  refused, and a sample starting before the series is refused rather than
  back-filled with zero.

Eleven self-tests, including that declaring a borrow series does not move the
carry-off path by one digit, that an intraday round trip carries nothing, that
Friday-to-Monday accrues three calendar days, and that the ledger identity
survives carry. `scripts/report/reproduce.py` on `main`'s tracked runs already
drifted before this branch — the 2026-09-19 data refresh was committed without
re-running them — and all 48 of the old trades reproduce bit for bit here
(`max|diff| = 0` on net and every cost item), with the 3 new ones all after the
old sample's end.

## 8. Caveat on the rates

`BENCHMARK_USD = 3.88%` is the Fed Funds effective rate of 2026-09-18 and the
±1.5% spread is IBKR's published headline for a small balance. Both are
defaults a run may override and both should be re-checked before any of this
is used to justify a live decision. The CFD margin figure quoted in §5 is
itself an estimate — the whatIf that would have measured it came back
`460 No trading permissions`.
