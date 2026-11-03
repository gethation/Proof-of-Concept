# Can a UMC perpetual stand in for the NYSE ADR?

Branch `umc-perp`, 2026-10-26 .. 10-28. A feasibility screen, not a backtest:
the contracts are 2–5 weeks old, so the question is answered from what each
venue publishes today (fees, books, trades, funding), not from history.

**Answer: no — not for ccf_umc as it trades now, and not at any hour the ADR
cannot cover.** One venue (Hyperliquid's `xyz:UMC`) has a usable book, only
from 10:00 to 16:00 New York time, at roughly 2–4x the ADR's taker cost. Every
ADR-linked book is empty outside US hours, which removes the perp's one
structural advantage, 24/7 trading.

Reproduce: `scripts/research/umc_perp_survey.py` (collector) and
`scripts/research/umc_perp_report.py` (tables, written to
`data/runs/study_umc_perp/report.txt`); `scripts/research/umc_perp_tw_leg.py`
(Taiwan-linked perps as the CCF leg). Raw inputs are in `data/raw/umc_perp/`.

## Venues: two different instruments

Found by scanning every ccxt exchange's market list plus the public contract
endpoints of 28 venues ccxt misses or mis-parses. Binance, OKX and Aster — the
venues with the deepest TSM books — list no UMC.

| family | venue / symbol | listed | 1 unit = |
|---|---|---|---|
| ADR-linked (~18.7 USDT) | Bybit `UMCUSDT` | 10-09 | 1 ADR (5 shares) |
| | Zoomex `UMCUSDT` — Bybit's book, level for level | 10-09 | |
| | Gate `UMC_USDT` | 10-12 | |
| | HTX `UMC-USDT` | 10-14 | |
| | BingX `NCSKUMC2USD-USDT` | — | |
| | Hyperliquid `xyz:UMC` (HIP-3, USDC margin) | — | |
| 2303.TW-linked (~3.8 USDT) | MEXC `UMCSTOCK_USDT` | 09-24 | 1 Taiwan share |
| | WEEX `UMCUSDT` | — | |
| | Bitget `TWUMCUSDT` | 10-14 | |

The Taiwan-linked contracts index the local share. They carry **no ADR
premium**, so they cannot replace the ADR leg; in US hours they barely move
with CCF's night session (60-minute correlation 0.29–0.41), so they cannot
replace the CCF leg either (see below).

## Fees are not the constraint

Base-tier taker 0.9–8 bps per side (MEXC 2.0, BingX/HTX 5.0, Bybit 5.5,
Bitget 6.0, Gate 7.5, WEEX 8.0; Hyperliquid ~0.9 under growth mode). Bybit's,
HTX's, WEEX's and Hyperliquid's rates are not confirmed for these contracts.
The ADR leg costs ~5.5 bps per side (IBKR $0.005/ADR plus half a cent).

## Books

Medians of 3-minute snapshots, 10-26 08:36 → 10-28 08:37 UTC (8,651
venue-snapshots: two US sessions, two CCF day sessions, the hours between).
"Take" is the per-side cost vs mid of a taker fill for one CCF lot (400 ADR,
~$7.5k) and one backtest leg (1M TWD, ~$31k).

| venue | session | spread | depth ±50 bps | take $7.5k | take $31k |
|---|---|---|---|---|---|
| **Hyperliquid** | **US RTH** | **28** | **$245k** | **15** | **26** |
| Hyperliquid | CCF day | 273 | $0 | 198 | 320 |
| Bybit | US RTH | 63 | $45 | 196 | 784 |
| Bybit | CCF day | 66 | $46 | 210 | 761 |
| HTX | US RTH | 154 | $0 | 90 | 101 (95% unfillable) |
| Gate | US RTH | 181 | $0 | 108 | 159 |
| BingX | US RTH | 67 | $46 | 165 | 278 |
| WEEX (TW) | any | ~125 | $0 | 370–650 | 390–700 |
| MEXC (TW) | US RTH | 23 | $764k | 14 | 16 |
| Bitget (TW) | US RTH | 16 | $111k | 9 | 19 |
| ADR (IBKR) | US RTH | 1 cent (~5) | — | ~5.5 | ~5.5 |

Hyperliquid's makers quote from about 10:00 New York (not the 09:30 open) to
16:00 and leave, on both sessions sampled; outside that window the hourly
median spread is 86–340 bps. Its mid follows the ADR's last trade in that
window (median +3 bps, sd 11; −1 on 10-26, +8 on 10-27). Bybit's mid also
tracks (+10, sd 14) but nobody quotes size near it; BingX's mid sat ~126 bps
over the ADR on both days. The Taiwan-linked books were much deeper on the
second US session than the first (MEXC within ±50 bps $394k → $1.3M), so
their medians move with the sample.

Taker round trip per leg, against the ADR's: Hyperliquid in RTH costs **+21
bps at 1 lot and +43 bps at $31k** more; every other ADR-linked venue costs
+175 bps or more, in every session. For scale, ccf_umc_best grosses ~159 bps
per trade (mean) and pays ~68 bps of costs on both legs.

## Volume is mostly synthetic

7 days to 10-26 08:00 Taipei, USDT notional per day:

| venue | per day | minutes with a trade | weekend share / weekend clock share |
|---|---|---|---|
| BingX | 1,229k | 100% | 0.99 |
| MEXC (TW) | 558k | 100% | 0.18 |
| HTX | 382k | 100% | 0.98 |
| Bitget (TW) | 376k | 18% | 0.17 |
| WEEX (TW) | 152k | 100% | 0.98 |
| Bybit | 24k | 10% | 1.04 |
| Hyperliquid | 9k | 2% | 0.69 |
| Gate | 1k | 1% | 1.05 |

BingX, HTX and WEEX trade every minute and as much on weekends as on weekdays
— flow that ignores the underlying's hours. HTX's minutes are 4 trades in 66%
of cases, largest print $102. Real ADR-linked flow is Bybit's ~$24k and
Hyperliquid's ~$9k a day; Bybit's median print over six hours was $6.70.

## Funding

CEX venues: under 2.5 bps/day in absolute value, mostly zero (Bybit 98% of
settlements). Hyperliquid funds hourly: mean −12.6, absolute **54 bps/day**.
ccf_umc_best's median hold is 1.96 days (p90 5.1), so on the one venue with a
book funding is a material, sign-dependent cost — measured over two weeks only.

## Nor can a Taiwan-linked perp replace the CCF leg

The opposite swap: keep the ADR and replace CCF with MEXC or Bitget. That
would cut the TW leg's cost. CCF costs ~55 bps per round trip at 119 TWD (the
0.5-TWD tick is ~42 bps), against ~29–33 bps on the 48-hour median for MEXC
and Bitget in US RTH. On 10-26 alone the two cost the same (~62 bps). It fails
on the signal. ccf_umc trades only in US RTH, against CCF's night session, and
the replacement has to move with the ADR in those hours
(`scripts/research/umc_perp_tw_leg.py`, 09-28 .. 10-27):

| leg, US RTH | hours | corr to ADR, 60m | beta | vol / ADR vol |
|---|---|---|---|---|
| CCF night | 102 | 0.89 | 0.88 | 0.99 |
| MEXC | 126 | 0.14 | 0.28 | 1.96 |
| Bitget | 30 | 0.52 | 0.29 | 0.56 |
| WEEX | 30 | 0.48 | 0.34 | 0.72 |

Nor do they catch up with the ADR later. On Mon–Thu sessions, MEXC's beta to
the ADR's session move is 0.55 inside RTH and 0.06 from the US close to 09:30
Taipei, against CCF's 0.81 and 0.16. Its deviation from CCF does largely
close at the Taiwan open, which is a separate trade (`docs/tw_perp_basis.md`). Built from
MEXC, the ADR premium has a within-session sd of 114 bps against CCF's 29, and
the two premium series correlate only 0.22. A strategy run on it would trade
the perp's own noise, not the ADR premium. The venues' index price is not
frozen at night, but it follows the ADR only partly. On 10-27 the ADR rose
~2.2% in its first three hours; MEXC's index rose ~1.1%, mostly within one
hour, then stayed flat through the US afternoon. Its composition is not
published.

## What is left

* **Short borrow.** Shorting the ADR needs a borrow; a perp does not. The
  `umc-cfd-costs` study priced that holding cost. If it exceeds ~21–43 bps per
  short trade, Hyperliquid in RTH could be worth a backtest on the short side
  only. Not tested here.
* **Re-survey in a few months.** These books are weeks old. The thing to watch
  is a market maker on an ADR-linked contract outside US hours — that, not
  RTH depth, is what would make a perp worth having.

## Notes on the data

* gate, weex and bitget serve only ~7 days of 1m bars and Hyperliquid 5,000;
  `data/raw/umc_perp/ohlcv_*` cannot be fetched again.
* Book sizes are stored in base units (contracts × contract size).
* TAIFEX: 10-23 and 10-26 were not trading days. `Daily_2026_10_27.zip` was
  night-only when fetched 10-26 and was moved aside, not committed (see the
  partial-zip trap); TAIFEX bars here end at the 10-22 night session.
