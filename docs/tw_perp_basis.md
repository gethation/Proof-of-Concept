# TAIFEX stock futures against Taiwan-linked perps

Branch `umc-perp`, 2026-10-29. Interim: a 48-hour book sampler on the five
perps runs to 10-31 01:40 Taipei. Its books at the 09:00 open and the ASE
perps' day-session books are still missing.

The question: can CCF (UMC) and VPF/OZF (ASE) be arbitraged against the perps
that track the same Taiwan share? Both legs reference one share, so the basis

    perp (USDT) × USDT/TWD / futures (TWD) − 1

carries no ADR premium. Whatever it does is the perp straying from the share
and coming back.

**Answer so far: not as a mean-reversion trade, in either name.** The basis
swings 50–200 bps inside a session. Filled at the same 5-minute bucket that
signalled, the swings look very profitable. Filled one bucket later, the
profit is gone: it was bid-ask bounce and stale prints.

**One effect survives, on UMC only.** MEXC's perp drifts away from CCF
during the night, while CCF follows the ADR. It snaps back to where CCF's
night session left it between 08:50 and 09:15, when the Taiwan cash market
opens. Entered before CCF's night close at 05:00 and closed at 09:15–10:00,
the trade went the right way on all 9 nights with a deviation over 100 bps,
and netted about +120–140 bps per trade after both legs' costs. That is 9
trades in four weeks on one venue: a candidate, not a result.

Reproduce: `scripts/research/tw_perp_basis.py`, written to
`data/runs/study_tw_perp_basis/report.txt` and `trades.csv`; the chart,
`scripts/research/tw_perp_basis_chart.py` to `basis_chart.html`. Perp bars,
funding and books come from `scripts/research/umc_perp_survey.py` (`history`;
`snapshot --prefix books_tw`).

## Contracts

| share | futures | sessions | perps linked to the Taiwan share |
|---|---|---|---|
| UMC 2303 | CCF, 2,000 sh | day 08:45–13:45 + night 15:00–05:00 | MEXC `UMCSTOCK_USDT`, Bitget `TWUMCUSDT`, WEEX `UMCUSDT` |
| ASE 3711 | OZF 2,000 sh; VPF 100 sh (listed 08-03) | **day only** — neither trades at night | Bitget `TWASXUSDT`, WEEX `ASEUSDT` |

The name `ASXUSDT` does not mean the Taiwan share. On BingX, Bitget
(`ASXUSDT`), MEXC (`ASXSTOCK_USDT`), HTX, WEEX (`ASXUSDT`) and Gate it trades
at ~43.4 USDT and tracks the ASX ADR (2 shares). Only Bitget `TWASXUSDT` and
WEEX `ASEUSDT` (~21.5 USDT = one 3711 share at ~698 TWD) track 3711.

WEEX's UMC perp printed nearly the same basis as MEXC on every night both
were sampled, to the bps on two nights. It looks like a copy of MEXC's price,
not a separate market. Its book (370–650 bps a side) rules it out either way,
and WEEX's ASE book is as bad.

## Costs, taker, per side

| leg | lot | per side | note |
|---|---|---|---|
| CCF | 2,000 sh ≈ $7.9k | 25.5 bps | registry book (`ccf_umc` displacement) + 88 TWD fee + tax |
| OZF | 2,000 sh ≈ $42.9k | 8.0 | half a 1-TWD tick + fee |
| VPF | 100 sh ≈ $2.2k | 19.9 | of which the 88-TWD fee is **12.6** |
| MEXC UMC | at CCF's lot | day 34.6 · US RTH 16.4 · other night 24.3 | taker 2 bps + half the book crossing |
| Bitget UMC | at CCF's lot | day 45.4 · US RTH 14.8 · other night 21.1 | taker 6 bps |
| Bitget TWASX | OZF lot / VPF lot | 16.6 / 8.3, night only so far | 5 snapshots; day pending |

A round trip costs ~100–120 bps on CCF/MEXC and ~140 on CCF/Bitget. VPF's
fee makes it the expensive way to hold ASE.

## The basis, by session

5-minute buckets in which both legs printed, 09-29 .. 10-28 (Bitget and
ASE from 10-19).

| pair | session | median | sd | within-session sd | half-life |
|---|---|---|---|---|---|
| CCF / MEXC | day | −14 | 72 | 63 | 5 min |
| | night, US RTH | −40 | 204 | 112 | 17 min |
| | night, other | −68 | 140 | 56 | 5 min |
| CCF / Bitget | day | +1 | 51 | 49 | 4 min |
| | night, US RTH | −21 | 156 | 57 | 11 min |
| OZF / Bitget TWASX | day | +8 | 73 | 69 | 2 min |
| VPF / Bitget TWASX | day | +7 | 74 | 69 | 2 min |

Within a session, the swings revert in minutes. That speed is the warning
sign: much of it is one leg's last trade bouncing between bid and ask.
CCF's tick alone is ~39 bps at 128.5 TWD.

## In-session reversion is an artifact

Rule: short the basis when it is *k* bps over its trailing 2-day median, long
when under, out when it crosses back. Net bps per trade:

| | k | A: fill same bucket | B: fill next bucket | C: B + per-session reference | D: C + flat each session |
|---|---|---|---|---|---|
| CCF / MEXC | 100 | **+69** (86% win) | −21 | −53 | −76 |
| | 200 | +191 | +83 (23 trades) | +31 | −62 |
| CCF / Bitget | 100 | +27 | −16 | −40 | −74 |
| OZF / Bitget TWASX | 100 | gross +186 | gross −17 | gross −17 | gross −17 |
| VPF / Bitget TWASX | 100 | gross +194 | gross −9 | gross −9 | gross −18 |

Filling five minutes later removes the edge everywhere. ASE turns negative
before costs. The only cells left positive (CCF/MEXC, large *k*, B and C)
carry positions from the night into the day session. Flat each session (D),
they lose too, which leads to the one real effect.

## The night-to-open catch-up (UMC, MEXC)

During the night CCF follows the ADR (60-minute correlation 0.89) and MEXC's
perp does not (0.14). The basis drifts, by 194 bps (sd) at the night's end.
At the Taiwan open, the perp's index resets to the cash price, which opens
where CCF's night session left it. The perp moves; CCF does not. Regressing
the basis change from 05:00 to 10:00 on the 05:00 deviation gives a slope of
−1.18: the perp leg contributes −1.21, CCF 0.01.

The share of the 05:00 deviation still open (median of 9 nights over 100 bps):

| 08:50 | 09:00 | 09:15 | 09:30 | 10:00 | 13:45 |
|---|---|---|---|---|---|
| 0.67 | 0.06 | 0.08 | −0.31 | −0.13 | 0.32 |

As a trade: signal on the median deviation from the previous day's median
basis over the night's last 30 minutes; enter at the final night bucket
(before 05:00), both legs; exit next morning. Costs are CCF both sides,
MEXC night entry and day exit. Funding is −0.3 bps.

| entry | exit | nights | right way | gross mean | cost | net mean | worst |
|---|---|---|---|---|---|---|---|
| > 100 bps | 09:00 | 9 | 89% | 194 | 105 | +89 | −141 |
| | 09:15 | 9 | 100% | 223 | 105 | +118 | −91 |
| | 09:30 | 9 | 100% | 243 | 105 | +138 | −84 |
| | 10:00 | 9 | 100% | 238 | 105 | +133 | −46 |
| | 13:45 | 9 | 78% | 138 | 105 | +33 | −223 |
| > 150 bps | 09:30 | 5 | 100% | 325 | 103 | +222 | +63 |

A day-session-only version is possible because 67% of the gap is still open
at 08:50: signal at 08:50, fill at 08:55, exit 09:30. It needs no night
position, but it gives up the move between 05:00 and 08:55. Over 11 mornings
above 100 bps, 73% went the right way, with gross 165 against cost 117 =
**+48** (exit 10:00: +66).

**For ASE this is the only form available**, since OZF/VPF have no night
session. It cannot be measured yet. Bitget TWASX printed in both opening
buckets on one morning out of five, so the test needs the perp's quotes,
not its trades. The sampler is collecting them.

Bitget's UMC perp drifts with MEXC's. Since 10-19 (its first bars), the
two venues' basis to CCF correlates 0.99 in the US-hours night and 0.96 in
the rest of the night, with the same sd (156 vs 158, 115 vs 122). On the
three nights both cover, the night-end deviation was −83/−23/−80 on Bitget
against −148/−41/−88 on MEXC. The drift belongs to the Taiwan-linked perps as
a group, not to one venue. An earlier draft read the sd of four night-end
values (43 bps) as Bitget being arbitraged; the paired series does not
support that. Bitget's costs are higher (6 bps taker, ~140 bps per round
trip with CCF), and three nights cannot test it on its own.
`scripts/research/tw_perp_basis_chart.py` draws both series.

## What is not known

* **Nine nights.** Four weeks, one venue, one month of a rising UMC. The exit
  time was picked after looking. The pattern is consistent night by night
  (the table in the report), but the size is not established.
* **The open's book.** MEXC's cost at 09:00–09:30 is the day-session median
  (34.6 bps a side), not the open's. The sampler measures it on 10-29 and
  10-30.
* **Why it persists.** Closing the gap needs both a TAIFEX account and a
  crypto venue. MEXC's index has no night price to anchor to, and Bitget's
  drifts the same way. Neither barrier is permanent.
* **Capital and FX.** The perp leg is USDT margin at MEXC. P&L here is
  basis change, with no FX or counterparty accounting.
* **Measured with ADR betas, the catch-up looks smaller.** On Mon–Thu
  sessions, MEXC captures 0.61 of the ADR's session move by 09:30 next day
  against CCF's 0.96. The trade's P&L is the basis to CCF, not the ADR
  projection, and that closes. The two views are each under 20 observations.

## Data

* Perp bars: MEXC since 09-25 (full listing history); Bitget and WEEX ~7 days
  per fetch, so `history` now merges into the existing CSVs instead of
  overwriting them. Funding the same way.
* OZF/VPF 1m bars rebuilt from the cached TAIFEX zips (`taifex_1m.py
  --from-cache --max-gap-days 13`: the Lunar New Year and the July 2026 hole).
  VPF needed the empty-frame fix from the adr-overnight branch, applied here.
* Daily zips 10-27 and 10-28 checked: both day and night sessions present.
