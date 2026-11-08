# CCF against the Taiwan-linked UMC perps, and the same on TSMC and ASE: the idea and the evidence

Status as of 2026-11-08. Everything here lives on branch `umc-perp`
(worktree `.claude/worktrees/umc-perp`). Sections 1–6.6 use the sample
2026-09-29 08:45 to 2026-11-03 04:59 Taipei: 34.8 calendar days, one month
in which UMC fell from 168.5 to 106 TWD. Section 6.7 (Bitget alone) uses
data to 2026-11-05 04:59. Section 7 (TSMC and ASE) uses data from 10-19 to
11-05 (TSMC) and 11-06 (ASE). Money is TWD unless marked.

## 1. The idea

Two instruments reference the same share, UMC (2303.TW):

* **CCF**, the TAIFEX stock future: 2,000 shares, TWD, day and night
  sessions.
* **USDT perps whose index is the Taiwan share**: MEXC `UMCSTOCK_USDT` and
  Bitget `TWUMCUSDT`. Priced per Taiwan share (~3.2–3.8 USDT).
  These are not the ADR-linked UMC perps (~18.7 USDT = 1 ADR), which have no
  book outside US hours.

Both legs reference one share, so the spread carries no ADR premium. Its
moves are the perp straying from the share and coming back.

**Why the perp strays.** During CCF's night session, CCF follows the US ADR
(60-minute correlation 0.89) while the perps barely do (0.14). The basis
drifts, with an sd of 194 bps at the night's end. At the Taiwan cash open the
perps' index resets to the cash price, which opens near where CCF's night
left it. The perp moves and CCF does not: regressing the 05:00→10:00 basis
change on the 05:00 deviation gives a slope of −1.18, of which the perp leg
contributes −1.21 and CCF 0.01. Share of the 05:00 deviation still open
(median of 9 nights over 100 bps):

| 08:50 | 09:00 | 09:15 | 09:30 | 10:00 | 13:45 |
|---|---|---|---|---|---|
| 0.67 | 0.06 | 0.08 | −0.31 | −0.13 | 0.32 |

Bitget's perp drifts with MEXC's. From 10-19, their basis to CCF correlates
0.99 (US-hours night) and 0.96 (rest of night), with the same sd. The drift
belongs to the Taiwan-linked perps as a group.

Inside a session the basis also swings 50–200 bps with 4–17 minute
half-lives. Most of that is one leg's last trade bouncing between bid and
ask (section 6.1).

**The strategy as tested** is the repo's standard z-score mean reversion
(`backtest/engine.py`) on the CCF/perp spread:

* `fair = perp_close × USDT/TWD / share_ratio` (share_ratio 1), and
  `spread = (fair − ccf) / (fair + ccf) × 200`, so 1 unit ≈ 1%.
* z is (spread − rolling mean) / rolling sample std over `window` 1-minute
  bars on the TAIFEX session grid: day 08:45–13:45, night 17:25–05:00,
  ~995 bars per trading day.
* Each threshold is shifted by the displacement (half the round-trip book
  width, in spread units): `z_short = z − disp/std`, `z_long = z + disp/std`.
* Short the spread (long CCF, short perp) when `z_short > entry_z`. Long it
  (short CCF, long perp) when `z_long < −entry_z`.
* A short exits when `z_long < −exit_z`, a long when `z_short > exit_z`. A
  positive exit_z therefore waits for the spread to overshoot the mean.
* Signals are taken at a bar's close and filled at the next bar's open, on
  both legs.
* Entries that cannot fill within 15 minutes are dropped. Positions are
  force-closed before weekend halts, because the perp trades through the
  weekend while CCF does not.
* Each leg is 1M TWD: CCF contracts = round(1M / (2,000 × price)), so 3 at
  168 and 5 at 106. The perp quantity matches that notional.
* The engine books against 2M TWD of capital (1x).

Bitget lists the same kind of perp on two more Taiwan shares, TSMC
(`TWTSMUSDT`) and ASE (`TWASXUSDT`). Section 7 runs the same engine on them
against their TAIFEX futures: QFF for TSMC, and OZF and VPF for ASE.

## 2. Instruments

| | CCF | MEXC `UMCSTOCK_USDT` | Bitget `TWUMCUSDT` |
|---|---|---|---|
| unit | 2,000 shares | contract size 0.01, min 1 contract | — |
| tick | 0.5 TWD at ≥100 TWD, 0.1 below 100 | 0.001 USDT | — |
| hours | day 08:45–13:45, night 17:25–05:00 | 24/7 | 24/7 |
| listed / first bars | — | 2026-09-24 | listed 10-14, bars from 10-19 |
| taker / maker fee | 88 TWD per contract per side + tax 0.002% of notional | 2 bps / 0 | 6 bps |
| margin | TAIFEX tier 2 (updated 11-02): initial 16.2%, maintenance 12.42%, settlement 12% | max 20x; initial 5%, maintenance 2% | max 20x; at 10x cross margin the largest position is 2,000,000 USDT (~670k shares, ~335 CCF lots) |
| funding | — | every 8h; since 09-29 mean +0.41 bps per settlement, mean abs 1.03 bps | every 8h; 65 settlements 10-14..11-05, mean +0.12 bps, most are 0 |
| minutes with a trade | — | ~100% | ~25% of TAIFEX-session minutes |

* TAIFEX tier 3 would be 20.25% initial and 15.53% maintenance.
* WEEX's `UMCUSDT` prints the same basis as MEXC, to the bps on two nights,
  and its book is 370–650 bps a side.

## 3. Costs

**Engine cost model** (`scripts/lib/pairs.py`, pairs `ccf_umcperp` and
`ccf_umcperp_mexc`):

* Displacement per side at reference price 139.5, scaled by 139.5 / CCF
  price. The whole figure scales, including the perp part, so at 106 the
  engine charges the perp ~27 bps per side.
  * merged book: 0.381 = CCF half tick 0.179 (0.25/139.5) + perp half
    crossing 0.202;
  * MEXC alone: 0.409 (perp 0.230).
* The perp half crossing is at 1M TWD, clock-weighted over 4 nights and
  3 day sessions (10-26..10-30), from 3-minute snapshots.
* Fees: MEXC 2 bps, plus TAIFEX fee and tax.
* Funding is off in every grid number below. Switched on, the top cells
  change by about +450 TWD: 18–24 settlements, a small net receipt.

**Perp half book crossing at 1M TWD (~$30.6k)**, bps, median of 3-minute
rounds:

| session | MEXC | Bitget | MEXC+Bitget |
|---|---|---|---|
| day | 36.9 | 48.4 | 34.3 |
| night | 17.0 | 18.6 | 14.2 |
| clock-weighted | 23.0 | 27.6 | 20.3 |

The Bitget-only pair `ccf_umcperp_bitget` uses displacement 0.455 (0.179 +
0.276) and Bitget's 6 bps taker fee.

**Perp cost per side by window**, including the taker fee, in bps, at 1 / 5
/ 10 CCF lots (1 lot = $7,913 then). Weekdays, 3 mornings, 15 rounds in each
open window:

| window | Bitget | MEXC | MEXC+Bitget |
|---|---|---|---|
| 04:00–05:00 | 16.2 / 27.1 / 43.4 | 8.6 / 10.2 / 12.8 | 8.6 / 10.2 / 12.5 |
| 08:45–09:00 | 36.2 / 43.2 / 57.6 | 19.3 / 25.5 / 29.0 | 19.3 / 25.3 / 28.8 |
| 09:00–09:15 | 89.1 / 181.4 / 235.7 | 47.4 / 52.4 / 55.3 | 43.8 / 50.8 / 53.2 |
| 09:15–10:00 | 52.0 / 78.6 / 97.2 | 41.1 / 45.0 / 49.3 | 36.7 / 43.4 / 48.2 |
| 10:00–13:45 | 46.0 / 56.9 / 70.4 | 33.9 / 38.6 / 41.2 | 31.2 / 36.1 / 39.2 |

**Earlier per-side estimates at one CCF lot** (basis study, CCF at ~128.5):

* CCF: 25.5 bps.
* MEXC: day 34.6, US RTH 16.4, rest of night 24.3.
* Bitget: day 45.4, US RTH 14.8, rest of night 21.1.
* A round trip came to ~100–120 bps for CCF/MEXC and ~140 for CCF/Bitget.

**Perp traded notional, 09:00–10:00, USD per weekday** (MEXC + Bitget):

| 10-20 | 10-21 | 10-22 | 10-23 | 10-26 | 10-27 | 10-28 | 10-29 |
|---|---|---|---|---|---|---|---|
| 4,981 | 116,885 | 14,144 | 48,911 | 5,069 | 5,447 | 131,832 | 751,564 |

On quiet days MEXC alone prints ~$4–5k an hour. One 1M TWD leg is ~$30.6k.

**Bitget book, one snapshot.** Taken from Bitget's app on 2026-11-05 at
about 14:20 Taipei, when CCF was closed: last 2.974, mark 2.979.

* Best bid 2.974, best ask 2.985: the inside spread is 36.9 bps.
* Nine levels a side:
  * asks 22,238 shares ($66,489) up to 2.998;
  * bids 20,610 shares ($61,155) down to 2.961.

Cost of walking that book against the mid (2.9795), before the 6 bps fee.
One CCF lot hedges 2,000 shares:

| CCF lots | shares | USD | buy | sell |
|---|---|---|---|---|
| 1 | 2,000 | 5,959 | 18.5 bps | 20.7 bps |
| 2 | 4,000 | 11,918 | 18.5 | 21.7 |
| 3 | 6,000 | 17,877 | 19.6 | 22.8 |
| 5 | 10,000 | 29,795 | 23.0 | 25.7 |
| 8 | 16,000 | 47,672 | 29.1 | 35.0 |
| 10 | 20,000 | 59,590 | 32.3 | 40.3 |

## 4. Data

* **CCF**: TAIFEX 1-minute front month (`data/bars/taifex/ccf1_1m.csv`).
  39.2% of frame minutes have no CCF print and carry the last price forward.
* **Perps**: 1-minute bars, plus a volume-weighted MEXC+Bitget composite
  (`data/bars/umc_perp/`). Minutes with no trade are forward-filled at zero
  volume.
* **Funding**: `data/funding/mexc_umcstock.csv`.
* **FX**: BitoPro USDT/TWD 1-minute bars.
* **Spread frame**: 21,933 rows. Mean −0.18, sd 1.59, min −11.54, max 5.05
  (spread units).
* `Daily_2026_11_03.zip` was night-only when fetched and is not in the
  cache. The 11-02 night session is in the bars.

## 5. Parameters searched

`scripts/report/grid.py`:

* window: 390, 780, 1170, 1560, 1950, 2340, 3120, 3900;
* entry_z: 1.5–4.0 in steps of 0.5;
* exit_z: 0, 0.25, 0.5.

That is 144 cells. The screen requires all of:

* at least 15 trades;
* a median of at least 2 ticks per trade;
* at most 15% of trades under 1 tick;
* a neighbour mean Sharpe at or above the grid median (5.56).

## 6. Results

### 6.1 Basis study before the grid (5-minute buckets, 09-29..10-28)

Rule: short the basis when it is *k* bps above its trailing 2-day median,
long when below, out when it crosses back. Net bps per trade:

| pair | k | fill same bucket | fill next bucket | + per-session reference | + flat each session |
|---|---|---|---|---|---|
| CCF / MEXC | 100 | +69 (86% win) | −21 | −53 | −76 |
| | 200 | +191 | +83 (23 trades) | +31 | −62 |
| CCF / Bitget | 100 | +27 | −16 | −40 | −74 |

The night-to-open trade was tested on its own:

* Rule: enter before 05:00 when the deviation exceeds 100 bps; exit the next
  morning.

| exit | nights | right way | gross | cost | net | worst |
|---|---|---|---|---|---|---|
| 09:00 | 9 | 89% | 194 | 105 | +89 | −141 |
| 09:15 | 9 | 100% | 223 | 105 | +118 | −91 |
| 09:30 | 9 | 100% | 243 | 105 | +138 | −84 |
| 10:00 | 9 | 100% | 238 | 105 | +133 | −46 |
| 13:45 | 9 | 78% | 138 | 105 | +33 | −223 |

* Day-only variant (signal 08:50, fill 08:55, exit 09:30): 11 mornings, 73%
  right way, net +48 bps.
* A sweep of this rule over 14 nights found a plateau: k 75–150, entry
  04:00–05:00, exit 09:20–10:30. The base cell netted +152 bps per trade
  against a cost of 91.
* Scored out of sample, re-picking the cell did worse than the fixed base:
  * leave-one-out: 86 bps per night vs 97.5;
  * expanding window: 10 vs 51 on nights 6 and later.

### 6.2 Z-score grid (data to 11-03)

* Composite leg (`ccf_umcperp`): 17 of 144 cells pass.
* MEXC alone (`ccf_umcperp_mexc`): 14 pass, top cell +455,851, Sharpe 10.85.

Survivors on the composite, in engine fills:

| window | entry_z | exit_z | trades | net | median ticks | Sharpe |
|---|---|---|---|---|---|---|
| 2340 | 1.5 | 0.5 | 16 | 438,668 | 5.9 | 10.43 |
| 2340 | 1.5 | 0 | 16 | 377,583 | 4.8 | 9.11 |
| 2340 | 1.5 | 0.25 | 16 | 390,568 | 5.1 | 9.05 |
| 1170 | 1.5 | 0 | 32 | 412,036 | 3.4 | 9.00 |
| 1950 | 1.5 | 0.5 | 20 | 406,439 | 5.8 | 8.82 |
| 1950 | 1.5 | 0 | 22 | 367,919 | 4.6 | 8.67 |
| 780 | 2.0 | 0 | 22 | 349,303 | 4.1 | 8.58 |
| 1950 | 1.5 | 0.25 | 21 | 379,653 | 4.6 | 8.29 |
| 780 | 2.0 | 0.5 | 20 | 318,127 | 4.2 | 7.07 |
| 1560 | 1.5 | 0.25 | 20 | 315,236 | 4.3 | 6.80 |
| 1560 | 1.5 | 0.5 | 18 | 321,735 | 4.8 | 6.78 |
| 780 | 1.5 | 0 | 38 | 367,434 | 2.8 | 6.75 |
| 1170 | 1.5 | 0.5 | 27 | 399,215 | 4.4 | 6.75 |
| 780 | 2.0 | 0.25 | 20 | 296,883 | 3.9 | 6.64 |
| 1170 | 1.5 | 0.25 | 29 | 376,370 | 3.6 | 6.46 |
| 1560 | 1.5 | 0 | 20 | 270,128 | 3.6 | 6.21 |
| 780 | 1.5 | 0.25 | 35 | 345,720 | 3.3 | 6.17 |

**Top cell w2340 e1.5 x0.5:**

* Gross 581,465, fill costs 142,797, net 438,668.
* All 16 trades won: 10 short, 6 long.
* Median hold 8.3 h, longest 20 h.
* Max drawdown on 2M is 2.4%.
* 103 entry signals were dropped by the 15-minute fill limit.

**w1950 e1.5 x0.5:** gross 583,152, costs 176,713, net 406,439, 95% won.
One exit was a forced weekend/halt close.

### 6.3 Where the profit sits

Net by holding pattern, w2340 e1.5 x0.5:

| pattern | trades | net | share |
|---|---|---|---|
| night → next day session | 6 | 133,174 | 30% |
| day only | 2 | 54,520 | 12% |
| night only | 3 | 66,353 | 15% |
| longer | 5 | 184,622 | 42% |

* In the other top cells, night→day trades carry 31–54% of the net.
* Summed over every cell with at least 5 trades: night→day 12.56M, same
  session 8.87M, longer 4.37M (total 25.80M).
* 95% of those 97 cells are profitable on same-session trades alone.

Trades of w2340 e1.5 x0.5:

| side | entry | exit | pattern | CCF in → out | net |
|---|---|---|---|---|---|
| short | 10-01 21:33 | 10-02 09:57 | night→day | 161.5 → 161.0 | 12,118 |
| short | 10-05 08:52 | 10-05 17:25 | longer | 165.5 → 154.0 | 11,508 |
| short | 10-05 20:56 | 10-06 09:24 | night→day | 152.5 → 151.0 | 29,377 |
| long | 10-07 00:36 | 10-07 20:34 | longer | 149.0 → 147.5 | 111,696 |
| short | 10-12 21:50 | 10-13 02:48 | night only | 144.0 → 144.0 | 21,280 |
| long | 10-13 02:49 | 10-13 08:47 | night→day | 144.0 → 142.0 | 28,413 |
| short | 10-14 21:10 | 10-14 22:45 | night only | 140.5 → 140.5 | 21,608 |
| short | 10-15 02:00 | 10-15 10:04 | night→day | 137.0 → 135.0 | 21,172 |
| short | 10-15 13:29 | 10-16 04:59 | longer | 132.5 → 135.0 | 12,688 |
| short | 10-16 08:47 | 10-16 08:57 | day only | 134.0 → 133.0 | 28,025 |
| short | 10-19 08:46 | 10-19 09:01 | day only | 126.0 → 127.0 | 26,495 |
| long | 10-19 13:42 | 10-20 02:29 | longer | 132.5 → 130.0 | 23,582 |
| long | 10-20 22:20 | 10-21 09:15 | night→day | 129.0 → 128.5 | 26,958 |
| long | 10-21 17:36 | 10-21 23:26 | night only | 130.0 → 128.5 | 23,465 |
| short | 10-30 04:15 | 10-30 12:15 | night→day | 112.5 → 109.0 | 15,136 |
| long | 11-02 09:19 | 11-02 22:51 | longer | 110.5 → 108.0 | 25,148 |

The 10-07 trade is 25% of the cell's net.

### 6.4 Fill timing

In this test both legs fill at their last price k minutes after the engine's
fill bar. Signals, exits and cost charges are unchanged.

| cell | engine | +1 min | +5 min | +15 min |
|---|---|---|---|---|
| w2340 e1.5 x0.5 | 438,668 (10.43) | 326,935 (8.76) | 178,148 (4.77) | 149,584 (3.84) |
| w2340 e1.5 x0 | 377,583 (9.11) | 248,385 (6.81) | 193,197 (5.31) | 130,356 (3.50) |
| w2340 e1.5 x0.25 | 390,568 (9.05) | 273,594 (7.26) | 175,947 (4.37) | 152,658 (3.74) |
| w1170 e1.5 x0 | 412,036 (9.00) | 231,622 (5.63) | 86,300 (2.20) | 82,907 (2.00) |
| w1950 e1.5 x0.5 | 406,439 (8.82) | 370,836 (8.77) | 234,983 (6.23) | 146,738 (3.64) |
| w1950 e1.5 x0 | 367,919 (8.67) | 300,166 (7.59) | 189,536 (5.42) | 114,023 (3.06) |

Net TWD (Sharpe per session).

Excluding night→day trades, the +5 min net is 112,987 for w2340 e1.5 x0.5
and 166,364 for w1950 e1.5 x0.5.

Whole grid with +5 min fills, top by Sharpe (≥10 trades):

| window | entry_z | exit_z | trades | net engine | net +5 min | Sharpe +5 min | median ticks | win rate |
|---|---|---|---|---|---|---|---|---|
| 1950 | 1.5 | 0.5 | 20 | 406,439 | 234,983 | 6.23 | 2.69 | 0.95 |
| 1950 | 1.5 | 0 | 22 | 367,919 | 189,536 | 5.42 | 2.36 | 0.82 |
| 2340 | 1.5 | 0 | 16 | 377,583 | 193,197 | 5.31 | 2.79 | 0.88 |
| 1560 | 2.0 | 0.25 | 13 | 248,869 | 183,515 | 5.21 | 1.94 | 0.92 |
| 3900 | 1.5 | 0.25 | 13 | 313,311 | 206,342 | 5.14 | 2.60 | 1.00 |
| 1950 | 1.5 | 0.25 | 21 | 379,653 | 202,489 | 5.08 | 1.84 | 0.90 |
| 1950 | 2.0 | 0 | 10 | 294,752 | 152,904 | 4.78 | 3.12 | 1.00 |
| 2340 | 1.5 | 0.5 | 16 | 438,668 | 178,148 | 4.77 | 1.89 | 0.94 |
| 1560 | 2.0 | 0.5 | 12 | 264,725 | 172,036 | 4.72 | 2.92 | 0.83 |
| 1560 | 1.5 | 0.5 | 18 | 321,735 | 193,541 | 4.71 | 2.19 | 0.89 |

* With +5 min fills, 90% of the 51 cells with at least 10 trades stay net
  positive, against 100% with engine fills.
* The plateau sits at window 1560–2340, entry 1.5–2.0, exit 0–0.5.

### 6.5 CCF's real quotes (Project-Lux)

Project-Lux records CCF ticks with a 5-level book about once a second
(`data/live_ccf_umc_execute.sqlite3`, table `market_ticks`, source
`fubon_ccf`).

**Coverage**

* It covers only 21:30–04:00 Taipei, over 23 nights.
* That is 27.3% of frame minutes, after matching contract months: Lux rolls
  days before the ccf1 series.
* It covers about a fifth of all fills; for the top cell, 7 of 32.

**What the CCF book looks like there**

* The book is 1 tick wide 99% of the time.
* A minute's last print sits at the bid 50% of the time, at the ask 48%,
  and inside 2%.

**Fills at the book vs the print the engine used**

* Over 486 covered fills, the book was on average 0.62 tick worse than the
  print: 0.69 on entries, 0.53 on exits.
* The engine charges 0.5 tick on top of the print.

**Net when CCF is re-priced from the book where covered**

Versions:

* A: the engine as run.
* B: A's trades with covered CCF fills re-priced at the book, the 5 levels
  walked, and the half-tick charge refunded.
* C: signals computed on the CCF mid, then priced as in B.

| | sum over cells with ≥10 trades | share net > 0 |
|---|---|---|
| A engine | 15.31M | 100% |
| A, fills +5 min | 4.86M | 90% |
| B book fills | 15.21M (−0.7%) | 100% |
| C mid signals + book fills | 15.62M (+2.0%) | 100% |

| cell | A | A +5 min | B | C |
|---|---|---|---|---|
| w2340 e1.5 x0.5 | 438,668 | 178,148 | 435,668 | 445,858 |
| w1950 e1.5 x0.5 | 406,439 | 234,983 | 402,939 | 405,047 |
| w1170 e1.5 x0 | 412,036 | 86,300 | 408,536 | 408,611 |
| w3900 e1.5 x0.25 | 313,311 | 206,342 | 309,811 | 294,565 |

**Where the +5 min loss happens** (computed on data to 10-31, same cells):

* 40% at the 08:45–09:15 open, mostly on the perp leg;
* 27% in the rest of the night;
* 21% in the rest of the day;
* 11% in the window Lux covers.

**Trades with both fills inside Lux's window, re-priced with both legs k
minutes later** (CCF at the book, perp at its print), net TWD:

| cell (trades) | k=0 | k=1 | k=2 | k=5 | k=15 |
|---|---|---|---|---|---|
| w2340 e1.5 x0.5 (1) | 22,193 | 25,976 | 27,867 | 29,759 | 10,844 |
| w1950 e1.5 x0.5 (1) | 24,022 | 29,684 | 33,459 | 22,135 | 12,698 |
| w390 e2 x0 (3) | 19,962 | 6,418 | 11,110 | −23,189 | −928 |

### 6.6 Leverage and capital

**5x on the backtest's size.** The same two 1M legs are posted at gross/5,
which is 400,000. Annualisation is simple, ×365/34.8.

| cell | fills | net | period return | annualised | annualised without best trade | max drawdown |
|---|---|---|---|---|---|---|
| w2340 e1.5 x0.5 | engine | 438,668 | 109.7% | 1,149% | 856% | −9.2% |
| | +1 min | 326,935 | 81.7% | 856% | 643% | −11.1% |
| | +5 min | 178,148 | 44.5% | 467% | 299% | −13.4% |
| w1950 e1.5 x0.5 | engine | 406,439 | 101.6% | 1,064% | 970% | −15.6% |
| | +1 min | 370,836 | 92.7% | 971% | 679% | −10.0% |
| | +5 min | 234,983 | 58.7% | 615% | 430% | −13.0% |

The leg size is fixed by perp volume, so these returns do not compound with
capital.

**Worst move against one leg while a position was open**, at 1-minute bar
closes, as a percentage of that leg's notional:

* CCF: 7.25%, on the 10-05 08:52 short, which is long CCF.
* Perp: 7.54%, on the 10-07 00:35 long in w1950.
* Most trades stay under 2% on both legs.

**One CCF contract.** This is the smallest size: leg notional set so that
every trade is one contract.

| cell | engine | +1 min | +5 min | max drawdown (TWD) |
|---|---|---|---|---|
| w2340 e1.5 x0.5 | 126,276 | 94,324 | 53,998 | 16,734–19,175 |
| w1950 e1.5 x0.5 | 115,421 | 109,609 | 70,315 | 17,038–24,890 |

Best single trade at one contract: 37,232. Largest entry notional: 331,000
at 165.5.

**Margin arithmetic for one contract at 106 TWD** (notional 212,000 per
leg):

| | CCF | MEXC perp |
|---|---|---|
| posted at 5x (20%) | 42,400 | 42,400 (~$1,300) |
| exchange initial | 34,344 (16.2%) | 10,600 (5%) |
| maintenance | 26,330 (12.42%) | 4,240 (2%) |
| adverse move before the maintenance line | 7.6% | 18% |

* At 5x both legs together come to 84,800. At 168 TWD, the same contract
  needs 134,400.
* Keeping the CCF leg above tier-2 maintenance through a 10% move takes
  22.4% posted (47,500 at 106). Through tier 3, it takes 25.5% (54,100).
* The two legs sit in separate accounts, a TWD futures account and a USDT
  perp account, and neither margins the other.

### 6.7 Bitget alone (data to 11-05)

Bitget's `TWUMCUSDT` was tested as the only perp leg (`ccf_umcperp_bitget`),
from its first bar on 10-19 11:30 to 11-05 04:59: 10,801 frame minutes,
about 12 trading days. MEXC alone and the composite were run on the same
bars.

**Grid.** 2 of 144 cells pass the screen on Bitget, 0 on MEXC and 1 on the
composite.

* With this few days, many high-threshold cells trade once. The grid median
  Sharpe is the one-trade value 3.46 on all three legs.
* Share of cells net positive: Bitget 83%, MEXC 88%, composite 88%.
* Summed net over all cells: Bitget 5.36M, MEXC 6.24M, composite 6.77M.

Top cells by Sharpe (≥8 trades), engine fills:

| leg | cell | trades | net | median ticks | Sharpe |
|---|---|---|---|---|---|
| Bitget | w1170 e1.5 x0.5 | 14 | 176,020 | 3.5 | 10.51 |
| Bitget | w1170 e1.5 x0.25 | 15 | 183,895 | 3.0 | 9.80 |
| Bitget | w1170 e1.5 x0 | 17 | 193,025 | 2.9 | 9.49 |
| MEXC | w780 e2 x0 | 9 | 110,788 | 2.6 | 9.09 |
| MEXC | w1170 e1.5 x0.5 | 14 | 174,058 | 3.5 | 8.62 |
| composite | w1170 e1.5 x0.25 | 17 | 178,238 | 2.6 | 9.46 |
| composite | w1170 e1.5 x0.5 | 15 | 178,643 | 3.2 | 8.92 |

**Fill timing over the same days.** Both legs are filled k minutes later, as
in 6.4. Net TWD:

| leg | cell | trades | engine | +1 min | +5 min | +15 min |
|---|---|---|---|---|---|---|
| Bitget | w1170 e1.5 x0 | 17 | 193,025 | 116,016 | 2,052 | −98,713 |
| | w1170 e1.5 x0.25 | 15 | 183,895 | 107,958 | 34,451 | −66,851 |
| | w1170 e1.5 x0.5 | 14 | 176,020 | 110,611 | 35,074 | −33,664 |
| | w780 e1.5 x0 | 16 | 101,092 | 10,209 | −59,892 | −90,354 |
| | w1950 e1.5 x0.5 | 7 | 91,829 | 43,486 | −14,523 | −10,375 |
| | w2340 e1.5 x0.5 | 4 | 43,377 | 42,303 | 20,085 | −22,849 |
| MEXC | w1170 e1.5 x0 | 14 | 142,226 | 85,675 | 47,145 | 26,254 |
| | w1170 e1.5 x0.25 | 14 | 159,689 | 99,029 | 79,151 | 22,795 |
| | w1170 e1.5 x0.5 | 14 | 174,058 | 91,077 | 83,267 | 16,862 |
| | w780 e1.5 x0 | 15 | 120,636 | 37,420 | 17,274 | −31,178 |
| | w1950 e1.5 x0.5 | 6 | 91,179 | 53,989 | 20,722 | −5,877 |
| | w2340 e1.5 x0.5 | 3 | 60,996 | 40,251 | 16,787 | −8,197 |

Summed over these six cells:

| leg | engine | +1 min | +5 min | +15 min |
|---|---|---|---|---|
| Bitget | 789,236 | 430,583 | 17,248 | −322,805 |
| composite | 780,177 | 351,387 | 184,926 | −156,341 |
| MEXC | 748,784 | 407,441 | 264,346 | 20,659 |

**Stale Bitget prices at fills.** Bitget trades in 25% of the frame's
minutes. Every other minute carries its last trade forward, so a fill there
is priced at a print that may be minutes old.

| cell | median age at fill | max | stale fills | net, both fills fresh | net, a stale fill |
|---|---|---|---|---|---|
| w1170 e1.5 x0 | 1 min | 18 | 18 of 34 | 71,386 (5 trades) | 121,638 (12 trades) |
| w1170 e1.5 x0.25 | 2 min | 18 | 17 of 30 | 66,219 (4 trades) | 117,676 (11 trades) |
| w1170 e1.5 x0.5 | 2 min | 18 | 17 of 28 | 33,172 (2 trades) | 142,848 (12 trades) |

* The window covers 11-04, when w1170 e1.5 x0 opened six trades in one day.
* The full-sample results in 6.2–6.6 were not rerun on the 11-05 data.

## 7. The same test on TSMC and ASE

Each pair below is the section 1 engine with its own pair definition in
`scripts/lib/pairs.py`. Funding is off everywhere. The grid's entry and exit
axes and the screen are those of section 5.

### 7.1 Instruments, data and costs

| | TSMC (2330) | ASE (3711) |
|---|---|---|
| TAIFEX future | QFF: 100 shares, tick 1 TWD, day and night sessions | OZF: 2,000 shares. VPF (mini, listed 08-03): 100 shares. Tick 1 TWD from 500 to 1,000 TWD, 0.5 below 500. **Day session only** |
| perp | Bitget `TWTSMUSDT`, 1 unit = 1 share | Bitget `TWASXUSDT`, 1 unit = 1 share |
| perps of a similar name that track the ADR instead | Bitget `TSMUSDT` | `ASXUSDT` on Bitget, BingX, HTX, WEEX and Gate, and MEXC `ASXSTOCK_USDT` (~43.4 USDT = 2 shares) |
| perp: first funding / first bars | 10-17 / 10-19 | 10-14 / 10-19 |
| funding, bps per 8h settlement | 59 settlements to 11-05: mean +0.02, 3 non-zero | 73 settlements to 11-07: mean −1.36, 21 non-zero, from −50.1 to +14.0 |
| frame | 10-19 11:30 .. 11-05 13:44, 11,102 minutes, day and night | 10-19 11:30 .. 11-06 13:43, 3,746 minutes, day only (~300 a day) |
| future over the frame | QFF 2,405 → 2,247 (range 2,235–2,460) | OZF 672 → 530 (516–707); VPF 670 → 527 (516–708) |
| perp over the frame | 73.96 → 67.78 USDT | 20.59 → 16.02 USDT |
| minutes in which the perp traded | 16% | 39% |
| minutes in which the future traded | 88% | OZF 85%, VPF 87% |
| spread, mean / sd (units) | −0.10 / 0.98 | OZF 0.04 / 0.89, VPF 0.04 / 0.90 |

* WEEX `ASEUSDT` also tracks 3711. The basis study found its book as poor
  as WEEX's UMC book (370–650 bps a side).
* TAIFEX published no file for 10-23 or 10-26. Neither day is in any frame
  in this document, CCF's included.
* With no night session, a position open at 13:45 waits for the next 08:45.
  The perp keeps trading through that time. The ASE grids use windows of
  day-session bars: 150, 300, 450, 600, 900, 1200, 1500 and 1950.

**Cost model.** Displacement per side, scaled by reference price / future
price as in section 3:

| pair | leg | displacement at ref price | future half tick | perp half crossing | perp fee |
|---|---|---|---|---|---|
| `qff_twtsm_bitget` | 1M TWD = 4 QFF (400 shares) | 0.250 at 2,247 | 0.022 | 0.228, from one book snapshot (11-05 16:12, TAIFEX closed) | 6 bps |
| `ozf_twasx_bitget` | 1M TWD = 1 OZF at every price in the sample | 0.484 at 698 | 0.072 | 0.412 at one OZF lot, day-session median of 100 three-minute snapshots on 10-29 (night: 0.251) | 6 bps |
| `vpf_twasx_bitget` | 70k TWD = 1 VPF; capital 140k | 0.329 at 698 | 0.072 | 0.257 at 100 shares, same snapshots | 6 bps |

* The TAIFEX fee is 88 TWD per contract per side on all three. That is
  3.9 bps of one QFF at 2,247, 0.6 bps of one OZF at 698, and 12.6 bps of
  one VPF at 698 (16.7 at 527). On VPF the fee is 25% of all trading cost.

**TWTSM book, 11-05 16:15** (both TAIFEX sessions closed):

* Inside spread 29.5 bps; $93–113 at the best bid and ask.
* Nothing within ±10 bps of the mid. Within ±25 bps, $16–23k a side;
  within ±50 bps, $58–67k.
* The book was identical across four snapshots 20 seconds apart.
* Open interest was ~557 shares (~$38k). One 4-lot QFF leg is 400 shares.
* TWUMC at the same time: inside spread 10–13 bps, $9–17k within ±10 bps.

**Speed of the basis** (5-minute buckets in which both legs printed,
10-19..10-28, `docs/tw_perp_basis.md`): the day-session basis of OZF and VPF
against TWASX has an sd of 73–74 bps and a half-life of 2 minutes. CCF
against the UMC perps: 4–5 minutes in the day session, 11–17 in US hours,
5 in the rest of the night (MEXC).

### 7.2 TSMC: QFF against `TWTSMUSDT`

Grid (windows 390–3900, as in section 5):

* 0 of 144 cells pass the screen.
* 60% of cells are net positive. Summed net is 1.04M; CCF against Bitget
  UMC, 10-19 to 11-05 04:59, summed 5.36M (6.7).
* The grid median Sharpe is 2.65.

Top cells by Sharpe (≥8 trades) are all window 780. Net TWD:

| cell | trades | Sharpe | engine | +1 min | +5 min | +15 min | cost ×1.5 | cost ×2 |
|---|---|---|---|---|---|---|---|---|
| w780 e2.5 x0.5 | 9 | 6.2 | 44,219 | 30,269 | −21,987 | −13,897 | −100 | −9,396 |
| w780 e2.5 x0.25 | 9 | 5.6 | 37,868 | 22,689 | −26,516 | −1,946 | −632 | −10,626 |
| w780 e2.5 x0 | 9 | 5.4 | 34,618 | 23,055 | −5,319 | −6,139 | 31,684 | −11,444 |
| w780 e2 x0.5 | 13 | 5.3 | 42,468 | 42,985 | −1,248 | −19,452 | 28 | −20,397 |
| w780 e1.5 x0.5 | 16 | 4.8 | 37,241 | 35,472 | −2,339 | 139 | −18,709 | −32,984 |
| w780 e2 x0.25 | 13 | 4.4 | 33,363 | 38,719 | −4,901 | −10,448 | −3,751 | −22,456 |
| w780 e1.5 x0.25 | 16 | 3.9 | 28,096 | 31,349 | −4,551 | 10,653 | −24,112 | −32,127 |
| w780 e2 x0 | 13 | 3.1 | 20,530 | 40,050 | 18,536 | −12,927 | 25,597 | −25,314 |

* "+k min" fills both legs k minutes late, as in 6.4. "cost ×s" multiplies
  the displacement, which also moves the signals, so a cell can trade
  differently under it.
* 56–77% of each cell's fills fall on a minute with no perp trade (median
  age 1–2.5 minutes). Trades with such a fill carry most of the net: 35,118
  of 44,219 in the top cell.
* By half month (exit time), every cell is positive in both halves with
  engine fills. With +5 min fills, 10-16..31 is negative in 7 of 8 cells.

### 7.3 ASE: OZF against `TWASXUSDT`

Grid:

* 4 of 144 cells pass the screen.
* 94% of cells are net positive; summed net 12.98M.
* The grid median Sharpe is 7.49.

Survivors, engine fills:

| window | entry_z | exit_z | trades | net | median ticks | Sharpe | max drawdown on 2M |
|---|---|---|---|---|---|---|---|
| 300 | 1.5 | 0.5 | 16 | 300,165 | 8.4 | 15.50 | 2.6% |
| 300 | 1.5 | 0.25 | 18 | 340,199 | 7.9 | 15.29 | 2.0% |
| 300 | 1.5 | 0 | 23 | 424,156 | 7.9 | 14.69 | 2.0% |
| 150 | 1.5 | 0.5 | 20 | 286,688 | 5.5 | 12.55 | 2.0% |

Top cells by Sharpe (≥8 trades), net TWD:

| cell | trades | Sharpe | engine | +1 min | +5 min | +15 min | cost ×1.5 | cost ×2 |
|---|---|---|---|---|---|---|---|---|
| w300 e1.5 x0.5 | 16 | 15.5 | 300,165 | 183,463 | 18,077 | −107,493 | 125,582 | 85,473 |
| w300 e1.5 x0.25 | 18 | 15.3 | 340,199 | 156,468 | −26,175 | −131,204 | 106,832 | 78,633 |
| w300 e1.5 x0 | 23 | 14.7 | 424,156 | 154,364 | −48,920 | −197,970 | 122,683 | 61,640 |
| w150 e1.5 x0 | 24 | 14.7 | 307,219 | 41,244 | −181,496 | −209,020 | 89,252 | 43,046 |
| w150 e1.5 x0.5 | 20 | 12.5 | 286,688 | 34,670 | −188,007 | −218,382 | 93,623 | 74,479 |
| w150 e1.5 x0.25 | 22 | 12.0 | 279,215 | 60,198 | −170,955 | −205,199 | 92,765 | 65,670 |
| w300 e2 x0.5 | 8 | 11.9 | 163,732 | 146,317 | 79,227 | −4,907 | 108,940 | 92,589 |
| w150 e2 x0 | 13 | 11.5 | 193,144 | 114,205 | −68,965 | −127,721 | 85,017 | 65,951 |

* With +5 min fills, 6 of the 8 cells are negative; with +15 min, all 8.
* Every cell is still positive at twice the displacement: 43–93k.
* By half month (exit time), w300 e1.5 x0, engine / +1 min / +5 min:
  * 10-16..31: 222,745 / 83,038 / 42,110;
  * 11-01..06: 201,411 / 71,327 / −91,031.
* Most trades open and close inside one day session: 69–87% of each cell's
  trades, carrying 66–89% of its net.
  * w300 e1.5 x0: median hold 0.35 h, longest 19.6 h, 3 of 23 trades held
    overnight.
  * w300 e1.5 x0.5: median hold 2.3 h, longest 26 h, 5 of 16 held overnight.
* 27–35% of each cell's fills fall on a minute with no perp trade; the
  median age at a fill is 0 minutes. For w300 e1.5 x0: 190,173 from trades
  with both fills fresh, 233,983 from trades with a stale fill.
* Worst move against one leg while a position was open, at bar closes:
  * OZF: 4.7–5.3%.
  * Perp: 2.1% in w300 e1.5 x0, 15.6% in w300 e1.5 x0.5. The 15.6% is a
    long-spread position (short OZF, long perp) held from 11-05 09:08 to
    11-06, while OZF was closed overnight. It closed at +1,672.

### 7.4 ASE at one VPF lot

`vpf_twasx_bitget`: every trade is one VPF (100 shares) against 100 perp
units. The engine books against 140k.

Grid:

* 14 of 144 cells pass the screen.
* 98% are net positive; summed net 0.87M.
* The grid median Sharpe is 7.71.

Top cells by Sharpe (≥8 trades), net TWD per lot:

| cell | trades | Sharpe | engine | +1 min | +5 min | +15 min | cost ×1.5 | cost ×2 | fee 20 TWD |
|---|---|---|---|---|---|---|---|---|---|
| w150 e1.5 x0 | 36 | 17.6 | 19,541 | 2,130 | −10,687 | −15,859 | 9,067 | 7,091 | 24,437 |
| w450 e1.5 x0.25 | 21 | 16.2 | 18,716 | 6,818 | −2,962 | −3,579 | 8,121 | 4,055 | 21,572 |
| w150 e1.5 x0.25 | 32 | 15.8 | 19,927 | 4,945 | −7,925 | −11,737 | 8,834 | 7,951 | 24,279 |
| w150 e1.5 x0.5 | 31 | 14.7 | 19,132 | 4,156 | −9,204 | −11,413 | 9,536 | 8,753 | 23,348 |
| w450 e1.5 x0.5 | 15 | 14.6 | 14,397 | 7,410 | −408 | −519 | 8,864 | 4,118 | 16,437 |
| w450 e1.5 x0 | 25 | 13.8 | 18,502 | 1,865 | −9,610 | −8,755 | 12,206 | 3,785 | 21,902 |
| w300 e2 x0.5 | 16 | 13.4 | 15,084 | 4,832 | −1,141 | −2,218 | 7,527 | 4,584 | 17,259 |
| w300 e1.5 x0.5 | 21 | 13.3 | 17,381 | 4,749 | −1,245 | −4,446 | 12,026 | 5,250 | 20,237 |

* Engine net is 14–20k a lot over 13 trading days, 10–14% of 140k.
* With +5 min fills, all 8 cells are negative.
* "fee 20 TWD" charges 20 TWD per VPF side in place of 88, everything else
  unchanged: +2.0k to +4.9k per cell.
* Per 100 shares, the result is close to OZF's divided by 20: OZF's w300
  e1.5 cells (300–424k) divided by 20 give 15–21k.
* w450 e1.5 x0.25: median hold 0.8 h, longest 23 h, 5 of 21 trades held
  overnight. w150 e1.5 x0: median 0.26 h, 4 of 36 overnight.
* Worst move against a leg while open:
  * VPF: 3.8–5.7%.
  * Perp: 12.2–12.6%. In w450 e1.5 x0.25 and w150 e1.5 x0 it is a
    long-spread position opened 11-05 at 13:41 / 13:36 and held to 11-06,
    which closed at −47 / −194.

## 8. What the evidence does not establish

* **The sample.** It covers one month, in which UMC fell 37%. The 10-07
  trade is a quarter of the top cell's net.
* **Perp quotes at the open.** The only open-window books are 15 three-minute
  snapshots on each of 3 mornings. Perp fills everywhere are at its last
  print plus a median half-crossing.
* **CCF's day-session book.** Lux has nothing outside 21:30–04:00. Day-session
  exits carry the clock-weighted perp cost (20.3 bps at 139.5, 17–27 bps
  across the sample's prices) where the measured 09:00–10:00 cost is
  37–53 bps.
* **Execution latency.** Nothing shows how fast both legs fill in practice.
  Results span the engine's fills and the +5 min fills.
* **Size.** A 1M TWD leg is ~$30.6k. On quiet days the perps trade ~$4–5k an
  hour in the open window.
* **Bitget's quotes.** Every Bitget fill in 6.7 is priced at its last trade.
  There is no history of its bid and ask on hand, so it is unknown what
  those fills would have cost at the quote. The one snapshot in section 3
  shows a two-sided book about 21,000 shares deep a side, with a 36.9 bps
  inside spread.
* **CCF's tick below 100 TWD.** On 11-05 at 14:20, the perps' price × USDT/TWD
  was 97.9 TWD. CCF's 11-05 day session is not in the data yet.
  * Below 100 TWD CCF's tick is 0.1, against 0.5 from 100 to 500.
  * Every pair here charges a 0.5 tick at all prices.
* **TSMC and ASE samples.** 12 trading days for TSMC and 13 for ASE, from
  10-19. Over them ASE fell from ~700 to ~530 and TSMC from 2,405 to 2,247.
* **The TWTSM and TWASX books.** TWTSM's perp cost comes from one snapshot
  taken while TAIFEX was closed, and TWASX's from one day (10-29). Every
  fill on either perp is at its last trade; there is no history of their
  bid and ask on hand.
* **OZF and VPF quotes.** No OZF or VPF quotes are on hand; Lux's are
  CCF's. OZF and VPF fills are at their last print plus half a tick (one
  tick is 14–19 bps at 530–700 TWD).
* **ASE below 500 TWD.** OZF and VPF's tick drops to 0.5 below 500. The
  sample's low was 516.

## 9. Where the numbers come from

| result | script | output |
|---|---|---|
| perp bars, composite, funding, half crossing | `scripts/research/umc_perp_bars.py` | `data/bars/umc_perp/`, `data/funding/mexc_umcstock.csv` |
| spread frame | `scripts/features/spread.py --pair ccf_umcperp` | `data/features/ccf_umcperp/spread_1m.csv` |
| grid | `scripts/report/grid.py --pair ccf_umcperp --entry-z 1.5,2.0,2.5,3.0,3.5,4.0` | `data/runs/grid_ccf_umcperp/grid.csv`, `survivors.csv` |
| holding pattern, fill timing | `scripts/research/umc_perp_grid_check.py` | `data/runs/grid_ccf_umcperp/check.txt`, `grid_fill5m.csv` |
| Lux CCF quotes | `scripts/research/umc_perp_lux_quotes.py` | `data/runs/grid_ccf_umcperp/lux_quotes.txt`, `lux_quotes_grid.csv` |
| leverage | `scripts/research/umc_perp_leverage.py` | `data/runs/grid_ccf_umcperp/leverage.txt` |
| Bitget alone: grid | `scripts/report/grid.py --pair ccf_umcperp_bitget` (and `--spread-file` cut to 10-19 11:30 with `--tag grid_ccf_umcperp_mexc_from1019` / `grid_ccf_umcperp_from1019`) | `data/runs/grid_ccf_umcperp_bitget/`, `grid_ccf_umcperp_mexc_from1019/`, `grid_ccf_umcperp_from1019/` |
| Bitget alone: fill timing, stale prices | `scripts/research/umc_perp_bitget_check.py` | `data/runs/grid_ccf_umcperp_bitget/check.txt` |
| basis study, night-to-open | `scripts/research/tw_perp_basis.py`, `tw_perp_night_grid.py` | `data/runs/study_tw_perp_basis/`; write-up `docs/tw_perp_basis.md` |
| perp survey (ADR-linked vs Taiwan-linked) | `scripts/research/umc_perp_survey.py` | `docs/umc_perp_feasibility.md` |
| raw perp books (3-minute snapshots, 10-26..10-29) | `umc_perp_survey.py snapshot` | `data/raw/umc_perp/snapshots_*.jsonl.gz`, `books_tw_*.jsonl.gz` |
| TSMC / ASE perp bars and funding | `umc_perp_survey.py history --only bitget_tsm` (or `bitget_ase`), then `umc_perp_bars.py` | `data/bars/umc_perp/bitget_twtsm_1m.csv`, `bitget_twasx_1m.csv`; `data/funding/bitget_twtsm.csv`, `bitget_twasx.csv` |
| TSMC / ASE grids | `scripts/report/grid.py --pair qff_twtsm_bitget` (`ozf_twasx_bitget`, `vpf_twasx_bitget` with windows 150–1950) | `data/runs/grid_<pair>/grid.csv`, `survivors.csv` |
| TSMC / ASE fill timing, cost scaling, stale prints, half months | `scripts/research/tw_perp_pair_check.py --pair <pair>` | `data/runs/grid_<pair>/check.txt` |
| TWTSM book (11-05 16:15) | order-book requests through ccxt, four snapshots | not saved |

**Outside sources**

* Margin: TAIFEX stock futures margin table, updated 2026-11-02.
* MEXC contract specs: `contract.mexc.com/api/v1/contract/detail`.
* Bitget position cap: Bitget's leverage dialog for TWUMCUSDT, 11-05.
* Full-depth perp history exists at Tardis.dev:
  * `mexc-futures` `UMCSTOCK_USDT` from 2026-09-24;
  * `bitget-futures` `TWUMCUSDT` from 2026-10-19. Its `books1` channel is
    best bid and ask at 1 ms.
* Free files without an API key, only for the first day of each month:
  * MEXC 2026-10-01: `incremental_book_L2` 11.6 MB, `book_snapshot_25`
    4.4 MB, `trades` 0.1 MB.
  * Bitget 2026-11-01, a Sunday with CCF closed: `quotes` 6 KB,
    `book_snapshot_5` 10 KB, `incremental_book_L2` 20 KB, `trades` 5 KB.
  * Any other day returns 401 without a key.
* How Tardis sells access (checked 11-05):
  * Only subscriptions to a data plan; no single instrument or date range.
  * A monthly subscription reaches 4 months back.
  * Perpetuals plan per month: Academic $350 (quarterly or yearly billing
    only, university email), Solo $700, Professional $1,000, Business
    $3,000.
* Tardis free trial:
  * One per account, and none for accounts that have had a subscription.
  * It covers days 1–10 of the previous calendar month (UTC), with 20 GB
    of transfer.
  * Started in November it covers 10-01..10-10, before Bitget's UMC perp
    existed. Started in December it covers 11-01..11-10.
* Bitget itself serves its order book only live (WebSocket `books1` and
  depth channels), with no historical download.
