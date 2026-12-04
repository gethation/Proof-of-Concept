# TAIFEX UNF / SPF against Binance's QQQ / SPY perps: z-score grid

Status 2026-11-17, branch `us-index-perp` (off `umc-perp`). Sample
2026-04-07 08:45 to 2026-11-16 13:44 Taipei, 223.2 calendar days (the perps
listed on 2026-04-06). Every result is a return on the pair's capital: the
two legs' gross notional, 3,000,000 TWD, unlevered.

## 1. Answer

Under the assumption that a futures leg with no trade in a minute can still
be filled at its last print, the grid looks excellent:

| pair | cells net positive | best cell (Sharpe) | return | annualised (simple) | max DD |
|---|---|---|---|---|---|
| UNF / QQQ | 99% of 144 | w1170 e2.5 x0.5, 671 trades | +39.7% | +65% | −0.4% |
| SPF / SPY | 100% of 144 | w1170 e1.5 x0.5, 202 trades | +26.6% | +44% | −1.6% |

The data contradicts that assumption. Between two futures prints, the next
print moves with the perp almost one for one, so the futures book moved even
though nobody traded (section 4). Traded only at real futures prices, both
pairs lose:

* UNF / QQQ: 0 of 144 cells are positive, with the perp at taker or at maker
  fees. The best cell returns −0.9%.
* SPF / SPY: the best cell returns +0.96% over 7.3 months, on 19–25 trades,
  at maker fees.

The "spread" the grid trades is the futures not having printed yet.

## 2. Instruments

| | UNF | SPF | Binance `QQQUSDT` / `SPYUSDT` |
|---|---|---|---|
| underlying | Nasdaq-100 | S&P 500 | QQQ / SPY (TradFi perp, 24/7, listed 2026-04-06) |
| contract | index × TWD 50 | index × TWD 200 | 1 unit = 1 ETF share, USDT |
| tick | 1 point (0.34 bps at 29,339) | 0.25 point (0.33 bps at 7,528) | 0.01 USDT |
| sessions (Taipei) | 08:45–13:45, 15:00–05:00 | same | 24/7 |
| expiry | third Friday, quarterly | same | — |
| trading | 15.4% of session minutes print, ~2 lots per trade | 0.6% of minutes, ~7 a day | ~99% of minutes, median $93M a day |
| cost per side used | half tick + TAIFEX 88 TWD/lot + tax 0.002% | same | taker 5 bps + half crossing 0.5 bps |

Sources: TAIFEX contract pages for UNF and SPF. Binance market info via ccxt.
The perp book was sampled once (11-17 01:25 Taipei, US RTH): inside spread
0.13–0.15 bps, and $45–48k walked costs ~0.1 bps. The engine charges 0.5 bps,
because no off-hours book was sampled.

The UNF book is not on hand. Consecutive UNF trades within 5 seconds are
unchanged 62% of the time, and the median non-zero step is 4 points
(1.4 bps), so the book is a few points wide. A 3-tick book changes the best
cell's return by about 2 points (section 5).

## 3. Construction

* **Bars.** UNF/SPF 1-minute front month from the TAIFEX time-and-sales zips
  (`taifex_ticks.py --from-cache --expiry-rule third_friday`). Perps from
  Binance (`ccxt_ohlcv.py --feed binance_qqqusdtp / binance_spyusdtp`).
  Funding is in `data/funding/binance_{qqq,spy}usdtp.csv`.
* **Spread.** Both legs reference a USD index, so the TWD rate is kept out.
  The overseas leg is the perp multiplied into index points (k ≈ 41.4 for
  QQQ, 10.1 for SPY), and FX is fixed at 1. Then
  `spread = (perp·k − fut) / (perp·k + fut) × 200`, so 1 unit is about 1%.
* **Rolls.** The futures/ETF ratio decays ~1.1% a quarter (carry) and jumps
  back at each roll.
  * At each roll, k is multiplied by the calendar ratio, measured before the
    roll from each contract's prints against the perp:
    * UNF: +1.16% (06-18), +1.10% (09-18);
    * SPF: +0.98%, +0.96%.
  * The engine force-closes on the old contract's last bar, so no trade books
    the calendar spread.
* **z-score, entry and exit, fills, weekend rule.** These are the repo's
  standard engine, as in `docs/ccf_umcperp_handoff.md` section 1.
* **Size.** One futures contract per leg at every price in the sample (~1.5M
  TWD), and the perp matched in notional.
* **Engine knobs added on this branch.** Both default to the previous
  behaviour, and the self-tests pass.
  * `PairSpec.night_start_minute`: 15:00 for the US index futures; stock
    futures stay at 17:25.
  * `PairSpec.roll_breaks`: forced closes at contract rolls.

## 4. Does the futures price move while nobody trades?

For each pair of consecutive futures prints (same contract, at most 60
minutes apart), the futures log change between them is regressed on the
perp's log change over the same minutes. Each end of the perp's change is
taken at the middle of its minute. If the book stood still, the slope would
be 0; if it followed the perp, 1.

| gap (min) | UNF pairs | UNF slope | UNF R² | SPF pairs | SPF slope | SPF R² |
|---|---|---|---|---|---|---|
| 1 | 8,088 | 0.72 | 0.29 | 48 | 0.84 | 0.33 |
| 2–3 | 6,399 | 0.91 | 0.55 | 37 | 0.90 | 0.14 |
| 4–7 | 5,051 | 0.99 | 0.70 | 33 | 0.86 | 0.59 |
| 8–15 | 3,372 | 0.96 | 0.74 | 52 | 1.04 | 0.86 |
| 16–60 | 2,326 | 0.98 | 0.83 | 143 | 0.93 | 0.86 |

A UNF print that is k minutes old is k minutes of the perp's move away from
where UNF actually trades next. A fill "at the last print" fills at a price
the book had already left.

## 5. The best cells under each fill assumption

Return on 3,000,000 TWD over 223 days. "Engine" is the grid's assumption.
The other rows change one thing each:

* next print: both legs fill at the next minute in which the future actually
  traded;
* fresh signal: the perp is held at the last futures-print minute, so a
  signal can only come from two real prices.

UNF / QQQ, w1170 e2.5 x0.5:

| variant | trades | return | annualised | max DD |
|---|---|---|---|---|
| engine (last print fillable) | 671 | +39.7% | +65% | −0.4% |
| engine, perp at maker 2 bps | 671 | +59.2% | +97% | −0.4% |
| engine, UNF book 3 ticks wide | 634 | +38.0% | +62% | −0.4% |
| engine, funding charged | 671 | +39.8% | +65% | −0.4% |
| fills 5 min late | 671 | −2.2% | −4% | −6.0% |
| next-print fills | 671 | −40.9% | −67% | −41.0% |
| fresh signal + next print | 358 | −17.7% | −29% | −17.8% |
| same, perp at maker 2 bps | 358 | −7.3% | −12% | −7.6% |

Of the engine's 671 trades:

* 43 have both UNF fills on a real print. They return −3.1% together, about
  −14.6 bps a trade.
* The 628 with a stale fill return +42.7%.
* Median hold is 15 minutes, about 3 trades a day.

The other five top cells behave the same way: engine +40% to +48%, next print
−41% to −68%, fresh signal −16% to −28%.

SPF / SPY, w1170 e1.5 x0.5:

| variant | trades | return | annualised | max DD |
|---|---|---|---|---|
| engine (last print fillable) | 202 | +26.6% | +44% | −1.6% |
| fills 5 min late | 202 | +23.7% | +39% | −1.6% |
| next-print fills | 202 | −12.5% | −20% | −14.0% |
| fresh signal + next print | 99 | −4.7% | −8% | −4.7% |
| same, perp at maker 2 bps | 99 | −1.7% | −3% | −2.2% |

None of SPF's engine trades has both fills on a print. A 5-minute delay
changes little only because the SPF price is typically hours old either way:
the median minute is 164 minutes after the last print.

**Monthly, UNF w1170 e2.5 x0.5** (return % by exit month):

| | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|
| engine | 2.5 | 5.0 | 11.3 | 6.1 | 3.5 | 2.7 | 3.4 | 5.1 |
| next print | −4.1 | −5.4 | −4.9 | −4.5 | −7.4 | −5.1 | −5.6 | −3.9 |
| fresh signal + next print | −1.6 | −2.4 | −2.4 | −1.6 | −3.2 | −2.1 | −2.5 | −2.0 |

**Whole grid on real prices** (fresh signal + next print, all 144 cells):

| pair | perp fee | cells > 0 | best return | median return |
|---|---|---|---|---|
| UNF / QQQ | taker | 0 | −3.1% | −15.4% |
| UNF / QQQ | maker | 0 | −0.9% | −6.7% |
| SPF / SPY | taker | 16 | +0.35% | −1.9% |
| SPF / SPY | maker | 52 | +0.96% (19–25 trades) | −0.4% |

On real prices the UNF signal grosses roughly +1 to +2 bps a trade. A round
trip costs ~11 bps at taker fees and ~7 at maker.

The standard screen passes 0 UNF cells, because over 15% of trades are under
1 tick. It passes 70 SPF cells on engine fills, which shows the screen cannot
see stale prices.

## 6. What this does not establish

* **Futures quotes.** No UNF or SPF bid/ask is on hand. Section 4 shows the
  book moves, but not exactly where a resting order would have filled.
* **Perp book off US hours.** It was sampled only once, in US RTH.
* **Dividends.** QQQ goes ex on the Monday after the quarterly expiry
  (~0.13%), SPY on the expiry Friday (~0.3%). Neither is adjusted.
* **FX conversion of the perp's PnL** is omitted. The error is
  (perp move) × (FX move), ~0.003% of notional.
* **Market making.** Quoting UNF and hedging on Binance is a different
  strategy, untested here.

## 7. Reproduce

```
python scripts/ingest/taifex_ticks.py --product UNF --expiry-rule third_friday --from-cache --max-gap-days 14 --out data/bars/taifex/unf1_1m.csv
python scripts/ingest/taifex_ticks.py --product SPF --expiry-rule third_friday --from-cache --max-gap-days 14 --out data/bars/taifex/spf1_1m.csv
python scripts/ingest/ccxt_ohlcv.py --feed binance_qqqusdtp --reference data/bars/taifex/unf1_1m.csv
python scripts/ingest/ccxt_ohlcv.py --feed binance_spyusdtp --reference data/bars/taifex/unf1_1m.csv
python scripts/ingest/funding.py --feed binance_qqqusdtp --since 2026-04-01
python scripts/ingest/funding.py --feed binance_spyusdtp --since 2026-04-01
python scripts/research/us_index_perp_bars.py
python scripts/features/spread.py --pair unf_qqq_binance --start "2026-04-07 08:45"
python scripts/features/spread.py --pair spf_spy_binance --start "2026-04-07 08:45"
python scripts/report/grid.py --pair unf_qqq_binance --entry-z 1.5,2.0,2.5,3.0,3.5,4.0
python scripts/report/grid.py --pair spf_spy_binance --entry-z 1.5,2.0,2.5,3.0,3.5,4.0
python scripts/research/us_index_perp_check.py --pair unf_qqq_binance
python scripts/research/us_index_perp_check.py --pair spf_spy_binance --min-trades 15
```

Outputs are in `data/runs/grid_<pair>/`: `grid.csv`, `survivors.csv`,
`check.txt`, `check_variants.csv` and `grid_fresh_signal_next_print.csv`.
