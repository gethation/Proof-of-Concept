# TMF (micro TAIEX futures) vs Binance EWTUSDT perpetual: plan, written before the runs

Recorded 2026-11-28 on branch `tx-ewt`, before any engine number for this pair
was computed. The user asked for a backtest after a descriptive first look
(`scripts/research/tx_ewt_perp_look.py`) found that Binance's EWTUSDT
perpetual (iShares MSCI Taiwan, a TradFi perp listed 2026-06-01) trades in
65% of TAIFEX day-session minutes, follows TX with a 5-minute return
correlation of 0.58 (beta 0.61) in the day session and 0.67 in the night, and
lags TX by about one 5-minute bucket (lag correlation 0.20).

## Why it might work, and why it might not

In Taiwan hours EWT is shut, so the perp has no ETF to arbitrage against; its
market makers can only lean on TX or on nothing. A slow, noisy follower of a
deep futures market is the ccf_umc shape (a retail book against a deep
reference). Against it: every earlier perp leg in this repo (UMC perps on
OKX/Bybit/MEXC/Bitget/Gate, TSM, ASX) made its engine profit from the perp
lagging, and lost it once fills moved five minutes later; and this book is
thin (a weekend snapshot holds about $4.7k a side within 10 bps of mid).

## Pair

`tmf_ewtperp` in `lib/pairs.py`, the `taifex_grid` model: TAIFEX clock, the
perp and USDT/TWD forward bars required on every clock minute.

- TW leg: TMF front month (10 TWD a point, 1-point tick), 1m bars built from
  the cached TAIFEX time-and-sales zips (`data/bars/taifex/tmf1_1m_ticks2026.csv`).
- Overseas leg: Binance EWTUSDT 1m klines (`data/bars/binance/ewtusdtp_1m.csv`);
  Binance's kline open is a real first trade (open equals the previous close
  on only 21% of consecutive traded bars).
- FX: BitoPro USDT/TWD 1m (the repo's perp FX leg).
- Funding: Binance's settlements (`data/funding/binance_ewtusdtp.csv`, 540 from
  2026-06-02, 96 non-zero, June +101 bps, October -36, November -54), always
  charged.
- share_ratio 1 (the level offset between TMF points and the perp's TWD
  price drops out of every z-score), weekend/halt rule on (the perp trades
  through TAIFEX halts).
- Size: one TMF a trade (`leg_notional_twd` 450,000 rounds to 1 contract at
  every TMF price in the sample), capital 900,000 TWD (twice the leg, the
  repo's convention, so returns compare with ccf_umc's).

Restriction: the shared TAIFEX clock is the stock-futures one (night from
17:25). TMF's night session opens at 15:00, so 15:00-17:24 is not traded or
used by the statistics here.

## Costs (per side)

- Perp crossing: average slippage to mid for $13.5k (one TMF) on Binance's
  book, 12.0 bps (buy 13.3, sell 10.8), one snapshot on Saturday 2026-11-28.
  Binance's archive has no best-bid/ask history for this symbol, so the
  displacement cannot be measured on weekdays; it is stressed at 0.5x and
  1.5x.
- TMF crossing: half a 1-point tick.
- Perp fee: 5 bps (Binance VIP0 taker); sensitivity at 2 bps.
- TMF fee: NT$20 a contract a side (an assumption, not the user's statement;
  sensitivity at the repo's NT$88) plus the 0.002% tax.

## Grid and fills (only these)

- window 300, 1000, 2000 bars (about a third of a day, one day, two days on
  the TAIFEX clock) x entry z 1.5, 2.0, 2.5 x exit z 0.0, 0.5: 18 cells.
- Fills: the engine's (next bar's open), and both legs at their last price
  1 and 5 minutes after the engine's fill bar (the `umc_perp_grid_check`
  method: signals, exits and costs unchanged, only fill prices move).
- Months reported separately; the 2026-07-01..07-06 TAIFEX hole is invalid
  by the engine's window-gap rule.

## Kill rule

The pair is rejected if no cell has positive net PnL with fills 5 minutes
late at base cost (funding charged). The engine's own fills are the ceiling,
the +5 minute fills the floor, as in every earlier perp study.

## If it survives

Walk-forward month by month (each month's cell chosen on earlier months
only), leave-one-month-out, sub-tick share of trades <= 15%, and a weekday
book measurement before any live use.

## Amendment, 2026-11-28, still before any engine number

Book walks for $13.5k on the other venues, the same Saturday: MEXC 3.9 / 4.0
bps to mid (touch 2.3 bps; taker fee 2 bps, maker 0), Bitget 13.9 / 20.1, OKX
and Bybit over 100 bps. MEXC's klines cannot carry fills (their open is the
previous close, found in the umc-perp study), so prices stay Binance's. One
cost variant is added: **mexc_cost**, Binance prices charged MEXC's snapshot
book (displacement x0.34 = (3.95 + 0.13) / 12.13) and a 2 bps fee, labelled
as a cost bound on another venue's prices, not a MEXC backtest. Kill rule
unchanged (judged at base cost).

## Result, 2026-11-28

*(On the engine of 2026-12-05, branch `tx-ewt`. The same runs on today's engine:
[tmf_ewtperp_main_engine.md](tmf_ewtperp_main_engine.md). Note that `share_ratio`
is 0.074 in the registry, not the 1 written above; it is a units constant.)*

Spread file 116,383 rows (2026-06-01..11-27, TMF native on 99.7%);
`validate.py --pair tmf_ewtperp` passes every check. Outputs in
`data/runs/study_tmf_ewtperp/` (`grid.csv`, `monthly.csv`, `report.txt`,
`checks.txt`).

Kill rule: **survives**, 13 of 18 cells positive at +5 minute fills and base
cost; the five losers are all window 300. Best cells (capital 900k, one TMF):

| cell | engine | +1m | +5m | +5m Sharpe |
|---|---|---|---|---|
| w2000 e1.5 x0.5 | 256k (28.5%) | 199k | 129k (14.3%) | 3.6 |
| w2000 e2.0 x0.5 | 247k (27.4%) | 200k | 122k (13.5%) | 3.9 |
| w2000 e2.5 x0.5 | 200k (22.2%) | 166k | 109k (12.1%) | 4.3 |

Costs: at +5m the w2000 cells stay positive with the perp crossing x1.5
(78-93k) and with TMF at NT$88 (99-109k); MEXC's cost puts them at 176-252k.
Funding nets about +2k on the top cell (received more than paid).

Checks (`scripts/research/tmf_ewtperp_checks.py`, not preregistered beyond
the plan's "if it survives"):

- 51-63% of the +5m net comes from trades opened and closed in one TAIFEX
  session; the rest is held across 05:00-08:45 or 13:45-17:25.
- Not a stale-print artifact: trades whose perp fills both sat on minutes
  with a Binance trade earn more per trade (1.2k at +5m) than the rest
  (0.4-1.2k).
- Walk-forward on +5m fills (cell picked on earlier months): +77.7k over
  Jul-Nov (8.6% of capital), only August negative (-7.8k). Leave-one-month-
  out: +93.0k, 5 of 6 months positive. Two cells (w1000 e2.5 x0.5, w2000
  e2.5 x0.5) are positive at +5m in every month.
- Sub-tick share 10.9% on the top cell (the TMF tick is tiny, so this screen
  says little here).

Open before any live use: the perp book was walked once, on a Saturday;
weekday depth in Taiwan hours is unmeasured. Capacity is about one or two
TMF on Binance ($4.7k a side within 10 bps of mid). 15:00-17:24 untested.
Six months of data.
