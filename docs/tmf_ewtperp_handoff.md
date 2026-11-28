# Handoff: TMF vs the EWT ETF perpetual — context and background

Written 2026-11-28 (Taipei) from the research on branch `tx-ewt` (commits
`1e84315`, `04efabe`). This document gives the context a coding agent needs
before building anything for this strategy: what the strategy is exactly as
it was backtested, what the evidence says, the facts about the markets and
venues involved, what the user has decided, and what is still unknown. It
deliberately says nothing about how a system should be built.

The user's own write-up of the same research, in Traditional Chinese, is
`reports/微台對EWT永續合約策略研究報告.md`; the plans with their results are
`docs/tx_ewt_plan.md`, `docs/tmf_ewtperp_plan.md` and
`docs/ewtperp_venues_plan.md`.

## 1. Status at handoff

- The research stage is finished. A preregistered engine backtest of TMF
  (TAIFEX micro TAIEX futures) against Binance's EWTUSDT perpetual survives
  the repo's +5-minute-fill floor; the cross-venue study found that the
  signal is the same on every venue whose price is live and that the money
  depends almost entirely on execution cost.
- Execution has **not** been validated. Every venue cost in this document
  comes from one Saturday evening (2026-11-28, 21:48-23:02 Taipei); no
  weekday book in Taiwan hours has been measured; no live order has been
  placed through an API.
- Decisions the user has made:
  - Orders will be placed **by API (automated)**, not by hand in an app.
  - The user **cannot short EWT on Binance**. Binance is a price source only.
  - The user placed a test short on **Bitget** by hand (sold 0.2 EWT at
    86.28, filled), so Bitget allows shorting for this account.
- Candidate perp execution venues for an API strategy: **MEXC**, **OKX**
  (only with RPI access per order, see 6.1) and **Bitget**. The Taiwan leg is
  TMF; the user's Taiwan broker is **Fubon** (the user's research brief: "all
  products Fubon offers, IBKR, and crypto exchanges").

## 2. The trade idea

When Taiwan's cash market is open the iShares MSCI Taiwan ETF (EWT, NYSE
Arca) is shut, so a 24/7 EWT perpetual on a crypto exchange has no ETF to
arbitrage against. Its market makers can only lean on TAIFEX index futures,
or on nothing. Measured on Binance (1m bars, 2026-06..11):

| window (Taipei) | perp vs | 5-min return corr | beta | lag-1 corr (perp follows) |
|---|---|---|---|---|
| TAIFEX day session 08:45-13:45 | TX | 0.58 | 0.61 | 0.20 |
| TAIFEX night before the US open | TX | 0.67 | 0.83 | 0.18 |
| US regular hours | EWT | 0.90 | 0.94 | 0.07 |

So in Taiwan hours the perp is a slow, noisy follower of a deep futures
market — the same structure as the repo's production pair ccf_umc (UMC stock
futures vs the UMC ADR). The trade is mean reversion of the spread between
TMF and the perp's TWD-converted price.

How the idea got here: TX night session against the EWT ETF itself was tried
first (`docs/tx_ewt_plan.md`). Once the USDTWD quote term and the TX roll
were removed, its edge was 11.6 / 6.9 / 3.4 bps a trade at 0 / 1 / 5-minute
fills (the last with t = 1.2), about 7.3% / 3.5% of capital over the year:
not pursued. The perp adds the hours EWT is closed and showed the lag above.

## 3. The strategy exactly as backtested

The repo's engine (`scripts/backtest/engine.py`) with the pair
`tmf_ewtperp` (`scripts/lib/pairs.py`). Everything below is what the
backtest did; nothing here was tuned after the runs except where stated.

### 3.1 Instruments and size

- Taiwan leg: **TMF**, TAIFEX micro TAIEX futures, front month, 10 TWD a
  point, 1-point tick. One contract a trade (`leg_notional_twd` 450,000
  rounds to one contract at every TMF price in the sample: 35,188-49,972).
- Overseas leg: the **EWT perpetual**, USDT-margined, quantity set to the
  same notional as the TMF leg: qty = (contracts x 10 x TMF price) /
  (perp price x USDT/TWD). Over the sample that is 131-140 EWT a trade
  (median 136, about $10.7k-15.7k, median $14.0k). One MTX (5 TMF) would be
  about 680 EWT and $70k, which these books do not hold.
- Capital convention: 900,000 TWD (twice the leg notional, the repo's ratio
  for every pair), so returns compare with ccf_umc's. Returns are not
  compounded and not annualised unless stated.

### 3.2 Clock and data frame

- One row per minute on the TAIFEX clock: day 08:45-13:45 and night
  17:25-05:00 Taipei. The engine's night clock is the stock-futures one;
  **TMF's night session actually opens at 15:00**, so 15:00-17:24 was neither
  traded nor used in any statistic. It is untested, not excluded on purpose.
- The TMF price is the minute's last trade (forward-filled within the
  session when no trade printed: 0.3% of minutes). The perp and FX legs must
  exist on every clock minute; a missing perp minute is treated as broken
  data, not a closed market.

### 3.3 Spread

    fair   = perp_close x USDTTWD_close / 0.074
    spread = (fair - TMF_close) / (fair + TMF_close) x 200

0.074 (`share_ratio`) is a units constant: perp x USDT/TWD ran at
0.072-0.075 of the TMF price over the sample (monthly medians 0.0727 June,
0.0751 September, 0.0734 November). It keeps fair within a few percent of
TMF so one spread unit stays about 1% of notional. Example (2026-11-27):
TMF 39,135, perp 86.76, USDT/TWD 33.016 gives fair 38,709 and spread -1.09.

### 3.4 Statistics and thresholds

- Mean and standard deviation: simple rolling mean and sample std of the
  spread over the last `window` bars (bars of the TAIFEX clock; about 1,000
  a trading day, so window 2000 is about two trading days).
- A window that spans a gap of more than 3.3 days between consecutive bars
  is invalid and takes no entries (this blanks the 2026-07-01..07-06 TAIFEX
  data hole and long holidays).
- Displacement `d`: half the round-trip book width in spread units (perp
  slippage to mid for the trade size plus half a TMF tick), rescaled each
  bar as `d x ref_price / TMF_price`. It moves the thresholds and is charged
  as cost, the same number in both places:
  - `z = (spread - mean) / sd`, `z_short = z - d/sd`, `z_long = z + d/sd`.
  - **Enter short the spread** (perp rich: short the perp, long TMF) when
    `z_short > entry_z`; **enter long the spread** (perp cheap: long the
    perp, short TMF) when `z_long < -entry_z`.
  - **Exit a short** when `z_long < -exit_z`; **exit a long** when
    `z_short > exit_z`. The spread has to cross the mean and go `exit_z`
    beyond it, net of the book, before the position closes.
- One position at a time; no scaling in or out.

### 3.5 Fills, timing and forced closes

- Signal at a bar's close, fill at the **next bar's open** ("engine fill" or
  "no delay"). The TMF open is the next minute's first trade (where no TMF
  trade printed, the forward-filled close is used and labelled). The perp
  open is Binance's next-minute first trade.
- An entry not filled within 15 minutes of its signal (for instance a
  signal on a session's last bar) is cancelled.
- **Halt rule**: the perp trades through TAIFEX closures, so the last
  session before any gap of more than 24 hours (weekends, holidays) takes no
  new entries and force-closes at its last bar's close.
- Delay variants (`delayed()` in `scripts/research/tmf_ewtperp_grid.py`):
  both legs and FX filled at their last price k minutes after the engine's
  fill bar (k = 1, 5); signals, exits and cost unchanged. The repo treats the
  +5-minute result as the floor and the engine fill as the ceiling.

### 3.6 Costs and PnL

- Per side: crossing = notional x d / 100; TAIFEX tax round(price x 10 x
  0.00002) TWD a contract; TMF broker fee **NT$20 a contract a side — an
  assumption, not the user's rate**; perp taker fee in bps of notional.
- Funding: the venue's actual settlements, booked at the first bar at or
  after each settlement time on whatever position is open.
- FX: the default "notional" book — the perp leg is marked as price x FX on
  its whole notional, so each trade is FX-neutral; the USDT held at the venue
  is not revalued. (`--fx-accounting accounts` exists in the engine for a
  two-account view; it was not used here.)

### 3.7 Parameters

The preregistered grid: window 300 / 1000 / 2000 x entry_z 1.5 / 2.0 / 2.5 x
exit_z 0.0 / 0.5 (18 cells). The cells quoted below:

- **w2000 e2.0 x0.5**: the cell used for every venue/cost curve.
- **w2000 e1.5 x0.5**: the best +5m cell on Binance's own cost.
- Month-by-month walk-forward picked w2000 e2.5 x0.5 (July), w2000 e1.5 x0.5
  (August) and w2000 e2.0 x0.5 (September-November).

## 4. Evidence

All on 2026-06-01..11-27 (179 days), funding charged, capital 900k.

### 4.1 Binance prices and costs (the preregistered run)

Binance cost: 12.0 bps slippage to mid for $13.5k (one Saturday walk) + 5 bps
taker; NT$20 TMF fee.

| cell | engine | +1m | +5m | +5m Sharpe | trades |
|---|---|---|---|---|---|
| w2000 e1.5 x0.5 | 28.5% | 22.1% | 14.3% | 3.6 | 147 |
| w2000 e2.0 x0.5 | 27.4% | 22.2% | 13.5% | 3.9 | 108 |
| w2000 e2.5 x0.5 | 22.2% | 18.5% | 12.1% | 4.3 | 74 |

- 13 of 18 cells positive at +5m; the five losers are all window 300.
- Max drawdown within about -1.4%; median holding time 7.7 hours.
- +5m net of the three w2000 cells: 109k-129k base; 78k-93k with perp
  crossing x1.5; 99k-109k with a NT$88 TMF fee.
- Walk-forward on +5m fills (cell picked on earlier months): +77.7k Jul-Nov
  (8.6% of capital), only August negative (-7.8k). Leave-one-month-out:
  +93.0k, 5 of 6 months positive. Two cells positive at +5m every month.
- Not a stale-print artefact: in the w2000 cells, trades whose perp fills
  both sat on minutes with a Binance trade earn 1.2k-1.6k each at +5m, more
  than the rest.
- 51-63% of the +5m net is from positions opened and closed within one
  TAIFEX session; the rest are held across 05:00-08:45 or 13:45-17:25.
- `scripts/report/validate.py --pair tmf_ewtperp` passes every check
  (spread vs raw bars, walk-forward invariance, trade invariants, ledger).

### 4.2 The same prices at each API-reachable venue's cost

Cell w2000 e2.0 x0.5, Binance's prices, each venue's API cost for 135 EWT
(walk of 2026-11-28 22:13, median of 3):

| execution venue | cost per side | no delay | +1m | +5m | +5m max DD | trades |
|---|---|---|---|---|---|---|
| MEXC | 6.9 bps | 39.4% | 32.8% | 22.9% | -0.6% | 131 |
| OKX with RPI access | 12.5 bps | 32.0% | 27.1% | 17.9% | -1.3% | 121 |
| Bitget | 20.0 bps | 24.3% | 18.6% | 10.7% | -1.4% | 102 |
| Binance (cannot short; reference) | 16.6 bps | 27.6% | 22.7% | 14.0% | -1.1% | 108 |

Each minute of delay costs every venue about the same (5-7 points from no
delay to +1m); the spread between venues is cost. These runs assume the
venue fills at Binance's price plus its own crossing — validated only for
MEXC (4.3).

### 4.3 Venue prices are interchangeable; cost is not

On MEXC's 29 days of history (+5m, w2000 e1.5 x0.5): MEXC prices at MEXC
cost 67.9k; MEXC prices at Binance cost 38.7k; Binance prices at MEXC cost
64.1k; Binance prices at Binance cost 36.8k. Deepcoin's 79 days match
Binance at a 5 bps fee and mostly fail at 15 bps. Bitget's own prices
produce 431k over 179 days, but that is stale prints (fill prices a median
12-48 minutes old); its fresh-print trades net -2k..18k.

## 5. Markets and venues

### 5.1 TAIFEX

- TMF: micro TAIEX futures, 10 TWD a point, tick 1 point; front month
  expires on the third Wednesday (the bar builder rolls on expiry; weekly
  contracts and calendar spreads excluded). Day 08:45-13:45, night
  15:00-05:00 Taipei. Tax 0.002% of notional a side.
- Historic 1m bars were built from TAIFEX's daily time-and-sales zips
  (`scripts/ingest/taifex_ticks.py --product TMF`); TMF is the product with
  the most rows in those zips. 2026-07-01..07-06 is missing from the cache.
- In TAIFEX's daily zips a day first ships night-only; a cache that keeps
  that first copy loses the day session (two such days were recovered in
  September).

### 5.2 The EWT perpetual, venue by venue

"EWT" is also the ticker of **Energy Web Token**; MEXC's spot EWT/USDT at
about $0.20 is that token, not the ETF. Every venue below lists the ETF
(prices 85.5-86.4 USD on 2026-11-28).

| venue | symbol | contract size | taker / maker (listed, VIP0) | 1m history obtainable | notes |
|---|---|---|---|---|---|
| Binance | EWTUSDT (TRADIFI_PERPETUAL) | 1 EWT | 5 / 2 bps | from listing 2026-06-01 | real kline opens; user cannot short |
| MEXC | EWT_USDT | 0.01 EWT | 2 / 0 bps | last ~30 days | prints every minute, volume barely related to Binance's (0.10); kline open = previous close; deepest API book |
| OKX | EWT-USDT-SWAP | 1 EWT | 5 / 2 bps | from 2026-06-04 | trades in ~23% of minutes; app depth is RPI (6.1) |
| Bitget | EWTUSDT (USDT-FUTURES) | 1 EWT | 6 / 2 bps | from 2026-06-01, ~2/3 of minutes missing | kline open = previous close; stale between trades; user shorted by hand |
| Bybit | EWTUSDT (linear) | 1 EWT | ccxt lists 6 / 1 bps (the cost runs used 5.5) | from 2026-06-04 | app warns EWTUSDT may be delisted; app depth is RPI, API-unreachable |
| Gate | EWT_USDT | 0.01 EWT | 5 / 2 bps | last ~7 days only | thin |
| Deepcoin | EWT/USDT:USDT (ccxt) | 0.1 EWT | ccxt lists 15 bps (unverified) | from 2026-09-09 | volume implausible for its book |
| XT, WOO, Bitrue, WEEX, HTX, Toobit, LBank, Crypto.com, Phemex | | | | short or none | wash volume, empty or thin books, or (Phemex) no data after 2026-08-19 |
| Hyperliquid | xyz:EWT (HIP-3) | | | last 5,000 minutes | hourly funding; lags Binance, trades ~15 bps below it |

Funding: 8-hourly on the ccxt venues; non-zero and venue-specific (Binance
June +101 bps, November -54; Bybit -127 bps over six months; Phemex -236 bps
June-August). Most venues serve only their last 100 settlements. Net
funding on the backtested positions was small (about +2k TWD on the top
Binance cell over six months).

### 5.3 FX and reference prices

- USDT/TWD: BitoPro 1m bars (`data/bars/bitopro/usdttwd_1m.csv`), the FX in
  the spread and in sizing.
- The EWT ETF itself: IBKR serves 1m TRADES for EWT, but the account has no
  NYSE Arca quote permission (BID_ASK, MIDPOINT and BID return error 162).

## 6. Execution findings

### 6.1 RPI: app-visible depth that an API order may not reach

On 2026-11-28 the user's app screens (22:04-22:13) showed thick OKX and
Bybit books while the APIs, minutes apart, showed almost nothing near mid.
The missing levels (OKX 121.88 @ 86.22, 121.87 @ 86.23, 244.16 @ 86.08;
Bybit 60-200 EWT near mid) are **Retail Price Improvement (RPI)** orders:

- **Bybit** (and per their docs Binance and Bitget): RPI orders match only
  non-algorithmic (app/web) orders and are left out of the API order book.
  They appear in `GET /v5/market/rpi_orderbook` (per level: price, ordinary
  size, RPI size).
- **OKX**: app and web orders reach RPI automatically; an OpenAPI order
  reaches it only if that order carries `rpiTakerAccess: true` (place,
  batch-place, amend, batch-amend; REST and WebSocket; limit, market, FOK,
  IOC). No application or VIP level is mentioned, but OKX may restrict or
  withdraw access per account. Such orders pass an "RPI speed bump" of
  unstated length; an amend that omits the flag silently loses access;
  non-RPI liquidity at a price fills before RPI. Fee treatment for RPI
  takers is not stated. The combined book is `GET /api/v5/market/books-rpi`;
  the ordinary one `GET /api/v5/market/books`. Source:
  https://www.okx.com/help/okx-retail-price-improvement-program-rpi
- **MEXC and Bitget**: their large levels are in the ordinary API book. The
  user's MEXC screen (22:13) costs 135 EWT at 6.4 bps a side including fee,
  the API 6.9.

Whether OKX's RPI liquidity on this product actually fills an API order
with the flag has not been tested.

### 6.2 What one TMF costs (135 EWT)

Slippage to mid, average of buy and sell, bps, before fees. "Snapshot" is
three walks at 22:13-22:14; "sampled" is the 77 rounds the book sampler took
every 30 s on 2026-11-28 22:21-23:02 (a Saturday night; US and Taiwan both
closed).

| book | snapshot | sampled median | sampled p75 | + taker fee | depth within 10 bps (sampled median) |
|---|---|---|---|---|---|
| MEXC | 4.95 | 5.6 | 7.9 | 2 | $17.6k |
| OKX books-rpi (flag on) | 7.5 | 8.1 | 9.3 | 5 | $0.5k |
| Bitget | 14.05 | 17.1 | 17.4 | 6 | $0.7k |
| Binance | 11.65 | 13.0 | 13.8 | 5 | $3.2k |
| Bybit rpi_orderbook (app only) | 5.5 | 7.2 | 8.1 | 5.5 | $5.2k |
| Bybit API | 55.9 | 47.3 | 58.1 | 5.5 | $0.1k |
| OKX API (no flag) | 138.9 | 137.6 | 156.5 | 5 | $0.07k |

Mid relative to Binance in the same rounds (median, sd): MEXC -1.2 / 2.0
bps, OKX -1.7 / 2.7, Bitget +3.5 / 2.0, Bybit -7.5 / 2.9. Within 10 bps of
mid only MEXC's sampled book held more than one TMF (about $17.6k); the
others held $3.2k or less. Two TMF (270 EWT) cost about 1.25x the one-TMF
slippage on MEXC and 1.6x on Binance in the 22:21 sample.

The book sampler (`scripts/research/ewtperp_book_sampler.py`, public
endpoints only) writes `data/raw/ewtperp_books/<Taipei date>.csv`; it stops
whenever the process that runs it stops, and has so far only run on that
Saturday night.

### 6.3 Latency

The backtest's edge falls with fill delay at the same rate on every venue:
about 5-7 points of the six-month return from no delay to +1 minute and
another 8-10 to +5 minutes (4.2). The perp lags TMF by roughly one
5-minute bucket in Taiwan hours (section 2), so most of the edge is
captured in the first minute after a signal.

## 7. Lessons from the live pair already running

The repo's production pair ccf_umc (CCF vs the UMC ADR) runs live in a
separate project, Project Lux (`C:\Users\huang\workplace\Project-Lux`; its
live store `data/live_ccf_umc_execute.sqlite3`), at one lot. A comparison of
2026-09-08..10-17 found the broker-reconciled live PnL (+15.8k TWD) close to
the backtest at live parameters (+14.5k), with live slippage 1,170 TWD a
round trip against the engine's 1,126, and five structural differences
between the two:

1. Live used the Fubon book **mid** for CCF; the backtest uses TAIFEX last
   trades (bid-ask bounce worth about 0.4 sigma on CCF).
2. Live had no equivalent of the backtest's 3.3-day window-gap guard.
3. The backtest rolls the futures on expiry and books the calendar basis on
   positions across it; live switched five business days before expiry.
4. Live's account carries the FX exposure of the USD leg; the backtest's
   notional book is FX-neutral.
5. Live was absent for 18.5% of the window's minutes (outages), which cost
   about 1.7k.

The live loop's own model PnL (+32.7k) was twice the real figure because it
priced no crossing. Lux also holds Fubon's 5-level CCF book (09-08..11-26)
and IBKR snapshots it recorded.

## 8. Data quirks met during the research

- Kline opens equal the previous close on MEXC, Bitget and Bybit (and on
  Bitget most minutes have no kline at all); only Binance's opens are real
  first trades. Fills built on those venues' klines are fiction at k = 0
  and stale at k > 0 where no trade printed.
- Reported volume is unreliable on several venues (MEXC prints every
  minute; Deepcoin, XT, WOO, Bitrue report volumes their books cannot
  carry).
- Venue APIs differ in history depth (MEXC ~30 days of 1m, Gate ~7 days,
  Hyperliquid 5,000 candles, several only the last day) and in funding
  history (often the last 100 settlements).
- The USDT/TWD term moves the spread; in an FX-neutral book that move is
  not PnL (it inflated the TX-vs-EWT toy by 2-7 bps a trade).
- November 2026 holds an extreme move (TX 44,769 on 11-11, 33,919 on
  11-21, 40,324 on 11-23, matched in both EWT feeds); it is a large share of
  November's PnL in every run.
- Phone screenshots from the user use a 12-hour clock ("10:04" was 22:04).

## 9. Open questions and unverified assumptions

- Weekday Taiwan-hours costs on MEXC, OKX (flag on) and Bitget: unmeasured.
  The preregistered rule for deciding them is at the end of
  `docs/ewtperp_venues_plan.md` (ten weekdays of samples, the TAIFEX-hours
  75th-percentile cost, mid-vs-Binance 5-minute sd at most 5 bps).
- Whether OKX RPI liquidity fills a flagged API order on this product, and
  how long the speed bump is.
- Whether MEXC's book fills at its quoted depth (its volume looks
  manufactured).
- The user's real TMF fee at Fubon (backtest assumed NT$20 a side).
- Account eligibility of a Taiwan resident for stock perpetuals on each
  venue, beyond what the user has shown (Binance no short; Bitget short ok).
- 15:00-17:24 TMF night trading: untested.
- Delisting: Bybit shows a delisting warning; Phemex's data ends 2026-08-19.
- Sample: six months, one extreme month, a cell chosen from 18 (the
  walk-forward 8.6% over five months is the less selected figure).
- Capacity beyond one or two TMF.

## 10. Where things are

| item | path |
|---|---|
| pair definitions | `scripts/lib/pairs.py`: `tmf_ewtperp`, `tmf_ewtperp_{bitget,deepcoin,mexc}` |
| engine and validation | `scripts/backtest/engine.py`, `scripts/report/validate.py` |
| spread builder | `scripts/features/spread.py --pair tmf_ewtperp` (writes `data/features/`, untracked) |
| grid, checks, venue study | `scripts/research/tmf_ewtperp_grid.py`, `tmf_ewtperp_checks.py`, `ewtperp_venues_{fetch,compare,grid}.py` |
| book sampler | `scripts/research/ewtperp_book_sampler.py` -> `data/raw/ewtperp_books/` |
| bars | `data/bars/taifex/tmf1_1m_ticks2026.csv`, `data/bars/binance/ewtusdtp_1m.csv`, `data/bars/ewtperp/<venue>_1m.csv`, `data/bars/bitopro/usdttwd_1m.csv` |
| funding | `data/funding/binance_ewtusdtp.csv`, `data/funding/ewtperp/<venue>.csv` |
| results | `data/runs/study_tmf_ewtperp/`, `data/runs/study_ewtperp_venues/`, `data/runs/study_tx_ewt/` |
| plans and results | `docs/tx_ewt_plan.md`, `docs/tmf_ewtperp_plan.md`, `docs/ewtperp_venues_plan.md` |
| report (Chinese) and figures | `reports/微台對EWT永續合約策略研究報告.md`, `reports/figures/tmf_ewtperp_*.png` |

Interpreter for the research code: `C:/Users/huang/anaconda3/envs/ConceptProof/python.exe`
(pandas 3; timestamps are microsecond-resolution, so integer conversions go
through `.as_unit("ns")`). The figure script needs the base Anaconda
interpreter (ConceptProof has no matplotlib).

## 11. Glossary

- **TX / MTX / TMF**: TAIFEX TAIEX futures, 200 / 50 / 10 TWD a point.
- **EWT**: iShares MSCI Taiwan ETF (NYSE Arca); also Energy Web Token's
  ticker on crypto venues.
- **Spread unit**: one unit of the spread formula, about 1% of notional.
- **Displacement (d)**: half the round-trip book width in spread units;
  shifts the entry/exit thresholds and is charged per fill.
- **Engine fill / no delay**: fill at the open of the bar after the signal.
  **+k**: both legs at their last price k minutes after that.
- **Cell**: one (window, entry_z, exit_z) combination, written w2000 e2.0 x0.5.
- **RPI**: Retail Price Improvement orders, liquidity reserved for
  non-algorithmic takers (OKX: also flagged API orders).
- **Halt rule**: no new entries in, and a forced close at the end of, the
  last TAIFEX session before a gap of more than 24 hours.
