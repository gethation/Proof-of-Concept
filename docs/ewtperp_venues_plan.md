# EWT perpetual on every venue: plan, written before the cross-venue numbers

Recorded 2026-11-28 on branch `tx-ewt`. The user asked for every venue's
EWTUSDT perpetual history to be downloaded and analysed for profitability and
operational feasibility, after `docs/tmf_ewtperp_plan.md` found that TMF vs
Binance's perp survives +5 minute fills.

## Venues

A ccxt scan (2026-11-28) found an EWT swap priced like the ETF (85.5-86.4 USD,
not Energy Web Token) on 16 ccxt venues: Binance, Bybit, OKX, Bitget, MEXC,
Gate, HTX, Phemex, LBank, XT, WOO, Toobit, Deepcoin, Bitrue, Crypto.com,
WEEX; plus Hyperliquid's HIP-3 market xyz:EWT. All are downloaded
(`scripts/research/ewtperp_venues_fetch.py`: 1m klines from 2026-06-01 or
listing, funding where served); coverage is whatever each API serves.

## Books (snapshot, Saturday 2026-11-28, median of 3 walks 15 s apart)

`data/runs/study_ewtperp_venues/book_snapshots_20261128.csv`: average
slippage to mid for $14k (one TMF), and depth within 10 / 25 bps of mid.
Saturday books may be thinner than Taiwan-hours weekday books; no venue's
weekday book is measured here.

## Questions and how each is answered

1. **Is the volume real?** Per venue: share of volume printed in minutes with
   no price change, correlation of minute volume with Binance's, traded-minute
   share by Taipei-clock block, and the snapshot book against reported
   volume. A venue whose reported volume is large while its book cannot fill
   $14k within 100 bps is treated as wash volume.
2. **Does its price follow TX and Binance?** 5-minute return correlation with
   Binance's perp (all hours) and with TX in the TAIFEX day session, lead/lag
   one bucket, and the level basis to Binance.
3. **Does TMF vs that venue make money?** Shortlist: venues whose $14k
   snapshot slippage is at most 25 bps (MEXC, LBank, Deepcoin, Bitget,
   Binance, Toobit, Hyperliquid) and that have at least two months of 1m
   history. Each becomes a registered pair `tmf_ewtperp_<venue>` identical to
   `tmf_ewtperp` except the perp bars, its own funding (charged where
   served; if none is served, run without and say so), its snapshot $14k
   slippage plus half a TMF tick as displacement, and its listed taker fee.
   Minutes a venue's kline file omits are forward-filled (volume 0, price the
   last close) so the perp leg covers the TAIFEX clock; the filled share is
   reported. Fills: +1 and +5 minutes only (both legs at the last price k
   minutes after the engine's fill bar), because several venues' kline opens
   are the previous close; Binance's engine fills are kept for reference.
   Same 18 cells as `tmf_ewtperp`. A venue passes if any cell is positive at
   +5 minutes; its fills are then split by whether its perp minute traded.
4. **Can it be operated?** From the numbers above plus what each venue
   publishes: capacity (TMF per trade within 25 bps), fees, funding level and
   variance, history length, and what an operator needs (accounts, USDT
   funding, API, uptime). Account eligibility for a Taiwan resident is not
   tested here and is stated as unknown where not published.

Kill rule per venue as above; the overall idea is not re-judged (it already
passed on Binance).

## Result, 2026-11-28

Data obtained (`ewtperp_venues_fetch.py`, Deepcoin paged backwards with
`until`): six months on Binance, Bybit, OKX, XT; WOO from 06-15, Crypto.com
from 08-04, Phemex 06-02..08-19 (nothing after: book empty, apparently
delisted), Deepcoin from 09-09, MEXC the last 30 days (its 1m limit),
Hyperliquid 5,000 bars; Toobit, HTX, WEEX, Bitrue serve only the last day;
Gate only its last ~7 days (none fetched), LBank none through ccxt. Most
venues serve only their last 100 funding settlements.

Volume and tracking (`compare.txt`): MEXC and Deepcoin print every minute
(kline open = previous close) with minute volume barely related to
Binance's (0.10 MEXC, 0.68 Deepcoin) while their prices follow Binance (5m
return corr 0.94 / 0.91). WOO's volume is uncorrelated with Binance's
(-0.004) and its book was empty; XT reports $8-14M a week against $0.9k of
depth within 10 bps; Bitrue $7.4M of 24h volume against 539 bps to fill
$14k: wash. Bitget trades in 31% of minutes; Bybit 20%, OKX 23%, Crypto.com
0.4%. Hyperliquid lags Binance (lag-1 corr 0.25) and sits 15 bps below it.

Engine (`grid.txt`, +5m fills, top cell w2000 e1.5 x0.5; Binance on the same
minutes at the same-day 16.1 bps walk):

| venue (window) | venue | Binance same minutes | cells positive at +5m |
|---|---|---|---|
| Bitget (179 d) | 431k | 84k | 17 / 18 |
| Deepcoin (79 d) | 70k | 49k | 15 / 18 (4 at a 15 bps fee) |
| MEXC (29 d) | 68k | 30k | 18 / 18 |

Bitget's lead is stale prices: its fills' prices are a median 12-48 minutes
old, and the few trades whose fills both sat on a traded Bitget minute net
-2k..18k. Rejected as evidence. MEXC's lead is its cost: MEXC prices at
Binance's cost earn 39k (Binance 37k at its registered walk), Binance prices
at MEXC's cost 64k. Deepcoin matches Binance at an assumed 5 bps fee and
mostly dies at the 15 bps ccxt lists.

Reading: the signal is common to every venue whose price is live; the money
is in execution cost, where MEXC's book (Saturday, $20k within 10 bps, 2 bps
taker) is the cheapest seen. MEXC's history is one month and its volume looks
manufactured, so its book has to be proven by fills, not klines.

## Correction, 2026-11-29, from the user's own screens

The user sent app screenshots (Saturday 2026-11-28 22:04-22:13 Taipei, the same evening as the snapshot) and two facts the
public data could not show: their Binance account cannot short EWT (so Binance
is a price source, not an execution venue), and OKX, Bybit, Bitget and Gate
books held more than one TMF (135 EWT). The venue screen above rested on one
Saturday-evening REST snapshot per venue and excluded OKX, Bybit and Gate on
it; that exclusion is withdrawn. Costing 135 EWT on the screenshots (Bybit and
Bitget grouped at 0.1, so bounds; Gate's column is cumulative):

| venue | buy / sell bps to mid | + taker fee | per side |
|---|---|---|---|
| OKX | 4.2 / 11.9 | 5.0 | 13.1 |
| Bitget | 15.9 / 5.8 | 6.0 | 16.8 |
| Bybit | 17.4 / 11.6 | 5.5 | 20.0 |
| Gate | 38.9 / 36.2 | 5.0 | 42.5 |

The 18-cell grid on Binance's prices at each venue's cost (prices of a live
venue behave like Binance's, shown for MEXC; not shown for these four):
+5m best cell OKX 19.3%, Bitget 14.6%, Bybit 11.3%, Gate 3.0% (4 of 18
cells positive), MEXC (Saturday walk) 26.0%, Binance 10.4%. Bybit's app warns
that EWTUSDT may be delisted under its token rules. The user's MEXC
screenshot was EWT/USDT spot at 0.20, Energy Web Token, not the ETF perp.

## API versus app depth (RPI), 2026-11-28 22:13

Re-walking the APIs minutes after the screenshots showed the small levels
identical and the large ones missing: OKX's 121.85 / 121.82 / 244.52 EWT
orders and Bybit's 60-200 EWT levels near mid exist only in the venues'
Retail Price Improvement books (`/api/v5/market/books-rpi`,
`/v5/market/rpi_orderbook`). Bybit's RPI orders match only non-algorithmic
(app/web) orders and are left out of the API book; Binance and Bitget
describe theirs the same way; OKX's help page lets app, web and opted-in
OpenAPI orders reach them. Bitget's and MEXC's large levels are in their
ordinary API books (the user's MEXC screen: 6.4 bps a side for 135 EWT, API
6.9). Cost of 135 EWT (median of 3, 22:13-22:14) and the 18-cell grid on
Binance's prices at that cost (+5m best cell, cells positive):

| venue / access | per side | +5m best | cells > 0 |
|---|---|---|---|
| MEXC, API | 6.9 | 26.7% | 18 |
| OKX with RPI (app, or opted-in API) | 12.5 | 19.9% | 15 |
| Bybit with RPI (app only) | 11.0 | 19.9% | 15 |
| Bitget, API | 20.0 | 11.1% | 10 |
| Binance, API (user cannot short) | 16.6 | 15.3% | 13 |
| OKX, API without RPI | 143.9 | -0.8% | 0 |
| Bybit, API (no RPI) | 61.4 | -2.2% | 0 |

So the earlier Saturday walk was right about the API books and wrong as a
verdict on the venues: an automated strategy reaches MEXC, Bitget and OKX
(if its RPI opt-in works for this product); Bybit's depth needs app orders.

## Book sampling, written 2026-11-28 22:25, before any sampled weekday

The user will execute by API, so the candidate execution legs are MEXC
(API depth), OKX with `rpiTakerAccess: true` and Bitget; Binance is the
price reference only (the user cannot short there). Every single-moment
cost above is replaced by samples: `scripts/research/ewtperp_book_sampler.py`
every 30 s from 2026-11-28 22:20, into `data/raw/ewtperp_books/<date>.csv`,
for at least ten weekdays. What the samples decide, per venue:

1. **Cost** for 135 EWT per side = (buy + sell) / 2 + taker fee, by
   Taipei-clock block (TAIFEX day 08:45-13:45, TAIFEX night before the US
   open, US RTH, weekend); median and 75th percentile, and the share of
   samples where 135 EWT cannot be filled.
2. **Price proxy**: the venue mid minus Binance's mid in the same round. If
   its 5-minute changes have a standard deviation above 5 bps in TAIFEX
   hours, Binance's prices do not stand in for the venue and the venue is
   judged on its own sampled mids instead.
3. **Verdict**: the 18-cell grid on Binance's prices at the venue's TAIFEX-
   hours 75th-percentile cost. A venue is executable if the best cell is
   positive at +5 minutes and at least half the cells are positive at +1.
4. OKX's RPI liquidity counts only after the user confirms with a small live
   API order carrying `rpiTakerAccess: true` that it fills against RPI levels
   (OKX applies an RPI speed bump of unstated length to such orders).
