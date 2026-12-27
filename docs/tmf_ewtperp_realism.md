# TMF / EWT perp: the backtest priced against the book the dry-run meets

2026-12-02. The registered study (`docs/tmf_ewtperp_plan.md`, `scripts/research/tmf_ewtperp_grid.py`)
stands unchanged; this adds an opt-in mode and a second study beside it.

## Why

The Lux dry-run of this pair (from 2026-11-30 23:13) decides on Binance's book walked for 135 EWT at
every minute and on TMF's own bid and ask. The registered backtest charges one Saturday's walk,
12.0 bps a side plus half a TMF tick, at every minute and on both sides, and Binance's VIP0 fee.
Measured on weekdays (S0 sampler, every 5 s), the width moves with the clock -- about 7 bps a side in
US hours, 12-14 in the Taipei day, 15-25 in the Taipei evening -- and the sell side is dearer than
the buy side in the evening. On 2026-12-01 19:03 the backtest's rules took a short entry
(z_short 2.28) that the dry-run did not (1.71): the evening book was twice the registered width.

What else differs, and what was done about it:

| | registered | dry-run | here |
|---|---|---|---|
| perp book width | 12.0 bps, both sides, always | walked 135 EWT, per side, per minute | **table by half hour and side, from S0** |
| TMF crossing | half a tick (0.5 pt) | own bid/ask (mean half spread 1.9 pt day, 1.4-1.6 night) | **measured** |
| perp fee | 5 bps (VIP0) | the account's 4 bps | **4 bps** |
| perp price | 1m kline close | book mid at the minute close | unchanged: they differ by a median 2 bps (0.07 sigma) over the dry-run's minutes; Binance's mark price is about as close (closer at night, further by day), its index price much further |
| sigma | sample std (ddof 1) | population std | unchanged (a factor 1.00025) |
| roll, holiday eves | at expiry; real close | 1 business day early, seed rebuilt; flat at 23:5x | not modelled (operator, 2026-12-02) |

## The engine change

`Params.book_cost = "frame"` (`--book-cost frame`) reads the width from the spread file, bar by bar
and side by side, in spread units: `disp_sell` (sell the perp, buy TMF -- a short spread's entry, a
long spread's exit) and `disp_buy`. The gate and the charge read the same numbers --
`z_short = z - disp_sell / std`, `z_long = z + disp_buy / std`, every fill charged its own side at its
own bar -- and `audit_trades` re-derives the charge from the frame on its own. The default path is
the engine bit for bit; three new self-tests: the regime's own width fed through the frame is the
default path, each side gates and is charged its own width, and a missing / zero / NaN / unknown
width is refused. All self-tests pass and the registered run reproduces exactly (108 trades;
247,001 / 199,880 / 121,592 TWD at the engine's fills, +1m, +5m).

## The cost table

`scripts/research/tmf_ewtperp_realistic.py` builds it from S0's Binance rows on the TAIFEX clock of
weekday sessions: the day session by Taipei half hour, the night by **New York** half hour, because
the book thickens when the US market opens (22:30 Taipei in winter, 21:30 in summer -- June to
October is most of the sample). New York half hours S0 has not seen (16:00-17:00, inside a TAIFEX
night only in summer; 6,113 of 116,383 bars) take the night's outside-US-hours level, the dearer one.
TMF's measured half spread is added to both sides. Output: `data/runs/study_tmf_ewtperp_realistic/`.

**The data is three weekday sessions (2026-11-30 .. 12-02, all winter time).** Whether the evening's
thin book follows New York's clock or Taipei's cannot be told until the March clock change, so the
study runs both.

## Does the engine now decide as the dry-run did?

`scripts/research/tmf_ewtperp_dryrun_check.py --store <Lux dry-run store>` (read-only) feeds the
engine the dry-run's own seed and live spreads and, as the book, each live bar's own directional
spreads. On 1,577 live bars (2026-11-30 23:23 .. 12-02 12:49): z, z_short, z_long equal Lux's to
7e-14 once the ddof factor is taken out, and both took 0 trades. **PASS.** With the table's width
instead of the bar's own book, the table's median error is under 0.7 bps in every segment
(absolute: 1.2-1.3 US hours, 1.5-1.6 day, 2.8-3.1 evening) and the decisions are the same (0 trades)
-- in-sample, since the table was built on these minutes.

## Result

Cell w2000 e2.0 x0.5, funding charged, 179 days, capital 900k, not annualised; S0 cut at
2026-12-02 12:30 (`--until`), which reproduces byte for byte.

| variant | trades | engine | +1m | +5m | +5m max DD |
|---|---|---|---|---|---|
| registered (12.0 bps flat, fee 5) | 108 | 27.4% | 22.2% | 13.5% | -1.8% |
| measured book, fee 5 | 95 | 22.9% | 16.7% | 9.7% | -2.1% |
| **measured book, fee 4 (realistic)** | **95** | **23.8%** | **17.7%** | **10.6%** | **-2.0%** |
| measured book p75, fee 4 | 92 | 22.8% | 17.1% | 9.9% | -2.0% |
| realistic, night keyed on Taipei time | 99 | 25.0% | 18.5% | 11.7% | -2.1% |

- The measured book takes over a quarter of the +5m result (13.5% -> 9.7%); the account's fee gives back 0.9 points.
- It is the evening that goes: registered 20 evening entries (+28.0k at +5m), realistic 12 (+9.8k).
  Day entries go 83 -> 77 and keep most of their money (85.7k -> 81.3k).
- 68 of the registered 108 entries are still taken; the rest are replaced by entries the dearer or
  cheaper book moves in time.
- Across the 18 cells the ranking holds: the w2000 cells stay best (w2000 e1.5 x0.5 112.8k at +5m,
  e2.0 x0.5 95.7k, e2.5 x0.5 99.9k); window 300 is negative in 5 of its 6 cells, as registered.

## 2026-12-27: the whole dry-run, in TWD

`scripts/research/tmf_ewtperp_dryrun_fit.py --store <Lux dry-run store>` puts the backtest beside
all 17,928 bars and 10 trades of 2026-11-30 .. 12-24. Output: `data/runs/study_tmf_ewtperp_dryrun_fit/`.

**What Lux made.** At mid, the dry-run's own `net_pnl_twd`, +15,787 TWD. At the prices its simulated
orders filled at, **+4,398**: crossing the book cost about 1,100 a trade. The store's
`executed_net_pnl_twd` adds up to +454,659 and is not usable: it multiplied an EWT price already in
TWD by the FX rate again. Lux fixed that on 2026-12-24 (`46485ba`); the rows were written before.

**Fed the record, the engine is the dry-run.** Lux's statistics, each bar's own book, one lot, 4 bps,
filled at the signal (`Params.fill_at="signal"`, new, off by default): the same 10 trades, entry and
exit on the same minutes, the worst one 12 TWD off, 26 in all. With the engine's own window in place
of Lux's statistics nothing changes.

**What a backtest without the record misses**, giving up one thing at a time (net at the fills,
before funding; Lux +4,398):

| | trades | same entry and exit | net TWD | worst trade in common |
|---|---|---|---|---|
| the record; or the engine's own window | 10 | 10 | 4,372 | 12 |
| filled at the next open (first quote, about 1 s on) | 10 | 10 | 5,800 | 1,612 |
| filled one minute later | 10 | 10 | -5,849 | 3,926 |
| filled five minutes later | 10 | 10 | -11,880 | 5,606 |
| the book from a clock table of the dry-run itself (in-sample) | 9 | 6 | 1,573 | 522 |
| the book from the three sessions above | 10 | 7 | 5,139 | 540 |
| the registered 12 bps and 5 bps fee | 10 | 6 | 6,334 | 546 |

- A fill a whole minute late moves these ten trades most: about 10,200 TWD, worse on eight of them.
  Two trades (12-14 09:00 and the false one of 12-15) are 7,400 of it, and over more signals the same
  minute costs far less. A few seconds cost little: see the next section.
- A table of widths gets the total about right and the trades wrong: 2 of Lux's 10 entries are
  missed and others appear, because the width decides which minute crosses the threshold.

### A few seconds late

A real order meets the book one to three seconds after the decision. Lux recorded both legs' bid and
ask about every 1.04 s, so `scripts/research/tmf_ewtperp_delay_cost.py` reads the later price instead
of modelling it. At no delay all 20 fills are Lux's own prices exactly. TWD lost, one lot; negative is
a better price:

| | +1 s | +3 s | +10 s | +60 s |
|---|---|---|---|---|
| a round trip, over more signals (entry at z 1.5, 236; exit at 0.5, 440) | 32 +-12 | 63 +-13 | 83 +-14 | 157 +-28 |
| the same with the entry at the real 2.0 (64 signals) | -12 +-32 | 25 +-29 | 52 +-33 | 111 +-72 |
| the dry-run's ten trades, all together | -2,394 | -2,326 | -2,158 | 10,392 |
| of those, without 12-09 08:45 and 12-15 09:00 | -241 | 230 | 1,162 | 6,848 |

- Up to ten seconds a round trip loses under a tenth of what crossing the book costs (about 1,140).
- The ten trades gained by waiting because of two: an entry on the first bar of a session and the
  false trade of the ex-dividend. They say nothing about waiting in general.
- The entry at 1.5 buys the sample; at 2.0 there are too few signals to tell the cost from zero. The
  worst tenth of entries at 1.5 lose at least 125, 234 and 265 TWD at 1, 3 and 10 s.
- Bars from 12-15 08:45 until the window had turned over are left out. Random minutes and sides cost
  2 to 5 TWD a fill. The +-, one standard error, takes the signals as independent.
- Both legs are taken from the same moment. An order that fills one leg first carries a risk that is
  not in here.

**The history with the book the dry-run met** (18 weekday sessions in place of 3, TMF's own bid and
ask in it; the 16:00-17:00 New York hour still has no measurement):

| w2000 e2.0 x0.5, funding, 179 days | trades | next open | +1m | +5m |
|---|---|---|---|---|
| registered | 108 | 27.4% | 22.2% | 13.5% |
| three sessions' book, fee 4 (the study above) | 95 | 23.8% | 17.7% | 10.6% |
| the dry-run's book, fee 4 | 97 | 24.7% | 19.3% | 10.9% |

**What cannot be matched.** The fills are simulated on both sides: no real order has been sent, so
how late it fills, and whether both legs do, is not known. The first 2,000 bars of the first contract have no seed
in the store (it keeps the last start's only), so the engine's own window is compared from bar 2,000
on; Lux took no trade before that. Lux books no funding in a dry-run, and the backtest would add
+3,129 TWD over these trades. Ten trades are too few to say what the strategy earns.

## The ex-dividend

EWT's perpetual went ex-dividend on 2026-12-15 at 09:00:01: the price lost 9.16%, settled to longs as
a special funding, and TMF did not move. The spread fell about 9.6 at once and the 2,000-bar mean took
until its window had turned over to follow. The dry-run bought the drop at 09:00 (trade 9, -11,735)
and entered nothing else until 12-22.

- `PairSpec.ex_events` lists the dates (the live system's list); `ordinary_funding_cap` (2%) is what
  tells a dividend from an ordinary funding. The rate is read from the funding file. The 12-30 dates
  are only reserved by the issuer and may pay nothing.
- The dividend is charged on the last close before the event. The engine had used the bar that books
  it, whose price is already 9% lower. No earlier result holds an ex-dividend, so none changes.
- `Params.ex_settle_minutes` (`--ex-settle-minutes 60`, Lux's setting; off by default): the event's
  own bar is judged on the old base; after it the window's earlier bars have their fair times
  `1 + rate`. No entry from that day's 08:45 until 60 minutes after the event, or, when no dividend
  was settled, until the window has turned over. Exits are never held back.
- `scripts/ingest/funding.py` refused any rate past 5% and could not have fetched this one; a feed
  marked `pays_dividends` takes down to -50%.

Against Lux's own version, replayed on the same quotes: 7,631 bars from 12-15 08:54, the mean within
4e-14 and z within 2e-11, the same three trades on the same minutes. On the record, with the rule, trade 9 goes and two
appear (12-15 11:01, +5,018; 12-16 09:54, +6,131): +27,262 in place of +4,372. **That is one
ex-dividend**, and the rule was written after seeing it.

## Not modelled

The fill itself: the walked price at the decision is charged, but a live market order lands seconds
later on whatever the book is then (plan R1, measured only by real orders, Lux M9/M10). The TMF fee
is still the NT$20 assumption. The contract roll and holiday-eve rules (above). Funding is charged
as before.

## Re-running

    python scripts/backtest/engine.py --self-test
    python scripts/research/tmf_ewtperp_realistic.py --until "2026-12-02 12:30"
    python scripts/research/tmf_ewtperp_dryrun_check.py --store <...>/live_tmf_ewtperp_dryrun.sqlite3
    python scripts/research/tmf_ewtperp_dryrun_fit.py --store <...>/live_tmf_ewtperp_dryrun.sqlite3
    python scripts/research/tmf_ewtperp_delay_cost.py --store <...>/live_tmf_ewtperp_dryrun.sqlite3

The S0 CSVs under `data/raw/ewtperp_books/` from 2026-11-29 on are not committed yet (the sampler
still writes the current day); the table needs them. Rebuild the table as S0 grows -- ten weekday
sessions by 2026-12-11.
