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

## Not modelled

The fill itself: the walked price at the decision is charged, but a live market order lands seconds
later on whatever the book is then (plan R1, measured only by real orders, Lux M9/M10). The TMF fee
is still the NT$20 assumption. The contract roll and holiday-eve rules (above). Funding is charged
as before.

## Re-running

    python scripts/backtest/engine.py --self-test
    python scripts/research/tmf_ewtperp_realistic.py --until "2026-12-02 12:30"
    python scripts/research/tmf_ewtperp_dryrun_check.py --store <...>/live_tmf_ewtperp_dryrun.sqlite3

The S0 CSVs under `data/raw/ewtperp_books/` from 2026-11-29 on are not committed yet (the sampler
still writes the current day); the table needs them. Rebuild the table as S0 grows -- ten weekday
sessions by 2026-12-11.
