# FX booked per account: what the notional book was hiding

Run 2026-10-16 on branch `fx-accounts`, cut from `main` ed4cc1a (the commit that
added `--fx-accounting accounts`). Bars to 2026-10-15 13:44+08 (the 2026-10-16
refresh, 90c0f46). Script: `scripts/research/fx_accounts.py` — `--run` repeats
the 12 engine runs; without it, it rebuilds the comparison from the runs on disk.
Machine output under `data/runs/study_fx_accounts/`; `report.txt` there is the
console record every number below comes from.

**Result: booking FX the way a live account does changes the three
configurations' account PnL by −5% to +7% and their Sharpe by at most 0.07.
No conclusion about which configuration is better moves. What moves the
account is a long-USD position the strategy never chose — the principal, and
the profit that piles up on the overseas side — and in this sample it gained
only because TWD weakened about 2%.**

## The question

Does the backtest account for what FX does to the PnL? It does, but in one
specific and unrealistic way. `engine.py` marks the overseas leg as
`os_dir · qty · (os_exit · fx_exit − os_entry · fx_entry)`, which is

    USD PnL converted at the exit's FX   +   os_dir · qty · os_entry · Δfx

The second term is FX on the leg's whole entry notional, as if TWD were sent
to the venue at every entry and brought home at every exit, at no cost.
Because the ADR's USD price absorbs FX (parity, measured below), that term
cancels the FX in the first one, and **every trade is FX-neutral by
construction** (`engine.py --self-test` proves it on a parity tape). The USD
principal at the venue is not marked at all.

A live book does neither. The futures leg's cash is TWD at the broker; the
overseas leg's PnL, fees and funding are USD at the venue; USD becomes TWD
only when it is sent home. The account's FX exposure is its USD cash, and a
position changes it: under parity the ADR is a TWD asset priced in USD, so
being long it (long spread) takes about one leg's notional N *off* the USD
exposure and being short it puts N *on* — the exposure runs between C − N and
C + N around the principal C.

## Parity, measured

Daily log returns of the overseas leg in USD regressed on the TW leg's and on
FX (`parity()` in the script):

| pair | horizon | b (TW) | k (FX) |
|---|---|---|---|
| qff_tsm | 1 day | 0.95 | −1.33 |
| qff_tsm | 5 days | 1.13 | −1.33 |
| ccf_umc | 1 day | 0.88 | −0.65 |
| ccf_umc | 5 days | 0.93 | −0.69 |

Parity is b = 1, k = −1. FX is small next to either equity leg (0.26–0.29% a
day against 2–5%), so k is noisy, but its sign is unambiguous: the USD price
falls when TWD weakens.

## Method

Each tracked configuration, its command read back out of its own
`summary.json`, run four ways with `--fx-accounting accounts`. The trades are
the same trades in every book (the script refuses otherwise); only the
accounting moves.

- **live** — the USD principal at the live account's own ratio to one leg's
  USD notional, from Project-Lux's execute configs: ccf_umc 5,653 USD of IBKR
  equity against ~7.4k USD of UMC (0.764 → 764,000 TWD on the backtest's
  1,000,000 leg); qff_tsm 2,346 USDT against ~8,300 USDT of perp at 4x (0.283 →
  283,000). Out at the first bar, home at the last.
- **live_m** — the same, with the USD account brought back to its principal at
  every month end, 1 bp per conversion (so its conversion cost is the cost per
  bp).
- **c1000k** — principal = one whole leg (half of the 2M capital).
- **c0** — no principal: what the trades alone do.

## Results

| configuration | notional book | account, live C | Sharpe | max drawdown |
|---|---|---|---|---|
| ccf_umc_best | 476,380 | **509,788** (+7.0%) | 4.41 → 4.37 | −2.24% → −2.37% |
| qff_tsm_best | 262,416 | **249,344** (−5.0%) | 2.00 → 1.93 | −3.01% → −3.33% |
| qff_tsm_recommended | 281,052 | **278,638** (−0.9%) | 2.63 → 2.61 | −3.44% → −3.90% |

The gap is exactly three parts:

| | ccf_umc_best | qff_tsm_best | qff_tsm_recommended |
|---|---|---|---|
| trade-level: the notional FX term taken out | +3,038 | −26,253 | −13,273 |
| FX on the USD principal | +16,538 | +5,260 | +5,260 |
| FX on USD profit between booking and going home | +13,832 | +7,921 | +5,599 |
| **account − notional** | **+33,408** | **−13,072** | **−2,414** |

USDTWD over the samples: FX_IDC 31.459 → 32.140 (+2.16%) for ccf_umc,
BitoPro USDT/TWD 31.795 → 32.386 (+1.86%) for qff_tsm.

Varying the principal (C = 0 / live / 1M) moves only the second row, linearly:
ccf_umc 493,250 / 509,788 / 514,897; qff_tsm_best 244,084 / 249,344 / 262,672;
qff_tsm_recommended 273,377 / 278,638 / 291,965. A monthly sweep shrinks the
third row (ccf_umc 13,832 → 5,769; qff_tsm to about zero) for 96–290 TWD in
total per bp of conversion cost.

## What it means

1. **The strategy's quality is unchanged.** Sharpe moves by 0.02–0.07 and the
   ranking of the three configurations stands. The notional book was not
   flattering the edge.
2. **The account-level gain is a directional FX position.** The principal and
   the accumulated USD profit are long USD for the whole sample; together they
   earned +11k (qff_rec) to +30k (ccf) because TWD happened to weaken. The same move the other way
   costs the same. That is a currency decision, not something the spread
   trade earns, and it should be taken (or hedged) on purpose.
3. **The USD side grows on its own.** Much of the profit lands on the overseas
   leg: ccf_umc's USD account goes from 24,286 to a peak of 44,913 USD,
   qff_tsm's from 8,901 to a peak of 21–24k USDT. Left alone, the FX exposure
   compounds with the strategy's success. A monthly sweep caps it at the
   principal and costs almost nothing.
4. **Per trade, the honest numbers are noisier.** The notional FX term is a
   median 1.1k–1.8k TWD a trade (max ~11k: qff's open 10-12 long, FX +113 bp
   in three days); 1–4 trades change sign, and the share under one tick rises
   2–6 pp (ccf 28 → 34%, qff_best 32 → 34%, qff_rec 26 → 29%). Its total is
   not systematic in sign: +3k on ccf, −26k / −13k on qff, where most of it is
   long-spread trades during TWD weakness.

## Limits

- The live ratios are snapshots (qff's of 2026-09-03), and the live qff leg is
  Binance while the backtest's is OKX.
- Conversions use the frame's FX: FX_IDC is a mid, not an executable rate;
  BitoPro USDT/TWD is executable but carries the USDT premium (median 25 bp
  over FX_IDC). Real bank conversion costs go in `--fx-cost-bps`.
- Crossing cost is booked in the TWD account; it covers both legs' books, so
  its USD share is mis-currencied — second order (cost × FX move).
- ccf_umc is missing the UMC sessions of 2026-09-22..25 (tvdatafeed's reach;
  see 90c0f46); its runs carry that hole in every book alike.
- One sample, one FX direction. The trade-level term's sign and the
  revaluation's sign are both properties of these eight months.

## What would change it

A sample where TWD strengthens is the obvious test — the second and third rows
flip, the first may not. Beyond that the open questions are about the
principal, not the strategy: how much USD the venue actually needs (Reg-T for
the ADR, perp margin at the chosen leverage), whether to hedge it, and how
often to sweep.
