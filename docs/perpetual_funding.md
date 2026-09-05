# What the perpetual's funding costs, and what survives being leaned on

Branch `worktree-perp-funding`. Studies: `funding_study.py`,
`funding_reliability.py`, `funding_drivers.py`, `funding_vs_spread.py`.
Runs under `data/runs/study_funding_*`.

qff_tsm is short or long a perpetual for as long as it holds a position, and
a perpetual settles funding every eight hours. The engine charged crossing,
TAIFEX fees, tax and the overseas taker fee, and nothing at all for that. A
position carried across a 52-hour TAIFEX halt crosses about six unpriced
settlements. This branch prices them, and then tries to break its own answer.

## The three questions

**Is funding structurally favourable given the side the strategy takes?**
On OKX it is a small income: short-perp positions receive 5,242 TWD against
1,843 paid. On Binance it is a cost, and one that looks decisive — dropping
the halt rule earns +26,888 without funding and only +6,177 with it, and the
Sharpe edge falls from +0.31 to +0.03.

**Does it concentrate in the TAIFEX halt?** Yes, and that is the mechanism
the halt rule already encodes. Whether funding tracks TSM's direction is nil
over the whole sample (Spearman +0.05 on Binance, +0.04 on OKX) and appears
only when TAIFEX is shut: +0.004 and −0.077 while open, +0.203 and +0.372
inside the halt. While the futures leg can arbitrage, the perp stays anchored
and funding says nothing; while it cannot, the move leaks into the premium.

**Does it change the halt-rule decision?** On OKX, no — the walk-forward
conclusions move by 0.01 Sharpe. On Binance it appeared to. That is the
finding the reliability module was written to attack.

## What reliability testing did to the Binance answer

It did not survive. **105% of Binance's funding cost is one trade**, and 65
of its 223 basis points is one settlement, 2026-04-27 08:00, inside a halt.
Exclude that single trade and the rule-off gain is +27,862 — the mean effect
is nil and the entire conclusion rested on one tail draw. The escalating ramp
through that halt does not repeat across Binance's other nonzero halts.

So the honest statement is not "funding makes the halt rule pay for itself".
It is that funding is small, that its worst observed instance was large
enough to reverse a conclusion on its own, and that a strategy holding
through halts is exposed to a draw like that with no way to see it coming.

## The relationship that is actually solid

Not the level. Funding against the live spread z is −0.06 on Binance and
−0.09 on OKX by rank; the sign is consistently negative across venues and
filters but never strong, on n = 101 and 56. The weekend version — does the z
the market closed at predict the halt's funding — is the one that would be
actionable, and **the two venues point in opposite directions**: −0.215 on
Binance against +0.493 on OKX. OKX's table looks convincing alone (z above 2
at the close gives 5 to 15 bps, negative z gives nothing) but rests on 14
weekends, and Binance's disagreement comes from an April regime OKX cannot
see. Do not trade this.

The solid relationship is with the **side**, and it follows from funding
being positive 95% of the time it is nonzero:

| side | Binance | OKX |
|---|---|---|
| long spread (long perp) | 23 of 23 paid, 26,762 TWD | 12 of 12 paid, 1,843 TWD |
| short spread (short perp) | 60% received | 70% received |

Not one receipt on the long-spread side, on either venue. Funding is
therefore not symmetric noise around the strategy: it is a directional tax on
the long-spread side and a subsidy to the short-spread side, and which one
applies is decided by the **sign** of the deviation at entry, not its size.

Magnitude does not follow magnitude either. The two largest settlements
Binance has printed, +65.15 and −64.25 bps, came with 8-hour moves of +0.43%
and −0.33%, while a −1.54% move produced −23 bps. And funding does not lead
price: correlation with the next eight hours is −0.00 to −0.07. It is a cost
to model, not a signal to trade.

## What this does not establish

- **The ADR is proxied by the perp.** This repo has no NYSE:TSM bars —
  `tv_bars.py` fetches UMC and FX only. The 0.99998 perp-versus-ADR
  correlation that justifies the proxy is inherited from the previous
  project, not re-verified here, and the perp is by construction the
  instrument whose premium sets funding. The direction reading is therefore
  mildly self-referential; the spread reading is not.
- **Coverage is partial and unfixable at the start.** OKX serves about three
  months, so 83 days of the sample (2026-03-12 to 06-03) have no settlements
  and never will; Binance reaches back to its 2026-04-03 listing, leaving 22
  days uncovered. History only accumulates going forward, which is why
  `update_data.py` captures funding on every pass.
- **The venues barely agree.** They correlate 0.38. Two venues' funding for
  the same instrument is not one measurement taken twice.

## What follows for the engine

Funding is charged by `--funding` and is **off by default**, on main. Leaving
it off is knowingly understating cost, and the switch exists so that the
understatement is a choice rather than an omission. It is off rather than on
because the sign of the effect is not settled: OKX reads as income for the
side this strategy takes and Binance as a cost, and the Binance cost is one
settlement wide.

The halt rule stays on regardless. Funding is not the reason — the reason is
that the frame has no bars inside a halt, so a run holding through one cannot
see its own drawdown. Funding is a second, smaller argument in the same
direction, and a good deal less reliable than the first.
