"""An ex-dividend of the overseas perpetual, and fills at the signal bar's close."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from backtest.audit import audit_trades
from backtest.book import load_funding
from backtest.engine import Params, Prepared, compute_signals, run_backtest
from lib.timeutil import TAIPEI_TZ
from synthetic import assert_same_run, base_spread, minutes, synthetic_frame, synthetic_funding, synthetic_spec
from tapes import random_case

EX_AT = pd.Timestamp("2026-01-06 09:00", tz=TAIPEI_TZ)
OFF = Params(100, 2.0, 0.5, funding=True)
ON = replace(OFF, ex_settle_minutes=60.0)


def ex_case(settled=None, *, rate=-0.09, tail=None, cap=0.02, events=("2026-01-06 09:00",)):
    """Two TAIFEX day sessions around a dividend at 09:00 of the second.

    The spread alternates +/-0.1 around 0, the fair drops by ``rate`` at the
    event and alternates around the base after it. ``settled`` is the funding
    file from the event on (default: the hour's own and the dividend, as Binance
    settles them); ``tail`` adds spread units to bars counted from the event.
    Returns (frame, spec, bar of the event).
    """
    stamps = minutes("2026-01-05 08:45", 300).append(minutes("2026-01-06 08:45", 300))
    ex = int(stamps.searchsorted(EX_AT))
    s = base_spread(600)
    fair = 100.0 * (200 + s) / (200 - s)
    fair[ex:] *= 1 + rate
    s = (fair - 100.0) / (fair + 100.0) * 200
    for offset, extra in (tail or {}).items():
        s[ex + offset] += extra
    if settled is None:
        settled = [("2026-01-06 09:00:00", -0.0007), ("2026-01-06 09:00:01", rate)]
    rows = [("2026-01-05 08:00:00", 0.0001), *settled]
    path = synthetic_funding(
        pd.DatetimeIndex([pd.Timestamp(t, tz=TAIPEI_TZ) for t, _ in rows]), [value for _, value in rows]
    )
    spec = synthetic_spec(session_model="taifex_grid", funding_bars=path, ex_events=events, ordinary_funding_cap=cap)
    return synthetic_frame(s, stamps), spec, ex


def refused(message: str, *run) -> None:
    try:
        run_backtest(*run)
    except (ValueError, RuntimeError) as exc:
        assert message in str(exc), f"{message!r} not in {exc}"
    else:
        raise AssertionError(f"must be refused: {message}")


def test_statistics_move_to_the_new_base():
    """after an ex-dividend every window is on the new base, against windows built by hand"""
    frame, spec, ex = ex_case()
    fair, tw = frame["fair"].to_numpy(), frame["tw_close_filled"].to_numpy()

    def window(j):  # bar j's window with the bars before the event on the new base
        f = fair[j - 99 : j + 1] * np.where(np.arange(j - 99, j + 1) < ex, 0.91, 1.0)
        t = tw[j - 99 : j + 1]
        return (f - t) / (f + t) * 200

    for params in (ON, replace(ON, sigma_kind="dev_ewm", sigma_window=50)):
        sig = compute_signals(frame, spec, params)
        old = compute_signals(frame, spec, replace(params, ex_settle_minutes=None))
        assert np.array_equal(sig["spread"], frame["spread"].to_numpy()), "no bar's own spread moves"
        for key in ("mean", "std"):
            assert np.array_equal(sig[key][: ex + 1], old[key][: ex + 1], equal_nan=True), (
                f"{key}: the event's own bar and those before it stay on the old base"
            )
        for i in (ex + 1, ex + 40, ex + 99, ex + 100, ex + 180):
            assert abs(sig["mean"][i] - window(i).mean()) < 1e-9, f"mean at event+{i - ex}"
            if params.sigma_kind == "sma":
                want = window(i).std(ddof=1)
            else:
                dev2 = np.array([(window(j)[-1] - window(j).mean()) ** 2 for j in range(99, i + 1)])
                weight = (1 - 2 / 51) ** np.arange(len(dev2))[::-1]
                want = np.sqrt((weight * dev2).sum() / weight.sum())
            assert abs(sig["std"][i] - want) < 1e-9, f"{params.sigma_kind} at event+{i - ex}"
        # and it matters: the untouched window is still walking there
        assert abs(old["mean"][ex + 1] - frame["spread"][ex + 1]) > 5
        assert abs(sig["mean"][ex + 1] - frame["spread"][ex + 1]) < 0.2


def test_entries_wait_for_the_book_to_settle():
    """no entry from 08:45 of an ex-dividend until the settle minutes are over; without the rule the drop is bought"""
    for offset, taken in ((-10, False), (59, False), (60, True)):
        frame, spec, _ = ex_case(tail={offset: 5.0})
        trades = run_backtest(frame, spec, ON)["trades"]
        assert len(trades) == int(taken), f"event{offset:+d}: {len(trades)} trades"
        if taken:
            assert trades.iloc[0]["entry_signal_ts"] == EX_AT + pd.Timedelta(hours=1)
            assert trades.iloc[0]["side"] == "short"
    frame, spec, _ = ex_case()
    bought = run_backtest(frame, spec, OFF)["trades"]
    assert bought.iloc[0]["side"] == "long" and bought.iloc[0]["entry_signal_ts"] == EX_AT
    valid = compute_signals(frame, spec, ON)["valid"]
    assert valid[299] and not valid[300], "blocked from the 08:45 open, not the evening before"


def test_a_reserved_date_may_pay_nothing():
    """a listed date with no dividend leaves the statistics alone and blocks until the window has turned over"""
    for settled in ([("2026-01-06 09:00:00", -0.0007)], [("2026-01-06 10:00:00", 0.0)]):
        frame, spec, ex = ex_case(settled, rate=0.0)
        sig, old = compute_signals(frame, spec, ON), compute_signals(frame, spec, OFF)
        assert sig["ex_dividends"][0].rate is None
        assert np.array_equal(sig["mean"], old["mean"], equal_nan=True)
        assert not sig["valid"][300 : ex + 99].any() and sig["valid"][ex + 99 :].all()
        assert np.array_equal(sig["valid"][:300], old["valid"][:300])
    # one alone, past what an ordinary funding can be, is the dividend
    frame, spec, _ = ex_case([("2026-01-06 09:00:01", -0.09)])
    assert compute_signals(frame, spec, ON)["ex_dividends"][0].rate == -0.09
    # and one of two is, however small
    frame, spec, _ = ex_case([("2026-01-06 09:00:00", 0.0001), ("2026-01-06 09:00:01", -0.004)], rate=-0.004)
    assert compute_signals(frame, spec, ON)["ex_dividends"][0].rate == -0.004


def test_the_dividend_is_charged_on_the_price_it_came_off():
    """short across an ex-dividend, the funding takes back what the drop gave, to the cent"""
    frame, spec, ex = ex_case([("2026-01-06 09:00:01", -0.09)], tail={k: 5.0 for k in range(-20, 0)})
    before = float(frame["overseas_close"][ex - 1])
    # a fill at the next open books the settlement, one second into the event's
    # minute, on the bar after it; a fill at a close, on that minute's own bar
    shared = Prepared(frame, spec)
    for fill_at, booked in (("next_open", ex + 1), ("signal", ex)):
        for accounting in ("notional", "accounts"):
            held = Params(100, 2.0, 60.0, funding=True, fill_at=fill_at, fx_accounting=accounting)  # an exit no z reaches
            run = run_backtest(frame, spec, held)
            audit_trades(frame, spec, run["trades"], fill_at=fill_at)
            assert_same_run(run, run_backtest(frame, spec, held, shared), f"{fill_at} through a shared Prepared")
            t = run["trades"].iloc[0]
            assert t["side"] == "short" and t["entry_ts"] < EX_AT < t["exit_ts"]
            assert abs(t["funding_twd"] - 0.09 * before * t["qty"]) < 1e-6
            equity = run["equity"]["equity"].to_numpy()
            assert abs(equity[-1] - spec.capital_twd - run["trades"]["net_pnl"].sum()) < 1e-6
        funding = load_funding(spec, pd.DatetimeIndex(frame["timestamp"]), fill_at)
        assert funding["dividend_mark"][booked] == ex - 1 and funding["rate"][booked] == 0.0
        assert funding["count"][booked] == 1
    # the audit reads the dividend for itself
    try:
        audit_trades(frame, spec, run["trades"].assign(funding_twd=t["funding_twd"] * 0.91), fill_at="signal")
    except RuntimeError as exc:
        assert "funding_twd" in str(exc)
    else:
        raise AssertionError("the audit must refuse a dividend charged on the price after it")


def test_ex_dividend_refusals():
    """a rule that cannot be right is refused by name: no funding, no list, a dividend nobody listed"""
    frame, spec, _ = ex_case()
    refused("needs funding", frame, spec, replace(ON, funding=False))
    refused("finite and >= 0", frame, spec, replace(ON, ex_settle_minutes=-1.0))
    refused("somebody else's", frame.assign(stat_mean=0.0, stat_std=1.0), spec, replace(ON, stats_source="frame"))
    refused("lists no ex-dividend", frame, replace(spec, ex_events=()), ON)
    refused("Unknown fill_at", frame, spec, replace(ON, fill_at="x"))
    frame, unlisted, _ = ex_case(events=("2026-01-07 09:00",))
    refused("ex_events does not list", frame, unlisted, ON)
    refused("ex_events does not list", frame, unlisted, OFF)  # charging funding is enough to meet it
    frame, uncovered, _ = ex_case([])
    refused("before the ex-dividend listed", frame, uncovered, ON)


def test_no_event_no_change():
    """over bars that hold no event the rule is the engine without it, and so is the list"""
    frame, spec, ex = ex_case(tail={-120: 5.0, -60: -5.0})
    frame = frame.iloc[: ex - 5].reset_index(drop=True)
    off, on = run_backtest(frame, spec, OFF), run_backtest(frame, spec, ON)
    assert len(off["trades"]) >= 1 and on["summary"]["ex_dividends"] == []
    assert off["trades"].equals(on["trades"]) and off["equity"].equals(on["equity"])
    plain = run_backtest(frame, replace(spec, ex_events=(), ordinary_funding_cap=None), OFF)
    assert_same_run(plain, off, "the list alone")


def test_fill_at_signal_is_the_signal_bars_close():
    """fill_at=signal takes the signal bar's own close and book on both legs, by hand; the audit knows which run it was"""
    spec = synthetic_spec()
    s = base_spread(60)
    s[30], s[40] = 3.0, -3.0
    n = len(s)
    # the opens are nonsense: a fill that reads one shows
    frame = synthetic_frame(s, minutes("2026-01-05 22:30", n)).assign(
        tw_open=7.0, overseas_open=7.0, fx_open=7.0,
        disp_sell=0.003 + np.arange(n) * 1e-5, disp_buy=0.011 + np.arange(n) * 1e-5,
    )
    params = Params(10, 2.0, 0.0, book_cost="frame", fill_at="signal")
    result = run_backtest(frame, spec, params)
    trades = result["trades"]
    audit_trades(frame, spec, trades, book_cost="frame", fill_at="signal")
    t = trades.iloc[0]
    assert t["side"] == "short" and t["exit_reason"] == "signal" and t["exit_ts"] > t["entry_ts"]
    assert t["entry_ts"] == t["entry_signal_ts"] and t["exit_ts"] == t["exit_signal_ts"]
    later = run_backtest(frame, spec, replace(params, fill_at="next_open"))["trades"]
    assert t["entry_signal_ts"] == later.iloc[0]["entry_signal_ts"], "when it fills is not what it decides"
    a, b = (frame.index[frame["timestamp"] == t[k]][0] for k in ("entry_ts", "exit_ts"))
    for i, side, width, notional in (
        (a, "entry", frame["disp_sell"][a], t["entry_notional"]),
        (b, "exit", frame["disp_buy"][b], t["contracts"] * spec.multiplier * frame["tw_close"][b]),
    ):
        assert t[f"tw_{side}"] == frame["tw_close"][i] and t[f"os_{side}"] == frame["overseas_close"][i]
        assert t[f"tw_{side}_basis"] == "close"
        assert abs(t[f"{side}_cost_crossing"] - notional * width / 100) < 1e-9
    equity = result["equity"]["equity"].to_numpy()
    assert abs(equity[-1] - spec.capital_twd - trades["net_pnl"].sum()) < 1e-6
    assert result["summary"]["params"]["fill_at"] == "signal"
    minute = pd.Timedelta(minutes=1)
    for wrong, fill_at in (
        (trades, "next_open"), (later, "signal"),
        # nor does the right price excuse the wrong bar
        (trades.assign(entry_signal_ts=trades["entry_signal_ts"] - minute), "signal"),
        (trades.assign(exit_signal_ts=trades["exit_signal_ts"] - minute), "signal"),
    ):
        try:
            audit_trades(frame, spec, wrong, book_cost="frame", fill_at=fill_at)
        except RuntimeError:
            continue
        raise AssertionError(f"the audit must refuse the other kind of fill as {fill_at}")


def test_fill_at_signal_respects_the_session():
    """fill_at=signal sends no order on a bar that may not open one, and drops it rather than keeping it"""
    # Friday's night session before a weekend is close-only, and nothing fills
    # on the 05:00 row: a signal on either opens nothing, then or later
    stamps = minutes("2026-01-09 08:45", 301).append(minutes("2026-01-09 17:25", 696)).append(minutes("2026-01-12 08:45", 301))
    for at, taken in ((200, True), (300, False), (600, False), (1150, True)):
        s = base_spread(len(stamps))
        s[at] += 5.0
        spec = synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
        frame = synthetic_frame(s, stamps)
        trades = run_backtest(frame, spec, Params(100, 2.0, 0.0, fill_at="signal"))["trades"]
        audit_trades(frame, spec, trades, fill_at="signal")
        opened = list(trades["entry_ts"]) if len(trades) else []
        assert opened == ([stamps[at]] if taken else []), f"bar {at}: opened {opened}"
    # nor on the bars' last one, which would close at the price it opened at
    s = base_spread(201)
    s[200] += 5.0
    spec = synthetic_spec(session_model="taifex_grid", weekend_force_close=True)
    for end, trades in ((201, 0), (202, 1)):
        frame = synthetic_frame(np.append(s, 0.1)[:end], stamps[:end])
        assert len(run_backtest(frame, spec, Params(100, 2.0, 0.0, fill_at="signal"))["trades"]) == trades


def test_skipping_changes_nothing_with_a_dividend():
    """stepping on the bars that can matter equals every bar, with a dividend on the tape and fills at the signal"""
    traded = paid = 0
    for seed in range(2000, 2040):
        frame, spec, params = random_case(seed)
        index = pd.DatetimeIndex(frame["timestamp"])
        params = replace(params, fill_at=("signal", "next_open")[seed % 2])
        plain = run_backtest(frame, spec, params)["trades"]
        if plain.empty:
            continue
        at = index[index.get_loc(plain["entry_ts"].iloc[len(plain) // 2]) + 1]  # a position is open across it
        stamps = pd.DatetimeIndex([index[0], at + pd.Timedelta(seconds=1), index[-1]])
        spec = replace(
            spec, funding_bars=synthetic_funding(stamps, [0.0001, -0.05, 0.0002]),
            ex_events=(f"{at:%Y-%m-%d %H:%M}",), ordinary_funding_cap=0.02,
        )
        params = replace(params, funding=True)
        if params.stats_source == "rolling" and seed % 4 < 2:
            params = replace(params, ex_settle_minutes=5.0)
        fast = run_backtest(frame, spec, params)
        assert_same_run(fast, run_backtest(frame, spec, params, every_bar=True), f"tape {seed}")
        audit_trades(
            frame, spec, fast["trades"], displacement_scale=params.displacement_scale,
            book_cost=params.book_cost, fill_at=params.fill_at,
        )
        traded += len(fast["trades"])
        if len(fast["trades"]):
            paid += int((fast["trades"]["funding_twd"].abs() > 1000).sum())
    assert traded > 80 and paid >= 5, f"the tapes barely trade ({traded}) or hold a dividend ({paid}): this proves nothing"
