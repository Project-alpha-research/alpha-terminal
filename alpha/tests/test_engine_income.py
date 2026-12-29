"""Dividends and cash interest in the accounting: worked out by hand on flat bars of 100."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.accounting import account, account_readings
from alpha_terminal.engine.benchmarks import hold
from lse_terminal.backtest.contract import Trade


def flat(n: int = 5, **columns: object) -> pd.DataFrame:
    prices = dict.fromkeys(("open", "high", "low", "close"), 100.0)
    ts = 1577923200 + np.arange(n) * 86400
    return pd.DataFrame({"ts": ts, **prices, "volume": 1.0, **columns}, index=range(n))


def trade(entry: int, leave: int, direction: str = "long") -> Trade:
    made = Trade(
        entry_ts=entry,
        exit_ts=leave,
        direction=direction,
        entry_price=100.0,
        exit_price=100.0,
        qty=float("nan"),
        pnl=0.0,
        pnl_pct=0.0,
        bars_held=leave - entry,
    )
    made._entry_i, made._exit_i = entry, leave
    return made


DIVIDEND = [0.0, 0.0, 0.0, 1.0, 0.0]  # 1 dollar a share, ex-date on bar 3


@pytest.mark.parametrize(
    ("entry", "leave", "direction", "received"),
    [
        (1, 4, "long", 100.0),  # 100 shares held over the ex-date
        (1, 3, "long", 100.0),  # sold on the ex-date: the dividend stays
        (3, 4, "long", 0.0),  # bought on the ex-date: too late
        (1, 2, "long", 0.0),  # sold the day before
        (1, 4, "short", -100.0),  # a short pays it
    ],
)
def test_who_gets_the_dividend(entry: int, leave: int, direction: str, received: float) -> None:
    held = trade(entry, leave, direction)
    booked = account([held], flat(dividend=DIVIDEND), 10_000, 0.0)
    assert booked.dividends == received
    assert held.pnl == received
    after = 10_000 + received
    assert [e for _, e in booked.equity_curve] == [10_000, 10_000, 10_000, after, after]


def test_the_readings_name_both_incomes() -> None:
    booked = account([trade(1, 3)], flat(dividend=DIVIDEND, cash_rate=0.0), 10_000, 0.0)
    readings = account_readings(booked, 0)
    assert (readings["alphaDividends"], readings["alphaCashInterest"]) == (100.0, 0.0)


def test_the_next_trade_is_sized_with_the_dividend() -> None:
    second = trade(4, 5)
    account([trade(1, 3), second], flat(6, dividend=[*DIVIDEND, 0.0]), 10_000, 0.0)
    assert second.qty == 101.0


def test_idle_cash_earns_the_rate_of_the_last_close() -> None:
    booked = account([], flat(3, cash_rate=3.6), 10_000, 0.0)  # 3.6% / 360 = 1 dollar a day
    assert [e for _, e in booked.equity_curve] == pytest.approx([10_000, 10_001, 10_002.0001])
    weekend = flat(2, cash_rate=[3.6, 99.0])  # the new rate is not known yet: 3 days at 3.6%
    weekend["ts"] = [1577923200, 1577923200 + 3 * 86400]
    assert account([], weekend, 10_000, 0.0).final_equity == pytest.approx(10_003)
    assert account([], flat(2, cash_rate=np.nan), 10_000, 0.0).interest == 0.0


def test_invested_money_earns_no_interest() -> None:
    booked = account([trade(0, 4)], flat(cash_rate=3.6), 10_000, 0.0)
    assert booked.interest == 0.0


def test_holding_puts_back_every_dividend_after_its_first_bar() -> None:
    held = hold(flat(dividend=[5.0, 1.0, 0.0, 0.0, 2.0]), 10_000, 0.0)
    assert held.final_equity == pytest.approx(10_000 * 1.01 * 1.02)


def test_bars_without_the_columns_book_as_before() -> None:
    booked = account([trade(1, 4)], flat(), 10_000, 0.001)
    assert (booked.dividends, booked.interest) == (None, None)
    assert "alphaDividends" not in account_readings(booked, 0)
    assert booked.final_equity == pytest.approx(9_980.0)


def test_the_size_the_script_gave_is_kept_for_a_second_booking() -> None:
    free, fixed = trade(1, 3), trade(4, 5)
    fixed.qty = 7.0
    bars = flat(6, dividend=[*DIVIDEND, 0.0])
    account([free, fixed], bars, 10_000, 0.0)
    again = [copy.copy(t) for t in (free, fixed)]
    for t in again:
        t.qty = t._asked_qty
    booked = account(again, flat(6), 10_000, 0.0)
    assert [t.qty for t in again] == [100.0, 7.0]
    assert booked.final_equity == 10_000.0


def test_later_dividends_and_rates_move_nothing_earlier() -> None:
    first = account([trade(1, 4)], flat(dividend=DIVIDEND, cash_rate=3.6), 10_000, 0.0)
    changed = flat(dividend=[0.0, 0.0, 0.0, 9.0, 9.0], cash_rate=[3.6, 3.6, 50.0, 50.0, 50.0])
    second = account([trade(1, 4)], changed, 10_000, 0.0)
    assert first.equity_curve[:3] == second.equity_curve[:3]
