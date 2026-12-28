"""The bookkeeping that the library's scripts share. Expected values are worked out by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas import steps
from alpha_terminal.ideas.steps import closes_of, forecast_change, hold_after, in_out, step_trades
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.research.bars_store import BarsStoreError

DAY = 86_400


def bars(opens: list[float], first: str = "2020-01-01") -> pd.DataFrame:
    days = pd.date_range(first, periods=len(opens), freq="D")
    price = np.array(opens, dtype=float)
    frame = {name: price for name in ("open", "high", "low", "close")}
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **frame, "volume": 1.0})


def test_in_out_buys_and_sells_at_the_next_open() -> None:
    assert in_out([False, True, True, False, False, False]) == [{"entry_i": 2, "exit_i": 4}]
    assert in_out([True] * 4) == [{"entry_i": 1, "exit_i": 3}]
    # A signal on the last bar but one would enter on the last bar and has nowhere to leave.
    assert in_out([False, False, True, True]) == []


def test_a_step_has_the_size_of_its_own_entry() -> None:
    df = bars([100, 100, 100, 100, 200, 200, 200, 200])
    target = [0.5, 0.5, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0]
    got = step_trades(df, target, steps=2, commission_pct=0.0, capital=1000.0)
    # 500 of 1,000 at 100 is 5 shares. At 200 the account is 1,500 and half is 750, but only 500
    # is free: 2.5 shares. The newest step leaves first.
    assert got == [
        {"entry_i": 1, "exit_i": 7, "qty": 5.0},
        {"entry_i": 4, "exit_i": 6, "qty": 2.5},
    ]


def test_a_move_smaller_than_a_step_trades_nothing() -> None:
    df = bars([100.0] * 6)
    assert step_trades(df, [0.45] * 6, steps=2) == []
    held = step_trades(df, [0.5, 0.1, 0.1, 0.1, 0.1, 0.1], steps=2, commission_pct=0.0)
    assert held == [{"entry_i": 1, "exit_i": 5, "qty": 500.0}]
    assert step_trades(df, [np.nan] * 6) == []


def test_the_stop_never_falls() -> None:
    close = [10.0, 11.0, 12.0, 11.0, 13.0, 13.0]
    enter = [False, True, False, False, False, False]
    floor = [8.0, 9.0, 11.5, 9.0, 9.0, 9.0]
    assert hold_after(close, enter, floor).tolist() == [False, True, True, False, False, False]


def test_a_constant_forecast_has_no_change() -> None:
    change = forecast_change(pd.Series([7.0] * 30), 10)
    assert change[:10].isna().all()
    assert (change[10:] == 0).all()


def test_another_market_is_read_from_the_source_that_goes_back_as_far(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short, long = bars([1.0] * 5, "2020-01-01"), bars([2.0] * 4000, "2010-01-01")
    monkeypatch.setattr(steps, "stored_bars", lambda symbol: short)
    monkeypatch.setattr(steps, "load_long", lambda symbol: long)
    assert closes_of("BBB", bars([9.0] * 5, "2020-01-01")).tolist() == [1.0] * 5
    assert closes_of("BBB", bars([9.0] * 5, "2010-01-01")).tolist() == [2.0] * 5
    # The newest close is used for a week and then no more.
    late = closes_of("BBB", bars([9.0] * 15, "2020-01-03"))
    assert late[:10].tolist() == [1.0] * 10
    assert late[10:].isna().all()

    def none(symbol: str) -> pd.DataFrame:
        raise (BarsStoreError if none.first else LocalDataError)("no")

    none.first = True
    monkeypatch.setattr(steps, "stored_bars", none)
    assert closes_of("BBB", bars([9.0] * 5, "2010-01-01")).tolist() == [2.0] * 5
    monkeypatch.setattr(steps, "load_long", none)
    with pytest.raises(LocalDataError, match="also reads BBB"):
        closes_of("BBB", bars([9.0] * 5))


def test_a_daily_close_is_not_put_on_hourly_bars() -> None:
    hourly = bars([9.0] * 5).assign(ts=lambda df: df["ts"].iloc[0] + 3600 * np.arange(5))
    with pytest.raises(LocalDataError, match="needs daily bars"):
        closes_of("BBB", hourly)


def test_later_bars_move_no_earlier_step_and_the_engine_flags_nothing(
    walk400: pd.DataFrame,
) -> None:
    def script_trades(df: pd.DataFrame) -> list[dict]:
        return step_trades(df, (df["close"] / df["close"].rolling(50).mean() - 0.95) * 10)

    whole = script_trades(walk400)
    assert len(whole) > 20
    for cut in (120, 200, 333):
        part = script_trades(walk400.iloc[:cut].reset_index(drop=True))
        assert [t for t in part if t["exit_i"] < cut - 1] == [
            t for t in whole if t["exit_i"] < cut - 1
        ]
    script = (
        "from alpha_terminal.ideas.steps import step_trades\n"
        "ratio = df['close'] / df['close'].rolling(50).mean()\n"
        "trades = step_trades(df, (ratio - 0.95) * 10)\n"
    )
    stats = AlphaEngine().run(script, walk400, "AAA", "1d", {}).stats
    assert (stats["alphaLookaheadFlags"], stats["alphaLookaheadErrors"]) == (0, 0)
    assert stats["alphaGrossLeverageMax"] <= 1.02
