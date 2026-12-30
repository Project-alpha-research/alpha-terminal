"""The fifteen small charts: the table on made-up markets, worked out by hand."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.daily_scan import READINGS
from alpha_terminal.home.small_charts import (
    DAYS_BACK,
    MARKETS,
    TABLE_NAME,
    chosen_markets,
    small_chart_tables,
)
from alpha_terminal.markets.bars import Panel, build_panel, clean_daily_bars
from alpha_terminal.markets.universe import Market, default_markets


def days(count: int, end: str = "2026-12-04") -> pd.DatetimeIndex:
    return pd.bdate_range(end=end, periods=count)


def panel_of(closes: dict[str, pd.Series]) -> Panel:
    close = pd.DataFrame(closes)
    return Panel(close, close, close, close, classes={s: "etf" for s in closes})


def straight(first: float, last: float, count: int = 61) -> pd.Series:
    return pd.Series(np.linspace(first, last, count), index=days(count))


def table_of(closes: dict[str, pd.Series]) -> pd.DataFrame:
    return small_chart_tables(panel_of(closes), {})[TABLE_NAME]


def test_the_change_since_the_day_sixty_trading_days_ago() -> None:
    table = table_of({"SPY": straight(100, 110), "QQQ": straight(50, 45)})
    assert len(table) == DAYS_BACK + 1 == 61
    assert table.iloc[0].tolist() == [0.0, 0.0]
    assert table.iloc[-1].tolist() == pytest.approx([10.0, -10.0])
    assert table.iloc[30].tolist() == pytest.approx([5.0, -5.0])


def test_only_the_last_sixty_one_days_of_spy_are_in() -> None:
    long = straight(1, 300, 300)
    # A coin has weekend bars; the days of the table stay those of SPY.
    calendar = pd.date_range(long.index[0], long.index[-1])
    coin = pd.Series(100.0 + np.arange(len(calendar)), index=calendar)
    table = table_of({"BTC/USD": coin, "SPY": long})
    assert table.index.equals(long.index[-61:])
    assert table.columns.tolist() == ["SPY", "BTC/USD"]
    expected = 100 * (coin[long.index[-61:]] / coin[long.index[-61]] - 1)
    assert table["BTC/USD"].tolist() == pytest.approx(expected.tolist())


def test_without_spy_the_days_are_those_of_the_first_market_there() -> None:
    iwm, extra = straight(10, 20, 80), straight(5, 6, 200)
    table = table_of({"AAPL": extra, "IWM": iwm})
    # AAPL stands in SPY's place, so it is the first market of the table.
    assert table.columns.tolist() == ["AAPL", "IWM"]
    assert table.index.equals(extra.index[-61:])


def test_a_later_bar_changes_an_earlier_row_only_through_its_new_first_day() -> None:
    rng = np.random.default_rng(5)
    walk = pd.Series(100 * np.exp(rng.normal(0, 0.02, 100).cumsum()), index=days(100))
    before, after = table_of({"SPY": walk.iloc[:99]}), table_of({"SPY": walk})
    shared = before.index.intersection(after.index)
    assert len(shared) == 60
    first = before.index[0]
    again = 100 * ((1 + after["SPY"] / 100) * walk[after.index[0]] / walk[first] - 1)
    assert again[shared].tolist() == pytest.approx(before["SPY"][shared].tolist())


def test_the_bar_still_forming_is_not_in() -> None:
    index = pd.bdate_range(end="2026-12-08", periods=320)
    raw = pd.DataFrame({f: 100.0 for f in ("open", "high", "low", "close", "volume")}, index=index)
    raw.iloc[-1] = 500.0
    now = datetime(2026, 12, 8, 15, tzinfo=UTC)
    panel = build_panel({Market("SPY", "etf"): clean_daily_bars(raw, "etf", now)})
    table = small_chart_tables(panel, {})[TABLE_NAME]
    assert table.index[-1] == pd.Timestamp("2026-12-07")
    assert (table["SPY"] == 0).all()


def test_fifteen_markets_in_one_order_and_the_first_other_one_for_one_that_is_missing() -> None:
    known = [market.symbol for market in default_markets()]
    assert len(MARKETS) == 15
    assert set(MARKETS) <= set(known)
    assert chosen_markets(known) == list(MARKETS)
    assert chosen_markets(known[::-1]) == list(MARKETS)
    others = [symbol for symbol in known if symbol not in MARKETS]
    without = [symbol for symbol in known if symbol != "XLE"]
    expected = [others[0] if symbol == "XLE" else symbol for symbol in MARKETS]
    assert chosen_markets(without) == expected
    # Two are missing: the first two others, each once. No others left: the places stay empty.
    two = [symbol for symbol in without if symbol != "SPY"]
    assert [s for s in chosen_markets(two) if s not in MARKETS] == others[:2]
    assert chosen_markets(["GLD", "AAA"]) == ["AAA", "GLD"]


def test_a_market_without_a_bar_keeps_its_close_for_four_rows() -> None:
    gaps = straight(100, 160)
    gaps.iloc[20:27] = float("nan")
    table = table_of({"SPY": straight(1, 2), "QQQ": gaps.reindex(days(61))})
    assert "QQQ" not in table  # 54 bars are fewer than 61
    longer = straight(100, 199, 100)
    longer.iloc[60:67] = float("nan")
    held = table_of({"SPY": straight(1, 2, 100), "QQQ": longer})["QQQ"]
    base = longer.iloc[39]
    assert held.iloc[20] == pytest.approx(100 * (longer.iloc[59] / base - 1))
    assert held.iloc[21:25].tolist() == pytest.approx([held.iloc[20]] * 4)
    assert held.iloc[25:28].isna().all()
    assert held.iloc[28] == pytest.approx(100 * (longer.iloc[67] / base - 1))


def test_too_little_history_gives_no_table() -> None:
    assert small_chart_tables(panel_of({"SPY": straight(1, 2, 60)}), {}) == {}
    assert small_chart_tables(panel_of({}), {}) == {}


def test_the_scan_makes_the_table_before_the_things() -> None:
    assert READINGS.index(small_chart_tables) == len(READINGS) - 2
