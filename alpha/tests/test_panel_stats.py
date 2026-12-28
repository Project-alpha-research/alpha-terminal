"""The pure maths of the panel reading, on literal frames.

Expected values are literals worked out by hand from the order's cases.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.research import panel_stats


def test_01_the_forward_return_is_bought_and_sold_at_later_opens() -> None:
    opens = pd.DataFrame({"A": [100.0, 102, 104, 106, 108, 110, 112]})
    first = panel_stats.forward_returns(opens, 2)["A"]
    expected = [0.0392157, 0.0384615, 0.0377358, 0.0370370]
    assert first.iloc[:4].tolist() == pytest.approx(expected, abs=1e-7)
    assert first.iloc[4:].isna().all()
    late = opens.copy()
    late.iloc[[5, 6], 0] = 999.0
    changed = panel_stats.forward_returns(late, 2)["A"]
    assert changed.iloc[:2].tolist() == first.iloc[:2].tolist()
    assert changed.iloc[2] != first.iloc[2]
    zero = opens.copy()
    zero.iloc[2, 0] = 0.0
    holed = panel_stats.forward_returns(zero, 2)["A"]
    assert math.isnan(holed.iloc[1])
    assert holed.iloc[0] == first.iloc[0]


def test_02_rebalance_rows_are_every_horizon_days() -> None:
    factor = pd.DataFrame(np.ones((12, 25)))
    factor.iloc[:3] = np.nan
    assert panel_stats.rebalance_rows(factor, 2) == [3, 5, 7]


def test_03_no_row_with_enough_markets_gives_none() -> None:
    few = pd.DataFrame(np.ones((12, 25)))
    few.iloc[:, 19:] = np.nan
    assert panel_stats.rebalance_rows(few, 2) == []
    assert panel_stats.rebalance_rows(pd.DataFrame(np.full((12, 25), np.nan)), 2) == []


def costed(top: list[float], every: list[float]) -> pd.DataFrame:
    table = pd.DataFrame({"top": top, "all": every})
    return panel_stats.with_costs(
        table.assign(ic=0.0, mid=0.0, bottom=0.0, turnover=0.0, n=20), 0.10
    )


def test_a_year_is_compounded_and_not_added_up() -> None:
    found = panel_stats.summarise(costed([0.10, -0.10], [0.10, 0.10]), 2)
    assert found["top_year"] == pytest.approx(-1.0)  # 1.1 * 0.9 = 0.99
    assert found["all_year"] == pytest.approx(21.0)  # 1.1 * 1.1 = 1.21
    assert found["spread_year"] == pytest.approx(-22.0)
    longer = panel_stats.summarise(costed([0.10, -0.10] * 2, [0.0] * 4), 2)
    assert longer["top_year"] == pytest.approx(-1.0)  # the same growth, over two years


def test_a_year_that_loses_everything_is_minus_100_percent() -> None:
    found = panel_stats.summarise(costed([-1.0, 0.5], [0.0, 0.0]), 2)
    assert (found["top_year"], found["spread_year"]) == (-100.0, -100.0)


def test_a_year_too_large_for_a_number_is_none_and_never_an_error() -> None:
    found = panel_stats.summarise(costed([9.0], [9.0]), 365.25)
    assert (found["top_year"], found["all_year"], found["spread_year"]) == (None, None, None)
    empty = panel_stats.summarise(costed([], []), 365.25)
    assert (empty["top_year"], empty["spread_year"]) == (0.0, 0.0)


def test_22_thirds_turnover_and_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(panel_stats, "MIN_MARKETS", 6)
    columns = list("ABCDEF")
    factor = pd.DataFrame([[6.0, 5, 4, 3, 2, 1], [6.0, 1, 5, 4, 3, 2], [1.0] * 6], columns=columns)
    factor.index = pd.date_range("2021-01-04", periods=3, freq="D")
    factor = pd.concat([factor, factor.iloc[[2]].set_axis([pd.Timestamp("2021-01-07")])])
    fwd = factor * 0 + 0.01
    table, skipped = panel_stats.period_table(factor, fwd, [0, 1])
    assert skipped == 0
    assert table["turnover"].tolist() == [1.0, 0.5]
    assert table["n"].tolist() == [6, 6]
    for column in ("top", "mid", "bottom", "all"):
        assert table[column].tolist() == pytest.approx([0.01, 0.01], abs=1e-12)
    costed = panel_stats.with_costs(table, 0.10)
    assert costed["top_net"].tolist() == pytest.approx([0.008, 0.009], abs=1e-12)
    assert costed["spread_net"].tolist() == pytest.approx([-0.002, -0.001], abs=1e-12)
    fwd.iloc[2] = [1.0, 2, 3, 4, 5, 6]
    constant, _ = panel_stats.period_table(factor, fwd, [2])
    assert constant["top"].iloc[0] == 5.5  # a tie is broken by column order
    assert constant["bottom"].iloc[0] == 1.5
