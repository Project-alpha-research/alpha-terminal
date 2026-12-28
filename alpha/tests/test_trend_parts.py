"""The parts of the trend forecast add up to it, and twins count as one."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.home.trend import SPEEDS, WARMUP_BARS, combined_forecast
from alpha_terminal.home.trend_parts import multiplier, parts, separate


def walk(seed: int, bars: int = 1500) -> pd.Series:
    moves = np.random.default_rng(seed).normal(0.0003, 0.01, bars)
    return pd.Series(100 * np.exp(np.cumsum(moves)), pd.bdate_range("2018-01-01", periods=bars))


def test_two_equal_parts_give_the_forecast_of_one():
    twins, apart = np.ones((2, 2)), np.eye(2)
    half = np.array([0.5, 0.5])
    assert multiplier(twins, half) == 1.0
    assert separate(twins) == 1.0
    assert multiplier(apart, half) == pytest.approx(np.sqrt(2))
    assert separate(apart) == 2.0
    # forecasts of 8 and 8 stay 8 when the second is a copy of the first
    assert multiplier(twins, half) * half @ np.array([8.0, 8.0]) == 8.0
    against = np.array([[1.0, -0.5], [-0.5, 1.0]])  # counted as 0, so risk is not raised for it
    assert multiplier(against, half) == pytest.approx(np.sqrt(2))
    assert multiplier(np.eye(16), np.full(16, 1 / 16)) == 2.5


def test_the_parts_add_up_to_the_number_on_home():
    for seed in range(5):
        close = walk(seed)
        found = parts(close)
        assert found.table["adds"].sum() == pytest.approx(found.forecast)
        assert found.forecast == combined_forecast(close).iloc[-1]
        assert list(found.table.index) == [f"{fast}/{slow}" for fast, slow in SPEEDS]
        cut = found.table["before_cap"].clip(-20, 20)
        assert np.allclose(cut, found.table["forecast"])


def test_six_speeds_on_one_price_are_far_fewer_than_six_signals():
    for seed in range(5):
        found = parts(walk(seed))
        assert 1.2 < found.separate < 3.5
        assert 1.0 < found.estimated < 1.6


def test_the_answer_for_a_day_does_not_need_a_later_day():
    close = walk(1)
    early = parts(close[:900])
    later = close.copy()
    later.iloc[900:] *= 3
    again = parts(later[:900])
    pd.testing.assert_frame_equal(early.table, again.table)
    assert (early.estimated, early.separate) == (again.estimated, again.separate)
    assert early.forecast == combined_forecast(later).iloc[899]


def test_too_few_bars_give_no_parts():
    assert parts(walk(1)[: WARMUP_BARS - 1]) is None
    assert parts(walk(1)[:WARMUP_BARS]).separate == 1.0
