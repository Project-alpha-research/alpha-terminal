"""Correlations on calm and falling days: planted ones are found, and only past closes decide."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.research.market_links import common_returns, compare, falls, middle, weather

DAYS = pd.bdate_range("2020-01-01", periods=1500)


def moves(seed: int, near: tuple[float, float], down: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shared, own = rng.normal(size=len(DAYS)), rng.normal(size=(len(DAYS), 3))
    part = np.where(down, near[1], near[0])[:, None]
    return pd.DataFrame(np.sqrt(part) * shared[:, None] + np.sqrt(1 - part) * own, index=DAYS)


def test_a_fall_counts_from_the_day_after():
    close = pd.Series([100, 95, 90, 91, 90.1, 89], index=DAYS[:6], dtype=float)
    assert weather(close, DAYS[:7]).tolist() == [None, False, False, True, False, False, True]
    # a Saturday reads Friday's close
    assert weather(close, pd.DatetimeIndex(["2020-01-04"])).tolist() == [True]


def test_a_later_close_changes_no_earlier_day():
    close = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 1500))), DAYS)
    whole = weather(close, DAYS)
    for cut in (100, 700, 1499):
        later = close.copy()
        later.iloc[cut:] = 1.0
        assert weather(later, DAYS)[: cut + 1].tolist() == whole[: cut + 1].tolist()


def test_a_planted_change_is_seen_and_a_steady_one_is_not():
    down = np.arange(len(DAYS)) % 500 < 150
    fell = pd.Series(down, index=DAYS, dtype=object)
    outside = 0
    for seed in range(1, 11):
        found = compare(moves(seed, (0.1, 0.6), down), fell, "a")
        assert middle(found["calm"]) == pytest.approx(0.1, abs=0.08)
        assert middle(found["falling"]) == pytest.approx(0.6, abs=0.08)
        assert found["range"][0] > 0.3
        steady = compare(moves(seed, (0.4, 0.4), down), fell, "a")
        outside += int(not steady["range"][0] < 0 < steady["range"][1])
        assert (steady["calm_days"], steady["falling_days"], steady["falls"]) == (1050, 450, 3)
    assert outside <= 1  # a 95% range misses about 1 in 20


def test_falling_days_close_together_are_one_fall():
    down = np.zeros(200, dtype=bool)
    assert falls(down) == 0
    down[[10, 11, 32, 120]] = True  # 20 calm days between 11 and 32, 87 before 120
    assert falls(down) == 2
    down[33] = down[54] = down[76] = True  # 20 calm days before 54, 21 before 76
    assert falls(down) == 3


def test_a_weekend_goes_into_the_next_common_day():
    coin = pd.Series([100, 110, 121, 133.1], pd.date_range("2024-01-05", periods=4))
    stock = pd.Series([50.0, 55.0], pd.DatetimeIndex(["2024-01-05", "2024-01-08"]))
    table = common_returns({"BTC/USD": coin, "SPY": stock})
    assert table.index.tolist() == [pd.Timestamp("2024-01-08")]
    assert table.iloc[0].tolist() == pytest.approx([0.331, 0.10])


def test_few_falling_days_give_the_numbers_without_a_range():
    down = np.arange(len(DAYS)) < 40
    found = compare(moves(1, (0.1, 0.6), down), pd.Series(down, DAYS, dtype=object), "a")
    assert found["falling_days"] == 40
    assert found["range"] is None
    none = compare(moves(1, (0.1, 0.6), down), pd.Series(False, DAYS, dtype=object), "a")
    assert none["falling"] is None
