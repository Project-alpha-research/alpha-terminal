"""Two made-up markets: a planted lead is found, a later close makes none, a ratio comes back."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.research.pair import (
    came_back,
    came_back_by_chance,
    common,
    leads,
    ranks,
)

DAYS = pd.date_range("2015-01-01", periods=2500)


def bars(opened: np.ndarray, close: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"open": opened, "close": close}, index=DAYS)


def one_day_lead(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The second market follows 0.15 of the first one's move on the next day."""
    rng, made = np.random.default_rng(seed), []
    first, second = rng.normal(0, 0.01, (2, len(DAYS)))
    second[1:] += 0.15 * first[:-1]
    for moves in (first, second):
        close = 100 * np.exp(np.cumsum(moves))
        made.append(bars(np.r_[100, close[:-1]], close))
    return made[0], made[1]


def coin_and_stock(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both follow the same news at once, but the stock's last trade is hours before the coin's."""
    rng = np.random.default_rng(seed)
    early, late = rng.normal(0, 0.01, len(DAYS)), rng.normal(0, 0.007, len(DAYS))
    news, own = np.cumsum(early + late), np.cumsum(rng.normal(0, 0.005, (2, len(DAYS))), axis=1)
    coin, stock = np.exp(news + own[0]), np.exp(news - late + own[1])
    return bars(np.r_[1, coin[:-1]], coin), bars(np.r_[1, np.exp(news + own[1])[:-1]], stock)


def pulled(seed: int) -> pd.Series:
    keep, made = 0.5 ** (1 / 20), [0.0]
    for shock in np.random.default_rng(seed).normal(0, 0.01, len(DAYS) - 1):
        made.append(keep * made[-1] + shock)
    return pd.Series(made, index=DAYS)


def test_a_planted_one_day_lead_is_found_in_its_direction():
    for seed in range(10):
        first, second = one_day_lead(seed)
        found = leads(first, second, "a")
        assert (found["strongest"], found["lag"]) == ("first", 1)
        assert found["rare"] < 0.05
        turned = leads(second, first, "a")
        assert (turned["strongest"], turned["lag"]) == ("second", 1)


def test_a_later_close_makes_no_lead():
    coin, stock = coin_and_stock(1)
    moves = [frame["close"].pct_change() for frame in (coin, stock)]
    assert moves[0].shift(1).corr(moves[1]) > 0.2  # what close beside close would show
    rare = [leads(*coin_and_stock(seed), str(seed))["rare"] for seed in range(20)]
    assert sum(value <= 0.05 for value in rare) <= 3


def test_a_ratio_with_a_pull_comes_back_more_often_than_chance():
    for seed in range(5):
        chance = came_back_by_chance(pulled(seed), "a")
        assert came_back(pulled(seed))["back"] > chance["high"]


def test_an_extreme_by_hand():
    level = pd.Series(np.r_[np.zeros(300), np.ones(10), np.zeros(80)])
    assert ranks(level).iloc[300] == 1.0
    assert ranks(level).iloc[299] == pytest.approx(0.5, abs=0.01)
    # ten days at the top are one extreme; the middle of its 252 days is 0, reached on day 310
    assert came_back(level) == {"extremes": 1, "too_new": 0, "back": 1.0}
    assert came_back(level[:350]) == {"extremes": 0, "too_new": 1, "back": None}
    stays = pd.Series(np.r_[np.zeros(300), np.linspace(1, 2, 90)])
    assert came_back(stays)["back"] == 0.0


def test_the_ratio_turned_round_has_the_same_extremes():
    for seed in range(5):
        assert came_back(-pulled(seed)) == came_back(pulled(seed))


def test_a_price_that_stands_still_has_no_link():
    first, _ = one_day_lead(1)
    still = bars(np.full(len(DAYS), 5.0), np.full(len(DAYS), 5.0))
    found = leads(first, still, "a")
    assert np.isnan([*found["first_leads"].values(), *found["second_leads"].values()]).all()
    assert (found["strongest"], found["lag"], found["link"], found["rare"]) == (None,) * 4


def test_later_days_change_no_rank():
    level = pulled(3)
    whole = ranks(level)
    later = level.copy()
    later.iloc[1000:] = 9.0
    pd.testing.assert_series_equal(ranks(later).iloc[:1000], whole.iloc[:1000])


def test_only_days_with_usable_bars_of_both_count():
    first, second = one_day_lead(1)
    first.iloc[5, 0] = np.nan
    second = second.drop(DAYS[7])
    kept = common(first, second)
    assert [len(frame) for frame in kept] == [2498, 2498]
    assert kept[0].index.equals(kept[1].index)
    assert kept[0]["close"].iloc[5] == pytest.approx(first["close"].iloc[6])
