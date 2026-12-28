"""The mixed account: weights by hand, costs by hand, and nothing from a later day."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.ideas.mix_book import WAYS, equal, even_risk, family, mix, weights_on

DAYS = pd.bdate_range("2020-01-01", periods=700)


def ideas(seed: int = 1, count: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    spread = 0.005 * np.arange(1, count + 1)
    return pd.DataFrame(rng.normal(0.0003, spread, (len(DAYS), count)), index=DAYS)


def test_weights_by_hand_without_correlation():
    cov = np.diag([0.04, 0.01, 0.01])
    assert np.allclose(WAYS["calm"](cov), [0.2, 0.4, 0.4])
    assert np.allclose(even_risk(cov), [0.2, 0.4, 0.4])
    assert np.allclose(family(cov), [1 / 9, 4 / 9, 4 / 9])


def test_two_alike_share_one_place():
    near = 1e-4 * np.array([[1, 0.9, 0], [0.9, 1, 0], [0, 0, 1.0]])
    assert np.allclose(equal(near), 1 / 3)
    for way in (even_risk, family):
        first, second, alone = way(near)
        assert first == pytest.approx(second)
        assert alone > first


@pytest.mark.parametrize("count", [1, 2, 5, 8])
def test_even_risk_gives_each_the_same_part_of_the_risk(count):
    rng = np.random.default_rng(count)
    cov = np.cov((rng.normal(size=(400, count)) @ rng.normal(size=(count, count))).T)
    cov = np.atleast_2d(cov)
    weight = even_risk(cov)
    part = weight * (cov @ weight)
    assert np.allclose(part / part.sum(), 1 / count, atol=1e-8)
    for way in WAYS:
        assert WAYS[way](cov).sum() == pytest.approx(1)
        assert (WAYS[way](cov) > 0).all()


def test_an_idea_that_did_not_move_gets_nothing_and_breaks_nothing():
    table = ideas().assign(still=0.0)
    assert weights_on(table, "even risk")[-1] == 0
    assert np.allclose(weights_on(table * 0, "family"), 0.25)
    assert np.allclose(weights_on(table, "equal"), 0.25)


@pytest.mark.parametrize("way", list(WAYS))
def test_one_idea_or_the_same_idea_twice_is_that_idea(way):
    one = ideas()[[0]]
    alone, twice = mix(one, way, 0.001), mix(pd.concat([one, one], axis=1), way, 0.001)
    assert np.allclose(alone.returns, one[0].reindex(alone.returns.index))
    assert np.allclose(twice.returns, alone.returns)
    assert twice.cost == pytest.approx(0, abs=1e-12)


def test_the_account_and_its_cost_by_hand():
    index = pd.bdate_range("2020-01-06", periods=60)
    index = index.append(pd.DatetimeIndex(["2020-04-01", "2020-05-01"]))
    table = pd.DataFrame({"a": 0.0, "b": 0.0}, index=index)
    table.loc["2020-04-01", "a"] = 0.10
    made = mix(table, "equal", 0.001)
    # half and half: +5%; then 0.55 and 0.50 of 1.05 go back to half, 0.0476 is moved
    assert made.returns.tolist() == pytest.approx([0.05, -0.001 * 2 * (0.55 / 1.05 - 0.5)])
    assert made.weights.shape == (2, 2)


@pytest.mark.parametrize("way", list(WAYS))
def test_later_days_change_no_earlier_weight_or_return(way):
    table = ideas()
    whole = mix(table, way, 0.001)
    for cut in (200, 431, 600):
        later = table.copy()
        later.iloc[cut:] *= -3
        again = mix(later, way, 0.001)
        day = DAYS[cut]
        pd.testing.assert_series_equal(again.returns[:day][:-1], whole.returns[:day][:-1])
        pd.testing.assert_frame_equal(again.weights[:day], whole.weights[:day])


def test_too_few_days_give_no_account():
    assert mix(ideas()[:60], "equal", 0.001) is None
