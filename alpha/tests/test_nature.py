"""The character of made-up markets: trending, snapping back, and neither."""

from __future__ import annotations

import numpy as np
import pytest
from alpha_terminal.research.nature import (
    STEPS,
    clustering,
    figures,
    half_life,
    lag_one,
    memory,
    pull,
    sentence,
    variance_ratios,
)

from alpha_patterns.cycles import variance_ratio

BARS = 2500


def trending(seed: int) -> np.ndarray:
    """Each day carries on 0.15 of the day before."""
    made = np.random.default_rng(seed).normal(0, 0.01, BARS)
    for i in range(1, BARS):
        made[i] += 0.15 * made[i - 1]
    return made


def snapping(seed: int, bars: int = 20) -> np.ndarray:
    """A level that loses half of its distance from the mean in `bars` bars."""
    shocks, keep = np.random.default_rng(seed).normal(0, 0.01, BARS), 0.5 ** (1 / bars)
    level = np.zeros(BARS + 1)
    for i in range(BARS):
        level[i + 1] = keep * level[i] + shocks[i]
    return np.diff(level)


def wild_and_calm(seed: int) -> np.ndarray:
    """No memory in direction, but wild days come together (GARCH 0.09, 0.89)."""
    rng, spread, made = np.random.default_rng(seed), 1e-4, np.zeros(BARS)
    for i in range(BARS):
        made[i] = np.sqrt(spread) * rng.normal()
        spread = 2e-6 + 0.09 * made[i] ** 2 + 0.89 * spread
    return made


def words(moves: np.ndarray, seed: int) -> str:
    return sentence(memory(moves, str(seed), draws=200)).split(".")[0]


def test_each_kind_of_market_gets_its_sentence_on_most_seeds():
    kinds = {
        "It tended to trend": trending,
        "It tended to snap back": snapping,
        "Cannot be told apart from random prices": wild_and_calm,
    }
    for expected, make in kinds.items():
        assert sum(words(make(seed), seed) == expected for seed in range(20)) >= 17


def test_the_variance_ratio_equals_the_carried_one():
    moves = trending(1)
    level = np.r_[0.0, np.cumsum(moves)]
    known = [variance_ratio(level, q=step).ratio for step in STEPS]
    assert variance_ratios(moves)[0] == pytest.approx(known)


def test_the_strength_puts_trending_first_and_snapping_last():
    made = [(trending, s) for s in range(10)] + [(snapping, s) for s in range(10, 20)]
    made += [(wild_and_calm, s) for s in range(20, 60)]
    strength = [memory(make(s), str(s), draws=500)["strength"] for make, s in made]
    order = np.argsort(strength).tolist()
    assert set(order[-10:]) == set(range(10))
    assert set(order[:10]) == set(range(10, 20))


def test_small_figures_by_hand():
    turn = np.array([1.0, -1.0, 1.0, -1.0])
    assert lag_one(turn)[0] == pytest.approx(-0.75)
    assert half_life(-0.5) == pytest.approx(1.0)
    assert half_life(0.01) is None
    assert half_life(pull(snapping(1))[0]) == pytest.approx(20, abs=5)


def test_wild_days_that_come_together_are_seen_and_steady_ones_are_not():
    found = figures(wild_and_calm(1), "a")["clustering"]
    assert found["value"] > found["high"]
    steady = figures(np.random.default_rng(2).normal(0, 0.01, BARS), "a")["clustering"]
    assert steady["low"] < steady["value"] < steady["high"]
    assert clustering(wild_and_calm(1))[0] == pytest.approx(found["value"])


def test_the_same_bars_give_the_same_figures():
    assert figures(trending(1), "a") == figures(trending(1), "a")
