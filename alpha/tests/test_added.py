"""What a new idea adds: a copy adds nothing, an own gain is seen."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.ideas.added import left_over

DAYS = pd.bdate_range("2017-01-02", periods=2500)


def held(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (len(DAYS), 2)), DAYS, columns=["a", "b"])


@pytest.mark.parametrize("size", [1.0, 0.5, -1.0])
def test_a_copy_of_any_size_leaves_nothing(size):
    old = held()
    found = left_over(size * old["a"], old, 252, "x")
    assert found["explained"] == pytest.approx(1)
    assert found["slopes"] == pytest.approx({"a": size, "b": 0}, abs=1e-9)
    assert found["left"] == pytest.approx(0, abs=1e-9)
    assert found["range"] == pytest.approx((0, 0), abs=1e-9)


def test_a_mix_of_the_old_ideas_leaves_nothing_too():
    old = held()
    assert left_over(old.mean(axis=1), old, 252, "x")["left"] == pytest.approx(0, abs=1e-9)


def test_an_own_gain_is_seen_and_luck_is_not():
    old, rng = held(), np.random.default_rng(5)
    own = pd.Series(rng.normal(0.0, 0.01, len(DAYS)), DAYS)
    own += 0.001 - own.mean()
    gain = left_over(0.5 * old["a"] + own, old, 252, "x")
    assert gain["left"] == pytest.approx(0.252, abs=0.02)
    assert gain["range"][0] > 0
    luck = left_over(0.5 * old["a"] + own - 0.001, old, 252, "x")
    assert luck["range"][0] < 0 < luck["range"][1]
    assert 0.1 < luck["explained"] < 0.3


def test_two_old_ideas_that_are_the_same_break_nothing():
    old = held().assign(c=lambda t: t["a"])
    found = left_over(old["a"], old, 252, "x")
    assert found["slopes"]["a"] == pytest.approx(0.5)
    assert found["explained"] == pytest.approx(1)


def test_too_few_days_or_no_move_gives_no_answer():
    old = held()
    assert left_over(old["a"][:59], old[:59], 252, "x") is None
    assert left_over(old["a"] * 0, old, 252, "x") is None
