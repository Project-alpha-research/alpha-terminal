"""The paired range of a Sharpe difference on planted series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.paired import sharpe_difference

DAY = 86400


def series(values: np.ndarray, start: int = 0) -> pd.Series:
    return pd.Series(values, index=(np.arange(len(values)) + start) * DAY)


@pytest.fixture
def base() -> np.ndarray:
    return np.random.default_rng(5).normal(0.0003, 0.01, 2000)


def test_two_equal_runs_have_no_difference(base: np.ndarray) -> None:
    found = sharpe_difference(series(base), series(base), 252, "1|1")
    assert found is not None
    assert (found["difference"], found["low"], found["high"]) == (0.0, 0.0, 0.0)


def test_a_small_steady_gain_on_the_same_days_is_seen(base: np.ndarray) -> None:
    found = sharpe_difference(series(base), series(base + 0.0003), 252, "1|2")
    assert found is not None
    assert found["difference"] == pytest.approx(0.0003 / base.std(ddof=1) * 252**0.5)
    assert 0 < found["low"] < found["difference"] < found["high"]


def test_two_unrelated_runs_cannot_be_told_apart(base: np.ndarray) -> None:
    other = np.random.default_rng(6).normal(0.0003, 0.01, 2000)
    found = sharpe_difference(series(base), series(other), 252, "1|3")
    assert found is not None
    assert found["low"] < 0 < found["high"]
    assert found == sharpe_difference(series(base), series(other), 252, "1|3")


def test_only_common_days_count(base: np.ndarray) -> None:
    found = sharpe_difference(series(base), series(base[:500], start=1900), 252, "1|4")
    assert found is not None
    assert found["bars"] == 100
    assert sharpe_difference(series(base), series(base, start=1950), 252, "1|5") is None
    assert sharpe_difference(series(base), series(np.zeros(2000)), 252, "1|6") is None
