"""What the ranking models learn from (`workers/lab/rank_labels.py`): numpy only, so no lab."""

from __future__ import annotations

import importlib
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.lab import LAB_FOLDER
from alpha_terminal.rank_markets.reading import forward_returns


@pytest.fixture
def rank_labels(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(LAB_FOLDER)
    return importlib.import_module("rank_labels")


def test_the_label_is_the_outcome_as_a_z_score_within_the_day(rank_labels: ModuleType) -> None:
    steps = np.random.default_rng(3).normal(0, 0.01, (40, 6))
    opened = 100 * np.exp(np.cumsum(steps, axis=0))
    opened[7, 2] = np.nan
    want = pd.DataFrame(forward_returns(opened, 5))
    want = want.sub(want.mean(axis=1), axis=0).div(want.std(axis=1), axis=0)
    np.testing.assert_allclose(rank_labels.labels(opened, 5), want.to_numpy())


def test_each_market_learns_one_other_market_on_every_day(rank_labels: ModuleType) -> None:
    """The shared days of neighbouring labels stay, and nobody learns its own outcome."""
    label = np.arange(8.0) + 100 * np.arange(50)[:, None]  # the market is label % 100
    label[10:20, 3] = np.nan
    for ring in rank_labels.rings(8, 5, np.random.default_rng(1)):
        got = rank_labels.handed_on(label, ring)
        assert (np.isnan(got) == np.isnan(label)).all()
        np.testing.assert_array_equal(np.sort(got, axis=1), np.sort(label, axis=1))
        source = got % 100
        assert (source != np.arange(8)).all()
        whole_days = np.delete(source, np.s_[10:20], axis=0)
        assert (whole_days == whole_days[0]).all()
        # A market without an outcome moves one other market's teacher, no more.
        assert (source[15] != source[0]).sum() == 2


def test_the_rings_differ_and_three_markets_have_two(rank_labels: ModuleType) -> None:
    rng = np.random.default_rng(1)
    assert len({tuple(r) for r in rank_labels.rings(12, 5, rng)}) == 5
    assert sorted(map(tuple, rank_labels.rings(3, 5, rng))) == [(0, 1, 2), (0, 2, 1)]


def test_with_the_mean_left_in_the_outcome_is_only_divided_by_the_spread(
    rank_labels: ModuleType,
) -> None:
    opened = np.array([[1.0, 1.0], [100.0, 100.0], [103.0, 101.0], [1.0, 1.0]])
    got = rank_labels.labels(opened, 1)
    np.testing.assert_allclose(got[0], [0.7071, -0.7071], atol=1e-4)
    got = rank_labels.labels(opened, 1, mean_left_in=True)
    np.testing.assert_allclose(got[0], [2.1213, 0.7071], atol=1e-4)


def _opens(days: int, markets: int) -> np.ndarray:
    steps = np.random.default_rng(5).normal(0, 0.01, (days + 2, markets))
    return 100 * np.cumprod(1 + steps, axis=0)


def _own_and_handed(own: np.ndarray, taught: np.ndarray) -> float:
    known = np.isfinite(own) & np.isfinite(taught)
    return float(np.corrcoef(own[known], taught[known])[0, 1])


@pytest.mark.parametrize(("markets", "today", "kept"), [(8, -1 / 7, 1 / 21), (16, -1 / 15, 0.0)])
def test_with_the_mean_left_in_the_outcome_of_another_market_is_no_opposite(
    rank_labels: ModuleType, markets: int, today: float, kept: float
) -> None:
    """With 8 markets the kept mean gives 1/21 and not 0: all outcomes of a day share a spread
    measured on 8 values, and for n normal outcomes that alone gives 1 / (1 + n(n - 3) / 2)."""
    opened = _opens(2000, markets)
    (ring,) = rank_labels.rings(markets, 1, np.random.default_rng(1))
    for mean_left_in, want in ((False, today), (True, kept)):
        own = rank_labels.labels(opened, 1, mean_left_in=mean_left_in)
        got = _own_and_handed(own, rank_labels.handed_on(own, ring))
        assert got == pytest.approx(want, abs=0.03)


def test_the_twins_of_both_programs_learn_with_the_mean_left_in(rank_labels: ModuleType) -> None:
    opened = _opens(300, 6)
    closed = opened.copy()
    closed[40, 2] = np.nan
    real, *twins = rank_labels.label_sets({"open": opened, "close": closed}, 5, 3, seed=7)
    want = rank_labels.labels(opened, 5)
    want[40, 2] = np.nan
    np.testing.assert_array_equal(real, want)
    whole = rank_labels.labels(opened, 5, mean_left_in=True)
    whole[40, 2] = np.nan
    assert len(twins) == 3
    for twin, ring in zip(twins, rank_labels.rings(6, 3, np.random.default_rng(7)), strict=True):
        np.testing.assert_array_equal(twin, rank_labels.handed_on(whole, ring))
        np.testing.assert_array_equal(np.isfinite(twin), np.isfinite(real))
