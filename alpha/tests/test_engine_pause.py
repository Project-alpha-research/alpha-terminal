"""The pause line by hand, and nothing from a day that has not closed."""

from __future__ import annotations

import numpy as np
import pytest
from alpha_terminal.engine.pause import pause_line

DAYS = np.array([-0.06, -0.05, -0.04, 0.03, 0.08, 0.04, 0.02])


def line(returns, held=True, rate=0.0, fall=0.10, back=0.05):
    held = np.broadcast_to(np.asarray(held, dtype=bool), len(returns))
    return pause_line(returns, held, fall=fall, back=back, rate=rate)


def test_a_fall_and_a_recovery_by_hand():
    # always on: 0.94, 0.893 (10.7% down), 0.857, 0.883, 0.954 (4.6% down), 0.992, 1.012
    made = line(DAYS)
    assert made.out.tolist() == [False, False, True, True, True, False, False]
    assert made.pauses == 1
    assert np.prod(1 + made.returns) == pytest.approx(0.94 * 0.95 * 1.04 * 1.02)


def test_an_open_position_pays_to_leave_and_to_come_back():
    made = line(DAYS, rate=0.001)
    assert made.returns.tolist() == pytest.approx([-0.06, -0.05, -0.001, 0, 0, 0.039, 0.02])
    flat = line(DAYS, held=[True, True, False, True, True, False, True], rate=0.001)
    assert flat.returns.tolist() == pytest.approx([-0.06, -0.05, 0, 0, 0, 0.04, 0.02])


def test_no_deep_fall_means_the_same_line():
    returns = np.random.default_rng(1).normal(0.001, 0.001, 300)
    made = line(returns)
    assert np.array_equal(made.returns, returns)
    assert made.pauses == 0


def test_a_later_day_changes_no_earlier_day():
    returns = np.random.default_rng(3).normal(0, 0.02, 800)
    whole = line(returns, rate=0.001)
    assert whole.pauses > 1
    for cut in (100, 400, 700):
        later = returns.copy()
        later[cut:] = -0.2
        again = line(later, rate=0.001)
        assert np.array_equal(again.returns[:cut], whole.returns[:cut])
        # the day of the cut itself is decided by the closes before it
        assert again.out[cut] == whole.out[cut]
