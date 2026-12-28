"""The range of a share and the correction for many tests keep their figures.

SciPy works both out. The expected figures were made with the hand-written code that stood here
before, so a SciPy release that changes a figure the owner reads fails here. The checks are ours:
SciPy raises another type of error, and it accepts an empty list.
"""

from __future__ import annotations

import pytest

from alpha_core import DataError
from alpha_validation.proportion import benjamini_hochberg, wilson_interval


@pytest.mark.parametrize(
    ("successes", "trials", "lower", "upper"),
    [
        (3, 40, 0.0258360257745882, 0.1986423352431054),
        (0, 40, 0.0, 0.0876216011972867),
        (40, 40, 0.9123783988027135, 1.0),
        (550, 1000, 0.5190327082257413, 0.5805846159257033),
    ],
)
def test_the_range_of_a_share(successes: int, trials: int, lower: float, upper: float) -> None:
    found = wilson_interval(successes, trials)
    assert (found.lower, found.upper) == pytest.approx((lower, upper), rel=0, abs=1e-12)
    assert type(found.lower) is type(found.upper) is float
    assert found.point == successes / trials
    assert (found.successes, found.trials, found.confidence) == (successes, trials, 0.95)


def test_the_correction_for_many_tests_keeps_the_order_of_the_input() -> None:
    found = benjamini_hochberg([0.001, 0.03, 0.02, 0.02, 0.6])
    expected = [0.005, 0.0375, 0.0333333333333333, 0.0333333333333333, 0.6]
    assert found.qvalues.tolist() == pytest.approx(expected, rel=0, abs=1e-12)
    assert found.rejected.tolist() == [True, True, True, True, False]
    assert (found.n_tests, found.n_rejected, found.alpha) == (5, 4, 0.05)


@pytest.mark.parametrize(
    ("successes", "trials", "confidence", "sentence"),
    [
        (0, 0, 0.95, "needs trials > 0"),
        (5, 3, 0.95, "needs 0 <= successes <= trials"),
        (1, 3, 1.0, r"confidence must be in \(0, 1\), got 1.0"),
    ],
)
def test_a_share_that_cannot_be_is_refused(
    successes: int, trials: int, confidence: float, sentence: str
) -> None:
    with pytest.raises(DataError, match=sentence):
        wilson_interval(successes, trials, confidence=confidence)


@pytest.mark.parametrize(
    ("pvalues", "sentence"),
    [
        ([], "non-empty"),
        ([0.01, float("nan")], "finite"),
        ([0.01, 1.2], r"in \[0, 1\]"),
    ],
)
def test_p_values_that_cannot_be_are_refused(pvalues: list[float], sentence: str) -> None:
    with pytest.raises(DataError, match=sentence):
        benjamini_hochberg(pvalues)
