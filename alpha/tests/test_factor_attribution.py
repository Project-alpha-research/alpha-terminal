"""What each known factor earned: the figures and the sentences of `factor_attribution`.

The figures were made with the hand-written regression that `statsmodels` replaced. They are written
out here, so that a new version of `statsmodels` cannot move a result without a red test.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from alpha_core import DataError
from alpha_validation.attribution import market_attribution
from alpha_validation.factor_attribution import _row, factor_attribution


def near(value: float | list[float]) -> object:
    return pytest.approx(value, rel=1e-9, abs=0)


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    g = np.random.default_rng(1)
    x = g.normal(0, 0.01, (500, 2))
    return 0.0002 + 0.8 * x[:, 0] + 0.3 * x[:, 1] + g.normal(0, 0.005, 500), x


def test_the_figures_are_those_of_the_hand_written_code(data) -> None:
    y, x = data
    found = factor_attribution(y, x, periods_per_year=252, factor_names=["a", "b"])
    a, b = found["factors"]
    assert (a["name"], b["name"]) == ("a", "b")
    assert a["beta"] == near(0.783744364738667)
    assert b["beta"] == near(0.3229511145535855)
    assert a["se"] == near(0.024604063020691232)
    assert b["se"] == near(0.02444863241486753)
    assert found["alpha_per_period"] == near(4.914190960951922e-05)
    assert found["alpha_se"] == near(0.00022788013779282955)
    assert found["alpha_p"] == near(0.8292620906799968)
    assert found["r_squared"] == near(0.7045063518173955)
    assert found["adj_r_squared"] == near(0.7033172425691758)
    assert found["residual_std"] == near(0.005255433808560544)
    assert found["hac_lags"] == 5


def test_one_factor_equals_the_market_attribution(data) -> None:
    y, x = data
    found = factor_attribution(y, x[:, :1], periods_per_year=252, factor_names=["a"])
    market = market_attribution(y, x[:, 0], periods_per_year=252)
    (row,) = found["factors"]
    assert row["beta"] == near(market["beta"])
    assert row["se"] == near(market["beta_se"])
    assert row["ci95"] == near(market["beta_ci95"])


def _too_few(y, x):
    return y[:35], x[:35]


def _missing(y, x):
    return np.where(np.arange(len(y)) == 7, np.nan, y), x


def _same_twice(y, x):
    return y, x[:, [0, 0]]


def _flat_factor(y, x):
    return y, np.column_stack([x[:, 0], np.full(len(y), 0.01)])


def _flat_returns(y, x):
    return np.full(len(y), 0.01), x


@pytest.mark.parametrize(
    ("change", "sentence"),
    [
        (_too_few, r"2 factors need at least 36 observations, got 35"),
        (_missing, r"strategy contains a missing or infinite value"),
        # The size of the number is rounding dust, so only its place is held.
        (
            _same_twice,
            r"design is collinear: condition number (inf|\d+\.\d) exceeds 30\.0; "
            r"columns involved: \['a', 'b'\]",
        ),
        (_flat_factor, r"factor 'b' does not vary, so its beta is undefined"),
        (_flat_returns, r"the strategy returns do not vary, so there is nothing to attribute"),
    ],
)
def test_data_it_cannot_read_gives_its_sentence(data, change, sentence) -> None:
    y, x = change(*data)
    with pytest.raises(DataError) as error:
        factor_attribution(y, x, periods_per_year=252, factor_names=["a", "b"])
    assert re.fullmatch(sentence, str(error.value))


def test_an_exact_fit_still_answers(data) -> None:
    _, x = data
    found = factor_attribution(2 * x[:, 0], x, periods_per_year=252, factor_names=["a", "b"])
    assert [row["beta"] for row in found["factors"]] == pytest.approx([2, 0], abs=1e-9)
    assert found["r_squared"] == pytest.approx(1)
    assert found["residual_std"] == pytest.approx(0, abs=1e-9)


def test_an_error_of_zero_has_no_t_and_no_p() -> None:
    row = _row(0.5, 0.0)
    assert (row["t"], row["p"], row["edge"]) == (None, None, "zero_standard_error")
    assert row["ci95"] == [0.5, 0.5]
