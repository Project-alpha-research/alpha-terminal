"""Calm or stormy from the past only, and which trades a state keeps."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from alpha_terminal.research.calm import (
    CALM,
    FIRST_FIT,
    ONE_STATE,
    REFIT,
    STORMY,
    Switch,
    calm_chance,
    calm_less_stormy,
    fit_switch,
    kept,
    states,
)

TRUE = Switch((0.0006, -0.0005), (0.007**2, 0.02**2), ((0.99, 0.01), (0.03, 0.97)))


def market(seed: int, bars: int = 2500) -> tuple[np.ndarray, np.ndarray]:
    """Closes, and the true state of the move into each bar (1 is stormy)."""
    rng, state = np.random.default_rng(seed), np.zeros(bars, dtype=int)
    for i in range(1, bars):
        change = rng.random() < (0.01, 0.03)[state[i - 1]]
        state[i] = 1 - state[i - 1] if change else state[i - 1]
    moves = rng.normal(np.array(TRUE.means)[state], np.sqrt(TRUE.variances)[state])
    moves[0] = 0
    return 100 * np.cumprod(1 + moves), state


def test_the_daily_update_by_hand():
    even = Switch((0.0, 0.0), (1.0, 4.0), ((0.9, 0.1), (0.1, 0.9)))
    # a move of 0: heights 1 and 1/2, so 0.5 becomes 2/3; then 0.9 * 2/3 + 0.1 / 3 before the next
    first, second = calm_chance(np.zeros(2), even)
    assert first == pytest.approx(2 / 3)
    before = 0.9 * 2 / 3 + 0.1 / 3
    assert second == pytest.approx(before / (before + (1 - before) / 2))
    assert calm_chance(np.array([1000.0]), even)[0] == pytest.approx(0, abs=1e-9)


def test_planted_states_are_found():
    for seed in range(3):
        close, state = market(seed)
        found, failed = states(close, lambda past: TRUE)
        assert failed == 0
        assert found[:FIRST_FIT].tolist() == [None] * FIRST_FIT
        assert ((found == STORMY) == (state == 1))[FIRST_FIT:].mean() > 0.9


def test_each_fit_sees_only_the_moves_before_its_year():
    close, _ = market(1, 1100)
    seen = []

    def fit(past):
        seen.append(len(past))
        return TRUE

    states(close, fit)
    assert seen == [FIRST_FIT - 1, FIRST_FIT + REFIT - 1, FIRST_FIT + 2 * REFIT - 1]


@pytest.mark.parametrize("cut", [600, 1004, 1700])
def test_later_bars_change_no_earlier_state(cut):
    def fit(past):  # numbers that depend on all moves it is given
        spread = float(np.var(past))
        return Switch((0.0, 0.0), (spread / 2, spread * 2), TRUE.moves)

    close, _ = market(2)
    later = close.copy()
    later[cut:] *= np.exp(np.random.default_rng(1).normal(0, 0.2, len(close) - cut))
    assert states(later, fit)[0][:cut].tolist() == states(close, fit)[0][:cut].tolist()
    assert states(close[:cut], fit)[0].tolist() == states(close, fit)[0][:cut].tolist()


def test_a_fit_that_does_not_settle_keeps_last_years_numbers():
    answers = iter([None, TRUE, None, TRUE])
    found, failed = states(market(1, 1400)[0], lambda past: next(answers))
    assert failed == 2
    assert set(found[: FIRST_FIT + REFIT]) == {None}
    assert set(found[FIRST_FIT + REFIT :]) <= {CALM, STORMY}


def test_a_trade_is_judged_on_the_bar_before_its_entry():
    trades = [SimpleNamespace(_entry_i=i) for i in (0, 1, 2, 3, 4)]
    assert kept(trades, np.array([True, False, None, True, False], dtype=object)) == [1, 4]


def trades_of(seed: int, storm_mean: float) -> tuple[np.ndarray, np.ndarray]:
    """200 trades: calm ones gain 0.3% on average with a spread of 1.5%, stormy ones spread 4.5%."""
    rng, calm = np.random.default_rng(seed), np.ones(200, dtype=bool)
    for i in range(1, 200):
        calm[i] = calm[i - 1] ^ (rng.random() < (0.1 if calm[i - 1] else 0.25))
    return np.where(calm, rng.normal(0.003, 0.015, 200), rng.normal(storm_mean, 0.045, 200)), calm


def test_the_range_sees_a_loss_in_storms_and_seldom_sees_one_that_is_not_there():
    lost = [calm_less_stormy(*trades_of(seed, -0.027), str(seed)) for seed in range(20)]
    assert sum(found["range"][0] > 0 for found in lost) >= 17
    same = [calm_less_stormy(*trades_of(seed, 0.003), str(seed)) for seed in range(40)]
    assert sum(not found["range"][0] <= 0 <= found["range"][1] for found in same) <= 6


def test_the_difference_by_hand_and_too_few_trades():
    results = np.r_[np.full(10, 0.02), np.full(10, -0.01)]
    calm = np.arange(20) < 10
    found = calm_less_stormy(results, calm, "x")
    assert (found["calm"], found["stormy"]) == pytest.approx((0.02, -0.01))
    assert found["gap"] == pytest.approx(0.03)
    assert found["range"] == pytest.approx((0.03, 0.03))
    assert calm_less_stormy(results, np.arange(20) < 9, "x") is None


def test_the_filter_equals_that_of_statsmodels():
    pytest.importorskip("statsmodels")
    from alpha_validation.regimes import volatility_regimes

    close, _ = market(1)
    moves = close[1:] / close[:-1] - 1
    known = np.array(volatility_regimes(moves, k=2)["filtered"])[:, 0]
    assert np.allclose(calm_chance(moves, fit_switch(moves)), known, atol=1e-9)


def closes(*parts: tuple[float, float, int]) -> np.ndarray:
    """Closes from 100 on, with moves of these means, volatilities and lengths."""
    rng = np.random.default_rng(500)
    moves = np.concatenate([rng.normal(*part) for part in parts])
    return 100 * np.cumprod(1 + np.r_[0.0, moves])


CALM_THEN_WILD = ((0, 0.005, 250), (0, 0.03, 250))
STEADY_THEN_BLOCKS = ((0, 0.01, 1000), *CALM_THEN_WILD * 2)


def counts(found: np.ndarray) -> tuple[int, int, int]:
    labels = found.tolist()
    return labels.count(CALM), labels.count(STORMY), labels.count(ONE_STATE)


@pytest.mark.parametrize(
    "parts",
    [[(0, 0.01, 2000)], [(-0.002, 0.007, 700), (0.0025, 0.007, 1300)]],
    ids=["one volatility", "a new mean and one volatility"],
)
def test_a_market_with_one_volatility_has_one_state(parts):
    found, failed = states(closes(*parts))
    assert found[:FIRST_FIT].tolist() == [None] * FIRST_FIT
    assert counts(found) == (0, 0, 1501)
    assert failed == 0


def test_two_planted_volatilities_stay_calm_and_stormy():
    calm, stormy, one = counts(states(closes(*CALM_THEN_WILD * 4))[0])
    assert (calm, stormy) == pytest.approx((746, 755), abs=5)
    assert one == 0


def test_a_market_that_gets_two_states_is_named_from_the_fit_that_sees_them():
    found, _ = states(closes(*STEADY_THEN_BLOCKS))
    assert set(found[500:1256]) == {ONE_STATE}
    calm, stormy, one = counts(found[1256:])
    assert (calm, stormy) == pytest.approx((243, 502), abs=5)
    assert one == 0


@pytest.mark.parametrize("cut", [1255, 1256, 1257, 1600])
def test_later_bars_change_no_earlier_one_state(cut):
    close = closes(*STEADY_THEN_BLOCKS)
    later = close.copy()
    later[cut:] *= np.exp(np.random.default_rng(1).normal(0, 0.05, len(close) - cut))
    whole = states(close)[0][:cut].tolist()
    assert ONE_STATE in whole
    assert states(close[:cut])[0].tolist() == whole
    assert states(later)[0][:cut].tolist() == whole


def test_one_state_is_no_fit_that_failed_and_a_failed_one_keeps_it():
    one = Switch(TRUE.means, TRUE.variances, TRUE.moves, one_state=True)
    answers = iter([TRUE, one, None, TRUE])
    found, failed = states(market(1, 1400)[0], lambda past: next(answers))
    assert failed == 1
    second, fourth = FIRST_FIT + REFIT, FIRST_FIT + 3 * REFIT
    assert set(found[FIRST_FIT:second]) <= {CALM, STORMY}
    assert set(found[second:fourth]) == {ONE_STATE}
    assert set(found[fourth:]) <= {CALM, STORMY}
