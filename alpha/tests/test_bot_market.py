"""The market a learning bot trades in (`workers/lab/bot_market.py`): numpy only, so no lab."""

from __future__ import annotations

import importlib
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.lab import LAB_FOLDER

FUNDS = 8
CASH = np.r_[np.zeros(FUNDS), 1.0]


@pytest.fixture
def bot_market(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(LAB_FOLDER)
    return importlib.import_module("bot_market")


def prices(days: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, FUNDS)), axis=0))
    return close * np.exp(rng.normal(0, 0.004, (days, FUNDS))), close


def one_gains_ten_percent() -> np.ndarray:
    """The first fund opens 10% higher from day 6 on: day 0's decision holds it from 1 to 6."""
    opened = np.full((20, FUNDS), 100.0)
    opened[6:, 0] = 110.0
    return opened


def some_weights(count: int, seed: int = 5) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.ones(FUNDS + 1), count)


@pytest.mark.parametrize(
    ("in_fund", "growth", "turnover"), [(1.0, 1.0989, 1.0), (0.5, 1.049475, 0.5)]
)
def test_one_fund_that_gains_ten_percent_by_hand(
    bot_market: ModuleType, in_fund: float, growth: float, turnover: float
) -> None:
    opened = one_gains_ten_percent()
    market = bot_market.Market(opened, opened, cost=0.001)
    wanted = np.r_[in_fund, np.zeros(FUNDS - 1), 1 - in_fund]
    got, _, traded = market.step(0, CASH, wanted)
    assert got == pytest.approx(growth, abs=1e-12)
    assert traded == pytest.approx(turnover)


def test_the_weights_drift_and_going_back_is_the_turnover_by_hand(bot_market: ModuleType) -> None:
    opened = one_gains_ten_percent()
    market = bot_market.Market(opened, opened, cost=0.001)
    half = np.r_[0.5, 0.5, np.zeros(FUNDS - 1)]
    _, drifted, _ = market.step(0, half, half)
    assert drifted[:2] == pytest.approx([0.5238, 0.4762], abs=5e-5)
    assert drifted.sum() == pytest.approx(1)
    growth, _, turnover = market.step(5, drifted, half)
    assert turnover == pytest.approx(0.0476, abs=5e-5)
    assert growth == pytest.approx(1 - 0.001 * 0.047619, abs=1e-9)


def test_an_action_becomes_weights_above_zero_that_add_up_to_one(bot_market: ModuleType) -> None:
    opened, close = prices(20)
    market = bot_market.Market(opened, close, cost=0.001)
    np.testing.assert_allclose(market.weights(np.full(9, 0.3)), np.full(9, 1 / 9))
    for action in np.random.default_rng(1).uniform(-1, 1, (50, 9)).astype(np.float32):
        got = market.weights(action)
        assert (got > 0).all()
        assert got.sum() == pytest.approx(1, abs=1e-12)
    assert market.weights(np.r_[1.0, np.full(8, -1.0)])[0] > 0.999


def test_what_is_seen_is_four_returns_a_fund_in_spreads_then_the_weights(
    bot_market: ModuleType,
) -> None:
    opened, close = prices(300)
    market = bot_market.Market(opened, close, cost=0.001)
    held = some_weights(1)[0]
    got = market.seen(280, held)
    assert got.shape == (41,)
    fund = pd.Series(close[:281, 2])
    spread = fund.pct_change().tail(60).std()
    want = [fund.pct_change(n).iloc[-1] / (spread * n**0.5) for n in (5, 20, 60, 252)]
    np.testing.assert_allclose(got[8:12], want)
    np.testing.assert_array_equal(got[-9:], held)


def test_a_fund_that_did_not_move_is_seen_as_zero(bot_market: ModuleType) -> None:
    opened, close = prices(300)
    close[:, 4] = 25.0
    got = bot_market.Market(opened, close, cost=0).seen(260, CASH)
    assert np.isfinite(got).all()
    assert (got[16:20] == 0).all()


def test_the_first_day_with_a_whole_look_back_is_252(bot_market: ModuleType) -> None:
    market = bot_market.Market(*prices(300), cost=0.001)
    assert np.isfinite(market.seen(252, CASH)).all()
    with pytest.raises(ValueError, match="252 earlier days"):
        market.seen(251, CASH)


def test_a_hole_in_the_prices_is_a_plain_sentence(bot_market: ModuleType) -> None:
    opened, close = prices(300)
    opened[40, 3] = np.nan
    with pytest.raises(ValueError, match="Each fund needs a price above 0 on every day"):
        bot_market.Market(opened, close, cost=0.001)


def test_later_prices_change_nothing_that_is_seen(bot_market: ModuleType) -> None:
    opened, close = prices(300)
    t = 270
    before = bot_market.Market(opened, close, cost=0.001).seen(t, CASH)
    later = np.random.default_rng(9).uniform(0.5, 2, (2, 300 - t - 1, FUNDS))
    opened[t + 1 :] *= later[0]
    close[t + 1 :] *= later[1]
    after = bot_market.Market(opened, close, cost=0.001).seen(t, CASH)
    np.testing.assert_array_equal(before, after)


def test_the_weights_shown_at_a_decision_know_nothing_of_the_next_open(
    bot_market: ModuleType,
) -> None:
    """The fill comes at the open after the decision; what drifted by then is not known yet."""
    opened, close = prices(300)
    days, plan = np.arange(252, 283, 5), some_weights(7)

    def shown(opened: np.ndarray, close: np.ndarray) -> np.ndarray:
        seen = []

        def choose(t: int, held: np.ndarray) -> np.ndarray:
            seen.append(held)
            return plan[len(seen) - 1]

        bot_market.Market(opened, close, cost=0.001).walk(days, choose)
        return np.array(seen)

    before = shown(opened, close)
    np.testing.assert_array_equal(before[0], CASH)
    worth = np.r_[plan[0, :-1] * close[257] / opened[253], plan[0, -1]]
    np.testing.assert_allclose(before[1], worth / worth.sum())
    opened[days[3] + 1 :] *= np.random.default_rng(9).uniform(0.5, 2, FUNDS)
    close[days[3] + 1 :] *= np.random.default_rng(8).uniform(0.5, 2, FUNDS)
    after = shown(opened, close)
    np.testing.assert_array_equal(before[:4], after[:4])
    assert (before[4] != after[4]).any()


def test_the_close_after_the_decision_does_not_change_its_fill(bot_market: ModuleType) -> None:
    opened, close = prices(300)
    wanted = some_weights(1)[0]
    growth, drifted, turnover = bot_market.Market(opened, close, 0.001).step(260, CASH, wanted)
    close[261] *= 1.5
    again = bot_market.Market(opened, close, 0.001).step(260, CASH, wanted)
    assert (growth, turnover) == (again[0], again[2])
    np.testing.assert_array_equal(drifted, again[1])


def test_the_days_to_learn_from_end_before_the_look_back_of_the_days_to_read(
    bot_market: ModuleType,
) -> None:
    days = pd.bdate_range("2015-01-01", periods=1500)
    market = bot_market.Market(*prices(1500), cost=0.001)
    for until in days[[700, 701, 702, 703, 704]]:
        learn, read = market.split(days, until)
        assert learn[0] == 252
        assert days[learn[-1] + 6] <= until < days[learn[-1] + 11]
        assert days[read[0] - 252] > until
        assert read[-1] + 6 <= 1499 < read[-1] + 11
        assert set(np.diff(learn)) == set(np.diff(read)) == {5}


def test_later_bars_change_no_day_to_learn_from(bot_market: ModuleType) -> None:
    days = pd.bdate_range("2015-01-01", periods=1500)
    until = days[700]
    whole, _ = bot_market.Market(*prices(1500), cost=0.001).split(days, until)
    short, none = bot_market.Market(*prices(705), cost=0.001).split(days[:705], until)
    np.testing.assert_array_equal(whole, short)
    assert len(none) == 0


def test_a_walk_is_its_single_steps(bot_market: ModuleType) -> None:
    market = bot_market.Market(*prices(400), cost=0.001)
    days, plan = np.arange(252, 383, 5), some_weights(27)
    growth, turnover, weights = market.walk(days, plan)
    held, product = CASH, 1.0
    for n, t in enumerate(days):
        one, held, traded = market.step(t, held, plan[n])
        product *= one
        assert turnover[n] == pytest.approx(traded, abs=1e-15)
    assert np.prod(growth) == pytest.approx(product, abs=1e-12)
    np.testing.assert_array_equal(weights, plan)


def test_a_walk_over_days_that_are_not_five_apart_is_a_plain_sentence(
    bot_market: ModuleType,
) -> None:
    market = bot_market.Market(*prices(400), cost=0.001)
    with pytest.raises(ValueError, match="5 trading days apart"):
        market.walk(np.array([252, 253]), some_weights(2))


def test_a_lab_without_a_package_names_it_for_each_seed(
    bot_market: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot_test = importlib.import_module("bot_test")
    monkeypatch.setattr(bot_test, "NEEDS", ("numpy", "a_package_nobody_has"))
    opened, close = prices(900)
    request = {"opened": opened, "close": close, "learn": np.arange(252, 600, 5),
               "read": np.arange(860, 890, 5), "cost": 0.001, "every": 5, "seeds": [0, 1],
               "seconds": 60}  # fmt: skip
    why = "the lab does not hold the package a_package_nobody_has"
    assert bot_test.main(request) == {"runs": [{"seed": s, "missing": why} for s in (0, 1)]}
