"""The day-by-day walk of a trading challenge, by hand and against the carried function."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from alpha_terminal.challenge_walk import at_least_one, walk

from alpha_validation.bootstrap import stationary_bootstrap_indices
from alpha_validation.propfirm import PropFirmRules, simulate_propfirm

RULES = PropFirmRules(
    account_size=50_000.0,
    profit_target=3_000.0,
    max_drawdown=2_000.0,
    trailing=False,
    lock_at_profit=None,
    daily_loss_limit=None,
    min_trading_days=2,
    profit_split=0.9,
    min_payout=1_000.0,
    min_funded_days=5,
    eval_fee=165.0,
)


def test_a_steady_gain_worked_out_by_hand() -> None:
    # 1% a day: 1.01^6 = 1.0615 is the first day above 53,000. Then a payout every 5 days.
    got = walk(np.full((1, 16), 0.01), RULES)
    one = 50_000 * (1.01**5 - 1)
    assert got.reached[0] and got.paid[0] and got.first_payout_day[0] == 11
    assert got.withdrawn[0] == pytest.approx(2 * one)
    assert got.cash(0.9)[0] == pytest.approx(0.9 * 2 * one - 165)
    assert got.unfinished[0] and got.lost[0] == 0


def test_each_new_attempt_costs_its_fee() -> None:
    # 5% down in a day ends an account whose limit is 2,000 of 50,000.
    got = walk(np.full((1, 3), -0.05), RULES, attempts=4)
    assert got.attempts[0] == 3 and got.lost[0] == 3
    assert got.cash(0.9)[0] == -3 * 165
    assert not got.unfinished[0]  # the last day ended the last account; none was bought after it
    assert walk(np.full((1, 9), -0.05), RULES, attempts=4).attempts[0] == 4


def test_the_fee_of_a_funded_account_is_paid_once_for_each_target_reached() -> None:
    got = walk(np.full((1, 6), 0.01), RULES, funded_fee=100.0)
    assert got.fees[0] == 265


def test_a_funded_day_without_profit_is_no_first_payout() -> None:
    # Without a least payout a flat day meets the firm's rule, but no money comes from it.
    free = replace(RULES, min_trading_days=0, min_payout=0.0, min_funded_days=1)
    got = walk(np.array([[0.07, 0.0, 0.0, 0.02], [0.07, 0.0, 0.0, -0.05]]), free)
    assert got.paid.tolist() == [True, False]
    assert got.first_payout_day[0] == 4
    assert got.withdrawn.tolist() == pytest.approx([1_000, 0])


@pytest.mark.parametrize(
    "rules",
    [
        RULES,
        replace(RULES, trailing=True),
        replace(RULES, trailing=True, lock_at_profit=1_500.0),
        replace(RULES, daily_loss_limit=700.0),
        replace(RULES, min_trading_days=30, min_funded_days=12, min_payout=2_500.0),
        replace(RULES, min_payout=0.0, min_funded_days=1),
    ],
)
def test_one_attempt_equals_the_carried_function(rules: PropFirmRules) -> None:
    returns = np.random.default_rng(5).normal(0.0005, 0.01, 700)
    theirs = simulate_propfirm(returns, rules, n_paths=400, seed=9, horizon_days=252)
    picks = stationary_bootstrap_indices(
        700, mean_block=5.0, n_resamples=400, rng=np.random.default_rng(9), length=252
    )
    ours = walk(returns[picks], rules)
    assert ours.reached.tolist() == list(theirs.path_passed)
    assert (ours.lost > 0).tolist() == list(theirs.path_busted)
    np.testing.assert_allclose(ours.cash(rules.profit_split), theirs.path_payout, atol=1e-6)


def test_later_days_change_nothing_before_them() -> None:
    paths = np.random.default_rng(2).normal(0, 0.012, (50, 200))
    changed = paths.copy()
    changed[:, 120:] *= -3
    for name in ("reached", "withdrawn", "attempts"):
        a = getattr(walk(paths[:, :120], RULES, attempts=3), name)
        b = getattr(walk(changed[:, :120], RULES, attempts=3), name)
        np.testing.assert_array_equal(a, b)
    long, short = walk(paths, RULES, attempts=3), walk(changed, RULES, attempts=3)
    early = long.first_payout_day <= 120
    np.testing.assert_array_equal(long.first_payout_day[early], short.first_payout_day[early])


def test_four_independent_attempts() -> None:
    assert at_least_one(0.498, 4) == pytest.approx(0.9365, abs=5e-5)
