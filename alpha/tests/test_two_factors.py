"""What a new ranking adds to an old one: a copy adds nothing, an own effect stays."""

from __future__ import annotations

import numpy as np
import pandas as pd
from alpha_terminal.research import panel_stats
from alpha_terminal.research.two_factors import alike, average_rank, grid, leftover, scores

DAYS, MARKETS, HORIZON = 1000, 60, 5


def made(seed: int, own: float):
    """Opens whose next days depend on `old` by 0.002 and on `new` by `own`; new holds old too."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2020-01-01", periods=DAYS)
    old, extra = (
        pd.DataFrame(rng.normal(size=(DAYS, MARKETS)), index=index).ewm(span=20).mean()
        for _ in range(2)
    )
    old, extra = (frame.div(frame.std(axis=1), axis=0) for frame in (old, extra))
    moves = 0.002 * old + own * extra + rng.normal(0, 0.02, (DAYS, MARKETS))
    # the move of day t+1 to t+2 at the opens follows the factor of day t
    opened = 100 * np.exp(moves.shift(2).fillna(0.0).cumsum())
    return old + extra, old, opened


def read(factor, opened):
    fwd = panel_stats.forward_returns(opened, HORIZON)
    rows = panel_stats.rebalance_rows(factor, HORIZON)
    table, _ = panel_stats.period_table(factor, fwd, rows)
    return table["ic"].mean()


def test_a_copy_and_a_stretched_copy_leave_nothing():
    _, old, _ = made(1, 0.0)
    for copy in (old, old * 3 + 5, np.exp(old)):
        assert leftover(copy, old).isna().all(axis=None)
        pd.testing.assert_frame_equal(average_rank(copy, old), old.rank(axis=1, pct=True))
        assert alike(copy, old) > 0.999999


def test_the_ranking_turned_round_leaves_nothing_too():
    _, old, _ = made(1, 0.0)
    assert leftover(-old, old).isna().all(axis=None)
    assert alike(-old, old) < -0.999999


def test_the_scores_by_hand_and_what_is_left_has_nothing_of_the_old_one():
    # places 1, 3 and 2 of 3: the bell curve at 1/6, 5/6 and 1/2
    ranks = pd.DataFrame([[1.0, 3.0, 2.0]]).rank(axis=1, pct=True)
    assert np.allclose(scores(ranks), [[-0.967422, 0.967422, 0.0]], atol=1e-6)
    new, old, _ = made(1, 0.0)
    left, known = leftover(new, old).to_numpy(), scores(old.rank(axis=1, pct=True)).to_numpy()
    for power in range(4):
        assert np.allclose((left * known**power).sum(axis=1), 0, atol=1e-8)


def test_a_borrowed_effect_is_seldom_taken_for_an_own_one():
    """Without an own effect the mean is near 0, and few ranges of two spreads miss 0."""
    means, missed = [], 0
    for seed in range(100, 120):
        new, old, opened = made(seed, own=0.0)
        fwd = panel_stats.forward_returns(opened, HORIZON)
        rest = leftover(new, old)
        rows = panel_stats.rebalance_rows(rest, HORIZON)
        found = panel_stats.period_table(rest, fwd, rows)[0]["ic"]
        means.append(found.mean())
        missed += abs(found.mean()) > 1.96 * found.std() / np.sqrt(len(found))
    assert abs(np.mean(means)) < 0.006
    assert missed <= 4


def test_an_own_effect_stays_and_a_borrowed_one_goes():
    for seed in range(1, 6):
        new, old, opened = made(seed, own=0.002)
        assert read(leftover(new, old), opened) > 0.05
        new, old, opened = made(seed, own=0.0)
        assert read(new, opened) > 0.04
        assert abs(read(leftover(new, old), opened)) < 0.03


def test_the_grid_shows_the_effect_inside_each_third_of_the_old_one():
    new, old, opened = made(1, own=0.002)
    fwd = panel_stats.forward_returns(opened, HORIZON)
    rows = panel_stats.rebalance_rows(new, HORIZON)
    cells = grid(new, old, fwd, rows)
    assert (cells[:, 2] > cells[:, 0]).all()
    assert (cells[2] > cells[0]).all()


def test_a_market_with_one_of_the_two_values_is_left_out_of_both():
    new, old, _ = made(1, own=0.002)
    old.iloc[10, 3] = np.nan
    rest = leftover(new, old).iloc[10]
    assert np.isnan(rest.iloc[3])
    again = leftover(new.drop(columns=3), old.drop(columns=3)).iloc[10]
    assert np.allclose(rest.drop(3), again)


def test_later_days_change_nothing_earlier():
    new, old, _ = made(2, own=0.002)
    whole = leftover(new, old)
    new.iloc[600:], old.iloc[600:] = 1.0, new.iloc[600:]
    pd.testing.assert_frame_equal(leftover(new, old).iloc[:600], whole.iloc[:600])
