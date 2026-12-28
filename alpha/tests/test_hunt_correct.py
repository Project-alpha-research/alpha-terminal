"""The statistics of the edge hunt, on made-up series with known answers and fixed seeds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.hunt import correct
from alpha_terminal.hunt.reading import rank_money, read
from scipy.signal import lfilter

from alpha_validation.factor_attribution import factor_attribution


def slow(rng: np.random.Generator, days: int, markets: int) -> np.ndarray:
    """A first-order series of unit size that keeps 0.97 of itself from day to day."""
    noise = rng.standard_normal((days, markets))
    return lfilter([np.sqrt(1 - 0.97**2)], [1, -0.97], noise, axis=0)


def left_of(moves: np.ndarray, score: np.ndarray, hold: int, seed: int, cost: float) -> float:
    prices = pd.DataFrame(100 * np.exp(np.cumsum(moves, 0)))
    money = rank_money(pd.DataFrame(score), hold, seed, prices)
    return correct.line(read(money, prices, prices, hold, cost, "day").net).p


def test_noise_looks_good_as_often_as_it_should() -> None:
    days, markets, found = 700, 40, []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        moves = rng.standard_t(5, (days, markets)) * 0.0155
        moves += rng.standard_t(5, days)[:, None] * 0.0085
        moves += rng.standard_t(5, (days, 5))[:, np.arange(markets) % 5] * 0.007
        hold = (5, 20, 60)[seed % 3]
        found.append(left_of(moves, slow(rng, days, markets), hold, seed, 0.0))
    assert 0.02 <= np.mean(np.array(found) < 0.05) <= 0.09


def test_a_planted_edge_is_seen_after_costs() -> None:
    days, markets = 700, 40
    for seed in range(3):
        rng = np.random.default_rng(seed)
        score = slow(rng, days, markets)
        moves = rng.standard_t(5, (days, markets)) * 0.0155
        moves += rng.standard_t(5, days)[:, None] * 0.0085
        moves[2:] += 0.001 * score[:-2]  # known at the close of t, earned from the open of t+1
        assert left_of(moves, score, 20, 1, 0.10) < 0.001


@pytest.fixture
def factors() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(1)
    known = pd.DataFrame(rng.normal(0, 0.01, (500, 2)), columns=["momentum", "calm"])
    noise = rng.normal(0, 0.005, 500)
    return known, 0.0002 + 0.8 * known["momentum"] + 0.3 * known["calm"] + noise


def test_the_line_equals_the_carried_module(factors) -> None:
    known, series = factors
    theirs = factor_attribution(
        series, known, periods_per_year=252, factor_names=["momentum", "calm"]
    )
    mine = correct.line(series, known)
    assert mine.left == pytest.approx(theirs["alpha_per_period"], abs=1e-9)
    assert mine.t == pytest.approx(theirs["alpha_t"], abs=1e-9)
    assert mine.explained == pytest.approx(theirs["r_squared"], abs=1e-9)
    assert mine.by == "momentum"


def test_a_series_that_is_a_known_column_has_nothing_left(factors) -> None:
    known, _ = factors
    found = correct.line(known["calm"] * 2, known)
    assert (found.left, found.t, found.p, found.by) == (0.0, 0.0, 1.0, "calm")
    assert found.explained == 1.0
    still = correct.line(np.zeros(500))
    assert (still.left, still.t, still.p, still.explained, still.by) == (0.0, 0.0, 1.0, 0.0, "")


def test_the_p_has_one_side() -> None:
    series = np.random.default_rng(2).normal(0.002, 0.01, 600)
    good, bad = correct.line(series), correct.line(-series)
    assert good.p < 0.05
    assert bad.p > 0.9
    assert good.p + bad.p == pytest.approx(1)


def test_a_column_that_never_moves_changes_nothing(factors) -> None:
    known, series = factors
    still = known.assign(still=0.0)
    assert correct.line(series, still).t == pytest.approx(correct.line(series, known).t, rel=0.01)


def test_the_marked_ideas_change_no_clean_number() -> None:
    clean = np.array([0.001, 0.02, 0.2, 0.6])
    alone = correct.corrected(clean, [True] * 4)
    assert alone.tolist() == pytest.approx([0.004, 0.04, 0.2 * 4 / 3, 0.6])
    both = correct.corrected(np.r_[clean, np.full(50, 1e-6)], [True] * 4 + [False] * 50)
    assert both[:4].tolist() == alone.tolist()
    assert both[4:].max() == pytest.approx(1e-6)
    assert correct.corrected([], []).tolist() == []


def test_look_alikes_share_a_group() -> None:
    rng = np.random.default_rng(3)
    one, other = rng.normal(size=(2, 400))
    series = pd.DataFrame(
        {
            "a": one,
            "b": one + 0.3 * rng.normal(size=400),
            "c": other,
            "against": -one,
            "still": 0.0,
        }
    )
    a, b, c, against, still = correct.alike(series)
    assert a == b
    assert len({a, c, against, still}) == 4
    assert correct.alike(series[["a"]]).tolist() == [1]
    assert correct.alike(series[[]]).tolist() == []


def test_both_ends_of_a_known_effect_are_read_before_costs() -> None:
    rng = np.random.default_rng(4)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 30)), 0)))
    score = pd.DataFrame(slow(rng, 300, 30))
    found = correct.known_effects({"calm": score}, prices, prices, 20)
    assert list(found) == ["calm, top third", "calm, bottom third"]
    top = read(rank_money(score, 20, 0, prices), prices, prices, 20, 0.0, "day")
    assert found["calm, top third"].tolist() == top.gross.tolist()
    assert np.corrcoef(found.T)[0, 1] < 0


def test_what_a_hunt_of_this_size_can_find() -> None:
    named, false = correct.chance(1.2, 24, 4, (6, 4), True)
    assert 0.53 <= named <= 0.63
    assert 0.05 <= false <= 0.18
    assert 0.32 <= correct.chance(1.2, 24, 20, (6, 4), True)[0] <= 0.42
    assert correct.chance(1.2, 24, 4, (6, 4), False)[0] > named  # all markets in both parts
    assert correct.chance(0.0, 3, 9, (6, 4), True)[0] <= 0.1  # more looks than groups
