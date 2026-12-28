"""Volatility forecasts: each formula by hand, made-up markets, and nothing from a later day."""

from __future__ import annotations

import numpy as np
import pytest
from alpha_terminal.research.vol_ahead import (
    WAYS,
    Garch,
    came,
    fit_garch,
    garch_ahead,
    long_ahead,
    loss,
    month_ahead,
    score,
    weighted_ahead,
)
from scipy.optimize import minimize

TRUE = Garch(mean=0.0, base=0.02, shock=0.10, carry=0.88)


def garch_market(seed: int, bars: int = 2500) -> np.ndarray:
    rng, spread, made = np.random.default_rng(seed), 1.0, np.zeros(bars)
    for i in range(bars):
        made[i] = np.sqrt(spread) * rng.normal()
        spread = TRUE.base + TRUE.shock * made[i] ** 2 + TRUE.carry * spread
    return made / 100


def plain_fit(pct: np.ndarray) -> Garch:
    """A plain search in place of `arch`, so that these tests need no extra package."""
    square, start = (pct - pct.mean()) ** 2, float(np.var(pct))

    def cost(x):
        shock, carry = np.exp(x) / (1 + np.exp(x).sum())
        base, spread, total = start * (1 - shock - carry), start, 0.0
        for value in square.tolist():
            total += np.log(spread) + value / spread
            spread = base + shock * value + carry * spread
        return total

    x = minimize(cost, [0.5, 2.5], method="Nelder-Mead", options={"maxiter": 60}).x
    shock, carry = np.exp(x) / (1 + np.exp(x).sum())
    return Garch(float(pct.mean()), start * (1 - shock - carry), float(shock), float(carry))


def read(moves: np.ndarray, fit) -> dict:
    ahead = {
        "long": long_ahead(moves, 10),
        "month": month_ahead(moves, 10),
        "weighted": weighted_ahead(moves, 10),
        "garch": garch_ahead(moves, 10, fit)[0],
    }
    return score(ahead, came(moves, 10), 10, "a")["ways"]


def test_the_formulas_by_hand():
    moves = np.full(30, 0.01)
    assert month_ahead(moves, 10)[20] == pytest.approx(0.001)
    assert np.isnan(month_ahead(moves, 10)[19])
    moves[25] = 0.03
    assert long_ahead(moves, 10)[25] == pytest.approx((25 * 1e-4 + 9e-4) / 26 * 10)
    assert month_ahead(moves, 10)[25] == pytest.approx((20 * 1e-4 + 9e-4) / 21 * 10)
    assert weighted_ahead(moves, 10)[25] == pytest.approx((0.94 * 1e-4 + 0.06 * 9e-4) * 10)
    assert came(moves, 3)[23] == pytest.approx(1e-4 + 9e-4 + 1e-4)
    assert np.isnan(came(moves, 3)[27:]).all()
    assert loss(np.array([1.0, 1.0]), np.array([1.0, 2.0])) == pytest.approx([0, 1 - np.log(2)])


def test_garch_sums_the_days_ahead():
    moves, numbers = np.zeros(501), Garch(0.0, 0.1, 0.1, 0.8)
    moves[:500:2], moves[1:500:2] = 0.01, -0.01
    ahead, failed = garch_ahead(moves, 2, lambda _: numbers)
    # the past has variance 1 and so has every day of it; day 500 stands still
    first = 0.1 + 0.8
    assert ahead[500] == pytest.approx((first + 0.1 + 0.9 * first) / 1e4)
    assert failed == 0


def test_garch_is_nearest_on_a_garch_market():
    nearest = 0
    for seed in range(6):
        ways = read(garch_market(seed), plain_fit)
        nearest += ways["garch"]["loss"] == min(ways[way]["loss"] for way in WAYS)
        assert ways["garch"]["range"][0] > 0
    assert nearest >= 5


def test_on_steady_volatility_nothing_beats_the_long_average_clearly():
    for seed in range(6):
        ways = read(np.random.default_rng(seed).normal(0, 0.01, 2500), plain_fit)
        assert ways["long"]["gap"] == 0
        assert ways["month"]["gap"] < 0 and ways["weighted"]["gap"] < 0
        assert abs(ways["garch"]["gap"]) < 0.01


@pytest.mark.parametrize("cut", [700, 1300])
def test_later_moves_change_no_earlier_forecast(cut):
    moves = garch_market(1, 1500)
    later = moves.copy()
    later[cut:] *= 4

    def fit(pct):
        return Garch(0.0, float(np.var(pct)) * 0.05, 0.1, 0.85)

    for make in (long_ahead, month_ahead, weighted_ahead, lambda m, d: garch_ahead(m, d, fit)[0]):
        assert np.array_equal(make(later, 10)[:cut], make(moves, 10)[:cut], equal_nan=True)


def test_a_fit_that_does_not_settle_keeps_last_years_numbers():
    moves, answers = garch_market(1, 1300), iter([None, TRUE, None, TRUE])
    ahead, failed = garch_ahead(moves, 10, lambda _: next(answers))
    assert failed == 2
    assert np.isnan(ahead[:752]).all() and np.isfinite(ahead[752:]).all()


def test_arch_finds_the_numbers_of_a_garch_market():
    arch = pytest.importorskip("arch")
    moves = garch_market(1, 5000)
    found = fit_garch(100 * moves)
    assert found.shock == pytest.approx(TRUE.shock, abs=0.03)
    assert found.carry == pytest.approx(TRUE.carry, abs=0.05)
    model = arch.arch_model(100 * moves, mean="Constant", vol="GARCH", p=1, q=1, rescale=False)
    fixed = model.fix([found.mean, found.base, found.shock, found.carry])
    known = float(fixed.forecast(horizon=10).variance.iloc[-1].sum()) / 1e4
    assert garch_ahead(moves, 10, lambda _: found)[0][-1] == pytest.approx(known, rel=1e-6)
