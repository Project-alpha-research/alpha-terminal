"""The extra numbers of a run against values worked out by hand."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.reports.numbers import (
    capture,
    expectancy,
    lo_sharpe,
    monthly,
    omega,
    recovery_factor,
    tail_ratio,
    ulcer_index,
)

DAY = 86400
JAN = 1577836800  # 2020-01-01


def trade(pnl_pct: float, stop: float | None = None) -> dict:
    return {"pnl": pnl_pct * 1000, "pnl_pct": pnl_pct, "entry_price": 100.0, "stop": stop}


def test_expectancy_in_r_uses_only_trades_with_a_stop() -> None:
    found = expectancy([trade(4.0, 98.0), trade(-2.0, 98.0), trade(-3.0)])
    assert found["r"] == pytest.approx(0.5)  # +2R and -1R
    assert found["r_trades"] == 2
    # The mean of 4, -2 and -3 is -1/3; the mean loss is 2.5.
    assert found["average_losses"] == pytest.approx(-1 / 3 / 2.5)
    assert expectancy([trade(4.0)]) == {"r": None, "r_trades": 0, "average_losses": None}


def test_omega_and_the_tail_ratio() -> None:
    assert omega(np.array([0.03, -0.01, 0.01, -0.01])) == pytest.approx(2.0)
    assert omega(np.array([0.01, 0.02])) is None
    ladder = np.arange(-50, 151) / 1000  # 5th percentile -0.04, 95th 0.14
    assert tail_ratio(ladder) == pytest.approx(3.5)
    assert tail_ratio(np.full(30, 0.01)) is None


def test_the_fall_numbers() -> None:
    equity = np.array([100.0, 110.0, 99.0, 104.5, 121.0])  # falls 0, 0, 10%, 5%, 0
    assert ulcer_index(equity) == pytest.approx(math.sqrt((0.1**2 + 0.05**2) / 5))
    assert recovery_factor(equity) == pytest.approx(21 / 11)
    assert recovery_factor(np.array([1.0, 2.0])) is None


def test_capture_counts_calendar_months() -> None:
    at = [JAN, JAN + DAY, JAN + 31 * DAY, JAN + 60 * DAY]  # two bars in January, then Feb, March
    market = pd.Series([0.0, 0.10, -0.10, 0.21], index=at)
    strategy = pd.Series([0.05, 0.0, -0.05, 0.0], index=at)
    assert monthly(market).tolist() == pytest.approx([0.10, -0.10, 0.21])
    found = capture(strategy, market)
    up = (math.sqrt(1.05 * 1.0) - 1) / (math.sqrt(1.10 * 1.21) - 1)
    assert (found["up_months"], found["down_months"]) == (2, 1)
    assert found["up"] == pytest.approx(up)
    assert found["down"] == pytest.approx(0.5)
    itself = capture(market, market)
    assert (itself["up"], itself["down"]) == (pytest.approx(1.0), pytest.approx(1.0))


def test_the_corrected_sharpe() -> None:
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0005, 0.01, 5000)
    plain = noise.mean() / noise.std(ddof=1) * math.sqrt(252)
    assert lo_sharpe(noise, 252) == pytest.approx(plain, rel=0.1)
    smooth = pd.Series(noise).rolling(5).mean().dropna().to_numpy()
    flattered = smooth.mean() / smooth.std(ddof=1) * math.sqrt(252)
    assert flattered > 2 * plain
    assert lo_sharpe(smooth, 252) == pytest.approx(plain, rel=0.15)
    assert lo_sharpe(np.full(10, 0.01), 252) is None
