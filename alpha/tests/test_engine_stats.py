"""The engine's own statistics: bars per year measured from the run's bars, and the degenerate runs.

Expected values are plain formulas and worked numbers written here, not a call into the code under
test. Every run passes `commission_pct: 0` so the default cost of a later order cannot move them.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.stats import measured_bars_per_year

DAY = 86400
BASE = 1577836800  # 2020-01-01 UTC
NO_COST = {"commission_pct": 0}


def f10(n: int = 10) -> pd.DataFrame:
    i = np.arange(n)
    open_ = 100.0 + i
    return pd.DataFrame(
        {
            "ts": BASE + i * DAY,
            "open": open_,
            "high": open_ + 2,
            "low": open_ - 2,
            "close": open_ + 1,
            "volume": 1000.0,
        }
    )


def run(script: str, candles: pd.DataFrame | None = None, **options):
    candles = f10() if candles is None else candles
    return AlphaEngine().run(script, candles, "T", "1d", options={**NO_COST, **options})


def all_numbers(stats: dict):
    for key, value in stats.items():
        if isinstance(value, dict):
            yield from all_numbers(value)
        elif isinstance(value, int | float) and not isinstance(value, bool):
            yield key, value


def test_bars_per_year_of_a_series_with_weekend_gaps_is_lower_than_365() -> None:
    ts = np.array([0, 1, 2, 3, 6, 7]) * DAY
    assert measured_bars_per_year(ts) == pytest.approx(5 * 365.25 / 7, rel=1e-12)


def test_bars_per_year_of_gap_free_daily_times_is_their_year() -> None:
    ts = BASE + np.arange(1096) * DAY
    assert measured_bars_per_year(ts) == pytest.approx(365.25, rel=1e-12)


def test_bars_per_year_of_gap_free_hourly_times() -> None:
    ts = BASE + np.arange(100) * 3600
    assert measured_bars_per_year(ts) == pytest.approx(365.25 * 24, rel=1e-12)


def test_bars_per_year_is_none_for_one_time_or_equal_times() -> None:
    assert measured_bars_per_year(np.array([BASE])) is None
    assert measured_bars_per_year(np.array([BASE, BASE])) is None


def test_returns_that_do_not_vary_give_sharpe_zero_and_a_plain_note() -> None:
    result = run("trades = []")
    assert result.stats["sharpeRatio"] == 0.0
    assert "Sharpe is not defined" in result.stats["alphaNotes"]


def test_equity_at_or_below_zero_stops_the_readings_and_stays_finite() -> None:
    script = 'trades = [{"entry_i": 1, "exit_i": 8, "dir": "short", "qty": 20000}]'
    result = run(script, extended_stats=True)
    numbers = list(all_numbers(result.stats))
    assert numbers
    assert all(math.isfinite(v) for _, v in numbers), numbers
    assert result.final_equity == pytest.approx(-40000.0)
    assert "Equity reached zero or below on 2020-01-06" in result.stats["alphaNotes"]
    assert result.stats["extended"]["annualizedReturn"] == -100.0


def test_a_single_bar_gives_zero_figures_and_says_why() -> None:
    result = run("trades = []", f10().iloc[:1])
    assert result.stats["alphaBarsPerYear"] == 0.0
    assert result.stats["alphaSharpeBasis"] == ""
    assert "need at least two bars" in result.stats["alphaNotes"]


def test_the_measured_figure_and_its_basis_are_read_on_the_result() -> None:
    result = run('trades = [{"entry_i": 0, "exit_i": 9}]')
    assert result.stats["alphaBarsPerYear"] == pytest.approx(365.25, rel=1e-12)
    assert result.stats["alphaSharpeBasis"] == "measured: 9 bar steps over 9.0 days"


def test_the_worst_fall_counts_the_first_bar_from_the_starting_money() -> None:
    close = np.r_[60.0, 60.0 + 5.0 * np.arange(1, 12)]  # it opens at 100, closes at 60, then rises
    open_ = np.r_[100.0, close[:-1]]
    candles = f10(12).assign(
        open=open_, high=np.maximum(open_, close), low=np.minimum(open_, close), close=close
    )
    result = run('trades = [{"entry_i": 0, "exit_i": 11}]', candles)
    stats = result.stats
    assert stats["maxDrawdown"] == pytest.approx(40000.0)
    assert stats["maxDrawdownPct"] == pytest.approx(40.0)
    assert stats["alphaHoldMaxDrawdownPct"] == pytest.approx(40.0)
    assert stats["alphaEarlierMaxDrawdownPct"] == pytest.approx(40.0)
    assert stats["alphaRecentMaxDrawdownPct"] == 0.0
    # The first bar's own return stays out of the Sharpe.
    equity = np.array([e for _, e in result.equity_curve])
    rets = np.diff(equity) / equity[:-1]
    assert stats["sharpeRatio"] == pytest.approx(
        rets.mean() / rets.std(ddof=1) * math.sqrt(365.25), rel=1e-12
    )
