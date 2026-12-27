"""The figures the parts of `luck_check` share: returns on the bars of the run, and their year.

Why it is built this way: a script may drop rows from its frame, and a late start has fewer bars.
Two results can be compared only over the same bars, so every return is first placed on the bar it
belongs to, by time. A bar without a return is a bar with the money in cash: its return is 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from alpha_terminal.engine.recorded import Recorded


def on_run_bars(bars: np.ndarray, times: Sequence[int], returns: Sequence[float]) -> np.ndarray:
    """The returns at `times`, one for each bar at the times `bars`; 0 where there is none."""
    placed = np.zeros(len(bars))
    placed[np.searchsorted(bars, np.asarray(times, dtype="int64"))] = returns
    return placed


def stored_returns(rec: Recorded) -> np.ndarray:
    """The return of the recorded run into each of its bars; the first bar has 0."""
    times, returns = rec.result["ts"], rec.result["returns"]
    return on_run_bars(rec.bars["ts"].to_numpy(dtype="int64"), times, returns)


def growth(returns: np.ndarray) -> np.ndarray:
    """What 1 became at each bar. An account at or below zero is gone and stays at 0."""
    return np.cumprod(np.maximum(1 + returns, 0.0))


def a_year(grown: float, years: float) -> float:
    """A growth over `years` as a return a year, in percent."""
    if years <= 0:
        return 0.0
    if grown <= 0:
        return -100.0
    return math.expm1(math.log(grown) / years) * 100


def year_figures(returns: np.ndarray, per_year: float) -> tuple[float, float | None]:
    """The return a year in percent and the Sharpe a year; None when they do not vary."""
    if len(returns) < 2 or not per_year > 0:
        return 0.0, None
    pct = a_year(float(growth(returns)[-1]), len(returns) / per_year)
    spread = float(np.std(returns, ddof=1)) if np.ptp(returns) > 0 else 0.0
    return pct, float(np.mean(returns)) / spread * math.sqrt(per_year) if spread > 0 else None
