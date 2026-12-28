"""The figures of ideas on their common days: how the returns correlate, and what each one made.

Why it is built this way: these are plain sums over arrays that know nothing of an idea, a run or
the journal, so they stand apart from `together.py`, which reads those and words the answer.
"""

from __future__ import annotations

import math

import numpy as np

from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import curve_figures, measured_bars_per_year
from alpha_terminal.engine.walkforward import sharpe

DAY = 86400
STILL = 1e-12  # a spread below this is rounding: the series does not move


def correlations(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The correlation matrix, nan for an idea that does not move, and which ideas move."""
    moves = returns.std(axis=1, ddof=1) > STILL
    found = np.full((len(returns), len(returns)), np.nan)
    if moves.any():
        found[np.ix_(moves, moves)] = np.corrcoef(returns[moves])
    return found, moves


def figures(common: np.ndarray, returns: np.ndarray) -> dict:
    """Return a year, volatility, Sharpe and deepest fall; None for one that is not defined."""
    stamps = common * float(DAY)
    equity = np.cumprod(1 + returns)
    with call("look"):  # the notes of the curve go into the call state
        year, _, fall = curve_figures(np.c_[stamps, equity].tolist(), 1.0, float(equity[-1]))
    root = math.sqrt(measured_bars_per_year(stamps) or 0.0)
    spread = float(np.std(returns, ddof=1))
    return {
        "year_pct": year if math.isfinite(year) else None,
        "volatility_pct": spread * root * 100,
        "sharpe": sharpe(returns) * root if spread > STILL else None,
        "worst_fall_pct": fall,
    }
