"""About how many separate bets several ideas are.

The number is 1 divided by the average of all squared entries of the correlation matrix, the
diagonal included: n / (sum of the squared eigenvalues / n). Equal ideas give 1, and n ideas that
have nothing to do with each other give n.

Why it is built this way: `together` and `mix` both say this number, so it is worked out once. An
idea that does not move has no correlation, so it is left out and not counted as a bet.
"""

from __future__ import annotations

import numpy as np

STILL = 1e-12  # a spread below this is rounding: the series does not move


def correlations(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The correlation matrix, nan for an idea that does not move, and which ideas move.

    `returns` has one row an idea.
    """
    moves = returns.std(axis=1, ddof=1) > STILL
    found = np.full((len(returns), len(returns)), np.nan)
    if moves.any():
        found[np.ix_(moves, moves)] = np.corrcoef(returns[moves])
    return found, moves


def separate_bets(returns: np.ndarray) -> float | None:
    """The number for the ideas that move; None when none does."""
    found, moves = correlations(returns)
    return float(1 / (found[np.ix_(moves, moves)] ** 2).mean()) if moves.any() else None
