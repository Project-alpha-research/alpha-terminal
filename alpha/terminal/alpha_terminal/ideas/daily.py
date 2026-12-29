"""The daily returns that are stored for an idea: those of its run, and its days on paper.

One reader for all who set ideas beside each other: `ideas/together.py` and the second look of the
edge hunt (`hunt/held.py`). Nothing is run again. A day is a UTC day, told by its number.
`figures` reads such returns on the days that several ideas share.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np

from alpha_terminal.engine.run_store import load_result
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import curve_figures, measured_bars_per_year, sharpe_per_bar
from alpha_terminal.follow.book import paper_days

DAY = 86400


def stored_returns(sha: str) -> tuple[np.ndarray, np.ndarray]:
    """The days and returns of a stored result, rising; a day may come more than once."""
    result = load_result(sha)
    days = np.array(result["ts"], dtype="int64") // DAY
    return days, np.array(result["returns"], dtype="float64")


def paper_returns(rows: Iterable[Mapping], follow_id: str) -> tuple[np.ndarray, np.ndarray]:
    """The days as the paper account counts them; a day that lost its bar has no data."""
    paper = paper_days(rows, follow_id)
    made = {on: ret for on, ret in paper.returns.items() if on not in paper.gone}
    days = np.array(list(made), dtype="datetime64[D]").astype("int64")
    return days, np.array(list(made.values()), dtype="float64")


def compounded(days: np.ndarray, returns: np.ndarray, common: np.ndarray) -> np.ndarray:
    """One return for each common day, with the returns since the common day before it."""
    place = np.searchsorted(common, days)
    used = (days >= common[0]) & (place < len(common))
    growth = np.ones(len(common))
    np.multiply.at(growth, place[used], 1 + returns[used])
    return growth - 1


def figures(common: np.ndarray, returns: np.ndarray) -> dict:
    """Return a year, volatility, Sharpe and deepest fall; None for one that is not defined."""
    stamps = common * float(DAY)
    equity = np.cumprod(1 + returns)
    with call("look"):  # the notes of the curve go into the call state
        year, _, fall = curve_figures(np.c_[stamps, equity].tolist(), 1.0, float(equity[-1]))
    root = math.sqrt(measured_bars_per_year(stamps) or 0.0)
    per_bar = sharpe_per_bar(returns)
    return {
        "year_pct": year if math.isfinite(year) else None,
        "volatility_pct": float(np.std(returns, ddof=1)) * root * 100,
        "sharpe": None if per_bar is None else per_bar * root,
        "worst_fall_pct": fall,
    }
