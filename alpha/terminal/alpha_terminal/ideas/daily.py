"""The daily returns that are stored for an idea: those of its run, and its days on paper.

One reader for all who set ideas beside each other: `ideas/together.py` and the second look of the
edge hunt (`hunt/held.py`). Nothing is run again. A day is a UTC day, told by its number.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from alpha_terminal.engine.run_store import load_result
from alpha_terminal.follow.book import GONE, newest_seen

DAY = 86400


def stored_returns(sha: str) -> tuple[np.ndarray, np.ndarray]:
    """The days and returns of a stored result, rising; a day may come more than once."""
    result = load_result(sha)
    days = np.array(result["ts"], dtype="int64") // DAY
    return days, np.array(result["returns"], dtype="float64")


def paper_returns(rows: Iterable[Mapping], follow_id: str) -> tuple[np.ndarray, np.ndarray]:
    """The days on paper with their newest value; a day that lost its bar has no data."""
    seen = newest_seen(rows, follow_id)
    seen = {on: value for on, value in seen.items() if value.position != GONE.position}
    days = np.array(list(seen), dtype="datetime64[D]").astype("int64")
    return days, np.array([value.ret for value in seen.values()], dtype="float64")


def compounded(days: np.ndarray, returns: np.ndarray, common: np.ndarray) -> np.ndarray:
    """One return for each common day, with the returns since the common day before it."""
    place = np.searchsorted(common, days)
    used = (days >= common[0]) & (place < len(common))
    growth = np.ones(len(common))
    np.multiply.at(growth, place[used], 1 + returns[used])
    return growth - 1
