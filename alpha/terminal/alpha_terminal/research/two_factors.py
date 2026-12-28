"""Does a new ranking say anything that an old one does not already say?

Why it is built this way: two factors that rank the markets nearly alike both look good, and then
seem to be two reasons. So each day the part of the new ranking that the old ranking explains is
taken out, and only the rest is read. A copy, a stretched copy or the old ranking turned round
leaves nothing. Ranks are used because the thirds of a panel test see nothing else.

The ranks are first turned into normal scores (the value a bell curve has at that place), and a
curve of the third degree is fitted, not a straight line through the ranks. With the straight line
a factor that only borrowed from the old one still seemed to add something in about one of three
made-up cases, because the line misses the ends of the ranking. With this form it is one in twenty,
as a 95% range promises. Everything of day t comes from the two factor values of day t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from alpha_terminal.research.panel_stats import MIN_MARKETS

NOTHING = 1e-9  # what rounding leaves of a score
DEGREE = 3
MIN_IN_GRID = 27  # three markets in each of the nine cells


def shared(new: pd.DataFrame, old: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both factors as ranks from 0 to 1 among the markets that have both on that day."""
    both = np.isfinite(new.astype(float)) & np.isfinite(old.astype(float))
    return new.where(both).rank(axis=1, pct=True), old.where(both).rank(axis=1, pct=True)


def average_rank(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """The two rankings as one, with equal weight."""
    first, second = shared(new, old)
    return (first + second) / 2


def scores(ranks: pd.DataFrame) -> pd.DataFrame:
    """Ranks from 0 to 1 as normal scores: place r of n becomes the bell curve's (r - 0.5) / n."""
    count = ranks.notna().sum(axis=1).replace(0, np.nan)
    place = ranks.sub(0.5 / count, axis=0)
    return pd.DataFrame(norm.ppf(place), index=ranks.index, columns=ranks.columns)


def leftover(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """The new scores less what the old scores explain; a day where nothing is left is empty.

    A day with fewer than `MIN_MARKETS` markets that have both values is empty too.
    """
    first, second = (scores(frame) for frame in shared(new, old))
    y, x = first.to_numpy(), second.to_numpy()
    rest = np.full(y.shape, np.nan)
    for day in range(len(y)):
        held = np.flatnonzero(np.isfinite(x[day]))
        if len(held) < MIN_MARKETS:
            continue
        curve = np.vander(x[day, held], DEGREE + 1)
        found = np.linalg.lstsq(curve, y[day, held], rcond=None)[0]
        left = y[day, held] - curve @ found
        if np.abs(left).max() > NOTHING:
            rest[day, held] = left
    return pd.DataFrame(rest, index=first.index, columns=first.columns)


def alike(new: pd.DataFrame, old: pd.DataFrame) -> float:
    """The middle of the daily rank correlations between the two factors."""
    first, second = shared(new, old)
    return float(first.corrwith(second, axis=1).median())


def grid(new: pd.DataFrame, old: pd.DataFrame, fwd: pd.DataFrame, rows: list[int]) -> np.ndarray:
    """Mean next return of the nine groups: old third (row, low to high), then new third in it."""
    first, second = (frame.to_numpy(dtype=float) for frame in shared(new, old))
    after, found = fwd.to_numpy(dtype=float), []
    for day in rows:
        held = np.flatnonzero(np.isfinite(first[day]) & np.isfinite(after[day]))
        if len(held) < MIN_IN_GRID:
            continue
        outer = held[np.argsort(second[day, held], kind="stable")]
        cells = []
        for part in np.array_split(outer, 3):
            inner = part[np.argsort(first[day, part], kind="stable")]
            cells.append([after[day, cell].mean() for cell in np.array_split(inner, 3)])
        found.append(cells)
    return np.mean(found, axis=0) if found else np.full((3, 3), np.nan)
