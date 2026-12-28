"""Which days train the model, which days stop it, and which days it is then read on.

Why it is built this way: a label at day t is the return from the open of t+1 to the open of
t+1+horizon, so the days just before a split know prices from after it. `horizon + 1` days are left
out on each side of the days that stop the training: every price a model was fitted on is older
than the first bar of the days it is stopped on, and those are older than the days it is read on.
One model is fitted a calendar year, on all the days before it, as a user would who refits in
January.
"""

from __future__ import annotations

import pandas as pd

TRAIN_DAYS = 504  # two years of trading days before the first split, as in Project-ALPHA
VALID_DAYS = 120


def days_needed(horizon: int) -> int:
    """Days before the first day that can be read."""
    return TRAIN_DAYS + VALID_DAYS + 2 * (horizon + 1)


def _fold(first: int, end: int, horizon: int) -> dict:
    gap = horizon + 1
    valid_end = first - gap
    train_end = valid_end - VALID_DAYS - gap
    return {
        "train": [0, train_end],
        "valid": [valid_end - VALID_DAYS, valid_end],
        "read": [first, end],
    }


def yearly_folds(days: pd.DatetimeIndex, horizon: int) -> list[dict]:
    """One split a calendar year, from the first day with enough days before it."""
    start = days_needed(horizon)
    years = days.year
    starts = [i for i in range(start, len(days)) if i == start or years[i] != years[i - 1]]
    return [_fold(a, b, horizon) for a, b in zip(starts, [*starts[1:], len(days)], strict=True)]


def today_fold(days: pd.DatetimeIndex, horizon: int) -> dict:
    """The split that reads the last day alone, fitted on every day whose outcome is known."""
    return _fold(len(days) - 1, len(days), horizon)
