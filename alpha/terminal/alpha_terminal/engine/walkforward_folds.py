"""Where the folds of a walk-forward lie: their bars, and the days of those bars.

Why it is built this way: the folds use the later part of the bars only, while the answer shows all
years. Bar numbers alone hide that, so each fold also gets its days and one note counts the bars
that are in no fold.
"""

from __future__ import annotations

import math

import numpy as np

from alpha_terminal.engine.state import note
from alpha_terminal.text import day

Fold = tuple[int, int, int, int]  # train_start, train_end, test_start, test_end (bar indexes)


def folds(n: int, folds: int, train: float) -> list[Fold]:
    """Their fold geometry; one fold fewer at a time while the bars do not fit; `[]` if none do."""
    # From the most bars could hold: a huge ask must not be counted down one at a time.
    for count in range(min(max(int(folds), 0), max(n, 0)), 0, -1):
        oos_len = math.floor(n * (1.0 - train) / count)
        if oos_len < 1:
            continue
        train_len = math.floor(oos_len * train / (1.0 - train) + 0.5)
        first_test_start = n - count * oos_len
        if train_len < 1 or first_test_start < train_len:
            continue
        starts = [first_test_start + k * oos_len for k in range(count)]
        return [(s - train_len, s - 1, s, s + oos_len - 1) for s in starts]
    return []


def add_days(rows: list[dict], window: np.ndarray) -> None:
    """Put the days beside the bar numbers of each fold, and say which bars the folds use."""
    for row in rows:
        for part, start, end in (
            ("Train", "trainStart", "trainEnd"),
            ("Test", "testStart", "testEnd"),
        ):
            row[f"alpha{part}From"] = day(int(window[row[start]]))
            row[f"alpha{part}To"] = day(int(window[row[end]]))
    if not rows:
        return
    first, last, before = rows[0], rows[-1], rows[0]["trainStart"]
    unused = f" The {before:,} bars before are in no fold." if before else ""
    if before == 1:
        unused = " The 1 bar before is in no fold."
    note(
        f"The folds choose settings on bars from {first['alphaTrainFrom']} and test them on "
        f"{first['alphaTestFrom']} to {last['alphaTestTo']}.{unused}"
    )
