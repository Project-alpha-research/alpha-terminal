"""Where the folds of a walk-forward lie: their bars, and the days of those bars.

Why it is built this way: the folds use the later part of the bars only, while the answer shows all
years. Bar numbers alone hide that, so each fold also gets its days and one note counts the bars
that are in no fold. Holding the market stands beside each fold, because the profit of the chosen
settings cannot be read without it. It is one position over all bars, cut as the settings are cut:
bought anew in each fold it would pay its costs again and miss the jump over the night before.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from alpha_terminal.engine.benchmarks import hold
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


def fresh_net(equity: np.ndarray, capital: float, start: int, end: int) -> float:
    """The profit of bars `start` to `end` in money, as if the slice began with the capital.

    The one long run has grown or shrunk before the slice, and its own money would weigh each fold
    by what came before it. With no money left before the slice there is nothing to earn on.
    """
    before = capital if start == 0 else float(equity[start - 1])
    return capital * (float(equity[end]) / before - 1.0) if before > 0.0 else 0.0


def add_holding(answer: dict, df: pd.DataFrame, capital: float, side_rate: float) -> None:
    """Put the profit of holding the test bars beside that of the chosen settings, and say both.

    Each fold starts with the capital and at the close before its first test bar, as `oosNetProfit`
    does.
    """
    rows = answer["folds"]
    if not rows:
        return
    held = np.array([equity for _, equity in hold(df, capital, side_rate).equity_curve])
    for row in rows:
        row["alphaHoldNetProfit"] = fresh_net(held, capital, row["testStart"], row["testEnd"])
    total = answer["alphaHoldOosNetProfit"] = sum(row["alphaHoldNetProfit"] for row in rows)
    # Rounded to whole numbers first, so that a sum just under 0 is not written as "-0".
    made, own = round(total), round(answer["totalOosNetProfit"])
    note(
        f"On the same test bars holding the market made {made:,}, and the chosen settings made "
        f"{own:,}, both {'after costs' if side_rate else 'not after costs'}. Random dates are not "
        "worked out for a walk-forward; a backtest of one setting shows them."
    )
