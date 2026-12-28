"""Lesson: one column that ranks markets, several columns with weights, and a hundred of noise.

The weights are learned on the first half of the days and read on the second, because a fit always
looks good on the days it was made from. The rank correlation comes from `panel_stats`, the
function behind the ranking test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.learn.lessons.market import paragraphs
from alpha_terminal.research.panel_stats import period_table
from alpha_terminal.text import table

TITLE = "A factor and a model"
QUESTION = "What is a factor, what is a model?"
CARD = "overfit"
SEED = 28  # of 40 seeds the one with the most usual figures
MARKETS, DAYS, HALF = 30, 120, 60
WEIGHT, NOISE = 0.1, 100


def _correlation(guess: np.ndarray, returns: np.ndarray, rows: range) -> float:
    """The mean rank correlation of a guess with the next return, over the days `rows`."""
    # `period_table` names the day after each row, so one empty day stands at the end.
    empty = np.full((1, MARKETS), np.nan)
    frames = [pd.DataFrame(np.vstack([values, empty])) for values in (guess, returns)]
    table, _ = period_table(*frames, list(rows))
    return float(table["ic"].mean())


def _model(columns: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """The guess of a model whose weights are learned on the first half only."""
    learned = columns[:HALF].reshape(-1, columns.shape[2])
    weights, *_ = np.linalg.lstsq(learned, returns[:HALF].ravel(), rcond=None)
    return columns @ weights


def figures(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    columns = rng.normal(size=(DAYS, MARKETS, 2 + NOISE))
    returns = WEIGHT * columns[:, :, :2].sum(axis=2) + rng.normal(size=(DAYS, MARKETS))
    guesses = {
        "factor": columns[:, :, 0],
        "model": _model(columns[:, :, :2], returns),
        "noise": _model(columns, returns),
    }
    halves = {"first": range(HALF), "second": range(HALF, DAYS)}
    return {
        f"{name}_{half}": _correlation(guess, returns, rows)
        for name, guess in guesses.items()
        for half, rows in halves.items()
    }


def run(seed: int = SEED) -> str:
    f = figures(seed)
    names = {
        "factor": "One factor",
        "model": "A model of 2 columns",
        "noise": f"The same with {NOISE} columns of noise",
    }
    rows = [["Rank correlation with the next return", "First half", "Second half"]]
    rows += [
        [label, f"{f[f'{name}_first']:.3f}", f"{f[f'{name}_second']:.3f}"]
        for name, label in names.items()
    ]
    return paragraphs(
        "A factor is one column that ranks markets, such as the return of the last year. A model "
        "weighs several columns.",
        f"Here are {MARKETS} made-up markets on {DAYS} days. Two columns each say a little about "
        "the next return. The weights are learned on the first half of the days only.",
        table(rows),
        f"The {NOISE} extra columns are pure noise. They raise the first figure, because a model "
        "with many columns learns the past by heart. They lower the second, on days it never saw.",
        "So read the part that did not help to choose, and ask how many columns were tried. The "
        "figures are before costs.",
    )
