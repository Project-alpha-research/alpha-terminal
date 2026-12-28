"""Lesson: a list that holds only the stocks that are left makes holding look better than it was.

The stocks move by chance alone and none has an edge, so the gap between the two means comes only
from who is missing. `forward_returns` is the function of the ranking test: a stock without a last
price gives no return there, which is how the losers drop out of a real test without a word.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.learn.lessons.market import paragraphs
from alpha_terminal.research.panel_stats import forward_returns

TITLE = "Missing data"
QUESTION = "What if the losers are missing?"
CARD = "bars"
SEED = 31  # of 40 seeds the one with the most usual figures
STOCKS, LEAVE = 60, 20
DAYS, LEAVE_DAY = 750, 500


def figures(seed: int) -> dict:
    moves = np.random.default_rng(seed).normal(0.0, 0.02, (DAYS, STOCKS))
    prices = pd.DataFrame(100 * np.cumprod(1.0 + moves, axis=0))
    gone = prices.iloc[LEAVE_DAY].nsmallest(LEAVE).index
    listed = prices.copy()
    listed.loc[listed.index > LEAVE_DAY, gone] = np.nan
    horizon = DAYS - 2  # bought at the second open, sold at the last one
    left = forward_returns(listed, horizon).iloc[0]
    # Whoever held a stock that left has its last price in cash.
    everyone = forward_returns(listed.ffill(), horizon).iloc[0]
    return {
        "all": int(everyone.count()),
        "left": int(left.count()),
        "all_mean": float(everyone.mean()) * 100,
        "left_mean": float(left.mean()) * 100,
        "gone_mean": float(everyone[gone].mean()) * 100,
    }


def run(seed: int = SEED) -> str:
    f = figures(seed)
    return paragraphs(
        f"{f['all']} made-up stocks move by chance alone for {DAYS} days, so nobody can choose "
        f"well among them. After {LEAVE_DAY} days the {LEAVE} lowest leave the exchange.",
        f"Mean return of holding all {f['all']}: {f['all_mean']:.1f}%\n"
        f"Mean return of the {f['left']} that are left: {f['left_mean']:.1f}%\n"
        f"Mean return of the {LEAVE} that left: {f['gone_mean']:.1f}%",
        "The second figure is higher, and nobody was skilled. The list was made at the end, so it "
        "knows who stayed.",
        "ALPHA's stock list holds survivors only as well, so a test on it looks better than life "
        "did. Read such a test beside holding the same list, not beside zero. The figures here "
        "are before costs.",
    )
