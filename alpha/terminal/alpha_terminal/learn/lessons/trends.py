"""Lesson: why trends may last, and one rule on prices that have a trend and on prices that do not.

Both series use the same draws, so the only difference between them is that in one each day takes a
part of the day before.
"""

from __future__ import annotations

import numpy as np

from alpha_terminal.learn.lessons.market import (
    backtest,
    bars,
    following,
    hold_while,
    paragraphs,
)
from alpha_terminal.text import table

TITLE = "Trends"
QUESTION = "Why may trends last?"
CARD = "earlier-recent"
SEED = 31  # of 40 seeds the one with the most usual figures
DAYS = 1500
SHARES = {"follow": 0.15, "none": 0.0}
LABELS = {"follow": "Each day takes 0.15 of the day before", "none": "Each day stands alone"}
GO_ON = (
    "\nMomentum before and after it was published: "
    "from alpha_terminal.ideas.published_returns import published; print(published('momentum'))"
)
ASK = 'Momentum before and after it was published: ask "Does momentum still work since then?"'
RULE = hold_while("df.close > df.close.rolling(10).mean()", 10)


def figures(seed: int) -> dict:
    draws = np.random.default_rng(seed).normal(0.0, 0.01, DAYS)
    return {
        name: backtest(RULE, bars(following(draws, share)), 0.0) for name, share in SHARES.items()
    }


def run(seed: int = SEED) -> str:
    found = figures(seed)
    rows = [["Made-up prices", "Trades", "Sharpe a year"]]
    rows += [
        [LABELS[name], str(got["trades"]), f"{got['sharpe']:.2f}"] for name, got in found.items()
    ]
    return paragraphs(
        "Three reasons people give: news is taken in slowly; people buy what others buy; large "
        "holders trade in pieces over many days. One reason against: once a trend is known, "
        "others take it, and it fades.",
        f"Here is one rule on two made-up series of {DAYS:,} days: hold while the close is above "
        "its 10-day mean. Both series use the same draws. The figures are before costs.",
        table(rows),
        "The rule earns more where one day follows another. So it is the market that decides if a "
        "trend rule can earn. In real prices that tie is small, it comes and goes, and costs are "
        "taken from it.",
    )
