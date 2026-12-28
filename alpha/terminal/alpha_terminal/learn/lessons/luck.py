"""Lesson: the best of a hundred rules without any skill, beside what the formula expects.

Each rule is long or short by a coin toss, so no rule knows anything. A rule that is long or out
would not do: such rules all follow the market, resemble each other, and their best one is lower
than the formula for independent tries says.
"""

from __future__ import annotations

import numpy as np

from alpha_terminal.learn.lessons.market import paragraphs
from alpha_terminal.text import table
from alpha_validation.dsr import deflated_sharpe, expected_max_sharpe

TITLE = "Luck"
QUESTION = "How good is the best of many empty tries?"
CARD = "deflated-sharpe"
SEED = 24  # of 40 seeds the one with the most usual figures
DAYS, RULES = 1000, 100
FIRST = (1, 10, 100)  # the best of the first so many rules


def figures(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0, 0.01, DAYS)
    sides = rng.choice([-1.0, 1.0], size=(RULES, DAYS))
    made = sides * market
    sharpes = made.mean(axis=1) / made.std(axis=1, ddof=1)
    best = made[int(np.argmax(sharpes))]
    return {
        "best": {n: float(sharpes[:n].max()) for n in FIRST},
        # A Sharpe a day over so many days without skill has a variance of one over the days.
        "expected": {n: expected_max_sharpe(1 / DAYS, n) for n in FIRST},
        "alone": deflated_sharpe(best).dsr,
        "deflated": deflated_sharpe(best, trial_sharpes=sharpes).dsr,
    }


def run(seed: int = SEED) -> str:
    f = figures(seed)
    rows = [["Rules tried", "Best Sharpe a day", "Expected from luck alone"]]
    rows += [[str(n), f"{f['best'][n]:.3f}", f"{f['expected'][n]:.3f}"] for n in FIRST]
    return paragraphs(
        f"{RULES} made-up rules trade one made-up market for {DAYS:,} days. Each is long or short "
        "by the toss of a coin, so none of them knows anything.",
        table(rows),
        "The more rules you try, the better the best one looks. Nothing was learned on the way.",
        "Shown alone, the best rule looks real: the chance that its true Sharpe is above zero "
        f"reads {f['alone'] * 100:.1f}%. The deflated Sharpe counts all {RULES} tries and gives "
        f"{f['deflated'] * 100:.1f}%. That is why ALPHA counts every try you make on a market, "
        "also the ones you would rather forget. The figures are before costs.",
    )
