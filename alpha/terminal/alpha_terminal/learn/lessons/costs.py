"""Lesson: the same small edge with many trades and with few, at three costs.

In these prices each day takes a little of the day before, so both rules gain before costs. The
lesson is about what the trades take away, so the edge itself is given.
"""

from __future__ import annotations

import numpy as np

from alpha_terminal.engine.checks import break_even_cost
from alpha_terminal.learn.lessons.market import (
    CAPITAL,
    backtest,
    bars,
    following,
    hold_while,
    paragraphs,
)
from alpha_terminal.text import table

TITLE = "Costs"
QUESTION = "What do costs do?"
CARD = "costs"
SEED = 30  # of 40 seeds the one with the most usual figures
DAYS = 1000
COSTS = (0.0, 0.05, 0.20)
RULES = {
    "often": ("Holds after a day that rose", hold_while("df.close > df.open", 1)),
    "seldom": (
        "Holds above its 100-day mean",
        hold_while("df.close > df.close.rolling(100).mean()", 100),
    ),
}


def figures(seed: int) -> dict:
    draws = np.random.default_rng(seed).normal(0.0004, 0.01, DAYS)
    frame = bars(following(draws, 0.15))
    found: dict = {
        name: {pct: backtest(script, frame, pct) for pct in COSTS}
        for name, (_, script) in RULES.items()
    }
    for runs in found.values():
        runs["even"] = break_even_cost(runs[0.05]["net"], runs[0.05]["paid"], 0.05)
    return found


def _even(name: str, runs: dict) -> str:
    label = RULES[name][0]
    if runs["even"] is None:
        return f"{label}: no profit before costs, so there is no break-even cost."
    return f"{label}: its profit would be gone at about {runs['even']:.2f}% a side."


def run(seed: int = SEED) -> str:
    found = figures(seed)
    dear = {name: runs[COSTS[-1]] for name, runs in found.items()}
    rows = [["Rule", "Trades", "Cost a side", "Net profit", "Paid in costs"]]
    for name, (label, _) in RULES.items():
        for pct in COSTS:
            got = found[name][pct]
            cells = [f"{got['net']:,.0f}", f"{got['paid']:,.0f}"]
            rows.append([label, str(got["trades"]), f"{pct:.2f}%", *cells])
    return paragraphs(
        f"Two rules trade the same made-up prices over {DAYS:,} days, each with {CAPITAL:,} at "
        "the start. In these prices a day often follows the day before, so there is something to "
        "earn.",
        table(rows),
        "\n".join(_even(name, runs) for name, runs in found.items()),
        "Only the cost changes from row to row. Every trade pays twice, once in and once out. At "
        f"{COSTS[-1]:.2f}% a side the rule with {dear['often']['trades']} trades paid "
        f"{dear['often']['paid']:,.0f}, and the rule with {dear['seldom']['trades']} trades paid "
        f"{dear['seldom']['paid']:,.0f}. A larger edge for each trade, or fewer trades, is what "
        "stands against costs.",
    )
