"""Lesson: one rule that reads tomorrow's close, and what the look-ahead check says about it.

An inner run does not make that check, so the lesson calls it, on the trades that the engine's own
reader made. Each open is the close before: then a day moves between its open and its close, and a
rule that knows the close has something to steal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lse_terminal.backtest.runner import _DEFAULT_TIMEOUT

from alpha_terminal.engine.lookahead import DEFAULT_CHECKS, check
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.learn.lessons.market import backtest, bars, hold_while, paragraphs
from alpha_terminal.text import table

TITLE = "Leaks"
QUESTION = "What does cheating look like?"
CARD = "look-ahead"
SEED = 7
DAYS = 1500
RULES = {
    "honest": ("Knows today's close", "df.close > df.close.rolling(20).mean()"),
    "cheat": ("Knows tomorrow's close", "df.close.shift(-1) > df.close.rolling(20).mean()"),
}


def _flags(script: str, frame: pd.DataFrame) -> tuple[int, int]:
    """The cut points where the script's earlier trades moved, and how many were tried."""
    engine = AlphaEngine()
    with call("lesson"):
        seen = frame.copy()
        raw, _ = engine._execute(script, seen, {}, {}, _DEFAULT_TIMEOUT)
        trades = engine._normalize(raw, seen)
        found = check(engine, script, frame, {}, {}, _DEFAULT_TIMEOUT, trades, DEFAULT_CHECKS)
    return found.flagged_cuts, found.checked


def figures(seed: int) -> dict:
    frame = bars(np.random.default_rng(seed).normal(0.0, 0.01, DAYS))
    found = {}
    for name, (_, condition) in RULES.items():
        script = hold_while(condition, 20)
        flags, tried = _flags(script, frame)
        found[name] = {**backtest(script, frame, 0.0), "flags": flags, "tried": tried}
    return found


def run(seed: int = SEED) -> str:
    found = figures(seed)
    rows = [["The same rule", "Sharpe a year", "Look-ahead check"]]
    for name, (label, _) in RULES.items():
        got = found[name]
        moved = f"{got['flags']} of {got['tried']} cut points moved"
        rows.append([label, f"{got['sharpe']:.2f}", moved])
    return paragraphs(
        f"One rule on {DAYS:,} made-up days that move by chance alone: hold while the close is "
        "above its 20-day mean. It runs twice. The second time one word in the code reads the "
        "close of the next day, a mistake that is easy to make.",
        table(rows),
        "There is nothing to earn in these prices, so the second Sharpe is made by the mistake "
        "alone. The check changes later bars and looks if earlier trades change. An honest "
        "rule decides the same with other later bars.",
        "The check tries some bars and not all, so a clean check is a good sign and no more. A "
        "Sharpe that looks too good is the other sign. The figures are before costs.",
    )
