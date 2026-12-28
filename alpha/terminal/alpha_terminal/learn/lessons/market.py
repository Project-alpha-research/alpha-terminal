"""What the lessons share: made-up prices, one rule run on them, and the shape of the text.

Why it is built this way: a lesson must show what a report shows, so the rule goes through ALPHA's
own engine. The run is inner work of the call "lesson", and inner work is never recorded.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd

from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call

FIRST_DAY = 1577836800  # 2020-01-01 00:00 UTC
DAY = 86400
CAPITAL = 100_000
WRAP = 88  # characters; a page of the Notebook shows as many on one line


def paragraphs(*parts: str) -> str:
    """The parts with an empty line between them; a part with its own line breaks keeps them."""
    return "\n\n".join(part if "\n" in part else textwrap.fill(part, WRAP) for part in parts)


def bars(returns: np.ndarray) -> pd.DataFrame:
    """Daily bars with these returns; each open is the close before, so a day moves inside it."""
    close = 100 * np.cumprod(1.0 + returns)
    opened = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": FIRST_DAY + np.arange(len(returns)) * DAY,
            "open": opened,
            "high": np.maximum(opened, close) * 1.002,
            "low": np.minimum(opened, close) * 0.998,
            "close": close,
            "volume": 1000.0,
        }
    )


def following(draws: np.ndarray, share: float) -> np.ndarray:
    """Returns in which each day takes `share` of the day before and adds its own draw."""
    found = np.array(draws, dtype=float)
    for day in range(1, len(found)):
        found[day] += share * found[day - 1]
    return found


def backtest(script: str, frame: pd.DataFrame, cost_pct: float) -> dict:
    """The figures of one run at `cost_pct` percent a side. No ledger row is written."""
    options = {"commission_pct": cost_pct, "capital": CAPITAL}
    with call("lesson"):
        result = AlphaEngine().run(script, frame.copy(), "MADE-UP", "1d", options, {})
    return {
        "net": float(result.net_profit),
        "paid": float(result.stats["alphaCostTotal"]),
        "trades": len(result.trades),
        "sharpe": float(result.stats["sharpeRatio"]),
    }


# The last trade is closed on the last bar. Left out, it would come and go with the bars that the
# look-ahead check hides, and an honest rule could be flagged.
HOLD_WHILE = """state = {condition}
trades = []; e = None
for i in range({warmup}, len(df) - 1):
    if e is None and state[i]: e = i + 1
    elif e is not None and not state[i]:
        trades.append({{"entry_i": e, "exit_i": i + 1}}); e = None
if e is not None and e < len(df) - 1: trades.append({{"entry_i": e, "exit_i": len(df) - 1}})"""


def hold_while(condition: str, warmup: int) -> str:
    """A script that holds from the next open while `condition` is true at the close."""
    return HOLD_WHILE.format(condition=condition, warmup=warmup)
