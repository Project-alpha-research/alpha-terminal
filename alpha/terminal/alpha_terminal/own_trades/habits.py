"""What closed trades show about their owner: sizes of wins, holding times, the account's return.

Why it is built this way: each number is one a person can work out by hand.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.own_trades.read import OwnTrade


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def summary(trades: Sequence[OwnTrade]) -> dict:
    """Counts, means and holding times; a trade of exactly 0 is neither a win nor a loss."""
    pct = np.array([t.pct for t in trades])
    days = np.array([(t.closed - t.opened).total_seconds() / 86_400 for t in trades])
    won, lost = pct > 0, pct < 0
    return {
        "trades": len(trades),
        "won": int(won.sum()),
        "lost": int(lost.sum()),
        "expectancy_pct": _mean(pct),
        "mean_win_pct": _mean(pct[won]),
        "mean_loss_pct": _mean(pct[lost]),
        "money": float(sum(t.money for t in trades)),
        "days_won": float(np.median(days[won])) if won.any() else None,
        "days_lost": float(np.median(days[lost])) if lost.any() else None,
    }


def account_return(
    trades: Sequence[OwnTrade], moves: Sequence[tuple[pd.Timestamp, float]], start: float
) -> float | None:
    """The account's return in percent without deposits: each result over the money before it.

    A deposit changes the money that the next result is divided by, and is itself no return. None
    when the money was ever used up.
    """
    events = [(t.closed, 1, t.money) for t in trades] + [(at, 0, m) for at, m in moves]
    money, growth = float(start), 1.0
    for _, kind, amount in sorted(events, key=lambda e: (e[0], e[1])):
        if kind:
            if money <= 0:
                return None
            growth *= 1 + amount / money
        money += amount
    return 100.0 * (growth - 1)
