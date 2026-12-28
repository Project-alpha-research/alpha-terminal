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

    A deposit or withdrawal is itself no return. It changes the money that a result is divided by
    only when it came before that trade was opened, or at that moment: a trade did not work with
    money that came later. None when the money a result is divided by is 0 or less.
    """
    money, growth = float(start), 1.0
    for trade in sorted(trades, key=lambda t: t.closed):
        # The moves up to the opening, and the results of the trades closed before this one.
        base = money + sum(amount for at, amount in moves if at <= trade.opened)
        if base <= 0:
            return None
        growth *= 1 + trade.money / base
        money += trade.money
    return 100.0 * (growth - 1)
