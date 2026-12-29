"""The small market a learning bot trades in: what it sees, what it may hold and what it earns.

It needs numpy only, so the terminal's own tests can check it on a machine without the lab, and the
terminal can use the same rules for the simple plans that the bot is compared with.

Why it is built this way: FinRL fills at the same close that it reads. Here a decision made at the
close of day t is filled at the open of t + 1 and held to the open where the next one is filled. So
the weights are carried twice: to the close of the next decision, which is what the bot is shown,
and on to the next open, where the turnover is counted. Shown the second, the bot would know a
price from after its decision.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

LOOK_BACKS = (5, 20, 60, 252)
SPREAD_DAYS = 60
FIRST = max(LOOK_BACKS)  # the first day with a whole look-back
SHARPNESS = 5  # with it an action from -1 to 1 can put nearly all the money in one fund
Wanted = np.ndarray | Callable[[int, np.ndarray], np.ndarray]


class Market:
    """Funds and cash. `opened` and `close` are (days, funds), `cost` a fraction of each side."""

    def __init__(self, opened: np.ndarray, close: np.ndarray, cost: float, every: int = 5) -> None:
        if not all((np.isfinite(prices) & (prices > 0)).all() for prices in (opened, close)):
            raise ValueError("Each fund needs a price above 0 on every day; choose common days.")
        self.opened, self.close, self.cost, self.every = opened, close, cost, every
        self.cash = np.r_[np.zeros(close.shape[1]), 1.0]

    def seen(self, t: int, weights: np.ndarray) -> np.ndarray:
        """What is known at the close of day t: four returns a fund in spreads, then `weights`."""
        if t < FIRST:
            raise ValueError(f"A decision needs {FIRST} earlier days, and day {t} has fewer.")
        recent = self.close[t - SPREAD_DAYS : t + 1]
        spread = (recent[1:] / recent[:-1] - 1).std(axis=0, ddof=1)
        # A fund whose price stood still has no spread; its return says nothing, so it reads 0.
        spread[spread == 0] = np.inf
        returns = [
            (self.close[t] / self.close[t - days] - 1) / (spread * np.sqrt(days))
            for days in LOOK_BACKS
        ]
        return np.r_[np.array(returns).T.ravel(), weights]

    @staticmethod
    def weights(action: np.ndarray) -> np.ndarray:
        """Weights above 0 that add up to 1, cash last, from one number of -1 to 1 for each."""
        # In 64 bits: the bot's own 32 bits would not add up to 1 closely enough.
        parts = np.exp(SHARPNESS * np.asarray(action, dtype=float))
        return parts / parts.sum()

    def step(self, t: int, held: np.ndarray, wanted: np.ndarray) -> tuple[float, np.ndarray, float]:
        """Growth to the next fill, the weights as they drifted up to it, and the turnover."""
        turnover = float(np.abs(wanted[:-1] - held[:-1]).sum())
        worth = self._worth(t, wanted, self.opened[t + 1 + self.every])
        growth = float((1 - self.cost * turnover) * worth.sum())
        return growth, worth / worth.sum(), turnover

    def at_next_close(self, t: int, wanted: np.ndarray) -> np.ndarray:
        """The weights bought after day t as they stand at the close of the next decision day."""
        worth = self._worth(t, wanted, self.close[t + self.every])
        return worth / worth.sum()

    def _worth(self, t: int, wanted: np.ndarray, prices: np.ndarray) -> np.ndarray:
        """What one unit of money, bought at the open of t + 1, is worth in each place."""
        return wanted * np.r_[prices / self.opened[t + 1], 1.0]

    def walk(
        self, decision_days: np.ndarray, wanted: Wanted
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Growth, turnover and the weights chosen, a step, from cash at the start.

        `wanted` is a table with a row a day, or a rule that is asked at each close with the day
        and the weights as they stand then.
        """
        if (np.diff(decision_days) != self.every).any():
            raise ValueError(f"The decision days must be {self.every} trading days apart.")
        held = shown = self.cash
        growth, turnover = np.empty(len(decision_days)), np.empty(len(decision_days))
        chosen = np.empty((len(decision_days), len(self.cash)))
        for n, t in enumerate(decision_days):
            chosen[n] = wanted(int(t), shown) if callable(wanted) else wanted[n]
            growth[n], held, turnover[n] = self.step(t, held, chosen[n])
            shown = self.at_next_close(t, chosen[n])
        return growth, turnover, chosen

    def split(
        self, days: np.ndarray, learn_until: object, gap: int = FIRST
    ) -> tuple[np.ndarray, np.ndarray]:
        """Row numbers of the decision days to learn from and of those to read.

        `days` holds the date of each row, in order. The gap is counted from `learn_until`, not
        from the last outcome before it, so no look-back of a read day touches the learned years.
        """
        last = int(np.searchsorted(days, learn_until, side="right")) - 1
        learn = np.arange(FIRST, last - self.every, self.every)
        read = np.arange(max(FIRST, last + gap + 1), len(days) - 1 - self.every, self.every)
        return learn, read
