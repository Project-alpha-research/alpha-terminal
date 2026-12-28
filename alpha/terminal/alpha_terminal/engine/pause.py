"""The line an idea would have made if it had been paused after a fall.

Why it is built this way: "stop when it falls 10%" sounds safe, but it also misses the recovery.
So the idea itself always runs on, on paper, and this second line only leaves out days. It pauses
the day after the always-on account closed `fall` below its highest close, and starts again the day
after that account has come back to within `back` of the high. Both are read from the always-on
account, because a paused one never recovers. Only closes before a day decide about that day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EDGE = 1e-9


@dataclass(frozen=True)
class Paused:
    returns: np.ndarray
    out: np.ndarray  # True on each day that was left out
    pauses: int


def pause_line(
    returns: np.ndarray, held: np.ndarray, *, fall: float, back: float, rate: float
) -> Paused:
    """`held` says for each day whether the idea carried a position into it.

    Leaving or taking back an open position pays `rate`, one side of the commission as a fraction.
    """
    returns, held = np.asarray(returns, dtype=float), np.asarray(held, dtype=bool)
    out, made = np.zeros(len(returns), dtype=bool), np.zeros(len(returns))
    worth = top = 1.0
    paused, pauses = False, 0
    for day, move in enumerate(returns):
        below = 1 - worth / top
        now = below >= (back if paused else fall) - EDGE
        cost = rate if now != paused and held[day] else 0.0
        pauses += int(now and not paused)
        paused = now
        out[day], made[day] = paused, (0.0 if paused else move) - cost
        worth *= 1 + move
        top = max(top, worth)
    return Paused(made, out, pauses)
