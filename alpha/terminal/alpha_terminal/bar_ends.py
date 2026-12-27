"""The moment each bar ends: the one rule for what a bar can know and for which bar is unfinished.

Why it is built this way: bars carry their start only. A bar lasts the usual distance between bars,
so a Friday does not last until Monday; but it never ends after the next bar starts, because a
February read as 31 days would hold values of March. The last bar has no next one to stop it, so it
takes the shortest distance seen: with uneven distances its end can be early and not late. Only
two or three months of equal length tell nothing of a shorter one: a last February is then up to
three days late.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bar_ends(ts: pd.Series, *, lone: int = 0) -> pd.Series:
    """The end of each bar in epoch seconds, from its start in epoch seconds.

    `lone` is the length in seconds of a bar that is alone: nothing in the bars tells it.
    """
    starts, place = np.unique(ts.to_numpy(), return_inverse=True)
    steps = np.diff(starts)
    if not len(steps):
        return ts + lone
    lengths, counts = np.unique(steps, return_counts=True)
    # The first of the most common distances is the shortest of them.
    usual = lengths[counts.argmax()]
    ends = np.append(np.minimum(starts[:-1] + usual, starts[1:]), starts[-1] + lengths[0])
    return pd.Series(ends[place], index=ts.index)
