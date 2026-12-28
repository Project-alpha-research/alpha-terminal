"""Did the source change closes it had sent before? Two copies of one market's bars, side by side.

Why it is built this way: a result can move because the vendor corrected old prices, and nobody sees
that in the result. Only days that both copies hold are compared: the history loses its first day
every day and gains a new last one, and neither is a change. A split moves all closes before it by
one ratio, so the closes are compared after taking out the usual ratio of the two copies. Where a
split lies inside the common days there are two usual ratios, so each day may match either end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ENDS = 20  # days at each end that set the usual ratio there


@dataclass(frozen=True)
class ChangedBars:
    common: int  # days that both copies hold
    changed: tuple[int, ...]  # epoch seconds of each common day whose close differs


def changed_closes(old: pd.DataFrame, new: pd.DataFrame, *, tolerance: float = 1e-3) -> ChangedBars:
    """The common days whose close differs by more than `tolerance` (0.001 is 0.1%)."""
    pair = pd.concat(
        [frame.drop_duplicates("ts").set_index("ts")["close"] for frame in (old, new)],
        axis=1,
        join="inner",
    ).dropna()
    if pair.empty:
        return ChangedBars(0, ())
    ratio = (pair.iloc[:, 1] / pair.iloc[:, 0]).to_numpy(dtype="float64")
    usual = {float(np.median(part)) for part in (ratio[:ENDS], ratio[-ENDS:])}
    off = np.min([np.abs(ratio / one - 1) for one in usual], axis=0) > tolerance
    return ChangedBars(len(pair), tuple(int(t) for t in pair.index[off]))
