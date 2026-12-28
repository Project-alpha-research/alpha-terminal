"""The trade that cost the account most, when it is not the one with the largest loss in percent.

Why it is built this way: the result of a trade is a percent of the money in that trade. A script
that sets its own sizes can lose 10% on one share and 3% on most of the account, and the second is
the one the owner has to see. So each loss is also read as a share of the account at the last close
before the entry. A run that puts the whole account into every trade has one worst trade, the one
with the lowest percent. There a gap between that close and the entry could name another one, so
such a run is not asked. This describes finished trades and is never a signal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.recorded import Recorded, sizes_used
from alpha_terminal.text import day

WHOLE = 1e-6  # how far from the whole account rounding can leave a size
SAME = 1e-9  # relative: two costs this close are one and the same loss


@dataclass(frozen=True)
class AccountCost:
    place: int  # its position among the trades
    trade: dict
    share: float  # its result over the account, below 0

    def say(self) -> str:
        # A share of a small position would round to -0.0%.
        size = f"{self.share:+.1%}" if self.share <= -0.001 else f"{self.share:+.3%}"
        dates = f"{day(self.trade['entry_ts'])} to {day(self.trade['exit_ts'])}"
        return f"Cost the account most: {size} of the account, {dates}."


def other_worst(rec: Recorded, trades: Sequence[dict], equity: pd.Series) -> AccountCost | None:
    """The trade that cost the account most; None when it is the largest loss, or none lost.

    `equity` is the account at each close. A trade that began when nothing was left has no share.
    """
    if not trades:
        return None
    sizes = sizes_used({**rec.result, "trades": trades})
    if np.all(np.isnan(sizes) | (np.abs(sizes - 1) <= WHOLE)):
        return None
    before = np.searchsorted(equity.index, [trade["entry_ts"] for trade in trades])
    account = np.r_[rec.capital, equity.to_numpy()][before]  # the capital before the first close
    pnl = np.array([trade["pnl"] for trade in trades])
    share = np.divide(pnl, account, out=np.zeros(len(pnl)), where=account > 0)
    place = int(share.argmin())
    largest = share[np.argmin([trade["pnl_pct"] for trade in trades])]
    if share[place] >= 0 or largest - share[place] <= SAME * -share[place]:
        return None
    return AccountCost(place, trades[place], float(share[place]))
