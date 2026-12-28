"""What differs in a panel of the small stocks: its last day, its sentence and a second cost.

Why it is built this way: a small stock is read once a week, so the files end on different days.
Ranked as they are, the last periods would hold only the few names read last. And a commission of
0.10% a side says less here, because the gap between buyer and seller is wider; so the figures after
costs are given a second time at a higher one. It is the same try, seen at two costs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.research import panel_stats

SECOND_COST_PCT = 0.5
_SHARED_BY_TENTHS = 9  # whole numbers: 0.9 times a count can miss it by a rounding


def end_together(bars: Mapping[str, pd.DataFrame], live: Sequence[str]) -> dict[str, pd.DataFrame]:
    """All markets cut at the newest day that at least 90% of the `live` ones have.

    Only the days count, never a price. When no day is shared so widely, nothing is cut.
    """
    if not live:
        return dict(bars)
    days, held_by = np.unique(
        np.concatenate([bars[symbol].index.to_numpy() for symbol in live]), return_counts=True
    )
    shared = days[held_by * 10 >= len(live) * _SHARED_BY_TENTHS]
    if not len(shared):
        return dict(bars)
    end = pd.Timestamp(shared[-1])
    return {symbol: frame.loc[:end] for symbol, frame in bars.items()}


def group_sentence(first_list_day: str | None) -> str:
    """What the owner must know about this group; the day is the first one with a small list."""
    before = f"before {first_list_day}" if first_list_day else "earlier"
    return (
        "1,000 smaller US stocks, ranks 301 to 1,300 by today's traded value: today's list, "
        f"chosen with hindsight. Stocks that failed {before} are missing, and that flatters small "
        f"stocks most. A smaller stock can cost more than {DEFAULT_COMMISSION_PCT:.2f}% a side, "
        "because the gap between buyer and seller is wider."
    )


def second_cost_readings(table: pd.DataFrame, per_year: float) -> dict:
    """The two figures after costs of a `period_table`, at the higher commission."""
    found = panel_stats.summarise(panel_stats.with_costs(table, SECOND_COST_PCT), per_year)
    return {
        "alphaPanelSecondCostPct": SECOND_COST_PCT,
        "alphaPanelSecondTopReturnPerYearPct": found["top_year"],
        "alphaPanelSecondTopMinusAllPerYearPct": found["spread_year"],
    }
