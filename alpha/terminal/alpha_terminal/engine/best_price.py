"""Fills at the best price of their bar: a price that nobody knows before the bar ends.

"Sold at the high of the day" gives a fine Sharpe. The reruns of the look-ahead check see it only at
the few bars they widen, and not at all in a run that is too slow for them. So these fills are
counted on the trades as they are, which needs no rerun. The best price is the low for a purchase
and the high for a sale. A fill at the bar's open or close says nothing, as both are fair prices to
trade at, and a bar without a range has no best price.

An honest limit order can lie exactly on the high by chance: on made-up prices in cents that was 2%
of the fills at a price of 100 and 18% at a price of 8. So a run is suspected only when more than
half of at least `ENOUGH` fills on one side are at the best price. It is a flag, never a refusal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import FILL_TOLERANCE

ENOUGH = 10  # fills inside their bar on one side; fewer say little


@dataclass(frozen=True)
class BestPrice:
    """For each side: the fills at the best price, and all fills inside the bar."""

    entries: tuple[int, int] = (0, 0)
    exits: tuple[int, int] = (0, 0)

    def __add__(self, other: BestPrice) -> BestPrice:
        entries, exits = (
            (mine[0] + its[0], mine[1] + its[1])
            for mine, its in ((self.entries, other.entries), (self.exits, other.exits))
        )
        return BestPrice(entries, exits)

    @property
    def sentences(self) -> list[str]:
        """One for each side where most fills are at the best price."""
        return [
            f"Look-ahead suspected: {best} of {inside} {side} are at the best price of their bar. "
            "Nobody knows that price before the bar ends."
            for side, (best, inside) in (("entries", self.entries), ("exits", self.exits))
            if inside >= ENOUGH and 2 * best > inside
        ]

    @property
    def readings(self) -> dict[str, int]:
        return {
            "alphaBestPriceFills": self.entries[0] + self.exits[0],
            "alphaBestPriceFlag": 1 if self.sentences else 0,
        }


def count(trades: Sequence[Trade], df: pd.DataFrame) -> BestPrice:
    """Count the fills of `trades` on the bars `df` that their bar numbers name."""
    opened, high, low, close = (
        df[name].to_numpy(dtype="float64") for name in ("open", "high", "low", "close")
    )

    def side(fills: Sequence[tuple[int, float, bool]]) -> tuple[int, int]:
        best = inside = 0
        for bar, price, buys in fills:
            slack = FILL_TOLERANCE * abs(price)
            ends = min(abs(price - opened[bar]), abs(price - close[bar])) <= slack
            within = low[bar] - slack <= price <= high[bar] + slack
            if ends or not within or high[bar] - low[bar] <= slack:
                continue
            inside += 1
            best += abs(price - (low if buys else high)[bar]) <= slack
        return int(best), inside

    return BestPrice(
        side([(t._entry_i, t.entry_price, t.direction == "long") for t in trades]),
        side([(t._exit_i, t.exit_price, t.direction != "long") for t in trades]),
    )
