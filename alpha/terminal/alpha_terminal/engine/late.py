"""The same trades filled later, and stop orders filled where a price gap really left them.

A backtest fills at the exact price its script names. A person reads a close in the evening and
acts at the next chance. So each fill is first asked when its price could be known, and only then
moved:

- the price is the open of its bar: the decision was made on the bar before;
- it is the close of its bar: the decision needed that close, so it was made on that bar;
- any other price was a stop or a limit order that rested in the market. It stays where it is.

The open is asked first, so a flat bar (open equal to close) counts as a fill at the open. That is
the kind reading: it moves such a fill less.

A resting order has its own problem: a stop cannot fill at its price when the bar opens beyond it.
`fill_after_gap` books those fills at the open. A target is a limit order, and a jump over it is a
better price, so it stays as the script gave it. An exit on its own entry bar stays too: that order
did not rest before the open.

Nothing here reads a bar after the one a fill lands on, and the given trades are never changed.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

OPEN, INSIDE, CLOSE = 0, 1, 2  # the order of prices within one bar
SAME_PRICE = 1e-9  # relative
# Where a fill goes when its price was known at the close of bar d: bars after d, and which price.
MOVES = {"next_open": (1, OPEN), "next_close": (1, CLOSE), "day_late": (2, OPEN)}

Moment = tuple[int, int]  # the bar, and the place within it


@dataclass(frozen=True)
class Moved:
    trades: list[Trade]
    too_short: int = 0  # the late exit does not come after the late entry
    after_end: int = 0  # the late entry is beyond the last bar


def _prices(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return bars["open"].to_numpy("float64"), bars["close"].to_numpy("float64")


def _place(price: float, bar: int, opens: np.ndarray, closes: np.ndarray) -> int:
    if math.isclose(price, opens[bar], rel_tol=SAME_PRICE):
        return OPEN
    return CLOSE if math.isclose(price, closes[bar], rel_tol=SAME_PRICE) else INSIDE


def _later(bar: int, place: int, when: str) -> Moment:
    """The bar and the place of a fill made at `place` of `bar`, once it is late."""
    if place == INSIDE:
        return bar, place
    known = bar - 1 if place == OPEN else bar
    steps, target = MOVES[when]
    return known + steps, target


def _refilled(trade: Trade, entry: tuple[int, float], leave: tuple[int, float], ts: np.ndarray):
    moved = copy.copy(trade)
    (moved._entry_i, moved.entry_price), (moved._exit_i, moved.exit_price) = entry, leave
    moved.entry_ts, moved.exit_ts = int(ts[entry[0]]), int(ts[leave[0]])
    moved.bars_held = leave[0] - entry[0]
    return moved


def move(trades: Sequence[Trade], bars: pd.DataFrame, when: str) -> Moved:
    """Copies of `trades` as a late person would fill them; `when` is "tested" or a key of `MOVES`.

    `bars` are the bars that the trades' numbers count. A trade keeps a size of its own.
    """
    if when == "tested":
        return Moved([copy.copy(trade) for trade in trades])
    opens, closes = _prices(bars)
    ts, last = bars["ts"].to_numpy("int64"), len(bars) - 1

    def price_at(moment: Moment, asked: float) -> float:
        bar, place = moment
        return asked if place == INSIDE else float((opens if place == OPEN else closes)[bar])

    moved, too_short, after_end = [], 0, 0
    for trade in trades:
        was = [
            (bar, _place(price, bar, opens, closes))
            for bar, price in (
                (trade._entry_i, trade.entry_price),
                (trade._exit_i, trade.exit_price),
            )
        ]
        entry, leave = (_later(bar, place, when) for bar, place in was)
        if entry[0] > last:
            after_end += 1
            continue
        if leave[0] > last:
            leave = (last, CLOSE)
        # Two resting orders of one bar share a moment; a trade that did not move is never late.
        if leave <= entry and [entry, leave] != was:
            too_short += 1
            continue
        moved.append(
            _refilled(
                trade,
                (entry[0], price_at(entry, trade.entry_price)),
                (leave[0], price_at(leave, trade.exit_price)),
                ts,
            )
        )
    # Moved by different steps, two entries can change places; the account walks in time order.
    moved.sort(key=lambda trade: (trade._entry_i, trade._exit_i))
    return Moved(moved, too_short, after_end)


def fill_after_gap(trades: Sequence[Trade], bars: pd.DataFrame) -> tuple[list[Trade], int]:
    """Copies of `trades` with each jumped stop filled at the open, and the number of such fills."""
    opens, closes = _prices(bars)

    def filled(price: float, bar: int, buys: bool) -> float:
        if bar == 0 or _place(price, bar, opens, closes) != INSIDE:
            return price
        # Above the last close a buy waits for a rise, below it a sale waits for a fall: a stop.
        side = 1 if buys else -1
        is_stop = side * (price - closes[bar - 1]) > 0
        return float(opens[bar]) if is_stop and side * (opens[bar] - price) > 0 else price

    out, changed = [], 0
    for trade in trades:
        long = trade.direction == "long"
        new = copy.copy(trade)
        new.entry_price = filled(trade.entry_price, trade._entry_i, long)
        if trade._exit_i > trade._entry_i:
            new.exit_price = filled(trade.exit_price, trade._exit_i, not long)
        changed += (new.entry_price != trade.entry_price) + (new.exit_price != trade.exit_price)
        out.append(new)
    return out, changed
