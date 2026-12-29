"""A pair trade: buy the cheap one of two markets, sell the dear one short, settled year by year.

Why it is built this way: the distance that is traded comes from one year and is used in the next
one, as in Gatev, Goetzmann and Rouwenhorst (2006). A distance chosen on the days it is traded on
always looks good. The account puts half of its money in each side, so it is never borrowed; both
sides pay commission going in and out, and the short side pays for the borrowed shares each day.

The distance is `log(first / second)` less its mean, in units of its spread, both from the year
before. An order follows a close and fills at the next open. At the end of a year a trade is closed.

A market sold short can rise without limit, so half an account can lose more than all of it. An
account that reaches zero at a close is closed at the next open and trades no more: multiplied on,
two such losses would make a gain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

YEAR = 252
NEEDED = YEAR + 21  # a year to measure and a month to trade
LEVELS = (1.0, 1.5, 2.0, 2.5, 3.0)
USUAL = 2.0


@dataclass(frozen=True)
class Prices:
    """The common days of both markets, oldest first; `day` counts calendar days."""

    first_open: np.ndarray
    first_close: np.ndarray
    second_open: np.ndarray
    second_close: np.ndarray
    day: np.ndarray


@dataclass(frozen=True)
class Costs:
    side: float  # commission a side, as a fraction
    borrow: float  # a year, as a fraction


@dataclass
class PairTrade:
    entry: int
    exit: int
    long_first: bool
    gross: float  # of the account, before costs
    costs: float  # commission
    borrow: float

    @property
    def net(self) -> float:
        return self.gross - self.costs - self.borrow


def distance(prices: Prices, past: slice) -> np.ndarray:
    """The distance on every day, measured with the mean and spread of the days in `past`."""
    level = np.log(prices.first_close / prices.second_close)
    spread = float(level[past].std(ddof=1))
    if not spread > 1e-12:
        return np.zeros(len(level))
    return (level - level[past].mean()) / spread


def _settle(prices: Prices, entry: int, leave: int, long_first: bool, costs: Costs) -> PairTrade:
    first = prices.first_open[leave] / prices.first_open[entry]
    second = prices.second_open[leave] / prices.second_open[entry]
    bought, sold = (first, second) if long_first else (second, first)
    days = float(prices.day[leave] - prices.day[entry])
    return PairTrade(
        entry,
        leave,
        long_first,
        gross=0.5 * (bought - sold),
        costs=0.5 * costs.side * (2 + bought + sold),
        borrow=0.5 * costs.borrow * days / 365,
    )


def trade(
    prices: Prices, far: np.ndarray, start: int, end: int, level: float, costs: Costs
) -> list[PairTrade]:
    """The trades whose orders come from the closes of days `start` to `end - 2`.

    In when the distance is at least `level`; out when it has crossed 0, or at the open of day
    `end - 1`, the last one.
    """
    made, inside, long_first = [], None, False
    for day in range(start, end - 1):
        if inside is None:
            # An order of the last close would be opened and closed at the same price.
            if abs(far[day]) >= level and day + 1 < end - 1:
                inside, long_first = day + 1, bool(far[day] < 0)
        elif (far[day] >= 0) == long_first or day + 1 == end - 1:
            made.append(_settle(prices, inside, day + 1, long_first, costs))
            inside = None
    return made


def _best(prices: Prices, far: np.ndarray, start: int, end: int, costs: Costs) -> float:
    """The level that made most in a year that is over; the usual one when none traded."""
    found = {k: trade(prices, far, start, end, k, costs) for k in LEVELS}
    worth = {k: float(np.prod([max(1 + t.net, 0.0) for t in v])) for k, v in found.items() if v}
    return max(worth, key=lambda k: (worth[k], -k)) if worth else USUAL


@dataclass
class PairBook:
    trades: list[PairTrade]
    levels: list[float]  # one a traded year
    starts: list[int]  # the first row of each traded year
    equity: np.ndarray  # at each close from the first traded day on, 1 at the start
    farthest: float  # the largest distance, either way, on the days that an order could follow


def _curve(prices: Prices, trades: Sequence[PairTrade], costs: Costs) -> np.ndarray:
    size, worth = len(prices.day), 1.0
    line = np.ones(size)
    for held in trades:
        entry, leave = held.entry, held.exit
        first = prices.first_close[entry:leave] / prices.first_open[entry]
        second = prices.second_close[entry:leave] / prices.second_open[entry]
        gain = 0.5 * (first - second) * (1 if held.long_first else -1)
        days = (prices.day[entry:leave] - prices.day[entry]) / 365
        line[entry:leave] = worth * (1 + gain - costs.side - 0.5 * costs.borrow * days)
        worth *= 1 + held.net
        line[leave:] = worth
    return line


def _until_gone(
    prices: Prices, trades: list[PairTrade], line: np.ndarray, costs: Costs
) -> tuple[list[PairTrade], np.ndarray]:
    """The trades and the account up to the first close at which nothing is left."""
    gone = np.flatnonzero(line <= 0)
    if not len(gone):
        return trades, line
    day = int(gone[0])
    kept = [held for held in trades if held.exit <= day]
    kept += [
        _settle(prices, held.entry, day + 1, held.long_first, costs)
        for held in trades
        if held.entry <= day < held.exit
    ]
    return kept, np.where(np.arange(len(line)) < day, line, 0.0)


def run(prices: Prices, costs: Costs, level: float | None = None) -> PairBook | None:
    """Every year after the first; `level` None takes the best of the year before.

    `None` with fewer than `NEEDED` common days.
    """
    size = len(prices.day)
    if size < NEEDED:
        return None
    trades, levels, starts, farthest = [], [], [], 0.0
    for start in range(YEAR, size - 1, YEAR):
        end = min(start + YEAR, size)
        far = distance(prices, slice(start - YEAR, start))
        chosen = level or _best(prices, far, start - YEAR, start, costs)
        trades += trade(prices, far, start, end, chosen, costs)
        levels.append(chosen)
        starts.append(start)
        farthest = max(farthest, float(np.abs(far[start : end - 2]).max(initial=0.0)))
    trades, line = _until_gone(prices, trades, _curve(prices, trades, costs), costs)
    return PairBook(trades, levels, starts, line[YEAR:], farthest)
