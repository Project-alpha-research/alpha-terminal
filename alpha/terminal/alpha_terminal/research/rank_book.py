"""One cash account that holds the highest-ranked markets, booked at the next open.

Why it is built this way: a panel test says what a third of the markets did next, but nobody can
hold that. Here the ranking of day t is traded at the open of the next day by one account, with
costs, a seat for each name and cash for an empty seat. A name keeps its seat until its rank falls
below the hold band, because most of the cost of a ranking rule is the names that go out and come
straight back (the buy and hold spread of Novy-Marx and Velikov, 2016). Sleeves are equal parts of
the same money that trade on different days, so no single day decides.

Nothing here reads a later bar: the choice uses day t, and an order that finds no price at the next
open is simply not filled. The factor, the markets and the settings belong to the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

GONE_BARS = 10  # a held market without a bar for this long is sold at its last close
DUST = 1e-9

# (names in rank order, names held now) -> the names to hold
Choose = Callable[[np.ndarray, list[int]], list[int]]


@dataclass
class Book:
    """What the account did. Rows are the panel's days; columns are its markets."""

    equity: np.ndarray  # at each close, all sleeves together
    cash: np.ndarray
    value: np.ndarray  # money in markets at each close
    names: np.ndarray  # number of different markets held at each close
    orders: int = 0
    bought: int = 0  # names that got a seat
    traded: float = 0.0  # money bought plus money sold
    fees: float = 0.0
    no_price: int = 0  # orders that found no open price
    gone: int = 0  # held markets whose bars stopped
    shares: np.ndarray = field(default_factory=lambda: np.zeros(0))  # of each market, at the end


def seats(
    ranked: np.ndarray,
    held: Sequence[int],
    count: int,
    band: int,
    sector: Mapping[int, str] | None = None,
    most: int | None = None,
) -> list[int]:
    """The names to hold: who sits and is still in the band stays, the best others fill up.

    `ranked` holds the markets, best first. With `most`, no more than that many new names of one
    sector sit together; a name without a known sector is not limited.
    """
    place = {int(name): i for i, name in enumerate(ranked)}
    stay = sorted((n for n in held if place.get(n, band) < band), key=lambda n: place[n])[:count]
    inside: dict[str, int] = {}
    for name in stay:
        word = (sector or {}).get(name)
        if word:
            inside[word] = inside.get(word, 0) + 1
    for name in (int(n) for n in ranked):
        if len(stay) >= count:
            break
        word = (sector or {}).get(name)
        if name in stay or (most is not None and word and inside.get(word, 0) >= most):
            continue
        stay.append(name)
        if word:
            inside[word] = inside.get(word, 0) + 1
    return stay


def rank_order(values: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Markets from the highest value to the lowest; equal values keep the panel's order."""
    names = np.flatnonzero(usable & np.isfinite(values))
    return names[np.argsort(-values[names], kind="stable")]


def swap_names(order: np.ndarray, partners: np.ndarray) -> np.ndarray:
    """One day's order with each name replaced by its partner.

    `partners` is an order of all markets: `partners[n]` is the partner of market n. A partner
    that is not ranked on this day gives way to its own partner, and so on. So each ranked name
    stands once in the result, also when a market starts late.
    """
    ranked = np.zeros(len(partners), dtype=bool)
    ranked[order] = True
    names = partners[order]
    while not (there := ranked[names]).all():
        names = np.where(there, names, partners[names])
    return names


class _Sleeve:
    def __init__(self, money: float, markets: int) -> None:
        self.cash = money
        self.shares = np.zeros(markets)

    def names(self) -> list[int]:
        return [int(n) for n in np.flatnonzero(self.shares > 0)]


def _sell(sleeve: _Sleeve, book: Book, name: int, shares: float, price: float, rate: float):
    money = shares * price
    sleeve.shares[name] -= shares
    sleeve.cash += money * (1 - rate)
    book.orders += 1
    book.traded += money
    book.fees += money * rate


def _trade(
    sleeve: _Sleeve,
    book: Book,
    want: list[int],
    at: tuple[np.ndarray, np.ndarray],
    rule: tuple[int, float, float],
) -> None:
    """Move one sleeve to `want` at the prices of this open: sales first, then what cash buys."""
    opened, marked = at  # today's open (nan without one) and the price that values a holding
    count, no_trade, rate = rule
    held = sleeve.names()
    seat = (sleeve.cash + float(sleeve.shares[held] @ marked[held])) / count
    out, new = [n for n in held if n not in want], [n for n in want if n not in held]
    book.no_price += int(np.sum(~np.isfinite(opened[out + new])))
    for name in (n for n in out if np.isfinite(opened[n])):
        _sell(sleeve, book, name, sleeve.shares[name], opened[name], rate)
        sleeve.shares[name] = 0.0
    lack: dict[int, float] = {}
    free = count - len(sleeve.names())  # a name that could not be sold keeps its seat
    for name in want:
        if not np.isfinite(opened[name]):
            continue
        now = sleeve.shares[name] * opened[name]
        if now <= 0:
            if free <= 0:
                continue
            free -= 1
        gap = seat - now
        if now > 0 and abs(gap) <= no_trade * seat + DUST * seat:
            continue
        if gap < 0:
            _sell(sleeve, book, name, -gap / opened[name], opened[name], rate)
        else:
            lack[name] = gap
    need = sum(lack.values()) * (1 + rate)
    part = min(1.0, max(sleeve.cash, 0.0) / need) if need > 0 else 0.0
    seated = 0
    for name, gap in lack.items():
        money = gap * part
        if money <= DUST * seat:
            continue
        seated += int(sleeve.shares[name] <= 0)
        sleeve.shares[name] += money / opened[name]
        sleeve.cash -= money * (1 + rate)
        book.orders += 1
        book.traded += money
        book.fees += money * rate
    book.bought += seated


def _drop_gone(sleeve: _Sleeve, book: Book, last: np.ndarray, silent: np.ndarray, rate: float):
    for name in sleeve.names():
        if silent[name] >= GONE_BARS:
            _sell(sleeve, book, name, sleeve.shares[name], last[name], rate)
            sleeve.shares[name] = 0.0
            book.gone += 1


def schedule(first: int, days: int, every: int, sleeves: int) -> list[list[int]]:
    """For each sleeve the days whose close is ranked: every `every` days, spread evenly."""
    return [
        list(range(first + round(k * every / sleeves), days - 1, every)) for k in range(sleeves)
    ]


def run_book(
    opened: np.ndarray,
    close: np.ndarray,
    choose: Sequence[Choose],
    ranked: Callable[[int], np.ndarray],
    dates: list[list[int]],
    *,
    count: int | Callable[[int], int],
    capital: float,
    rate: float,
    no_trade: float = 0.0,
) -> Book:
    """Book every sleeve over all days.

    `dates[k]` are the days whose close sleeve k ranks; its orders fill at the next day's open.
    `choose[k]` picks the names. `count` is the number of seats, or a function of the ranked day.
    `rate` is the commission a side as a fraction, `no_trade` the part of a seat that a kept name
    may be away from its size before it is traded back.
    """
    days, markets = close.shape
    parts = [_Sleeve(capital / len(dates), markets) for _ in dates]
    due = [set(d) for d in dates]
    book = Book(*(np.zeros(days) for _ in range(3)), np.zeros(days, dtype=int))
    last = np.full(markets, np.nan)
    silent = np.zeros(markets, dtype=int)
    for day in range(days):
        for k, part in enumerate(parts):
            _drop_gone(part, book, last, silent, rate)
            if day and day - 1 in due[k]:
                order = ranked(day - 1)
                size = count(day - 1) if callable(count) else count
                price = opened[day]
                marked = np.where(np.isfinite(price), price, last)
                want = choose[k](order, part.names())
                _trade(part, book, want, (price, marked), (max(size, 1), no_trade, rate))
        seen = np.isfinite(close[day])
        last[seen] = close[day][seen]
        silent = np.where(seen, 0, silent + 1)
        total = np.sum([p.shares for p in parts], axis=0)
        inside = np.flatnonzero(total > 0)
        book.cash[day] = sum(p.cash for p in parts)
        book.value[day] = float(total[inside] @ last[inside])
        book.names[day] = len(inside)
    book.equity = book.cash + book.value
    book.shares = np.sum([p.shares for p in parts], axis=0)
    return book
