"""The account check: the idea as one small account that holds a few names, over all years.

The hunt reads an idea as a third of the markets, or as every match, and nobody holds that. Here
`research.rank_book` books ten seats with whole costs. A ranking keeps a name until it falls below
place 30; a moment takes the first free seats and leaves after its hold. All years and all markets
are in it, so it says how the idea is lived with and is no second look.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.stats import curve_figures
from alpha_terminal.hunt.reading import MIN_MARKETS, SEATS
from alpha_terminal.hunt.signals import Scores
from alpha_terminal.hunt.store import Idea
from alpha_terminal.hunt.summary import percent
from alpha_terminal.hunt.tried import table_of
from alpha_terminal.research.rank_book import Book, rank_order, run_book, schedule, seats

CAPITAL = 100_000.0
BAND = 30
_YEAR = 252
_NEVER = 1e9  # seats a kept name may be away from its size: a moment is held untouched


@dataclass
class _Picks:
    """Who gets a seat on each day; it keeps what was bought when, to say how thin the names are."""

    table: np.ndarray  # values, or True where a match begins
    usable: np.ndarray
    idea: Idea
    count: int
    band: int

    def __post_init__(self) -> None:
        self.day = 0
        self.since: dict[int, int] = {}
        self.bought: list[tuple[int, int]] = []

    def ranked(self, day: int) -> np.ndarray:
        self.day = day
        if self.idea.kind == "rank":
            return rank_order(self.table[day], self.usable[day])
        return np.flatnonzero(self.table[day].astype(bool) & self.usable[day])

    def choose(self, ranked: np.ndarray, held: list[int]) -> list[int]:
        if self.idea.kind == "rank":
            wanted = seats(ranked, held, self.count, self.band)
        else:
            stay = [n for n in held if self.day - self.since[n] < self.idea.hold]
            new = [int(n) for n in ranked if n not in held]
            wanted = stay + new[: self.count - len(stay)]
        for name in wanted:
            if name not in held:
                self.since[name] = self.day
                self.bought.append((self.day, name))
        return wanted


def account(idea: Idea, panel: object) -> dict | None:
    """The figures of the account; None when too few markets ever had a value."""
    # One order by chance for each idea: equal values must not favour the start of the alphabet.
    order = np.random.default_rng(int(idea.key[:8], 16)).permutation(panel.close.shape[1])
    table = table_of(idea, Scores(panel)).iloc[:, order]
    close, opened = (frame.iloc[:, order].to_numpy(float) for frame in (panel.close, panel.open))
    opened, close = (np.where(prices > 0, prices, np.nan) for prices in (opened, close))
    usable = np.isfinite(close)
    ranks = idea.kind == "rank"
    there = usable & np.isfinite(table.to_numpy(float))
    on = np.flatnonzero(there.sum(axis=1) >= MIN_MARKETS if ranks else (table & there).any(axis=1))
    if not len(on) or on[0] >= len(close) - 2:
        return None
    markets = int(there[on[-1]].sum())
    # In a small group ten seats are most of the names, so the seats are a third as in the search.
    count = min(SEATS, max(1, markets // 3)) if ranks else SEATS
    picks = _Picks(table.to_numpy(), usable, idea, count, min(BAND, 3 * count, 2 * markets // 3))
    first = int(on[0])
    book = run_book(
        opened,
        close,
        [picks.choose],
        picks.ranked,
        schedule(first, len(close), idea.hold if ranks else 1, 1),
        count=count,
        capital=CAPITAL,
        rate=idea.cost / 100,
        no_trade=0.0 if ranks else _NEVER,
    )
    traded = (panel.close * panel.volume).iloc[:, order].rolling(20, min_periods=1).mean()
    return _figures(book, first, panel.close.index, picks, traded.to_numpy(float))


def _figures(book: Book, first: int, days: pd.Index, picks: _Picks, traded: np.ndarray) -> dict:
    equity, stamps = book.equity[first:], (days[first:] - pd.Timestamp(0)).total_seconds()
    curve = np.c_[stamps, equity].tolist()
    year, _, fall = curve_figures(curve, CAPITAL, float(equity[-1]))
    years = (days[-1] - days[first]).days / 365.25
    recent = [pair for pair in picks.bought if pair[0] >= len(days) - _YEAR] or picks.bought
    money = [traded[day, name] for day, name in recent if np.isfinite(traded[day, name])]
    return {
        "year": year / 100,
        "fall": fall / 100,
        "bought": book.bought / years,
        "paid": book.fees / years / float(equity.mean()),
        "cash": float(np.mean(book.cash[first:] / equity)),
        "middle": float(np.median(money)) if money else None,
        "seats": picks.count,
        "band": picks.band if picks.idea.kind == "rank" else None,
        "first": f"{days[first]:%Y-%m-%d}",
        "last": f"{days[-1]:%Y-%m-%d}",
    }


def account_lines(idea: Idea, panel: object) -> list[str]:
    found = account(idea, panel)
    if found is None:
        return ["As a small account: too few bars, so no money ever went in."]
    leaves = (
        f"a name leaves below place {found['band']}"
        if found["band"]
        else f"the first matches take the free seats for {idea.hold} days"
    )
    lines = [
        f"As one small account of {found['seats']} seats ({leaves}), {found['first']} to "
        f"{found['last']}: {percent(found['year'])} a year after {idea.cost:.2f}% a side, the "
        f"rise of all markets included; worst fall {abs(found['fall']) * 100:.0f}%; "
        f"{found['bought']:.0f} names bought a year; commission {found['paid'] * 100:.1f}% a year; "
        f"{found['cash'] * 100:.0f}% in cash. This account saw all years, so it is no second look."
    ]
    if found["middle"]:
        lines.append(
            f"How thin: the middle name it bought trades about {_money(found['middle'])} a day, "
            f"so an order up to {_money(found['middle'] / 100)} stays under 1% of that."
        )
    return lines


def _money(value: float) -> str:
    for size, word in ((1e9, " billion"), (1e6, " million")):
        if value >= size:
            return f"${value / size:,.1f}{word}"
    return f"${value:,.0f}"
