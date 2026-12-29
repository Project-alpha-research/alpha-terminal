"""The one reading of the edge hunt: what an idea earned each day beside its own group.

An idea says each day how much money goes into each market at the next open. What is bought on one
day is held untouched for `hold` days and then sold at the open, as a person would do it. All sums
are parts of one fixed account of size 1, so nothing compounds and thousands of ideas of any kind
become daily series that can stand beside each other. Frames are days by markets.

Why own code: `rank_markets.reading` holds overlapping returns over `horizon` days, not a daily
account. `research.rank_book` is the account and stays the check on this reading, but it takes 0.4
to 1.1 seconds an idea and this takes 0.03, and a hunt reads thousands. The tests hold the two
beside each other.

No look-ahead: row t is made from money that the close of day t decides, and it is earned from the
open of t+1 to the open of t+2. An order that finds no open is not filled.
"""

from __future__ import annotations

import copy
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.stats import measured_bars_per_year

CUT = pd.Timestamp("2022-12-31")  # the last day the search reads
HOLDS = (5, 20, 60)
SEATS = 10
MIN_MARKETS = 9
LOW_COST, HIGH_COST = 0.10, 0.50  # percent a side: the two costs every idea is shown at
AGAINST = ("day", "average")
_DUST = 1e-15
_EPOCH = pd.Timestamp("1970-01-01")


def half(symbol: str) -> int:
    """0 for the search, 1 for the second look. Not `hash`: Python changes it at every start."""
    return zlib.crc32(symbol.encode()) % 2


def part[Panel](panel: Panel, which: str, split_markets: bool, cut: pd.Timestamp = CUT) -> Panel:
    """The panel that the search, or a second look, may read.

    A look gets all days of its markets, because a signal needs the days before. Its reader takes
    the rows after `cut` only.
    """
    if which not in ("search", "look"):
        raise ValueError('The part is "search" or "look".')
    wanted = 0 if which == "search" else 1
    columns = [c for c in panel.close.columns if not split_markets or half(c) == wanted]
    found = copy.copy(panel)
    for name, whole in vars(panel).items():
        if isinstance(whole, pd.DataFrame):  # also the frames that only coins have
            frame = whole[columns]
            # `object`, because the panel of the bars library is frozen.
            object.__setattr__(found, name, frame.loc[:cut] if which == "search" else frame)
    if hasattr(panel, "markets"):
        kept = tuple(market for market in panel.markets if market.symbol in set(columns))
        object.__setattr__(found, "markets", kept)
    return found


def prices(open_: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """What a holding is worth at each open: the open, or without one the last close before it."""
    return open_.where(open_ > 0).fillna(close.where(close > 0).ffill().shift(1))


def _with_a_close(frame: pd.DataFrame, close: pd.DataFrame | None) -> pd.DataFrame:
    return frame if close is None else frame.where(close > 0)


def rank_money(
    values: pd.DataFrame, hold: int, seed: int, close: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Each day one `hold`-th of the account, in equal parts, into the top third.

    So no start day decides. With `close`, a market without one that day is not ranked. Equal values
    are ordered by chance, one order of the markets for each `seed`: in the order of the columns the
    end of the alphabet would always win.
    """
    values = _with_a_close(values.replace([np.inf, -np.inf], np.nan), close)
    order = np.random.default_rng(seed).permutation(values.shape[1])
    place = values.iloc[:, order].rank(axis=1, method="first").reindex(columns=values.columns)
    count = values.notna().sum(axis=1)
    seats = (count // 3).where(count >= MIN_MARKETS, 0)
    top = place.gt(count - seats, axis=0)
    return top.div(seats.where(seats > 0), axis=0).fillna(0.0) / hold


def match_money(
    matches: pd.DataFrame, hold: int, close: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The free money, in equal parts, into the matches that begin on a day.

    One name gets at most a seat, `1 / SEATS`, so a name that is still held gets no second part. All
    names together never get more than is free: 1 less what went in on the last `hold - 1` days.
    """
    begins = matches.eq(True).to_numpy()
    if close is not None:
        begins = begins & (close > 0).to_numpy()
    days, markets = begins.shape
    money = np.zeros((days, markets))
    went_in = np.zeros(days)
    free_again = np.zeros(markets, dtype=int)
    for day in np.flatnonzero(begins.any(axis=1)):
        new = np.flatnonzero(begins[day] & (free_again <= day))
        free = 1.0 - went_in[max(0, day - hold + 1) : day].sum()
        if not len(new) or free <= _DUST:
            continue
        went_in[day] = min(len(new) / SEATS, free)
        money[day, new] = went_in[day] / len(new)
        free_again[new] = day + hold
    return pd.DataFrame(money, index=matches.index, columns=matches.columns)


def _evenly(total: pd.Series, open_: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    there = (close > 0) & (open_.shift(-1) > 0)
    count = there.sum(axis=1)
    return there.mul((total / count.where(count > 0)).fillna(0.0), axis=0).astype(float)


def group_money(money: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """The same money each day, in equal parts of every market with a close and a next open."""
    filled = money.where(open_.shift(-1) > 0, 0.0)  # an order without an open spends nothing
    return _evenly(filled.sum(axis=1), open_, close)


def shares(money: pd.DataFrame, open_: pd.DataFrame, hold: int) -> pd.DataFrame:
    """The shares held for a part of the account: row t from the open of t+1 to that of t+2."""
    units = (money / open_.where(open_ > 0).shift(-1)).fillna(0.0)
    held = units.rolling(hold, min_periods=1).sum()
    return held.where(held > _DUST, 0.0)


def book(
    money: pd.DataFrame, open_: pd.DataFrame, marks: pd.DataFrame, hold: int
) -> tuple[pd.Series, pd.Series]:
    """What was earned and what changed hands each day, as parts of the account, before costs."""
    held = shares(money, open_, hold)
    gross = (held * (marks.shift(-2) - marks.shift(-1))).fillna(0.0).sum(axis=1)
    traded = (held.diff().fillna(held).abs() * marks.shift(-1)).fillna(0.0).sum(axis=1)
    return gross.iloc[:-2], traded.iloc[:-2]  # the last two rows have no open to sell at


@dataclass(frozen=True)
class Reading:
    """One idea as daily series. `net` is after `cost_pct` a side on what it traded."""

    net: pd.Series
    gross: pd.Series
    traded: pd.Series
    beside: pd.Series  # what the group earned

    def cut(self, first: object) -> Reading:
        """The same reading from the day `first` on."""
        return Reading(*(s.loc[first:] for s in (self.net, self.gross, self.traded, self.beside)))

    def figures(self) -> dict[str, float]:
        """Parts of the account a year; `trips` counts the account bought and sold once as one."""
        year = days_a_year(self.gross.index)
        before, traded = (float(s.mean()) * year for s in (self.gross, self.traded))
        if not len(self.gross):
            before = traded = 0.0
        return {
            "before": before,
            "low_cost": before - traded * LOW_COST / 100,
            "high_cost": before - traded * HIGH_COST / 100,
            "trips": traded / 2,
            "days": len(self.gross),
        }


def days_a_year(index: pd.Index) -> float:
    """Measured from the days themselves: about 252 for stocks and 365 for coins."""
    if not isinstance(index, pd.DatetimeIndex):
        return 252.0
    seconds = ((index - _EPOCH) // pd.Timedelta(seconds=1)).to_numpy()
    return measured_bars_per_year(seconds) or 252.0


def read(
    money: pd.DataFrame,
    open_: pd.DataFrame,
    close: pd.DataFrame,
    hold: int,
    cost_pct: float,
    against: str,
) -> Reading:
    """Book the money and set it beside its group.

    `against="day"`: the group's gain with the same money on the same days is taken off, before
    costs, so what is left is the choice of names. `against="average"`: nothing is taken off, and
    `beside` is the group's own daily series, held all the time; `correct.line` takes it as a
    column, so what is left there is the choice of days.
    """
    if against not in AGAINST:
        raise ValueError('An idea is read against "day" or "average".')
    marks = prices(open_, close)
    gross, traded = book(money, open_, marks, hold)
    if against == "day":
        beside = book(group_money(money, open_, close), open_, marks, hold)[0]
        gross = gross - beside
    else:
        always = pd.Series(1.0 / hold, index=money.index)
        beside = book(_evenly(always, open_, close), open_, marks, hold)[0]
    return Reading(gross - traded * cost_pct / 100, gross, traded, beside)
