"""Did the trades of a rerun move? The comparison behind the look-ahead check.

A trade that is still open in the copy is no evidence: many scripts write a trade down only when it
ends, and with other later prices it may never end. So when a copy has no entry after the cut bar, a
trade that was open on that bar and is missing there is left out of the comparison.

An exit on a hidden bar says less than one before it. A trade that leaves at the bar's close leaves
at another price without any fault, and an honest stop inside the bar is hit by the far fall of the
shaped pair. So at an entry it is compared on the flat pair only, without the trades that left at
the close; and at an exit the shaped pair leaves out a trade that ends inside the bar only in the
copy, such as one of several open trades that has a stop.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import FILL_TOLERANCE


def _same(a: object, b: object) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        # An unset quantity is nan on both sides, and nan never equals itself.
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-12)
    return a == b


def _order(row: tuple) -> tuple:
    # Every column takes part, with a nan at a fixed place: rows that tie on their first columns
    # (two entries on one bar) would otherwise keep the order of their exits, which may move.
    return tuple((1, 0.0) if isinstance(v, float) and math.isnan(v) else (0, v) for v in row)


def _equal(first: Sequence[tuple], second: Sequence[tuple]) -> bool:
    ordered = [sorted(rows, key=_order) for rows in (first, second)]
    if len(ordered[0]) != len(ordered[1]):
        return False
    return all(
        len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
        for a, b in zip(*ordered, strict=True)
    )


def _entry(t: Trade) -> tuple:
    return (t._entry_i, t.direction, t.entry_price, t.qty)


def _entries(trades: Sequence[Trade], bar: int) -> list[tuple]:
    return [_entry(t) for t in trades if t._entry_i <= bar]


def _exits(trades: Sequence[Trade], bar: int) -> list[tuple]:
    return [(t._entry_i, t._exit_i, t.exit_price) for t in trades if t._exit_i <= bar]


def _exits_moved(base: Sequence[Trade], rerun: Sequence[Trade], bar: int) -> bool:
    return not _equal(_exits(base, bar), _exits(rerun, bar))


def _at(price: float, other: float) -> bool:
    return math.isclose(price, other, rel_tol=FILL_TOLERANCE)


def _trades_moved(
    base: Sequence[Trade], rerun: Sequence[Trade], bar: int, seen: pd.DataFrame, shaped: bool
) -> bool:
    """Did an entry up to the hidden `bar`, or an exit that it cannot excuse, move?"""
    if not _equal(_entries(base, bar), _entries(rerun, bar)):
        return True
    if shaped:
        return _exits_moved(base, rerun, bar - 1)
    close = float(seen["close"].iloc[bar])
    # Named by their entry, because in the copy such a trade leaves at another price.
    at_close = {t._entry_i for t in base if t._exit_i == bar and _at(t.exit_price, close)}
    kept = [
        [t for t in trades if t._exit_i < bar or t._entry_i not in at_close]
        for trades in (base, rerun)
    ]
    return _exits_moved(*kept, bar)


def _without_new_stops(
    base: Sequence[Trade], rerun: Sequence[Trade], bar: int, opened: float
) -> list[Trade]:
    """The rerun without the trades that end inside the shaped `bar` there and not in `base`."""
    left = {t._entry_i for t in base if t._exit_i == bar}
    return [t for t in rerun if t._exit_i != bar or t._entry_i in left or _at(t.exit_price, opened)]


def _evidence(base: Sequence[Trade], rerun: Sequence[Trade], bar: int) -> list[Trade]:
    """The trades of `base` whose absence from `rerun` says something.

    Without an entry after `bar` the rerun may still be in a trade that it never wrote down, so a
    trade that was open on `bar` and is not in the rerun is left out.
    """
    if any(t._entry_i > bar for t in rerun):
        return list(base)
    entered = {t._entry_i for t in base if t._entry_i <= bar <= t._exit_i}
    unmatched = [_entry(t) for t in rerun if t._entry_i in entered]
    kept = []
    # In the order of the exits: of two equal entries the one that ended first is the one written.
    for trade in sorted(base, key=lambda t: t._exit_i):
        if trade._entry_i in entered:
            row = _entry(trade)
            twin = next((other for other in unmatched if _equal([row], [other])), None)
            if twin is not None:
                unmatched.remove(twin)
            elif trade._exit_i >= bar:
                continue
        kept.append(trade)
    return kept


def leaves_at_open(base: Sequence[Trade], seen: pd.DataFrame, bar: int) -> bool:
    opened = float(seen["open"].iloc[bar])
    return all(_at(t.exit_price, opened) for t in base if t._exit_i == bar)


def moved(
    base: Sequence[Trade],
    rerun: Sequence[Trade],
    bar: int,
    kind: str,
    seen: pd.DataFrame,
    shaped: bool,
) -> bool:
    """Does the rerun on one copy say that the script knew more than it could at `bar`?"""
    first = _evidence(base, rerun, bar)
    if kind == "entry":
        return _trades_moved(first, rerun, bar, seen, shaped)
    if shaped:
        rerun = _without_new_stops(base, rerun, bar, float(seen["open"].iloc[bar]))
    return _exits_moved(first, rerun, bar)
