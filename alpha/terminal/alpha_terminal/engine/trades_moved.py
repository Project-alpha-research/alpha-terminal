"""Did the trades of a rerun move? The comparison behind the look-ahead check.

A trade that is still open in the copy is no evidence: many scripts write a trade down only when it
ends, and with other later prices it may never end. So when a copy has no entry after the cut bar, a
trade that was open on that bar and is missing there is left out of the comparison.

An exit on a hidden bar says less than one before it. A trade that leaves at the bar's close leaves
at another price without any fault, and an honest stop inside the bar is hit by the far fall of the
shaped pair. So at an entry it is compared on the flat pair only, without the trades that left at
the close; and at an exit the shaped pair and the widened one leave out a trade that ends inside the
bar only in the copy, such as one of several open trades that has a stop.

A purchase at the close of a hidden bar costs another price in the copy without any fault. So a
trade that entered at that close is compared without its price: in the copy it must enter at the
copy's own close, for the same size or, as a script may buy for a fixed amount, the same money. That
amount may be in whole shares, so the money may differ by the price of one share. A script that
decides on that close is still found, because there the trade itself comes or goes.

What a trade that ends on a bar may know of it depends on its price, so `exit_kinds` names each exit
bar: one left at its open is hidden, one left at its close is whole, any other is widened. An exit
inside the bar at a price far better than its close may be an order, or a sale that the finished day
decided and that nobody could still make. So one copy has its close on the other side of that price.
There the trade must still end on the bar; its price may move, as that of the widened bar may.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from copy import copy

import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import FILL_TOLERANCE

FAR = 0.1  # of the bar's range; slippage or a close rounded to a cent stays nearer to the close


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
    """The rerun without the trades that end inside the changed `bar` there and not in `base`."""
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


def exit_kinds(base: Sequence[Trade], seen: pd.DataFrame) -> dict[int, str]:
    """Each exit bar in time order: did its trades leave at the "open", the "close" or "inside"?

    A bar left at both its open and its close counts as "close", as does one where they are equal.
    One that a trade left inside at a price far better than its close is "over" when a long did, and
    else "under".
    """
    opened, close = seen["open"].to_numpy(), seen["close"].to_numpy()
    prices: dict[int, list[float]] = {}
    far: dict[int, set[str]] = {}
    for trade in base:
        bar = trade._exit_i
        prices.setdefault(bar, []).append(trade.exit_price)
        if _better(trade, seen) > FAR * float(seen["high"].iloc[bar] - seen["low"].iloc[bar]):
            far.setdefault(bar, set()).add("over" if trade.direction == "long" else "under")
    kinds = {}
    for bar in sorted(prices):
        at_open = [_at(price, float(opened[bar])) for price in prices[bar]]
        at_close = [_at(price, float(close[bar])) for price in prices[bar]]
        if all(at_open) and not all(at_close):
            kinds[bar] = "open"
        elif all(map(any, zip(at_open, at_close, strict=True))):
            kinds[bar] = "close"
        else:
            kinds[bar] = min(far.get(bar, {"inside"}))
    return kinds


def _better(trade: Trade, seen: pd.DataFrame) -> float:
    """How much better than the close of its bar a trade left inside it; 0 at the open or close."""
    opened, close = (float(seen[name].iloc[trade._exit_i]) for name in ("open", "close"))
    if _at(trade.exit_price, opened) or _at(trade.exit_price, close):
        return 0.0
    more = trade.exit_price - close
    return more if trade.direction == "long" else -more


def _went_on(base: Sequence[Trade], rerun: Sequence[Trade], bar: int, seen: pd.DataFrame) -> bool:
    """Is a trade that left inside `bar` at a better price than its close not ended there now?"""
    left = Counter(
        (t._entry_i, t.direction) for t in base if t._exit_i == bar and _better(t, seen) > 0
    )
    return bool(left - Counter((t._entry_i, t.direction) for t in rerun if t._exit_i == bar))


def _same_size(t: Trade, other: Trade) -> bool:
    one_share = max(t.entry_price, other.entry_price)
    apart = abs(t.qty * t.entry_price - other.qty * other.entry_price)
    return _same(t.qty, other.qty) or apart <= one_share


def _by_size(trades: Sequence[Trade]) -> list[Trade]:
    return sorted(trades, key=lambda t: _order((t.qty,)))


def _with_first_prices(
    base: Sequence[Trade], rerun: Sequence[Trade], bar: int, seen: pd.DataFrame, close: float
) -> list[Trade]:
    """The rerun, where a purchase at the close of `bar` has the price and size it had in `base`.

    `close` is that of the copy. A purchase with no such twin in `base` keeps its own price.
    """
    first_close = float(seen["close"].iloc[bar])
    # Both by size: 2 shares can pass for 1, and would then take the twin of the 1 share beside it.
    twins = _by_size([t for t in base if t._entry_i == bar and _at(t.entry_price, first_close)])
    out = []
    for trade in _by_size(rerun):
        if trade._entry_i == bar and _at(trade.entry_price, close):
            twin = next(
                (t for t in twins if t.direction == trade.direction and _same_size(t, trade)), None
            )
            if twin is not None:
                twins.remove(twin)
                out.append(_priced_as(trade, twin))
                continue
        out.append(trade)
    return out


def _priced_as(trade: Trade, twin: Trade) -> Trade:
    # A shallow copy keeps the bar numbers, which are no fields of a Trade.
    trade = copy(trade)
    trade.entry_price, trade.qty = twin.entry_price, twin.qty
    return trade


def moved(
    base: Sequence[Trade],
    rerun: Sequence[Trade],
    bar: int,
    kind: str,
    seen: pd.DataFrame,
    pair: str,
    close: float,
) -> bool:
    """Does the rerun on one copy say that the script knew more than it could at `bar`?

    `pair` names the pair of the copy, and `close` is the close of `bar` in the copy.
    """
    if kind == "entry":
        rerun = _with_first_prices(base, rerun, bar, seen, close)
    first = _evidence(base, rerun, bar)
    if kind == "entry":
        return _trades_moved(first, rerun, bar, seen, pair == "shaped")
    if pair in ("over", "under"):
        return _exits_moved(first, rerun, bar - 1) or _went_on(first, rerun, bar, seen)
    if pair in ("shaped", "widened"):
        rerun = _without_new_stops(base, rerun, bar, float(seen["open"].iloc[bar]))
    return _exits_moved(first, rerun, bar)
