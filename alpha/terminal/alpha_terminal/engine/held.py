"""Which closed trades of a stored run held money, and the sentence on those that held none.

While one trade uses the whole account, the engine books a second one with nothing. Why it is built
this way: every look at the trades of a run has to leave out the same ones, or two looks at one run
count different trades. So the rule and its sentence live here once. It reads closed trades only
and gives no signal, so it cannot look ahead.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

NOTHING = 1e-9  # of the capital: what rounding leaves when all of it is in use


def still_open(trades: Sequence[Mapping]) -> Iterator[list[Mapping]]:
    """For each trade, in the order of their entries, the earlier ones that are still open then.

    On one bar the engine first closes the trades of earlier bars, so of the trades that end there
    only one that also started there is still open.
    """
    still: list[Mapping] = []
    for trade in trades:
        opened = trade["entry_ts"]
        still = [t for t in still if t["exit_ts"] > opened or t["entry_ts"] == opened]
        yield still
        still.append(trade)


def _money_in(trade: Mapping) -> float | None:
    """The money in a trade: its stored size at its entry price.

    An older result stores no size. There it comes from the profit, and is None when that is
    exactly 0, for then the result cannot tell.
    """
    if trade.get("qty") is not None and trade.get("entry_price") is not None:
        return trade["qty"] * trade["entry_price"]
    return trade["pnl"] * 100 / trade["pnl_pct"] if trade["pnl"] and trade["pnl_pct"] else None


def _all_in_use(still: Sequence[Mapping], equity: float, side_rate: float) -> bool:
    """Whether the known money in the open trades adds up to the closed equity.

    The entry costs of the open trades are paid and not yet in the closed equity, so the money may
    be short of it by that much. More money than equity comes from quantities that the script set,
    and those do not run out, so it does not show that a trade held nothing.
    """
    money = sum(_money_in(trade) or 0.0 for trade in still)
    return money * (1 + side_rate) >= equity * (1 - NOTHING) and money <= equity * (1 + NOTHING)


def held_trades(result: Mapping, side_rate: float) -> tuple[list[dict], int]:
    """The closed trades that held money, and the number of those that held none.

    While one trade uses the whole account, the engine books a second one with nothing, or with the
    billionth of a cent that rounding leaves. Counted as a trade it would move the mean, its range
    and the size that the run used. In an older result, without sizes, a trade that broke even also
    has a profit of 0, so a profit of 0 is left out only where the account was fully in use.
    """
    closed = [trade for trade in result["trades"] if trade["pnl_pct"] is not None]
    closed.sort(key=lambda trade: (trade["entry_ts"], trade["exit_ts"]))
    held, booked = [], float(result["capital"])
    for trade, still in zip(closed, still_open(closed), strict=True):
        money = _money_in(trade)
        if money is None:
            equity = booked - sum(t["pnl"] for t in still)
            empty = bool(still) and _all_in_use(still, equity, side_rate)
        else:
            empty = bool(still) and money <= NOTHING * result["capital"]
        if not empty:
            held.append(trade)
        booked += trade["pnl"]
    return held, len(closed) - len(held)


def empty_line(empty: int) -> str:
    count = "1 more trade" if empty == 1 else f"{empty} more trades"
    return f"{count} started while all the money was in use and held none, so not counted here."
