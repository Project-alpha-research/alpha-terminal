"""Which plan belongs to which trade or follow, and what the trade did of it.

Why it is built this way: a trade gets the newest plan that was there before it was opened, so a
plan written later can never flatter it. Every fact comes with its number and is worked out from the
owner's own prices and days. Holidays are not known here, so bars are weekdays, and the day after
the planned one still counts as it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, time, timedelta

import numpy as np

from alpha_terminal.notes.show import leaving
from alpha_terminal.notes.write import one_line
from alpha_terminal.own_trades.read import OpenTrade, OwnTrade
from alpha_terminal.own_trades.review import count
from alpha_terminal.text import cut

SIDES = {"long": 1, "short": -1}
BEFORE = timedelta(days=10)  # how long before a trade, or a follow, a plan may be written
AT_STOP = 0.005  # so near the stop, as a part of it, an exit is one at the stop
SLACK = 1  # bars after the planned day that still count as it
ROUNDING = 1e-9  # an average price is a division, so it can miss the target by a last digit
BEYOND, STOP, TARGET = "left beyond the stop", "left at the stop", "reached the target"
ON_DAY, EARLIER = "left on the planned day", "left earlier than planned"
LONGER, UNMEASURED = "held longer than planned", "left by a reason the plan does not measure"

FACTS = (BEYOND, STOP, TARGET, ON_DAY, EARLIER, LONGER, UNMEASURED)


def written_at(row: Mapping) -> datetime:
    return datetime.fromisoformat(row["at"])


def _same(row: Mapping, trade: OwnTrade | OpenTrade) -> bool:
    return row["symbol"] == trade.symbol and SIDES[row["direction"]] == trade.side


def plan_of_each(
    trades: Sequence[OwnTrade | OpenTrade], rows: Sequence[Mapping]
) -> list[Mapping | None]:
    """The plan of each trade: the newest from the 10 days before it that no earlier trade used."""
    found: list[Mapping | None] = [None] * len(trades)
    used: set[int] = set()
    for place in sorted(range(len(trades)), key=lambda place: trades[place].opened):
        trade = trades[place]
        fits = [
            row
            for row in rows
            if row["n"] not in used
            and _same(row, trade)
            and timedelta(0) < trade.opened - written_at(row) <= BEFORE
        ]
        if fits:
            found[place] = max(fits, key=lambda row: (written_at(row), row["n"]))
            used.add(found[place]["n"])
    return found


def bars_held(trade: OwnTrade, asset_class: str) -> int:
    """The bars from the opening day, which is not counted, to the closing day."""
    first, last = trade.opened.date(), trade.closed.date()
    if asset_class == "crypto":
        return (last - first).days
    one = timedelta(days=1)
    return int(np.busday_count(first + one, last + one))


def facts(trade: OwnTrade, row: Mapping, bars: int) -> dict[str, str]:
    """What the trade did of what the plan says, each with its number."""
    found = {}
    worse = trade.side * (row["stop"] - trade.exit)
    if abs(worse) <= AT_STOP * row["stop"] * (1 + ROUNDING):
        found[STOP] = f" ({trade.exit:.6g})"
    elif worse > 0:
        found[BEYOND] = f" by {100 * worse / row['entry']:.1f}% of the entry"
    goal = row["target"]
    if goal is not None and trade.side * (trade.exit - goal) >= -ROUNDING * goal:
        found[TARGET] = f" ({trade.exit:.6g})"
    if (days := row["days"]) is not None:
        if bars > days + SLACK:
            found[LONGER] = f" ({bars} bars, planned {days})"
        elif bars >= days:
            found[ON_DAY] = f" ({count(bars, 'bar', 'bars')})"
        elif not found:  # the stop and the target are part of the plan, so they are not early
            found[EARLIER] = f" ({count(bars, 'bar', 'bars')}, planned {days})"
    return found or {UNMEASURED: ""}


def late_lines(
    trades: Sequence[OwnTrade | OpenTrade], rows: Sequence[Mapping], used: set[int]
) -> list[str]:
    """How many plans were written while their trade was running already."""
    late: set[int] = set()
    at_midnight = False
    for trade in trades:
        closed = getattr(trade, "closed", None)
        mine = {
            row["n"]
            for row in rows
            if row["n"] not in used
            and _same(row, trade)
            and trade.opened <= written_at(row)
            and (closed is None or written_at(row) <= closed)
        }
        late |= mine
        midnight = datetime.fromtimestamp(trade.opened.timestamp()).time() == time(0)
        at_midnight |= bool(mine) and midnight
    if not late:
        return []
    said = (
        "1 plan was written after the trade was opened. It is not used."
        if len(late) == 1
        else f"{len(late)} plans were written after the trade was opened. They are not used."
    )
    if at_midnight:
        said += " A list that gives only days puts each opening at midnight."
    return [said]


def plan_from_start(rows: Sequence[Mapping], follow: Mapping, ended: Mapping | None) -> list[str]:
    """The line on the plan a follow began with; empty without one. `ended` is its last line.

    The newest plan of the 10 days before the start, else the first one after it: a plan that was
    written when the days were known must not take the place of the one from the start.
    """
    began = written_at(follow)
    mine = [
        row
        for row in rows
        if row["idea"] == one_line(follow["name"])
        and began - BEFORE <= written_at(row)
        and (ended is None or written_at(row) <= written_at(ended))
    ]
    if not mine:
        return []
    place = max(0, sum(written_at(row) <= began for row in mine) - 1)
    row, later = mine[place], len(mine) - place - 1
    other = "" if row["symbol"] == follow["symbol"] else f" for {row['symbol']}"
    said = (
        f"Plan of {row['at'][:10]}{other}: stop {row['stop']:.10g}, out {cut(leaving(row), 80)}, "
        f"wrong if {cut(row['wrong_if'].rstrip('. '), 100)}."
    )
    return [f"{said} {count(later, 'later plan', 'later plans')}." if later else said]
