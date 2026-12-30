"""The paper part of a story: what the follow of the idea made, from the paper journal alone.

Why it is built this way: the story puts its parts together, and only this one reads the journal. It
gives the lines of that part and says which market they are of, so that the limits of the story can
name what is not known of that market.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from alpha_terminal.follow.book import journal, paper_returns
from alpha_terminal.follow.show import FEW_DAYS
from alpha_terminal.ideas.story_records import Records
from alpha_terminal.journal import JournalError


@dataclass(frozen=True)
class Paper:
    lines: Sequence[str] = field(default_factory=tuple)
    market: str = ""  # the market of the return on paper; empty while there is no such return


def _told(rows: Sequence[Mapping], plan: Mapping) -> Paper:
    returns = paper_returns(rows, plan["follow"])
    count = len(returns)
    stopped = any(r["type"] == "end" and r["follow"] == plan["follow"] for r in rows)
    ended = " The follow has ended." if stopped else ""
    if not count:
        return Paper([f"Followed on paper since {plan['start']}: no paper day yet.{ended}"])
    made = math.prod(1 + one for one in returns) - 1
    after = "after costs" if plan["options"]["commission_pct"] > 0 else "not after costs"
    few = " Too few days to tell." if count < FEW_DAYS else ""
    line = (
        f"Followed on paper since {plan['start']}: {count} day{'' if count == 1 else 's'}, "
        f"paper return {made:+.2%} {after}.{few}{ended}"
    )
    return Paper([line], plan["symbol"])


def paper_of(records: Records) -> Paper:
    """The newest follow of the saved idea; no line when it was never followed."""
    if records.idea is None:
        return Paper()
    try:
        rows, problems = journal().read()
    except JournalError as error:
        return Paper([str(error)])
    mine = [r for r in rows if r["type"] == "start" and r["idea"] == records.idea["id"]]
    if not mine:
        return Paper()
    told = _told(rows, mine[-1])
    return Paper([*told.lines, *problems], told.market)
