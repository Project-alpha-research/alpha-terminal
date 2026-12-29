"""What a rule says about the charts of an eye test: do they fit it, and did it look ahead?

Why it is built this way: both questions run the rule again on the stored bars of the markets in the
test, so they share one reading of them. The owner must stay blind, so a sentence from here counts
charts and names no market and no day. A problem is a sentence beside the test and never withholds
it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping

import numpy as np

from alpha_terminal.setup_lab.ahead import Rule, check_lookahead
from alpha_terminal.setup_lab.many import CHECKED_MARKETS
from alpha_terminal.setup_lab.scan import MarketRead, read_library

Charts = Iterable[tuple[str, int]]  # the market and the time of the match bar of each chart


def _run_on(
    charts: Charts, held: list[dict], rule: Rule, use: Callable[[MarketRead, list[int]], None]
) -> dict:
    """Give `use` each market of the charts, with the places of its match bars in the bars."""
    days: dict[str, list[int]] = {}
    for symbol, ts in charts:
        days.setdefault(symbol, []).append(ts)

    def placed(read: MarketRead) -> None:
        use(read, np.flatnonzero(read.df["ts"].isin(days[read.symbol])).tolist())

    # No warm-up: the matches are known, and only the rule's answer on their bars is asked.
    asked = [row for row in held if row["symbol"] in days]
    return read_library(asked, lambda symbol: rule, 0, placed)


def first_error(found: Mapping) -> list[str]:
    """The first error of the rule in what `read_library` found, without the market before it."""
    if not found["first_error"]:
        return []
    return [f"The first error: {found['first_error'].split(': ', 1)[1]}"]


def misfit_lines(charts: list[tuple[str, int]], held: list[dict], rule: Rule) -> list[str]:
    """How many charts of an earlier test do not fit the rule that was sent now, if any.

    A chart whose market can no longer be read is not counted: nothing is known about it.
    """
    wrong = 0

    def use(read: MarketRead, bars: list[int]) -> None:
        nonlocal wrong
        wrong += int((~read.mask[bars]).sum())

    said = first_error(_run_on(charts, held, rule, use))
    if wrong:
        said.append(
            f"{wrong} of {len(charts)} charts in this test {'does' if wrong == 1 else 'do'} not "
            "fit the rule you sent. This is the earlier test with this name: use another name, or "
            "new=True."
        )
    return said


def lookahead_counts(charts: list[tuple[str, int]], held: list[dict], rule: Rule) -> dict:
    """What `check_lookahead` saw at the charts of the markets that have the most of them."""
    most = {symbol for symbol, _ in Counter(s for s, _ in charts).most_common(CHECKED_MARKETS)}
    counts = {"checked": 0, "flagged": 0, "errors": 0}

    def use(read: MarketRead, bars: list[int]) -> None:
        seen = check_lookahead(read.df, rule, read.mask, bars)
        counts["checked"] += seen["checked"]
        counts["flagged"] += len(seen["flags"])
        counts["errors"] += seen["errors"]

    _run_on([chart for chart in charts if chart[0] in most], held, rule, use)
    return counts


def lookahead_line(key: Mapping) -> list[str]:
    """The sentence of the check in a key file; none when it saw nothing or was not made."""
    counts = key.get("lookahead")
    if not counts or not counts["flagged"]:
        return []
    checked = counts["checked"] - counts["errors"]  # an error is no answer
    return [
        "Look-ahead suspected: when later bars were removed or changed, the rule gave another "
        f"answer on {counts['flagged']} of {checked} checked matches. The charts may have been "
        "picked with days that you cannot see."
    ]
