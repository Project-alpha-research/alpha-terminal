"""Does a rule read later bars? The one look-ahead check of every Setup Lab answer.

Why it is built this way: a rule that reads tomorrow is found when tomorrow changes and an answer of
today moves with it. Taking the later bars away is not enough. On the last bar of a cut copy "not
lower tomorrow" is True, because a missing price is not lower, and that is also the answer which
made the bar a match. So the rule also runs on the two copies of `engine.later_bars`, where the
later bars all fall and all rise: one of the two turns such an answer round, also when the rule
compares two later bars with each other. The cut bar itself stays whole, because a rule may read the
whole bar. The check only flags; it never withholds a result.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np
import pandas as pd

from alpha_terminal.engine.later_bars import changed_copies
from alpha_terminal.owner_code import RULE_ERRORS

CUTS = 8
Rule = Callable[[pd.DataFrame], Any]


def _copies(df: pd.DataFrame, t: int) -> Iterator[pd.DataFrame]:
    """The bars without those after `t`, then the two copies with other bars after `t`."""
    yield df.iloc[: t + 1].reset_index(drop=True)
    yield from changed_copies(df, t)


def _same(rule: Rule, bars: pd.DataFrame, before: np.ndarray) -> bool | None:
    """Are the first answers on these bars those of `before`? None when the rule raised an error."""
    try:
        again = np.asarray(rule(bars))
    except RULE_ERRORS:
        return None
    return again.shape == (len(bars),) and np.array_equal(again[: len(before)], before)


def cut_counts(*checks: Mapping) -> tuple[int, int]:
    """The cut points that these answers of `check_lookahead` looked at, and the flagged ones."""
    return sum(c["checked"] for c in checks), sum(len(c["flags"]) for c in checks)


def check_lookahead(df: pd.DataFrame, rule: Rule, mask: np.ndarray, matches: list[int]) -> dict:
    """Rerun the rule on changed copies of the bars, at cut points spread over the matches.

    `checked` counts cut points. A point is flagged when an answer up to it moved on any copy, and
    is an error when none moved but the rule raised on one.
    """
    picks = np.linspace(0, len(matches) - 1, min(CUTS, len(matches))).round().astype(int)
    found: dict = {"checked": 0, "flags": [], "errors": 0}
    for t in dict.fromkeys(matches[i] for i in picks):
        found["checked"] += 1
        raised = False
        for bars in _copies(df, t):
            same = _same(rule, bars, mask[: t + 1])
            if same is False:
                found["flags"].append(t)
                break
            raised |= same is None
        else:
            found["errors"] += raised
    return found
