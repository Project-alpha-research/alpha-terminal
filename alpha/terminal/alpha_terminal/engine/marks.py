"""What a rule or a ranking said on each market, as short hashes that newer bars leave as they are.

Why it is built this way: the settings of a test on many markets do not say which rule it was, and
the source of a function that was made in `run_python` cannot be read. So a ledger row holds, as
`marks`, a hash of the answers on each market up to its last bar. A later test on more bars cuts its
own answers at that same bar and hashes them again: equal hashes are the same rule. A mark holds
days in place of bar numbers, so a market that joins the list and brings days of its own moves no
other market's mark.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

MARKETS = 50  # so many markets leave a mark, the first by name; more would make each row long
LETTERS = 16


class Part(NamedTuple):
    """One rule, condition or ranking on one market; a rule has days and no values."""

    days: np.ndarray  # seconds, in time order
    values: np.ndarray


class Answers(NamedTuple):
    """The answers of one test, by market and then by the name of the part."""

    parts: Mapping[str, Mapping[str, Part]]
    matches: Mapping[str, np.ndarray] | None  # the days of the matches; None for a ranking

    def marks(self, last: int) -> dict[str, str]:
        return {name: self._mark(name, last) for name in sorted(self.parts)[:MARKETS]}

    def _mark(self, market: str, last: int) -> str:
        digest = hashlib.sha256()
        for name, (days, values) in self.parts[market].items():
            known = days[: np.searchsorted(days, last, side="right")]
            digest.update(f"{name}|{len(known)}|".encode())
            digest.update(known.tobytes())
            digest.update(values[: len(known)].tobytes())
        return digest.hexdigest()[:LETTERS]

    def equal(self, marks: Mapping[str, str], last: int, least: int) -> bool:
        """Whether an older test up to `last` with these `marks` had the same answers.

        A market that only one of the two tests read stops nothing. With fewer than `least` matches,
        or days with values, two different rules look the same too often.
        """
        shared = [market for market in marks if market in self.parts]
        if any(self._mark(market, last) != marks[market] for market in shared):
            return False
        return bool(shared) and self._count(shared, last) >= least

    def _count(self, markets: Sequence[str], last: int) -> int:
        """The matches of these markets together, or the days with values of each ranking."""
        if self.matches is not None:
            return sum(int((self.matches[market] <= last).sum()) for market in markets)
        ranked = zip(*(self.parts[market].values() for market in markets), strict=True)
        return min(
            len(np.unique(np.concatenate([days[days <= last] for days, _ in one])))
            for one in ranked
        )


def rule_answers(
    ts: np.ndarray, said: Mapping[str, Sequence[int]], matches: Sequence[int]
) -> tuple[dict[str, Part], np.ndarray]:
    """One market of `of_markets`: `said` holds the bars on which each part of the rule is true,
    and `matches` the bars that count as its matches."""

    def days(bars: Sequence[int]) -> np.ndarray:
        return ts[np.asarray(bars, dtype=np.int64)].astype(np.int64)

    return {name: Part(days(bars), np.empty(0)) for name, bars in said.items()}, days(matches)


def of_markets(markets: Mapping[str, tuple[dict[str, Part], np.ndarray]]) -> Answers:
    """The answers of a rule, from `rule_answers` on each market."""
    return Answers(
        {name: parts for name, (parts, _) in markets.items()},
        {name: matches for name, (_, matches) in markets.items()},
    )


def ranking_answers(*rankings: pd.DataFrame) -> Answers:
    """The answers of rankings with days down and the same markets across."""
    parts: dict[str, dict[str, Part]] = {str(market): {} for market in rankings[0].columns}
    for number, values in enumerate(rankings):
        days = pd.DatetimeIndex(values.index).as_unit("s").asi8
        for market, column in values.items():
            # A day without a value is left out, which says the same and holds no kind of nan; + 0.0
            # makes -0 a 0.
            known = column.notna().to_numpy()
            own = column.to_numpy(dtype=np.float64)[known] + 0.0
            parts[str(market)][str(number)] = Part(days[known], own)
    return Answers(parts, None)
