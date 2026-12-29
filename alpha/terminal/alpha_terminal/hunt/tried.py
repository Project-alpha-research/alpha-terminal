"""One idea on one part of the panel: its daily series and the numbers the store keeps.

The search and the second look go through the same call, so they can never measure two different
things. All sums are parts of the account a year, beside the idea's own group: for an idea against
the average the group is a column of the line, and what is left of it moves the sums.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import pandas as pd
from scipy.stats import t as student

from alpha_terminal.hunt import bred, correct, formulas, leaders, shapes
from alpha_terminal.hunt.makers import TOSS, toss_table
from alpha_terminal.hunt.published import WITH_CODE, library_table
from alpha_terminal.hunt.reading import Reading, days_a_year, match_money, rank_money, read
from alpha_terminal.hunt.signals import KNOWN, Scores
from alpha_terminal.hunt.store import Idea
from alpha_terminal.owner_code import RULE_ERRORS

GROUP = "the group"
# These carry their code too, for the panel test and the Setup Lab; here many of them share work.
_TABLES = {module.MAKER: module.idea_table for module in (formulas, bred, shapes, leaders)}
# What the code of an idea can raise; the idea then keeps the error and stays in the list.
FAILURES = (*RULE_ERRORS, SyntaxError)


def idea_of(row: Mapping[str, object]) -> Idea:
    return Idea(**{field.name: row[field.name] for field in fields(Idea)})


def table_of(idea: Idea, scores: Scores) -> pd.DataFrame:
    """What the idea says of each market and day: a value, or True on the day of a match."""
    if idea.maker == TOSS:
        return toss_table(idea, scores.panel.close)
    if idea.maker in WITH_CODE:
        return library_table(idea, scores.panel)
    if idea.maker in _TABLES:
        return _TABLES[idea.maker](idea, scores)
    name, side, *switch = idea.body.split("|")
    return scores.score(name, side, idea.kind, *switch)


def ask_for(ideas: Sequence[Idea], scores: Scores) -> None:
    """The tables of all formulas among these ideas, one question for each program of the lab."""
    for source in (formulas, bred):
        wanted = [source.formula_of(idea) for idea in ideas if idea.maker == source.MAKER]
        source.tables_of(scores).want(wanted)


def money_of(idea: Idea, scores: Scores) -> pd.DataFrame:
    """How much goes into each market at the next open, for each day."""
    table, close = table_of(idea, scores), scores.panel.close
    if idea.kind == "rank":
        return rank_money(table, idea.hold, int(idea.key[:8], 16), close)
    return match_money(table, idea.hold, close)


@dataclass(frozen=True)
class Tried:
    reading: Reading  # from the first day on which money went in
    line: correct.Line  # on the return after the idea's own cost, beside its group
    figures: dict[str, float]
    sharpe: float | None  # a day, less the group; None when nothing went in

    def numbers(self, stage: str) -> dict[str, object]:
        """The columns of one stage of the store: `search` or `look`."""
        names = ("before", "low_cost", "high_cost", "trips", "days")
        days = self.reading.net.index
        last = str(days[-1])[:10] if len(days) else ""
        return {f"{stage}_{name}": self.figures[name] for name in names} | {f"{stage}_last": last}

    def spread(self) -> tuple[float, float]:
        """The 95% range of the sum a year after the idea's own cost."""
        line, days = self.line, len(self.reading.net)
        year = days_a_year(self.reading.net.index)
        wide = abs(line.left / line.t) * student.ppf(0.975, max(days - 1, 1)) if line.t else 0.0
        return (line.left - wide) * year, (line.left + wide) * year


def try_idea(
    idea: Idea, scores: Scores, after: pd.Timestamp | None = None, cost: float | None = None
) -> Tried:
    """Read the idea; with `after`, only the days later than it. `cost` replaces the idea's own."""
    panel, money = scores.panel, money_of(idea, scores)
    cost = idea.cost if cost is None else cost
    found = read(money, panel.open, panel.close, idea.hold, cost, idea.against)
    days = found.net.index
    went_in = days[(money.sum(axis=1) > 0).reindex(days)]
    # Before the first order the account stands still: those days would only thin out the numbers.
    first = went_in[0] if len(went_in) else None
    found = found.cut(first) if first is not None else Reading(*(4 * [found.net.iloc[:0]]))
    if after is not None:
        later = found.net.index[found.net.index > after]
        found = found.cut(later[0]) if len(later) else Reading(*(4 * [found.net.iloc[:0]]))
    if len(found.net) < 3:
        nothing = correct.Line(0.0, 0.0, 1.0, 0.0, "")
        return Tried(found, nothing, found.figures(), None)
    line = correct.line(found.net, beside(idea, found))
    figures = found.figures()
    if idea.against == "average":
        moved = line.left * days_a_year(found.net.index) - _after(found, cost)
        figures |= {k: figures[k] + moved for k in ("before", "low_cost", "high_cost")}
    left_moves = float(found.net.std(ddof=1)) * math.sqrt(max(0.0, 1 - line.explained))
    return Tried(found, line, figures, line.left / left_moves if line.t else None)


def _after(found: Reading, cost: float) -> float:
    return float(found.gross.mean() - found.traded.mean() * cost / 100) * days_a_year(
        found.gross.index
    )


def beside(idea: Idea, found: Reading) -> pd.DataFrame | None:
    """The group's own series as a column, for an idea that is read against its average."""
    return found.beside.to_frame(GROUP) if idea.against == "average" else None


def known_columns(scores: Scores, hold: int) -> pd.DataFrame:
    """Both ends of the four known effects on this part, held as long as the idea."""
    panel = scores.panel
    values = {words: scores.raw(name) for words, name in KNOWN.items()}
    return correct.known_effects(values, panel.open, panel.close, hold)
