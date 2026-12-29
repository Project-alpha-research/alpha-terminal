"""The ideas you follow, as columns beside a find: what is held already is no news.

A find of any ground is run again on its own ground, before costs. A followed script is not run: its
returns are stored. One other ground is loaded at a time and let go, because the memory is small.

The days have to fit. Row t of a find is earned from the open of day t+1 to the open of day t+2, so
it is named by the day on which it ends, as a paper day is. What a held idea earned on days that the
find does not have goes into the next day that it has. A script has returns from close to close,
which lie across two rows, so it gives two columns: the day a row begins, and the day it ends.

An idea with few days in the look would be a column of nothing, so it is left out and named.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from alpha_terminal.engine.run_store import RunStoreError
from alpha_terminal.follow.book import active, journal, tested_as
from alpha_terminal.hunt import correct, formulas
from alpha_terminal.hunt.makers import GROUNDS, Ground
from alpha_terminal.hunt.paper import KIND, followed_now
from alpha_terminal.hunt.reading import part
from alpha_terminal.hunt.signals import Scores
from alpha_terminal.hunt.store import Idea
from alpha_terminal.hunt.summary import HELD
from alpha_terminal.hunt.tried import FAILURES, try_idea
from alpha_terminal.ideas.daily import DAY, compounded, paper_returns, stored_returns
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.text import cut as shortened

LEAST_DAYS = 60
_WHY = 200  # characters of an error


class Beside(NamedTuple):
    """The held ideas on the days of one look."""

    columns: dict[str, pd.DataFrame]  # by the key of the plan; a script has two columns
    missing: list[tuple[str, str]]  # the name of an idea that is no column, and why

    def frame(self, days: pd.Index) -> pd.DataFrame:
        return pd.concat([pd.DataFrame(index=days), *self.columns.values()], axis=1)


def label(plan: Mapping) -> str:
    """How the columns of a followed idea begin."""
    tested = f"idea {plan['number']}" if plan.get("kind") == KIND else tested_as(plan)
    return f"{plan['name']} ({tested}{HELD}"


def onto(earned: pd.Series, days: pd.DatetimeIndex, before: pd.Timestamp) -> pd.Series:
    """What was earned after `before` and up to each of `days`, since the one before it.

    The sums of the hunt are parts of one fixed account, so they are added. A day on which nothing
    is known has no value.
    """
    earned = earned[earned.index > before]
    place = days.searchsorted(earned.index)
    inside = place < len(days)
    return earned[inside].groupby(days[place[inside]]).sum().reindex(days)


def script_days(plan: Mapping, rows: Sequence[Mapping]) -> pd.Series:
    """A followed script, one return a UTC day: its test up to the start, then its paper days."""
    days, returns = stored_returns(plan.get("result_sha256") or "")
    tested = days <= np.datetime64(plan["start"], "D").astype("int64")
    later, on_paper = paper_returns(rows, plan["follow"])
    days, returns = np.r_[days[tested], later], np.r_[returns[tested], on_paper]
    once = np.unique(days)
    made = compounded(days, returns, once) if len(once) else returns
    return pd.Series(made, index=pd.to_datetime(once * DAY, unit="s"))


def held_plans(rows: list[dict]) -> dict[str, dict]:
    """The first line of every followed idea: a find by the key of its idea, a script by its id."""
    scripts = {row["follow"]: dict(row) for row in active(rows) if row.get("kind") != KIND}
    return followed_now(rows) | scripts


class HeldIdeas:
    """The daily series of `plans`, each made once, for the looks on one ground."""

    def __init__(
        self, plans: Mapping[str, Mapping], rows: list[dict], ground: Ground, scores: Scores
    ) -> None:
        self._plans, self._rows, self._ground, self._scores = plans, rows, ground, scores
        self._earned: dict[str, pd.Series | str] = {}  # by day, or why there is nothing

    def make(self, looked_at: Sequence[Idea] = ()) -> None:
        """Make what is not made yet; without an answer of the lab this raises.

        The formulas of the ideas that are looked at are in the same question, because each one
        starts the lab.
        """
        grounds: dict[str, dict[str, Idea]] = {self._ground.name: {}}
        for key, plan in self._plans.items():
            if key in self._earned:
                continue
            if plan.get("kind") == KIND:
                grounds.setdefault(plan["symbol"], {})[key] = Idea(**plan["of_hunt"])
                continue
            try:
                self._earned[key] = script_days(plan, self._rows)
            except RunStoreError as error:
                self._earned[key] = str(error)
        self._run(grounds.pop(self._ground.name), self._scores, looked_at)
        for name, ideas in grounds.items():
            self._elsewhere(GROUNDS[name], ideas)

    def _elsewhere(self, ground: Ground, ideas: dict[str, Idea]) -> None:
        """The panel lives as long as this call."""
        try:
            panel = ground.load()
        except BarsStoreError as error:
            self._earned |= dict.fromkeys(ideas, str(error))
            return
        # The cut only ends the part of the search; a look has all days of its markets.
        self._run(ideas, Scores(part(panel, "look", ground.split_markets)))

    def _run(self, ideas: dict[str, Idea], scores: Scores, looked_at: Sequence[Idea] = ()) -> None:
        asked = [idea for idea in (*looked_at, *ideas.values()) if idea.maker == formulas.MAKER]
        formulas.tables_of(scores).want([formulas.formula_of(idea) for idea in asked])
        calendar = scores.panel.close.index
        for key, idea in ideas.items():
            # An idea whose code fails now is named, and the look still counts.
            try:
                gross = try_idea(idea, scores, cost=0.0).reading.gross
            except FAILURES as error:
                self._earned[key] = f"its code raised {type(error).__name__}: {error}"
                continue
            self._earned[key] = gross.set_axis(calendar[calendar.get_indexer(gross.index) + 2])

    def beside(self, days: pd.Index, own: str = "") -> Beside:
        """The held ideas on the rows `days` of a find; `own` is its key, no column of itself."""
        self.make()
        calendar = self._scores.panel.close.index
        at = calendar.get_indexer(days)
        rows, begins, ends = (calendar[at + more] for more in range(3))
        found = Beside({}, [])
        for key, plan in self._plans.items():
            if key == own:
                continue
            earned, name = self._earned[key], label(plan)
            if isinstance(earned, str):
                found.missing.append((plan["name"], shortened(earned, _WHY).rstrip(".")))
                continue
            if not len(days):
                made = {}
            elif plan.get("kind") == KIND:
                made = {name: onto(earned, ends, begins[0])}
            else:
                made = {
                    f"{name}, the day a row begins": onto(earned, begins, rows[0]),
                    f"{name}, the day it ends": onto(earned, ends, begins[0]),
                }
            count = max((int(series.count()) for series in made.values()), default=0)
            if count < LEAST_DAYS:
                why = f"it has returns for {count} of these {len(days):,} days"
                found.missing.append((plan["name"], why))
                continue
            columns = {column: series.to_numpy() for column, series in made.items()}
            found.columns[key] = pd.DataFrame(columns, index=days).fillna(0.0)
        return found


def share_line(idea: Idea, panel: object, cut: pd.Timestamp, known: Sequence[str] = ()) -> str:
    """How much of the idea the followed one that shares most holds already, or nothing.

    Worked out now, before costs, on the days after the cut; nothing is written. `known` are the
    columns of its second look: a followed idea among them was compared there.
    """
    try:
        rows = journal().read()[0]
        plans = {
            key: plan
            for key, plan in held_plans(rows).items()
            if key != idea.key and not any(name.startswith(label(plan)) for name in known)
        }
        if not plans:
            return ""
        ground = GROUNDS[idea.ground]
        scores = Scores(part(panel, "look", ground.split_markets, cut))
        held = HeldIdeas(plans, rows, ground, scores)
        held.make([idea])
        gross = try_idea(idea, scores, after=cut, cost=0.0).reading.gross
        shares = {
            plans[key]["name"]: correct.line(gross, columns).explained
            for key, columns in held.beside(gross.index).columns.items()
        }
    except (*FAILURES, OSError):  # the pick and the text go on without the line
        return ""
    if not shares:
        return ""
    most = max(shares, key=shares.get)
    share = max(0.0, shares[most]) * 100
    return f'It shares {share:.0f}% of its moves with "{most}", which you follow already.'
