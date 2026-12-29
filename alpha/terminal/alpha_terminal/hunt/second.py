"""The second look: who gets one, and what it writes down once for ever.

The search picks the best idea of a group of look-alikes, because twenty versions of one idea are
one find and not twenty. It gives looks to 4% of the groups and at least 4: with few looks a real
edge has to beat fewer lucky ones. No group gets a look in which an idea had one in an earlier hunt,
so the later years are not read again and again until they please. The owner can ask for a second
look at any idea; nothing here refuses one.

`looks.parquet` keeps the daily series of ideas that had a second look: the search days and the days
after the cut in one column, for a later hunt and for the paper days.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Sequence

import pandas as pd

from alpha_terminal.files import locked, write_whole
from alpha_terminal.follow.book import journal
from alpha_terminal.hunt import correct, formulas
from alpha_terminal.hunt.held import HeldIdeas, held_plans
from alpha_terminal.hunt.makers import TOSS, Ground
from alpha_terminal.hunt.reading import Reading, days_a_year, part
from alpha_terminal.hunt.signals import Scores
from alpha_terminal.hunt.store import Store, StoreError, hunt_folder
from alpha_terminal.hunt.tried import Tried, beside, idea_of, known_columns, try_idea

SHARE, AT_LEAST = 0.04, 4
# The end of each known effect that is said to pay, and the words for it.
EFFECT_HOLD = 20
EFFECTS = {
    "12-month momentum, top third": "12-month momentum",
    "one-month move, bottom third": "what fell most in a month",
    "60-day swings, bottom third": "calm markets",
    "money traded, bottom third": "little money traded",
}
_LOOKS = "looks.parquet"


def read_series(name: str) -> pd.DataFrame:
    """A file of daily series, one column an idea number; empty when there is none."""
    path = hunt_folder() / name
    if not path.exists():
        return pd.DataFrame()
    found = pd.read_parquet(path)
    return found.set_axis([int(column) for column in found.columns], axis=1)


def looked_series(number: int) -> pd.Series:
    """The daily series of an idea with a second look, after costs; empty when it is gone."""
    found = read_series(_LOOKS)
    return found[number].astype(float) if number in found.columns else pd.Series(dtype=float)


def add_series(name: str, series: dict[int, pd.Series]) -> pd.DataFrame:
    """Put series into the file; one that is there already is replaced. A missing day is 0."""
    path = hunt_folder() / name
    with locked(path, StoreError):
        new = pd.DataFrame(series).astype("float32")
        found = read_series(name)
        kept = found.drop(columns=[n for n in new.columns if n in found.columns])
        joined = new if kept.empty else pd.concat([kept, new], axis=1, sort=True)
        joined = joined.sort_index().fillna(0.0)
        packed = io.BytesIO()
        joined.set_axis([str(column) for column in joined.columns], axis=1).to_parquet(packed)
        write_whole(path, packed.getvalue())
    return joined


def choose(store: Store, hunt: int, ground: str, series: pd.DataFrame) -> tuple[int, list[int]]:
    """The number of groups in this hunt, and the ideas that get a second look, best first."""
    ideas = store.ideas()
    real = ideas[(ideas["ground"] == ground) & (ideas["maker"] != TOSS)]
    mine = real[(real["hunt"] == hunt) & real["search_sharpe"].notna()].set_index("number")
    mine = mine.loc[[number for number in mine.index if number in series.columns]]
    # Each pair of ideas is compared, so a very large hunt compares its best ones.
    best = mine.sort_values("search_t", ascending=False, kind="stable").head(correct.COMPARED)
    mine = best.sort_index()
    if mine.empty:
        return 0, []
    # The smallest `look_p` first, so the first one of a group is the one to name.
    looked = real[real["look_p"].notna()].sort_values(["look_p", "number"])["number"].tolist()
    earlier = read_series(_LOOKS)
    earlier = earlier[[n for n in earlier.columns if n in looked and n not in mine.index]]
    earlier = earlier.reindex(series.index).fillna(0.0)
    numbers = [*mine.index, *earlier.columns]
    groups = correct.alike(pd.concat([series[list(mine.index)], earlier], axis=1))
    group_of = dict(zip(numbers, groups, strict=True))
    twins: dict[int, int] = {}
    for number in looked:
        if number in earlier.columns:
            twins.setdefault(group_of[number], int(number))
    store.write_groups({number: group_of[number] for number in mine.index}, twins)
    used = {group_of[number] for number in numbers if number in looked}
    chosen: list[int] = []
    for number, row in mine.sort_values("search_t", ascending=False, kind="stable").iterrows():
        if row["search_t"] > 0 and group_of[number] not in used:
            used.add(group_of[number])
            chosen.append(int(number))
    count = len({group_of[number] for number in mine.index})
    return count, chosen[: max(AT_LEAST, math.ceil(SHARE * count))]


def _left(found: Reading, known: pd.DataFrame, held: pd.DataFrame, rows: range) -> correct.Line:
    """What the columns leave on `rows`. They are before costs, so a copy of a held idea is found
    there."""
    if len(held.columns):
        copy = correct.line(found.gross.iloc[rows], held.iloc[rows])
        if copy.explained >= 1:
            return copy
    return correct.line(found.net.iloc[rows], pd.concat([known, held], axis=1).iloc[rows])


class Looker:
    """Second looks on one ground; the known effects are worked out once for a hold."""

    def __init__(self, store: Store, panel: object, ground: Ground, cut: pd.Timestamp) -> None:
        self.store, self.cut = store, cut
        self.scores = Scores(part(panel, "look", ground.split_markets, cut))
        self.searched = Scores(part(panel, "search", ground.split_markets, cut))
        self._known: dict[int, pd.DataFrame] = {}
        rows = journal().read()[0]
        self._plans = held_plans(rows)
        self._held = HeldIdeas(self._plans, rows, ground, self.scores)

    def ask_lab(self, rows: Sequence[dict]) -> None:
        """All formulas of these ideas in one question a part, because each one starts the lab.

        Those that are followed come along: without an answer they would be missing from a look
        that is written once for ever.
        """
        if not rows:
            return
        ideas = [idea_of(row) for row in rows]
        self._held.make(ideas)
        wanted = [formulas.formula_of(idea) for idea in ideas if idea.maker == formulas.MAKER]
        formulas.tables_of(self.searched).want(wanted)

    def _known_at(self, hold: int) -> pd.DataFrame:
        if hold not in self._known:
            self._known[hold] = known_columns(self.scores, hold)
        return self._known[hold]

    def effects(self) -> dict[str, float]:
        """What the known effects earned a year on the days since the cut, before costs."""
        found = self._known_at(EFFECT_HOLD)
        found = found[found.index > self.cut]
        if found.empty:
            return {}
        year = days_a_year(found.index)
        return {words: float(found[name].mean()) * year for name, words in EFFECTS.items()}

    def toss(self, row: dict) -> None:
        """Before costs and against luck only: a toss costs money, and that is no news."""
        found = try_idea(idea_of(row), self.scores, after=self.cut, cost=0.0)
        self._write(row, found, found.line, [])

    def look(self, row: dict, asked: bool = False) -> bool:
        """The one second look of an idea; False when it had one, and then nothing changes."""
        idea = idea_of(row)
        found = try_idea(idea, self.scores, after=self.cut)
        days = found.reading.net.index
        known = self._known_at(idea.hold).reindex(days)
        beside_held = self._held.beside(found.reading.gross, own=row["key"])
        held = beside_held.frame(days)
        group = beside(idea, found.reading)
        if group is not None:
            known = pd.concat([known, group], axis=1)
        if found.sharpe is None:
            left, rows, asked_by = found.line, range(len(days)), []
        else:
            rows, asked_by = beside_held.read_on()
            left = _left(found.reading, known, held, rows)
        # The series goes first: a kill between the two leaves a look to do again, not a gap.
        whole = [try_idea(idea, self.searched).reading.net, found.reading.net]
        add_series(_LOOKS, {row["number"]: pd.concat(whole)})
        compared = {
            "compared": len(beside_held.columns),
            "missing": beside_held.missing,
            "itself": row["key"] in self._plans,
            "parts": beside_held.parts(asked_by),
            "read_on": len(rows),
        }
        columns = [*known.columns, *held.columns]
        return self._write(row, found, left, columns, asked, look_held=json.dumps(compared))

    def _write(
        self,
        row: dict,
        found: Tried,
        left: correct.Line,
        known: list[str],
        asked: bool = False,
        **more: object,
    ) -> bool:
        low, high = found.spread()
        facts = {
            "look_left": left.left,
            "look_t": left.t,
            "look_p": left.p,
            "look_explained": left.explained,
            "look_by": left.by,
            "look_known": json.dumps(known),
            "look_from": low,
            "look_to": high,
            "look_asked": int(asked),
        }
        return self.store.write_look(row["number"], facts | more | found.numbers("look"))
