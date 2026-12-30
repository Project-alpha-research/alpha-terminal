"""Published ideas of the library as ideas of the hunt.

A record of the library that carries code for the panel reading or the Setup Lab becomes one idea,
held as long as the record says. Its code stands in the idea, so a changed record is a new idea and
an old number still belongs to the code that made it. The code gets the part of the panel that is
read and nothing else. A record that sells short is left out: the hunt only buys.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from alpha_terminal.engine.moved_names import with_new_names
from alpha_terminal.hunt.signals import NONE, code_of
from alpha_terminal.hunt.store import Idea
from alpha_terminal.ideas.library import Record, load_records
from alpha_terminal.setup_lab.study import answers

PUBLISHED, FAMILY = "library", "published"
# An idea of the owner and his assistant (`added.py`) carries its code in the same way.
WRITTEN, WRITTEN_FAMILY = "written", "your own"
WITH_CODE = (PUBLISHED, WRITTEN)
_HOLD = 5  # days, for a record that names none; `run_idea` reads it in the same way
_KINDS = {"panel_test": "rank", "setup_lab": "when"}


def _why(record: Record) -> str:
    return (
        f"{record.mechanism_claimed} The years up to {record.year_published} were known when it "
        "was published."
    )


def library_ideas(ground: object, view: pd.DataFrame) -> Iterator[Idea]:
    for record in load_records("checked"):
        run = record.run
        if run is None or run.run_with not in _KINDS:
            continue
        if record.direction == "short" or record.market not in ground.library:
            continue
        kind, hold = _KINDS[run.run_with], run.horizon or _HOLD
        yield Idea(
            name=f"{record.name}, {hold} days",
            kind=kind,
            body=f"{record.id}|{run.warmup}\n{run.code}",
            ground=ground.name,
            family=FAMILY,
            hold=hold,
            against=ground.against[kind],
            cost=ground.cost,
            why=_why(record),
            other_side=NONE,
            maker=PUBLISHED,
        )


def library_table(idea: object, panel: object) -> pd.DataFrame:
    """What the record's code says on this panel: a value, or True on the day of a match."""
    space: dict = {"pd": pd, "np": np}
    exec(compile(with_new_names(code_of(idea)), "<idea>", "exec"), space)
    if idea.kind == "rank":
        made = space["factor"](panel)
        if not isinstance(made, pd.DataFrame):
            raise TypeError("The code gave no table with days down and markets across.")
        made = made.reindex(index=panel.close.index, columns=panel.close.columns)
        return made.astype(float).replace([np.inf, -np.inf], np.nan)
    warmup = int(idea.body.partition("\n")[0].partition("|")[2])
    found = {name: _matches(space["rule"], panel, name, warmup) for name in panel.close.columns}
    table = pd.DataFrame(found).reindex(panel.close.index)
    return table.eq(True).set_axis(panel.close.columns, axis=1)


def _matches(rule: object, panel: object, name: object, warmup: int) -> pd.Series:
    """The matches of one market, on its own bars alone, as the Setup Lab hands them to a rule."""
    names = ("open", "high", "low", "close", "volume")
    bars = pd.DataFrame({column: getattr(panel, column)[name] for column in names})
    bars = bars[bars["close"] > 0]
    if len(bars) <= warmup:
        return pd.Series(False, index=bars.index)
    seconds = (bars.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    bars = bars.reset_index(names="day")
    bars.insert(0, "ts", seconds)
    said = answers(bars.drop(columns="day"), rule)
    said[:warmup] = False
    return pd.Series(said, index=pd.DatetimeIndex(bars["day"]))
