"""The store of the edge hunt: every hunt and every idea, one row each, in one SQLite file.

Why SQLite: Python ships it, a kill in the middle of a write leaves the state before the write, and
`pandas.read_sql` gives the tables back. Three rules live here and not in the callers:

- The same idea is one row for ever. Its key is a hash of everything that decides its result.
- A second look is written once. A later write of the same look changes nothing.
- `counted` says that the run ledger holds the try. A kill between the two files leaves it at 0,
  and the next step sees which ideas it still has to count.

`search_view` is all that a maker of ideas may read. It holds no result of a second look, because
ideas made from second looks would use up the years that are kept to check them.

A backup must not copy a file in the middle of a write, so `safe_copy` puts a whole copy beside it.
When the file is missing or damaged, the store starts from that copy and says so in `told`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from alpha_terminal.files import locked, write_whole
from alpha_terminal.paths import state_dir

FOLDER = "hunt"
WAITING, SEARCHED, LOOKED = "waiting", "searched", "looked at twice"
FOLLOWED = "followed"  # it was picked; the journal of the follows says if that goes on
# Of a hunt; the four above are of an idea.
SEARCHING, STOPPED, DONE = "searching", "stopped", "done"
_WAIT_SECONDS = 30
# What a hunt is made of, and what a step has done with it.
_HUNT_COLUMNS = (
    "ground TEXT, families TEXT, until TEXT, cut TEXT, split_markets INTEGER, night INTEGER, "
    "made TEXT, state TEXT, last_step TEXT, note TEXT, facts TEXT, alike INTEGER, chosen TEXT, "
    "faults TEXT"  # the price jumps and the holes in the bars it read, see `bar_faults.py`
)
_IDEA_COLUMNS = (
    "key TEXT UNIQUE NOT NULL, hunt INTEGER, name TEXT, kind TEXT, body TEXT, ground TEXT, "
    "family TEXT, hold INTEGER, against TEXT, cost REAL, why TEXT, other_side TEXT, maker TEXT, "
    "clean INTEGER, state TEXT, error TEXT, counted INTEGER DEFAULT 0, "
    "search_sharpe REAL, search_t REAL, search_p REAL, search_before REAL, search_low_cost REAL, "
    "search_high_cost REAL, search_trips REAL, search_days INTEGER, search_last TEXT, "
    "search_group INTEGER, "
    "look_left REAL, look_t REAL, look_p REAL, look_explained REAL, look_by TEXT, "
    "look_known TEXT, look_before REAL, look_low_cost REAL, look_high_cost REAL, look_from REAL, "
    "look_to REAL, look_trips REAL, look_days INTEGER, look_last TEXT, look_asked INTEGER, "
    "look_held TEXT, "  # which followed ideas the look was compared with, and which not
    "look_twin INTEGER, "  # the look-alike that had its look before this hunt gave out its own
    "flag TEXT"  # what the look-ahead check of a written idea said
)


class StoreError(RuntimeError):
    """The store cannot be used; the message says what to do."""


@dataclass(frozen=True)
class Idea:
    """One idea, whatever made it. `body` is its signal, its seed or its code."""

    name: str
    kind: str  # "rank": a value for each market and day; "when": yes or no
    body: str
    ground: str
    family: str
    hold: int
    against: str  # "day" or "average", fixed before the test
    cost: float  # percent a side
    why: str
    other_side: str  # why nobody takes it
    maker: str
    clean: bool = True  # False when it was written after second looks were known

    @property
    def key(self) -> str:
        decides = (self.kind, self.body, self.ground, self.hold, self.against, float(self.cost))
        return hashlib.sha256(json.dumps(decides).encode()).hexdigest()


def hunt_folder() -> Path:
    return state_dir() / FOLDER


class Store:
    """`told` holds a sentence when the store had to start from its copy, or from nothing."""

    def __init__(self) -> None:
        self.path = hunt_folder() / "hunt.db"
        self.copy = hunt_folder() / "hunt-copy.db"
        self.told = ""
        # Two programs that both find the file missing must not both put the copy in its place.
        with locked(self.path, StoreError):
            self._start()

    def _start(self) -> None:
        # SQLite makes an empty file before its first write: a kill at that place left no store.
        missing = not self.path.exists() or not self.path.stat().st_size
        if missing or _damaged(self.path):
            self._from_copy(missing)
        with self._open() as base:
            base.execute(
                f"CREATE TABLE IF NOT EXISTS hunts (hunt INTEGER PRIMARY KEY, {_HUNT_COLUMNS})"
            )
            base.execute(
                f"CREATE TABLE IF NOT EXISTS ideas (number INTEGER PRIMARY KEY, {_IDEA_COLUMNS})"
            )
            # A store from before a column was there gets it now; its rows are empty in it.
            for table, columns in (("hunts", _HUNT_COLUMNS), ("ideas", _IDEA_COLUMNS)):
                held = {row["name"] for row in base.execute(f"PRAGMA table_info({table})")}
                for column in columns.split(", "):
                    if column.split()[0] not in held:
                        base.execute(f"ALTER TABLE {table} ADD COLUMN {column}")

    def _from_copy(self, missing: bool) -> None:
        what = "was missing" if missing else "was damaged"
        if not missing:
            self.path.replace(self.path.with_name("hunt-damaged.db"))
        # The rest of an unfinished write belongs to the old file and would damage the new one.
        self.path.with_name("hunt.db-journal").unlink(missing_ok=True)
        if self.copy.exists() and not _damaged(self.copy):
            write_whole(self.path, self.copy.read_bytes())
            self.told = (
                f"The store of the edge hunt {what} and starts again from its last whole copy. "
                "Work done after that copy is done again."
            )
        elif not missing:
            self.told = (
                "The store of the edge hunt was damaged and there is no whole copy, so it starts "
                "empty. The damaged file is kept as hunt-damaged.db."
            )

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One connection for one piece of work: all of it is written, or nothing."""
        try:
            with closing(sqlite3.connect(self.path, timeout=_WAIT_SECONDS)) as base, base:
                base.row_factory = sqlite3.Row
                yield base
        except (sqlite3.OperationalError, pd.errors.DatabaseError) as error:
            # `read_sql` puts the error of SQLite inside one of its own.
            error = error.__cause__ or error
            raise StoreError(f"The store of the edge hunt cannot be used: {error}.") from error

    # --- hunts -------------------------------------------------------------------------------

    def new_hunt(self, **facts: object) -> int:
        names = ", ".join(facts)
        with self._open() as base:
            marks = ", ".join("?" * len(facts))
            made = base.execute(
                f"INSERT INTO hunts ({names}) VALUES ({marks})", tuple(facts.values())
            )
            return int(made.lastrowid)

    def set_hunt(self, hunt: int, **facts: object) -> None:
        names = ", ".join(f"{name} = ?" for name in facts)
        with self._open() as base:
            base.execute(f"UPDATE hunts SET {names} WHERE hunt = ?", (*facts.values(), hunt))

    def hunts(self) -> list[dict]:
        """Every hunt, the oldest first."""
        with self._open() as base:
            return [dict(row) for row in base.execute("SELECT * FROM hunts ORDER BY hunt")]

    def hunt(self, hunt: int) -> dict:
        return next(row for row in self.hunts() if row["hunt"] == hunt)

    # --- ideas -------------------------------------------------------------------------------

    def put(self, ideas: Sequence[Idea], hunt: int) -> int:
        """Add the ideas that are not there yet, and say how many those were."""
        added = 0
        with self._open() as base:
            for idea in ideas:
                row = {**asdict(idea), "clean": int(idea.clean), "key": idea.key}
                row |= {"hunt": hunt, "state": WAITING}
                marks = ", ".join("?" * len(row))
                done = base.execute(
                    f"INSERT OR IGNORE INTO ideas ({', '.join(row)}) VALUES ({marks})",
                    tuple(row.values()),
                )
                added += done.rowcount
        return added

    def hand_over(self, old: int, new: int) -> None:
        """Give the ideas that an ended hunt never read to a new one."""
        with self._open() as base:
            base.execute(
                "UPDATE ideas SET hunt = ? WHERE hunt = ? AND state = ?", (new, old, WAITING)
            )

    def search_again(self, numbers: Sequence[int], hunt: int | None) -> None:
        """Let ideas that got an error wait once more, in this hunt."""
        with self._open() as base:
            base.executemany(
                "UPDATE ideas SET hunt = ?, state = ?, error = NULL WHERE number = ?",
                [(hunt, WAITING, int(number)) for number in numbers],
            )

    def ideas(self, hunt: int | None = None) -> pd.DataFrame:
        """All ideas, or those of one hunt, in the order they were made."""
        where, given = ("", ()) if hunt is None else (" WHERE hunt = ?", (hunt,))
        with self._open() as base:
            return pd.read_sql(f"SELECT * FROM ideas{where} ORDER BY number", base, params=given)

    def idea(self, number: int) -> dict | None:
        with self._open() as base:
            row = base.execute("SELECT * FROM ideas WHERE number = ?", (int(number),)).fetchone()
        return None if row is None else dict(row)

    def waiting(self, hunt: int, most: int, without: Collection[str] = ()) -> list[dict]:
        """The next ideas to search, but none of the makers in `without`."""
        marks = ", ".join("?" * len(without))
        with self._open() as base:
            rows = base.execute(
                f"SELECT * FROM ideas WHERE hunt = ? AND state = ? AND maker NOT IN ({marks}) "
                "ORDER BY number LIMIT ?",
                (hunt, WAITING, *without, most),
            )
            return [dict(row) for row in rows]

    def search_view(self) -> pd.DataFrame:
        """The ideas and their search numbers, without anything from a second look."""
        found = self.ideas()
        found = found.loc[:, [name for name in found if not name.startswith("look_")]]
        # That a look was made is news too: only the best of the search get one. So is a pick.
        return found.assign(state=found["state"].replace([LOOKED, FOLLOWED], SEARCHED))

    def write_search(self, rows: Sequence[Mapping[str, object]]) -> None:
        """The search numbers, or the error, of the ideas in `rows`; each row names its number."""
        with self._open() as base:
            for row in rows:
                facts = {k: v for k, v in row.items() if k != "number"} | {"state": SEARCHED}
                names = ", ".join(f"{name} = ?" for name in facts)
                base.execute(
                    f"UPDATE ideas SET {names} WHERE number = ? AND state = ?",
                    (*facts.values(), row["number"], WAITING),
                )

    def uncounted(self, hunt: int) -> list[dict]:
        """The ideas that were read and that no ledger row holds yet; an error is no try."""
        with self._open() as base:
            rows = base.execute(
                "SELECT * FROM ideas WHERE hunt = ? AND state != ? AND error IS NULL "
                "AND counted = 0 ORDER BY number",
                (hunt, WAITING),
            )
            return [dict(row) for row in rows]

    def set_counted(self, numbers: Sequence[int]) -> None:
        with self._open() as base:
            base.executemany(
                "UPDATE ideas SET counted = 1 WHERE number = ?", [(int(n),) for n in numbers]
            )

    def write_groups(
        self, groups: Mapping[int, int], twins: Mapping[int, int] | None = None
    ) -> None:
        """The number of the group of look-alikes, for each idea number; `twins` names the earlier
        idea of a group that had its second look, for each group that has one."""
        twins = twins or {}
        with self._open() as base:
            base.executemany(
                "UPDATE ideas SET search_group = ?, look_twin = ? WHERE number = ?",
                [(int(group), twins.get(group), int(n)) for n, group in groups.items()],
            )

    def write_look(self, number: int, facts: Mapping[str, object]) -> bool:
        """The second look of an idea. The first one stays: False when there was one already."""
        names = ", ".join(f"{name} = ?" for name in facts)
        with self._open() as base:
            done = base.execute(
                f"UPDATE ideas SET {names}, state = CASE state WHEN ? THEN state ELSE ? END "
                "WHERE number = ? AND look_p IS NULL",
                (*facts.values(), FOLLOWED, LOOKED, int(number)),
            )
            return done.rowcount == 1

    def set_idea(self, number: int, **facts: object) -> None:
        """Words about an idea, such as its state; the numbers have their own calls."""
        names = ", ".join(f"{name} = ?" for name in facts)
        with self._open() as base:
            base.execute(f"UPDATE ideas SET {names} WHERE number = ?", (*facts.values(), number))

    # --- the copy ----------------------------------------------------------------------------

    def safe_copy(self) -> None:
        """A whole copy for the backup, also while another program writes."""
        with self._open() as base:
            write_whole(self.copy, base.serialize())


def _damaged(path: Path) -> bool:
    try:
        with closing(sqlite3.connect(path, timeout=_WAIT_SECONDS)) as base:
            return base.execute("PRAGMA quick_check").fetchone()[0] != "ok"
    except sqlite3.DatabaseError as error:
        # A busy file is no damaged file.
        return not isinstance(error, sqlite3.OperationalError)
