"""One step of a hunt: read waiting ideas, count them, give the second looks, then end.

Why in steps: a hunt can take hours on a computer that its owner uses. So a step works for some
minutes, saves after each batch, and the next one goes on from what is stored, also after a kill.
One lock file keeps two steps apart, and little free memory ends a step.

The order of the writes makes a kill harmless. The daily series are saved first, then the numbers of
the ideas, then the row in the run ledger, then the mark that they are counted. A step begins with
the ideas that are not counted yet; its row carries the hash of their keys, so work done twice is
one look in the count of tries.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import time
from collections.abc import Iterator
from datetime import datetime

import filelock
import pandas as pd

from alpha_terminal.hunt import bred, formulas
from alpha_terminal.hunt.bar_faults import keep_faults
from alpha_terminal.hunt.going import BY_NIGHT, can_work, is_night, step_lock
from alpha_terminal.hunt.makers import GROUNDS, TOSS
from alpha_terminal.hunt.page import is_old, write_page
from alpha_terminal.hunt.reading import part
from alpha_terminal.hunt.second import Looker, add_series, choose, read_series
from alpha_terminal.hunt.signals import Scores
from alpha_terminal.hunt.store import DONE, SEARCHING, Store, hunt_folder
from alpha_terminal.hunt.tried import FAILURES, idea_of, try_idea
from alpha_terminal.hunt.tries import (
    count,
    count_again,
    count_formulas,
    count_looks,
    facts_of,
    hash_of,
)
from alpha_terminal.journal import JournalError
from alpha_terminal.lab import LabError
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.text import cut

BATCH = 200
NICE = 10
START_ABOVE, STOP_BELOW = 40, 25  # percent of the memory that is free
BUSY = "Another step of the edge hunt is working."
GOES_ON = "The rest comes in the next step."
AT_ITS_END = "The hunt is at its end."
NOTHING = "The edge hunt has nothing to do."


def free_memory() -> int | None:
    """Percent of the memory that is free, or None on a computer without this program."""
    try:
        said = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r"free percentage: (\d+)%", said.stdout)
    return int(found[1]) if found else None


def waits_for_memory() -> str:
    """Why no step can start now, or nothing when there is enough memory."""
    free = free_memory()
    if free is None or free > START_ABOVE:
        return ""
    return (
        f"The edge hunt waits: {free}% of the memory is free and it starts above "
        f"{START_ABOVE}%. Close some programs, or ask for the hunt again later."
    )


def step(seconds: float = 600) -> str:
    """Work on the oldest open hunt for at most `seconds` and say in a sentence what was done."""
    hunt_folder().mkdir(parents=True, exist_ok=True)
    try:
        # A text that looks at the lock holds it for a moment, and that must not end this step.
        with step_lock(1):
            return _step(time.monotonic() + seconds)
    except filelock.Timeout:
        return BUSY


def steps() -> Iterator[str]:
    """Step after step, until one of them can do nothing more now."""
    while True:
        said = step()
        yield said
        if GOES_ON not in said and AT_ITS_END not in said:
            return


def _step(deadline: float) -> str:
    store = Store()
    told = f"{store.told} {count_again(store)}".strip()  # what a step before a kill had read
    hunts = store.hunts()
    ready = can_work(hunts, is_night())
    if not ready:
        is_open = any(hunt["state"] == SEARCHING for hunt in hunts)
        said = f"The edge hunt {BY_NIGHT}" if is_open else NOTHING
        # A kill after the last write of a hunt left the page of the time before.
        if hunts and is_old(store):
            store.safe_copy()
            said = f"{said} {write_page(store)}"
        return f"{told} {said}".strip()
    if waits := waits_for_memory():
        said = f"{told} {waits}".strip()
        store.set_hunt(ready[0]["hunt"], last_step=_minute(), note=said)
        return said
    # The owner's own programs come first. A system that refuses this must not stop the hunt.
    with contextlib.suppress(PermissionError):
        os.nice(max(0, NICE - os.nice(0)))
    work = _Work(store, ready[0], deadline)
    try:
        said = work.run()
    except (BarsStoreError, JournalError, LabError) as error:  # the looks read what is followed
        said = str(error)
    said = f"{store.told} {said}".strip()
    store.set_hunt(ready[0]["hunt"], last_step=_minute(), note=said)
    store.safe_copy()
    return f"{said} {write_page(store)}".strip()


def _minute() -> str:
    return datetime.now().isoformat(timespec="minutes")


class _Work:
    def __init__(self, store: Store, hunt: dict, deadline: float) -> None:
        self.store, self.hunt, self.number = store, hunt, hunt["hunt"]
        self.deadline = deadline
        self.ground = GROUNDS[hunt["ground"]]
        self.cut = pd.Timestamp(hunt["cut"])
        self.file = f"search-{self.number}.parquet"
        self.formulas = hunt_folder() / f"search-{self.number}-formulas"

    def run(self) -> str:
        # A missing package must end the step here, not stand as an error on every idea.
        import statsmodels.api  # noqa: F401

        panel = self.ground.load()
        keep_faults(self.store, self.number, panel)
        search = part(panel, "search", self.ground.split_markets, self.cut)
        look = part(panel, "look", self.ground.split_markets, self.cut)
        facts = facts_of(search, look, self.cut)
        if made := json.loads(self.hunt["facts"] or "{}").get("formulas"):
            facts["formulas"] = made  # the search was done in a step before this one
        self.store.set_hunt(self.number, facts=json.dumps(facts))
        done, stop = self._search(search)
        said = [f"{done} ideas read."] if done else []
        if not stop and self._breeds(facts):
            stop, trouble = self._breed(search, facts)
            if not stop:
                done, stop = self._search(search)
                said += [trouble, f"{done} ideas of the formula search read."]
        said.append(count(self.store, self.store.hunt(self.number)))
        if not stop:
            looker = Looker(self.store, panel, self.ground, self.cut)
            looks, stop, trouble = self._looks(looker, facts)
            said += [f"{looks} second looks, coin tosses included."] if looks else []
            said.append(trouble if trouble not in said else "")
        if not stop:
            for path in hunt_folder().glob(f"search-{self.number}[.-]*"):
                path.unlink(missing_ok=True)
            self.store.set_hunt(self.number, state=DONE)
            stop = AT_ITS_END
        return " ".join(filter(None, [*said, stop]))

    def _why_stop(self) -> str:
        """The reason to end this step now, or nothing."""
        if self.store.hunt(self.number)["state"] != SEARCHING:
            return "The hunt was stopped."
        if time.monotonic() >= self.deadline:
            return GOES_ON
        free = free_memory()
        if free is not None and free < STOP_BELOW:
            return f"Only {free}% of the memory is free; the rest comes in the next step."
        return ""

    def _breeds(self, facts: dict) -> bool:
        wanted = bred.asked(json.loads(self.hunt["families"] or "null"))
        enough = len(self.ground.symbols()) >= bred.MIN_MARKETS
        return wanted and enough and "formulas" not in facts and not self._last_day_is_over()

    def _breed(self, search: object, facts: dict) -> tuple[str, str]:
        """The formula search, saved after each call; its best become ideas of this hunt.

        Back come the reason to end the step, and a sentence when the ledger row failed.
        """
        state = bred.load(self.number)
        while not bred.finished(state):
            if stop := self._why_stop():
                return stop, ""
            try:
                state = bred.next_call(state, search, self.number)
            except LabError as error:
                return f"The formula search waits. {error}", ""
            bred.save(self.number, state)
        key = hash_of(bred.texts_of(state), f"formula search {self.number}")
        made = facts | {"formulas": bred.facts_of(state, search) | {"key": key}}
        self.store.put(list(bred.ideas_of(self.ground, state)), self.number)
        # The row goes first: a kill between the two leaves work to do again, not a missing count.
        trouble = count_formulas(self.store.hunt(self.number) | {"facts": json.dumps(made)})
        facts |= made
        self.store.set_hunt(self.number, facts=json.dumps(facts))
        return "", trouble

    def _tables(self, rows: list[dict], scores: Scores) -> None:
        """What the lab has to work out before these ideas can be read."""
        makers = {row["maker"] for row in rows}
        if formulas.MAKER in makers:
            formulas.tables_of(scores, self.formulas).want(formulas.in_use())
        if bred.MAKER in makers:
            wanted = [bred.formula_of(idea_of(r)) for r in rows if r["maker"] == bred.MAKER]
            bred.tables_of(scores).only(wanted)

    def _search(self, search: object) -> tuple[int, str]:
        scores, done, without, trouble = Scores(search), 0, (), ""
        while not self._last_day_is_over():
            rows = self.store.waiting(self.number, BATCH, without)
            if not rows:
                return done, trouble
            if stop := self._why_stop():
                return done, stop
            try:
                self._tables(rows, scores)
            except LabError as error:
                # The others are searched, and the formulas wait for a lab that answers.
                without = (formulas.MAKER, bred.MAKER)
                trouble = f"The formulas wait. {error}"
                continue
            self._batch(rows, scores)
            done += len(rows)
        return done, ""

    def _last_day_is_over(self) -> bool:
        until = self.hunt["until"]
        return bool(until) and datetime.now().date().isoformat() > until

    def _batch(self, rows: list[dict], scores: Scores) -> None:
        series, found = {}, []
        for row in rows:
            try:
                tried = try_idea(idea_of(row), scores)
            except FAILURES as error:
                found.append(
                    {"number": row["number"], "error": cut(f"{type(error).__name__}: {error}", 300)}
                )
                continue
            series[row["number"]] = tried.reading.net
            numbers = {
                "search_sharpe": tried.sharpe,
                "search_t": tried.line.t,
                "search_p": tried.line.p,
            }
            found.append({"number": row["number"], **numbers, **tried.numbers("search")})
        if series:
            add_series(self.file, series)
        self.store.write_search(found)

    def _looks(self, looker: Looker, facts: dict) -> tuple[int, str, str]:
        chosen = self._chosen()
        trouble = count_looks(self.store, self.store.hunt(self.number))
        done = 0
        rows = [self.store.idea(number) for number in chosen]
        formulas.tables_of(looker.searched, self.formulas)  # the tables of the search are there
        looker.ask_lab([row for row in rows if pd.isna(row["look_p"])])
        rows += [
            row
            for row in self.store.ideas(self.number).to_dict("records")
            if row["maker"] == TOSS and pd.notna(row["search_days"])
        ]
        for row in rows:
            if pd.notna(row["look_p"]):
                continue
            if stop := self._why_stop():
                return done, stop, trouble
            looker.toss(row) if row["maker"] == TOSS else looker.look(row)
            done += 1
        self.store.set_hunt(self.number, facts=json.dumps(facts | {"effects": looker.effects()}))
        return done, "", trouble

    def _chosen(self) -> list[int]:
        """Chosen once: after a kill the same ideas get their look, whatever was looked at since."""
        kept = self.store.hunt(self.number)["chosen"]
        if kept is not None:
            return json.loads(kept)
        groups, chosen = choose(self.store, self.number, self.ground.name, read_series(self.file))
        self.store.set_hunt(self.number, alike=groups, chosen=json.dumps(chosen))
        return chosen
