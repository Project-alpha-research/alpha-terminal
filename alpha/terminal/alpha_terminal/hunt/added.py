"""`hunt.add`: an idea that the owner and his assistant wrote goes into the hunt.

It is read, counted and corrected like every other idea. Two things are different. Its code can do
anything, so it runs once here, on the search part only, with the look-ahead check of `panel_test`;
a flag stands on the idea and refuses nothing. And it may have been written after second looks were
seen. Such an idea is marked (`clean` is False) and corrected in a list of its own, because many
versions of a good idea would loosen the line for the others.
"""

from __future__ import annotations

import ast
import hashlib
import time

import pandas as pd
from pydantic import ValidationError

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.hunt import summary
from alpha_terminal.hunt.makers import GROUNDS, TOSS, Ground
from alpha_terminal.hunt.open_hunts import hunt_for_more
from alpha_terminal.hunt.page import refresh_page
from alpha_terminal.hunt.published import WRITTEN, WRITTEN_FAMILY, library_table
from alpha_terminal.hunt.reading import CUT, part
from alpha_terminal.hunt.store import Idea, Store, StoreError
from alpha_terminal.hunt.tried import FAILURES
from alpha_terminal.ideas.library import Run
from alpha_terminal.research.bars_store import BarsStoreError

MOST_DAYS = 60
ASK_WHY = (
    "Give the idea its reason (why) and why nobody takes it (other_side), one sentence each: an "
    "idea without them can be luck that nobody questions. Nothing was added."
)
MARKED = (
    "It is marked, because it was written after second looks were known; "
    "paper days are the clean test."
)
_TOOLS = {"rank": ("panel_test", "factor(p)"), "when": ("setup_lab", "rule(df)")}


def add(
    name: str,
    code: str,
    ground: str,
    hold: int,
    why: str = "",
    other_side: str = "",
    kind: str = "rank",
) -> str:
    """Add an idea of your own: `code` holds `def factor(p)` for a ranking, or `def rule(df)`.

    `p` has the frames open, high, low, close and volume, days down and markets across; `df` has the
    bars of one market. `kind` is "rank" or "when". `hold` is the number of days. `why` says why it
    may work and `other_side` why nobody takes it. `hunt.start` then searches it with the others.
    """
    place = GROUNDS.get(str(ground).lower().strip())
    if trouble := _wrong(name, code, place, hold, kind):
        return f"{trouble} Nothing was added."
    if not str(why).strip() or not str(other_side).strip():
        return ASK_WHY
    idea = Idea(
        name=f"{' '.join(name.split())}, {hold} days",
        kind=kind,
        body=f"{WRITTEN}|0\n{code}",
        ground=place.name,
        family=WRITTEN_FAMILY,
        hold=hold,
        against=place.against[kind],
        cost=place.cost,
        why=" ".join(why.split()),
        other_side=" ".join(other_side.split()).rstrip("."),
        maker=WRITTEN,
    )
    try:
        return _add(Store(), place, idea, code)
    except (StoreError, BarsStoreError) as error:
        return f"Nothing was added. {error}"


def _wrong(name: str, code: str, place: Ground | None, hold: int, kind: str) -> str:
    if place is None:
        return f"The hunt knows these grounds: {', '.join(GROUNDS)}."
    if kind not in _TOOLS:
        return 'The kind is "rank" or "when".'
    if not isinstance(name, str) or not name.strip():
        return "Give the idea a name."
    if isinstance(hold, bool) or not isinstance(hold, int) or not 1 <= hold <= MOST_DAYS:
        return f"The hold is a whole number of days from 1 to {MOST_DAYS}."
    tool, wanted = _TOOLS[kind]
    try:
        Run(rule=name, differs="", run_with=tool, code=code, data_held="yes", data_note="")
    except ValidationError as error:
        said = error.errors()[0]["msg"].removeprefix("Value error, ")
        return f"The code needs def {wanted}: {said}."
    return ""


def _add(store: Store, ground: Ground, idea: Idea, code: str) -> str:
    ideas = store.ideas()
    there = ideas.loc[ideas["key"] == idea.key, "number"]
    if len(there):
        return f"The hunt has this idea already: it is idea {int(there.iloc[0])}."
    search = part(ground.load(), "search", ground.split_markets, CUT)
    try:
        flag = _look_ahead(idea, search)
    except FAILURES as error:
        return f"Nothing was added. Its code raised an error: {type(error).__name__}: {error}."
    marked = _second_looks_known(ideas, ground) or _tested(code, idea.kind)
    idea = Idea(**{**idea.__dict__, "clean": not marked})
    hunt = hunt_for_more(store, ground, CUT)
    store.put([idea], hunt)
    number = int(store.ideas(hunt).set_index("key").loc[idea.key, "number"])
    store.set_idea(number, flag=flag or None)
    store.safe_copy()
    return summary.whole(
        [
            store.told,
            f"Added as idea {number} of the edge hunt: {idea.name}, {ground.words}.",
            flag,
            MARKED if marked else "",
            f'It is not searched yet. When all your ideas are in, say: "Hunt for edges in '
            f'{ground.words}." Each one counts as a try.',
        ],
        (),
        *filter(None, [refresh_page()]),
        grounds=[ground.name],
    )


def _look_ahead(idea: Idea, search: object) -> str:
    """One run on the search part, then on shorter ones: earlier values must not move."""
    from alpha_terminal.research.panel_test import check_lookahead

    def table(panel: object) -> pd.DataFrame:
        return library_table(idea, panel).astype(float)

    started = time.monotonic()
    values = table(search)
    return " ".join(check_lookahead(table, search, values, time.monotonic() - started)[1])


def _second_looks_known(ideas: pd.DataFrame, ground: Ground) -> bool:
    of_ground = ideas[(ideas["ground"] == ground.name) & (ideas["maker"] != TOSS)]
    return bool(of_ground["look_p"].notna().any())


def _tested(code: str, kind: str) -> bool:
    """True when a normal test ran this code, because such a test shows the recent years."""
    wanted = {"rank": "factor", "when": "rule"}[kind]
    own = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == wanted]
    texts = [code, *(ast.get_source_segment(code, node) or "" for node in own)]
    # A test hashes the whole code, or the function alone with the end of its last line.
    forms = {form for text in texts for form in (text, text.strip(), f"{text.strip()}\n")}
    hashes = {hashlib.sha256(form.encode()).hexdigest() for form in forms}
    try:
        return any(row.get("script_hash") in hashes for row in read_rows())
    except LedgerError:
        return False  # a damaged ledger is said by the next step of the hunt
