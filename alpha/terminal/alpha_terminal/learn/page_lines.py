"""The lines of the pages of a run, each with the card that explains it.

Why it is built this way: `explain` is asked about lines copied from the page, and a wrong card is
worse than none. So the page itself is made again, by the function that writes it, and a line gets
its card from the place where it stands: the heading above it, else the name it begins with. A new
card shows its figures from the same lines, so they cannot differ from the page. Nothing is guessed:
a line that has neither has no card. The page of an idea that the owner saved is read too: it has
lines of its own, and what the owner wrote there explains no reading, so it has no card. A
Setup Lab run has no report page: its lines are those of the page of a saved setup and of the page
with its charts, from the row that both show. The pictures of a backtest are the last page asked,
because they must be drawn again; only their table holds figures to explain.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby

from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import RecordedError
from alpha_terminal.engine.repeats import find_repeat
from alpha_terminal.ideas.saved import SETUP_LAB, WHY, report_pages
from alpha_terminal.learn.cards import Card, by_start, flat, named
from alpha_terminal.notebook import SAFE_DOLLAR, Line, layout
from alpha_terminal.reports.ideas import group_ideas
from alpha_terminal.reports.page import IDEA_HEAD, idea_document
from alpha_terminal.reports.pictures import picture_page
from alpha_terminal.reports.setup_page import NO_TABLE, RULE_HEAD, figure_lines, results_lines
from alpha_terminal.reports.words import CHECKS_MISSING, error_line
from alpha_terminal.return_source import MISSING, page_parts
from alpha_terminal.setup_lab.controls import EVENTS
from alpha_terminal.setup_lab.report import recorded_line

# The bars held, a count, or the name of a column, that stand before the name of a reading.
_BEFORE_A_NAME = re.compile(r"^(After \d+ bars?: )?((\d+|Whole run:|Earlier part:|Recent part:) )?")
# The blocks that close each page: they stand under no heading, whatever part comes before them.
CLOSING = 2
ENOUGH_WORDS = 4  # a shorter piece of a line can be a word that the owner typed


@dataclass(frozen=True)
class PageLine:
    text: str
    card: Card | None
    heading: bool


def page_lines(row: dict) -> list[PageLine]:
    """The page of the idea with the figures of the run in `row`; empty for a row without a page."""
    if row.get("kind") == SETUP_LAB:
        return _setup_lines(row)
    ideas = group_ideas(read_rows()).items()
    number = row["run_index"]
    for idea, rows in ideas:
        if any(one["run_index"] == number for one in rows):
            # The page shows its last run, and its table holds every run of the idea.
            last = sorted(rows, key=lambda one: one["run_index"] == number)
            return _lines(idea_document(idea, last))
    return []


def _has_table(row: Mapping) -> bool:
    return "horizons" in (row.get("readings") or {})


def _setup_lines(row: Mapping) -> list[PageLine]:
    """The lines that the two pages of a setup print from its row."""
    if not _has_table(row):  # an older row, which may lack the other fields too
        return _lines(layout([Line(""), *results_lines(row)])[0])
    before = read_rows()[: row["run_index"] - 1]
    way = row["readings"].get("counted", EVENTS)
    look = {"run_id": row["run_index"], "seed": row["options"]["seed"], "counted": way}
    look["repeat"] = find_repeat(before, row)
    lines = [*figure_lines(row), Line(recorded_line(look))]
    *others, last = _lines(layout([Line(""), *lines])[0])
    # It can begin with the name of an earlier run, as answers without random dates do too.
    return [*others, replace(last, card=named("random-dates"))]


def picture_lines(row: Mapping) -> list[PageLine]:
    """The table and the legends of the pictures of a backtest; empty for a run without them.

    The headings and what stands above them are left out: they are found by their beginning.
    """
    try:
        blocks = picture_page(row["run_index"])
    except RecordedError:
        return []
    found: list[PageLine] = []
    headings = 0
    for block in blocks:
        headings += bool(block.get("bold"))
        if headings < 2 or block.get("bold") or not block.get("text"):  # the first is the name
            continue
        lines = block["text"].replace(SAFE_DOLLAR, "$").split("\n")
        card = by_start(lines[0]) if block.get("mono") else None
        found += [PageLine(line, card, False) for line in lines]
    return found


def saved_lines(row: dict) -> list[list[PageLine]]:
    """The lines of each saved idea's page that holds the run; the name is the owner's too."""
    return [
        [PageLine(blocks[0]["text"].replace(SAFE_DOLLAR, "$"), None, True), *_lines(blocks)]
        for blocks in report_pages(row["run_index"])
    ]


def _lines(blocks: Sequence[dict]) -> list[PageLine]:
    found: list[PageLine] = []
    held: Card | None = None  # the card of the heading above
    head = ""
    # The first block is the name of the idea, which can be any word.
    for place, block in enumerate(blocks[1:], start=1):
        if place == len(blocks) - CLOSING:
            held = None
        lines = block.get("text", "").replace(SAFE_DOLLAR, "$").split("\n")
        if block.get("bold"):
            head, held = lines[0], named(lines[0])
            found.append(PageLine(head, held, True))
            continue
        if head in (IDEA_HEAD, RULE_HEAD) or lines[0].startswith(WHY):
            found += [PageLine(line, None, False) for line in lines if line]
            head = ""  # what the owner wrote is one block, and the figures can follow it
            continue
        # Each note has a line of its own, and all of them are one reading.
        first = by_start(lines[0])
        above = first if lines[0].startswith("Notes: ") else held
        for line in filter(None, lines):
            # A row that begins with a figure has no name, so the head of its table explains it.
            row_of_table = block.get("mono") and above is None and line[0].isdigit()
            found.append(PageLine(line, _card_of(line, first if row_of_table else above), False))
    return found


def _card_of(line: str, above: Card | None) -> Card | None:
    own = by_start(_BEFORE_A_NAME.sub("", line))
    if above is None:
        return own
    # "Return a year" also stands under "When it changed"; "Best 5 days" has a card of its own.
    return own if own is not None and not own.readings else above


def look_up(text: str, lines: Sequence[PageLine]) -> tuple[bool, Card | None]:
    """Whether the text stands on the page, and its card when the page leaves no doubt."""
    said = flat(text)
    held = [line.card for line in lines if flat(line.text) == said]
    if not held and _is_a_piece(said):
        # A table is copied in one piece, so lines that share a card are read as one text.
        piece = re.compile(rf"(?<!\w){re.escape(said)}(?!\w)")
        joined = groupby(lines, key=lambda line: line.card)
        held = [
            card for card, same in joined if piece.search(flat(" ".join(one.text for one in same)))
        ]
    fits = {card for card in held if card is not None}
    return bool(held), fits.pop() if len(fits) == 1 else None


def _is_a_piece(said: str) -> bool:
    count = len(said.split())
    return count >= ENOUGH_WORDS or (count > 1 and any(map(str.isdigit, said)))


def newest_with_parts() -> dict | None:
    """The newest run whose page says where its return comes from; None when there is none."""
    rows = [row for rows in group_ideas(read_rows()).values() for row in rows]
    for row in sorted(rows, key=lambda one: one["run_index"], reverse=True):
        if row.get("result_sha256") and not error_line(row) and page_parts(row)[0][0]:
            return row
    return None


def newest_setup() -> dict | None:
    """The newest Setup Lab run whose row holds its table; None when there is none."""
    rows = (row for row in reversed(read_rows()) if row.get("kind") == SETUP_LAB)
    return next((row for row in rows if _has_table(row) and not error_line(row)), None)


def why_missing(lines: Sequence[PageLine]) -> str | None:
    """The page's own sentence when the stored files of the run cannot be read."""
    known = (CHECKS_MISSING, MISSING, NO_TABLE)
    return next((line.text for line in lines if line.text in known), None)
