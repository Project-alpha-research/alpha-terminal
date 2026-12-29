"""The lines of the report page of a run, each with the card that explains it.

Why it is built this way: `explain` is asked about lines copied from the page, and a wrong card is
worse than none. So the page itself is made again, by the function that writes it, and a line gets
its card from the place where it stands: the heading above it, else the name it begins with. A new
card shows its figures from the same lines, so they cannot differ from the page. Nothing is guessed:
a line that has neither has no card. The page of an idea that the owner saved is read too: it has
lines of its own, and what the owner wrote there explains no reading, so it has no card.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas.saved import WHY, report_pages
from alpha_terminal.learn.cards import Card, by_start, flat, named
from alpha_terminal.notebook import SAFE_DOLLAR
from alpha_terminal.reports.ideas import group_ideas
from alpha_terminal.reports.page import IDEA_HEAD, idea_document
from alpha_terminal.reports.words import CHECKS_MISSING, error_line
from alpha_terminal.return_source import MISSING, page_parts

# A count, or the name of a column, that stands before the name of a reading.
_BEFORE_A_NAME = re.compile(r"^(\d+|Whole run:|Earlier part:|Recent part:) ")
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
    ideas = group_ideas(read_rows()).items()
    number = row["run_index"]
    for idea, rows in ideas:
        if any(one["run_index"] == number for one in rows):
            # The page shows its last run, and its table holds every run of the idea.
            last = sorted(rows, key=lambda one: one["run_index"] == number)
            return _lines(idea_document(idea, last))
    return []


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
        if head == IDEA_HEAD or lines[0].startswith(WHY):
            found += [PageLine(line, None, False) for line in lines if line]
            head = ""  # the idea is one block, and the figures of the run follow it
            continue
        # Each note has a line of its own, and all of them are one reading.
        above = by_start(lines[0]) if lines[0].startswith("Notes: ") else held
        found += [PageLine(line, _card_of(line, above), False) for line in lines if line]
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


def why_missing(lines: Sequence[PageLine]) -> str | None:
    """The page's own sentence when the stored files of the run cannot be read."""
    return next((line.text for line in lines if line.text in (CHECKS_MISSING, MISSING)), None)
