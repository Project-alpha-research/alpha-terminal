"""The lines of the pages of a run, each with the card that explains it.

Why it is built this way: `explain` is asked about lines copied from the page, and a wrong card is
worse than none. So the page itself is made again, by the function that writes it, and a line gets
its card from the place where it stands: the heading above it, else the name it begins with. A new
card shows its figures from the same lines, so they cannot differ from the page. Nothing is guessed:
a line that has neither has no card. The page of an idea that the owner saved is read too: it has
lines of its own, and what the owner wrote there explains no reading, so it has no card. A
Setup Lab run has no report page: its lines are those of the page of a saved setup and of the page
with its charts, from the row that both show. The rows of a shape search and of mined shapes hold no
table, so their pages cannot be made again: they are read from the owner's Notebooks, and so is the
story of an idea, which each page tells by the run it names. The pictures of a backtest are the last
page asked, because they must be drawn again.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby

from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import RecordedError
from alpha_terminal.engine.repeats import find_repeat
from alpha_terminal.ideas.card import LABELS
from alpha_terminal.ideas.saved import SETUP_LAB, WHY, report_pages
from alpha_terminal.learn.cards import Card, by_sentence, by_start, flat, named
from alpha_terminal.notebook import SAFE_DOLLAR, Line, layout
from alpha_terminal.reports.ideas import group_ideas
from alpha_terminal.reports.page import IDEA_HEAD, idea_document
from alpha_terminal.reports.pictures import picture_page
from alpha_terminal.reports.setup_page import NO_TABLE, RULE_HEAD, figure_lines, results_lines
from alpha_terminal.reports.words import CHECKS_MISSING, error_line
from alpha_terminal.reports.write import written_pages
from alpha_terminal.return_source import MISSING, page_parts
from alpha_terminal.setup_lab.controls import EVENTS
from alpha_terminal.setup_lab.report import recorded_line
from alpha_terminal.shapes.mine_report import WRAP
from alpha_terminal.terminal_api import TerminalApi

# The bars held, a count, or the name of a column, that stand before the name of a reading.
_BEFORE_A_NAME = re.compile(r"^(After \d+ bars?: )?((\d+|Whole run:|Earlier part:|Recent part:) )?")
# The blocks that close each page: they stand under no heading, whatever part comes before them.
CLOSING = 2
ENOUGH_WORDS = 4  # a shorter piece of a line can be a word that the owner typed
# The pages of the two shape calls: how their keys in the index begin, by the kind of their run.
SHAPE_KEYS = {"find_shape": "find-shape|", "mine_shapes": "mine-shapes|"}
# The sentence on a repeat names the earlier run too, but not in these words.
_RECORDED = re.compile(r"Recorded as run (\d+)|no new try \(run (\d+)\)")
_DAY = r"\d{4}-\d\d-\d\d"
# What the lines of these pages begin with, and the card of each. They stand here and not in
# `SENTENCES`, because a word that the owner types can begin like some of them.
_SHAPE_LINES = (
    (rf"The shape of .+ from {_DAY} to ", "shape-finds"),
    (r"Counted: |No stretch is alike", "shape-finds"),
    (r"\d+ other markets? had this shape", "shape-finds"),
    (r"[\d,]+ older finds? (is|are) not in this list", "shape-finds"),
    (rf"\S+ {_DAY} to {_DAY} ", "shape-finds"),
    (rf"After \d+ days?: |\s*over by {_DAY}: ", "after-finds"),
    (r"Shapes that repeat in |Each part: matches|A match counts from ", "shape-groups"),
    (r"\d+ (up|down|flat)\b|training: |unseen: |\d+ groups were made", "shape-groups"),
    (r"The unseen range leaves out zero|No group('s unseen range| has enough)", "shape-groups"),
    (r"Groups? [\d, ]+ held in training only|The difference changed its sign", "shape-groups"),
    (r"How clearly the groups stand apart: ", "groups-apart"),
    (rf"\d+ markets read, |\d+ of \d+ markets? |{_DAY} has no bar|Left out: |Data: ", "bars"),
    (r"Commission \d", "costs"),
    (r"The same (test was made before|look as run)|Not recorded", "record"),
)
_STORY_LINES = (
    (r"Step \d+: run \d+|Newest (finished run with figures|run): run \d+", "record"),
    (r"Commission: |Run \d+: (commission |not after costs)", "costs"),
)
# The parts of a story in the words of the report pages; the others hold what the owner wrote.
_READ_PARTS = ("Other explanations", "What is known", "Limits")


@dataclass(frozen=True)
class PageLine:
    text: str
    card: Card | None
    heading: bool


def page_lines(row: dict, api: TerminalApi | None = None) -> list[PageLine]:
    """The page of the idea with the figures of the run in `row`; empty for a row without a page."""
    if row.get("kind") == SETUP_LAB:
        return _setup_lines(row)
    if row.get("kind") in SHAPE_KEYS:
        pages = _shape_pages(row["kind"], api)
        return next((lines for run, lines in pages if run == row["run_index"]), [])
    ideas = group_ideas(read_rows()).items()
    number = row["run_index"]
    for idea, rows in ideas:
        if any(one["run_index"] == number for one in rows):
            # The page shows its last run, and its table holds every run of the idea.
            last = sorted(rows, key=lambda one: one["run_index"] == number)
            return _lines(idea_document(idea, last))
    return []


def _starts(line: str, known: Sequence[tuple[str, str]]) -> Card | None:
    return next((named(card) for start, card in known if re.match(start, line)), None)


def _text_of(block: Mapping) -> str:
    return (block.get("text") or "").replace(SAFE_DOLLAR, "$")


def _shape_pages(kind: str, api: TerminalApi | None) -> Iterator[tuple[int, list[PageLine]]]:
    """Each page of this kind of shape call that names its run, with the number of the run."""
    for blocks in written_pages(SHAPE_KEYS[kind], api):
        # The page of mined shapes breaks its lines, also between "run" and its number.
        said = " ".join(" ".join(_text_of(block).split()) for block in blocks)
        if found := _RECORDED.findall(said):
            width = WRAP if kind == "mine_shapes" else math.inf
            yield int("".join(found[-1])), _shape_lines(blocks, width)


def _shape_lines(blocks: Sequence[dict], width: float) -> list[PageLine]:
    """The lines of the page; one that goes on with the sentence above it has the card of that."""
    found = []
    for place, block in enumerate(blocks):
        heading, before = place == 0 or bool(block.get("bold")), None
        for line in filter(str.strip, _text_of(block).split("\n")):
            own = None if heading else _shape_card(line)
            if own is None and before is not None and _goes_on(before.text, line, width):
                own = before.card
            before = PageLine(line, own, heading)
            found.append(before)
    return found


def _shape_card(line: str) -> Card | None:
    return _starts(line, _SHAPE_LINES) or by_sentence(_BEFORE_A_NAME.sub("", line))


def _goes_on(before: str, line: str, width: float) -> bool:
    """Whether the page broke a sentence here: its next word had no room, or a list indents it."""
    return line.startswith("  ") or len(before) + 1 + len(line.split()[0]) > width


def story_lines(run: int, api: TerminalApi | None = None) -> Iterator[list[PageLine]]:
    """The lines of each story that names the run."""
    for blocks in written_pages("story-", api):
        if re.search(rf"\brun {run}\b", "\n".join(map(_text_of, blocks))):
            yield _story_lines(blocks)


def _story_lines(blocks: Sequence[dict]) -> list[PageLine]:
    found, part = [], ""
    for place, block in enumerate(blocks):
        text = _text_of(block)
        lines = [line for line in text.split("\n") if line]
        if not lines:
            continue  # the drawing
        heading = place == 0 or bool(block.get("bold"))
        part = text if heading else part
        if heading or text.startswith(f"{LABELS['rivals']}: "):
            cards = [None] * len(lines)
        elif part == "The data":
            cards = [named("bars")] * len(lines)
        elif part in _READ_PARTS:
            cards = [_starts(line, _STORY_LINES) for line in lines]
            plain = _cards_of(lines, bool(block.get("mono")), None)
            cards = [own or other for own, other in zip(cards, plain, strict=True)]
        else:  # one item is one block, and a changed line of the script is no step
            own = None if block.get("mono") or part != "What was done" else lines[0]
            cards = [own and _starts(own, _STORY_LINES)] * len(lines)
        found += [PageLine(line, card, heading) for line, card in zip(lines, cards, strict=True)]
    return found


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
    """The page of the pictures of a backtest; empty for a run without them. Its name and its
    legends have no card."""
    try:
        blocks = picture_page(row["run_index"])
    except RecordedError:
        return []
    found: list[PageLine] = []
    headings = 0
    for block in blocks:
        heading = bool(block.get("bold"))
        headings += heading
        lines = [line for line in _text_of(block).split("\n") if line]
        legend = headings > 1 and not heading and not block.get("mono")
        # The first heading is the name of the page.
        card = None if not lines or legend or (heading and headings == 1) else by_start(lines[0])
        found += [PageLine(line, card, heading) for line in lines]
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
        cards = _cards_of(lines, bool(block.get("mono")), held)
        found += [PageLine(line, card, False) for line, card in zip(lines, cards, strict=True)]
    return [line for line in found if line.text]


def _cards_of(lines: Sequence[str], mono: bool, held: Card | None) -> list[Card | None]:
    """The card of each line of one block; `held` is that of the heading above."""
    # Each note has a line of its own, and all of them are one reading.
    first = by_start(lines[0])
    above = first if lines[0].startswith("Notes: ") else held
    # A row that begins with a figure has no name, so the head of its table explains it.
    return [
        _card_of(line, first if mono and above is None and line[:1].isdigit() else above)
        for line in lines
    ]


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


def newest_shape(kind: str, api: TerminalApi | None = None) -> dict | None:
    """The newest run of this kind of shape call that has a page; None when there is none."""
    paged = {run for run, _ in _shape_pages(kind, api)}
    rows = (row for row in reversed(read_rows()) if row["run_index"] in paged)
    return next((row for row in rows if row.get("kind") == kind), None)


def why_missing(lines: Sequence[PageLine]) -> str | None:
    """The page's own sentence when the stored files of the run cannot be read."""
    known = (CHECKS_MISSING, MISSING, NO_TABLE)
    return next((line.text for line in lines if line.text in known), None)
