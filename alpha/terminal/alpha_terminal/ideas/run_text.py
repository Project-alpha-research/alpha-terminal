"""The printed answer of `run_idea`: the rule and source of the idea, then the tool's own text.

Why it is built this way: the assistant reads up to 3,000 characters of a printed answer, so what a
longer one loses is said. The head gives way first: the later work, the source, the length of the
lines on past studies, then the note on data. Whole lines from the end of the tool's text go last. A
look-ahead sentence, a run number, the commission, the words on survivors and missing names, those
on the contracts of a future, the lines on files in My Data, and what was left unread are never
lost.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from alpha_terminal.ideas.library import Record, Run
from alpha_terminal.ideas.shelf import sentences
from alpha_terminal.text import MAX_TEXT, cut, fit

# Characters of a line on a past study in a long text, and of every line of the head when nothing
# else is left to shorten.
TOP_LINE = 300
PAGE_REST = "The page of this idea holds the rest."
# A line of a tool's text, or a sentence of the note on data, that is never cut.
_KEPT = re.compile(
    r"look-ahead|not recorded|\brun \d|^commission|survivors only|names that failed|were used up"
    r"|names that left|delisted stocks are absent|^that flatters|^how lse joins"
    r"|^data: my data |^my data has ",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Answer:
    """What the tools gave: the text, the runs, and the lines under it that always stay."""

    text: str
    run_ids: list[int]
    under: list[str] = field(default_factory=list)


def _shortened(top: list[str], answer: Answer) -> str:
    """The text with whole lines cut from the end of the tool's own text until it fits."""
    # A line that starts with spaces belongs to the one above it: the earlier and recent means
    # never go, or stay, without the figures they split.
    parts = re.split(r"\n(?! )", answer.text)
    loose = [i for i, part in enumerate(parts) if not _KEPT.search(part)]

    def left_out(count: int) -> str:
        lines = sum(parts[i].count("\n") + 1 for i in loose[len(loose) - count :])
        words = "line of the result was" if lines == 1 else "lines of the result were"
        return f"{lines} {words} cut." if lines else ""

    def draw(shown: Sequence[int]) -> list[str]:
        gone = set(loose[len(shown) :])
        return [part for i, part in enumerate(parts) if i not in gone]

    return fit([*top, PAGE_REST, ""], loose, answer.under, left_out=left_out, draw=draw)


def whole_text(record: Record, run: Run, studied: list[str], version, answer: Answer) -> str:
    source = record.source
    year = source.year if source.year is not None else "year not stated"
    about = [
        record.name,
        f"Rule: {run.rule}",
        *([] if version is None else [f"Version: {version}"]),
        f"What differs from the source: {run.differs}",
    ]
    origin = f"Source: {source.authors} ({year}), {source.title}, {source.venue}, {source.url}"
    data_note = f"Data held: {run.data_held}. {run.data_note}"
    later = f"What later work found: {record.decay_evidence}"
    short = [cut(line, TOP_LINE) for line in studied]
    missing = [said for said in sentences(run.data_note) if _KEPT.search(said)]
    # Each step gives up one thing more, and is taken only when the text is still too long.
    for studies, notes in (
        (studied, [origin, data_note, later]),
        (studied, [origin, data_note, PAGE_REST]),
        (studied, [data_note, PAGE_REST]),
        (short, [data_note, PAGE_REST]),
        (short, [*missing, PAGE_REST]),
    ):
        text = "\n".join([*studies, *about, *notes, "", answer.text, *answer.under])
        if len(text) < MAX_TEXT:
            return text
    top = [*short, *about, *missing]
    text = _shortened(top, answer)
    if len(text) >= MAX_TEXT:
        text = _shortened([cut(line, TOP_LINE) for line in top], answer)
    return text
