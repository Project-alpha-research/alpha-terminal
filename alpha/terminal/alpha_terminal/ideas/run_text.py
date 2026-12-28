"""The printed answer of `run_idea`: the rule and source of the idea, then the tool's own text.

Why it is built this way: the assistant reads up to 3,000 characters of a printed answer, so what a
longer one loses is said. The head gives way first, then whole lines from the end of the tool's
text. A look-ahead sentence, a run number, the commission, the words on survivors and what was left
unread are never lost.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from alpha_terminal.ideas.library import Record, Run
from alpha_terminal.text import MAX_TEXT, cut, fit

TOP_LINE = 300  # characters of a line of the head when nothing else is left to shorten
PAGE_REST = "The page of this idea holds the rest."
# A line of a tool's text that is never cut.
_KEPT = re.compile(
    r"look-ahead|not recorded|\brun \d|^commission|survivors only|names that failed|were used up",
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
    top = [
        *studied,
        record.name,
        f"Rule: {run.rule}",
        *([] if version is None else [f"Version: {version}"]),
        f"What differs from the source: {run.differs}",
    ]
    origin = f"Source: {source.authors} ({year}), {source.title}, {source.venue}, {source.url}"
    data_note = f"Data held: {run.data_held}. {run.data_note}"
    later = f"What later work found: {record.decay_evidence}"
    text = fit(
        top,
        [data_note, origin, later],  # the last one goes first
        ["", answer.text, *answer.under],
        left_out=lambda count: PAGE_REST if count else "",
        draw=lambda shown: [line for line in (origin, data_note, later) if line in shown],
    )
    if len(text) >= MAX_TEXT:
        text = _shortened(top, answer)
    if len(text) >= MAX_TEXT:
        text = _shortened([cut(line, TOP_LINE) for line in top], answer)
    return text
