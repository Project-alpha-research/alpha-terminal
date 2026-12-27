"""Printed text: days, tables, one cut line, and a text short enough to quote whole.

Why it is built this way: nearly every call answers with a text that the assistant prints, and each
module had its own copy of these few lines. They live here once. This module imports none of our
other packages, so every one of them can import it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

# Our choice, so that the assistant can quote a text whole. The terminal itself keeps the last
# 20,000 characters of what a call prints.
MAX_TEXT = 3000


@dataclass(frozen=True)
class Reading:
    """What a call returns: `print` shows the text, `data` holds the figures behind it."""

    text: str
    data: dict

    def __str__(self) -> str:
        return self.text


def day(ts: float | None) -> str:
    return "" if ts is None else datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def minute(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M")


def table(rows: Sequence[Sequence[str]]) -> str:
    """Columns separated by two spaces and padded to the widest cell, for a `mono` block."""
    widths = [max(len(row[col]) for row in rows) for col in range(len(rows[0]))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in rows
    )


def cut(text: object, size: int) -> str:
    """The text on one line of at most `size` characters, with "..." where it was cut."""
    line = " ".join(str(text).split())
    return line if len(line) <= size else line[: size - 3] + "..."


def fit[Item](
    head: Sequence[str],
    items: Sequence[Item],
    tail: Sequence[str],
    *,
    left_out: Callable[[int], str],
    limit: int = MAX_TEXT,
    draw: Callable[[Sequence[Item]], Sequence[str]] = list,
) -> str:
    """The lines as one text shorter than `limit`, with items taken from the end until it fits.

    `left_out(n)` is the sentence about the n items taken away, or "" for no sentence; it stands
    between the items and the tail. `draw` makes the lines of the items that stay, for a text where
    they depend on each other, such as a table. The head, the sentence and the tail always stay.
    """
    shown = len(items)
    while True:
        said = left_out(len(items) - shown)
        text = "\n".join([*head, *draw(items[:shown]), *([said] if said else []), *tail])
        if len(text) < limit or not shown:
            return text
        shown -= 1
