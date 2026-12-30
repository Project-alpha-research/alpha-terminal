"""Printed text: days, tables, one cut line, and a text short enough to quote whole.

Why it is built this way: nearly every call answers with a text that the assistant prints, and each
module had its own copy of these few lines. They live here once. This module imports none of our
other packages, so every one of them can import it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import get_close_matches

# Our choice, so that the assistant can quote a text whole. The terminal itself keeps the last
# 20,000 characters of what a call prints.
MAX_TEXT = 3000
_ONE_WORD = re.compile(r"from alpha_terminal\S* import .*$|[^\s`]*`[^`]*`\S*|\S+")
MAX_NAMES = 5  # markets named in one line of a text on many markets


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


def chance(share: float) -> str:
    """In whole percents; never 0% or 100%, because no chance here is certain."""
    if share < 0.01:
        return "under 1%"
    return "over 99%" if share > 0.99 else f"{share:.0%}"


def cut(text: object, size: int) -> str:
    """The text on one line of at most `size` characters, with "..." where it was cut."""
    line = " ".join(str(text).split())
    return line if len(line) <= size else line[: size - 3] + "..."


def broken(line: str, width: int, indent: str = "") -> str:
    """The line in lines of at most `width` letters, broken between words; `indent` starts the
    lines after the first. An address, a call and code between backticks are never broken."""
    start = line[: len(line) - len(line.lstrip())]
    lines: list[str] = []
    for word in _ONE_WORD.findall(line):
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += f" {word}"
        else:
            lines.append((indent if lines else start) + word)
    return "\n".join(lines)


def first_names(names: Sequence[str], between: str = ", ") -> str:
    """At most `MAX_NAMES` of them, and how many more there are; all of them are in `.data`."""
    more = len(names) - MAX_NAMES
    return between.join(names[:MAX_NAMES]) + (f" and {more} more" if more > 0 else "")


def alike(name: str) -> str:
    """A name for comparing: without capitals, and with "-" and "_" read as a space."""
    return " ".join(name.casefold().replace("-", " ").replace("_", " ").split())


def near_names(wanted: str, names: Mapping[str, str], most: int = 3) -> list[str]:
    """The shown names nearest to `wanted`; `names` maps each name that counts to the shown one."""
    shown = {alike(name): label for name, label in names.items()}
    found = get_close_matches(alike(wanted), shown, n=max(len(shown), 1))
    return list(dict.fromkeys(shown[name] for name in found))[:most]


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
