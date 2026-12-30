"""Which row and which column of a Markdown table a place in a text belongs to.

Why it is built this way: in a table the name of a number stands in the first cell of its row and
in the head of its column, and the head is on another line. The checker reads sentences, so it asks
here for the two names. A row counts as the head only above a line of dashes, as in Markdown:
without one, the first row is a row like the others.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

_BAR = re.compile(r"(?<!\\)\|")
_RULE = re.compile(r"\s*\|[\s:|-]*-[\s:|-]*")


@dataclass(frozen=True)
class Cell:
    row_head: str
    column_head: str  # "" in the head itself, and when the table has none


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in _BAR.split(line)[1:]]


def _head_above(text: str) -> list[str]:
    """The cells of the head of the table whose rows end this text."""
    rows: list[str] = []
    for line in reversed(text.split("\n")):
        if not line.lstrip().startswith("|"):
            break
        if rows and _RULE.fullmatch(rows[-1]):
            return _cells(line)
        rows.append(line)
    return []


def cell_at(text: str, at: int) -> Cell | None:
    """The names of the cell at this place, or None outside a table."""
    start = text.rfind("\n", 0, at) + 1
    line = text[start:].partition("\n")[0]
    if not line.lstrip().startswith("|"):
        return None
    column = len(_BAR.findall(text[start:at])) - 1
    head = _head_above(text[: start - 1]) if start else []
    return Cell(_cells(line)[0], head[column] if 0 <= column < len(head) else "")


def table_rows(text: str) -> Iterator[tuple[list[str], list[str]]]:
    """The head and the cells of each row of each table; a row without a head has an empty one."""
    start = 0
    for line in text.split("\n"):
        if line.lstrip().startswith("|") and not _RULE.fullmatch(line):
            yield (_head_above(text[: start - 1]) if start else []), _cells(line)
        start += len(line) + 1
