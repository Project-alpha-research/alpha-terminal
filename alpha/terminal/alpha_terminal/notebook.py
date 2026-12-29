"""Helpers that write a report as a page in the owner's Notebooks.

Why it is built this way: a Notebook `PUT` replaces the whole document, so a page the owner wrote
on would be lost. A page is therefore only replaced while it is exactly as we wrote it (its sha256
equals the one we stored); otherwise the caller writes a new page and the owner's stays as it is.
Their text blocks render `$...$` as maths with no escape, so no text we write holds a `$`.
Their page hides what does not fit in a block, so a block is made as large as its text needs.
"""

from __future__ import annotations

import hashlib
import json
import math
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from alpha_terminal.reports.svg import thin
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

REPORT_FOLDER = "ALPHA reports"
SAFE_DOLLAR = "＄"  # full-width dollar sign (U+FF04): looks alike, starts no maths
_MAX_POINTS = 200
_VIEW = {"x": 0, "y": 0, "zoom": 1}
# The width of a letter and the height of a line in their styles, as parts of the font size.
_LETTER, _MONO_LETTER = 0.55, 0.61
_LEADING, _MONO_LEADING = 1.45, 1.5
_PADDING = 8
EVEN_SIZE, EVEN_LETTERS = 14, 83  # the letters of a `mono` line that fit in a text of 720


@dataclass(frozen=True)
class Line:
    text: str
    size: int = 16
    bold: bool = False
    mono: bool = False


def safe_text(text: str) -> str:
    return text.replace("$", SAFE_DOLLAR)


def _box(line: Line, w: int) -> tuple[int, int]:
    """The width and the height that show the whole text; only a `mono` text can widen `w`."""
    typed = line.text.split("\n")
    if line.mono:  # their page does not wrap it
        w = max(w, math.ceil(_MONO_LETTER * line.size * max(map(len, typed)) + _PADDING))
        count, leading = len(typed), _MONO_LEADING
    else:
        letters = max(1, int(w / (_LETTER * line.size)))
        count = sum(len(textwrap.wrap(text, letters)) or 1 for text in typed)
        leading = _LEADING
    least = (60 if line.size >= 28 else 40) + 22 * (len(typed) - 1)
    return w, max(least, math.ceil(count * line.size * leading + _PADDING))


def layout(
    lines: Sequence[Line], *, x: int = 40, y: int = 40, w: int = 720, first_id: int = 1
) -> tuple[list[dict], int]:
    """One text block per line, stacked downward; returns the blocks and the y after the last."""
    blocks: list[dict] = []
    for number, line in enumerate(lines, start=first_id):
        width, h = _box(line, w)
        block = {
            "id": f"b{number}",
            "type": "text",
            "x": x,
            "y": y,
            "w": width,
            "h": h,
            "text": safe_text(line.text),
            "size": line.size,
        }
        if line.bold:
            block["bold"] = True
        if line.mono:
            block["mono"] = True
        blocks.append(block)
        y += h + 16
    return blocks, y


def ink_line(
    block_id: str, values: Sequence[float], *, x: int, y: int, w: int, h: int
) -> dict | None:
    """A line chart as one of their ink blocks: at most 200 points, the deepest among them."""
    n = len(values)
    if n < 2:
        return None
    lo, hi = min(values), max(values)
    points = [
        [
            round(w * i / (n - 1), 1),
            round(h / 2 if hi == lo else h - h * (values[i] - lo) / (hi - lo), 1),
        ]
        for i in thin(np.asarray(values), _MAX_POINTS).tolist()
    ]
    return {
        "id": block_id,
        "type": "ink",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "points": points,
        "color": "#2563eb",
        "width": 2,
    }


def page_sha256(blocks: list[dict]) -> str:
    return hashlib.sha256(
        json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _store(api: TerminalApi, page_id: str, name: str, folder: str, blocks: list[dict]) -> None:
    api.put(
        f"/api/notebooks/{page_id}",
        {"name": name, "folder": folder, "blocks": blocks, "view": dict(_VIEW)},
    )


def create_page(api: TerminalApi, name: str, folder: str, blocks: list[dict]) -> str:
    page_id = api.post("/api/notebooks", {"name": name, "folder": folder})["id"]
    _store(api, page_id, name, folder, blocks)
    return page_id


def replace_own_page(
    api: TerminalApi,
    page_id: str,
    name: str,
    folder: str,
    blocks: list[dict],
    *,
    expected_sha: str,
) -> bool:
    """Replace the page only while it is as we wrote it; False when deleted or changed."""
    try:
        page = api.get(f"/api/notebooks/{page_id}")
    except TerminalApiError as error:
        if error.status == 404:
            return False
        raise
    if page_sha256(page.get("blocks", [])) != expected_sha:
        return False
    _store(api, page_id, name, folder, blocks)
    return True
