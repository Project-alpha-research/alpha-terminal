"""Helpers that write a report as a page in the owner's Notebooks.

Why it is built this way: a Notebook `PUT` replaces the whole document, so a page the owner wrote
on would be lost. A page is therefore only replaced while it is exactly as we wrote it (its sha256
equals the one we stored); otherwise the caller writes a new page and the owner's stays as it is.
Their text blocks render `$...$` as maths with no escape, so no text we write holds a `$`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

REPORT_FOLDER = "ALPHA reports"
SAFE_DOLLAR = "＄"  # full-width dollar sign (U+FF04): looks alike, starts no maths
_MAX_POINTS = 200
_VIEW = {"x": 0, "y": 0, "zoom": 1}


@dataclass(frozen=True)
class Line:
    text: str
    size: int = 16
    bold: bool = False
    mono: bool = False


def safe_text(text: str) -> str:
    return text.replace("$", SAFE_DOLLAR)


def layout(
    lines: Sequence[Line], *, x: int = 40, y: int = 40, w: int = 720, first_id: int = 1
) -> tuple[list[dict], int]:
    """One text block per line, stacked downward; returns the blocks and the y after the last."""
    blocks: list[dict] = []
    for number, line in enumerate(lines, start=first_id):
        h = (60 if line.size >= 28 else 40) + 22 * line.text.count("\n")
        block = {
            "id": f"b{number}",
            "type": "text",
            "x": x,
            "y": y,
            "w": w,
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
    """A line chart as one of their ink blocks, thinned to at most 200 points."""
    n = len(values)
    if n < 2:
        return None
    step = math.ceil((n - 1) / (_MAX_POINTS - 1))
    kept = [values[i] for i in range(0, n - 1, step)] + [values[-1]]
    lo, hi = min(kept), max(kept)
    last = len(kept) - 1
    points = [
        [
            round(w * k / last, 1),
            round(h / 2 if hi == lo else h - h * (v - lo) / (hi - lo), 1),
        ]
        for k, v in enumerate(kept)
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
