"""Build the Home board from the widget files under `alpha/widgets/`.

Why it is built this way: their Dashboards keep a board as plain stored data, and a widget is
only a string of code. So a widget is a real `.js` file we can read and test, and this module
turns the files into the stored shape. The board carries no key beyond the ones their
`dashClean` keeps, and the hash lets `seed-home` tell our copy from one the owner changed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

HOME_BOARD_ID = "alpha-home"
# Works because uv installs our package editable, the only way we install it.
WIDGETS_DIR = Path(__file__).resolve().parents[3] / "widgets"
COMMON_TOKEN = "/*__ALPHA_COMMON__*/"
_LEFT_OVER = "__ALPHA_"


class BoardError(RuntimeError):
    """The board cannot be built from the widget files."""


def _read(name: str) -> str:
    try:
        return (WIDGETS_DIR / name).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise BoardError(
            f"The Home board cannot be built: the file {name} is missing from {WIDGETS_DIR}."
        ) from None


def tokens() -> dict[str, str]:
    """The text put in place of each token in a widget file."""
    return {COMMON_TOKEN: _read("_common.js")}


def _fill(code: str, replacements: Mapping[str, str]) -> str:
    # The common text goes first: it may hold tokens of its own, which the later passes fill.
    code = code.replace(COMMON_TOKEN, replacements[COMMON_TOKEN])
    for token, text in replacements.items():
        if token != COMMON_TOKEN:
            code = code.replace(token, text)
    return code


def build_board() -> dict:
    try:
        spec = json.loads(_read("home.json"))
    except json.JSONDecodeError as err:
        raise BoardError(
            f"The Home board cannot be built: home.json is not valid JSON ({err})."
        ) from None
    replacements = tokens()
    widgets = []
    for entry in spec["widgets"]:
        code = _fill(_read(entry["file"]), replacements)
        if _LEFT_OVER in code:
            raise BoardError(
                f"The Home board cannot be built: {entry['file']} still holds a {_LEFT_OVER}... "
                "token that no replacement fills."
            )
        widgets.append(
            {
                "id": entry["id"],
                "title": entry["title"],
                "code": code,
                "w": entry["w"],
                "h": entry["h"],
                "every": entry["every"],
            }
        )
    return {"id": spec["id"], "name": spec["name"], "widgets": widgets}


def board_hash(board: Mapping) -> str:
    text = json.dumps(board, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(text.encode("utf-8")).hexdigest()
