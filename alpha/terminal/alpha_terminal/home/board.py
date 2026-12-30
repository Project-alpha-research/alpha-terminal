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

from alpha_terminal.home.breadth import LOSERS_LINE
from alpha_terminal.home.things import THING_SENTENCES
from alpha_terminal.home.volatility import STATE_WORDS
from alpha_terminal.markets.bars import (
    FINDING_SENTENCES,
    FOOTER_LINE,
    NO_EDGE_LINE,
    SHORT,
    SHORT_SENTENCE,
)
from alpha_terminal.markets.tables import CURRENCIES
from alpha_terminal.markets.universe import CLASS_WORDS

HOME_BOARD_ID = "alpha-home"
# Works because uv installs our package editable, the only way we install it.
WIDGETS_DIR = Path(__file__).resolve().parents[3] / "widgets"
COMMON_TOKEN = "/*__ALPHA_COMMON__*/"
VARS_TOKEN = "/*__ALPHA_VARS__*/"
_LEFT_OVER = "__ALPHA_"

# Copies of the limits in their `dashClean` (dash.js). A board past them is cut or changed
# by their dashboard without a word, so it fails here first. A Node test proves the copies agree.
DASH_CODE_MAX = 60000
DASH_COLS = 12
DASH_MIN_W = 3
DASH_MIN_H = 3
DASH_MAX_H = 14
DASH_EVERY = (0, 5, 15, 30, 60, 300, 900)
DASH_MAX_WIDGETS = 60
_ID_MAX, _TITLE_MAX, _NAME_MAX = 40, 80, 40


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
    return {
        COMMON_TOKEN: _read("_common.js"),
        "__ALPHA_CLASSES__": json.dumps(CLASS_WORDS),
        "__ALPHA_VOL_WORDS__": json.dumps(STATE_WORDS),
        "__ALPHA_THINGS__": json.dumps(THING_SENTENCES),
        "__ALPHA_FINDINGS__": json.dumps(FINDING_SENTENCES),
        "__ALPHA_SHORT__": json.dumps({"bit": SHORT, "sentence": SHORT_SENTENCE}),
        "__ALPHA_NO_EDGE__": json.dumps(NO_EDGE_LINE),
        "__ALPHA_FOOTER__": json.dumps(FOOTER_LINE),
        "__ALPHA_CURRENCIES__": json.dumps(CURRENCIES),
        "__ALPHA_LOSERS__": json.dumps(LOSERS_LINE),
    }


def _fill(code: str, replacements: Mapping[str, str]) -> str:
    # The common text goes first: it may hold tokens of its own, which the later passes fill.
    code = code.replace(COMMON_TOKEN, replacements[COMMON_TOKEN])
    for token, text in replacements.items():
        if token != COMMON_TOKEN:
            code = code.replace(token, text)
    return code


def _with_vars(code: str, entry: Mapping) -> str:
    """Put the entry's `vars` where the file has the token: one file can serve several widgets."""
    declared = f"const ALPHA_VARS = {json.dumps(entry.get('vars', {}))};"
    return code.replace(VARS_TOKEN, declared)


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
        code = _fill(_with_vars(_read(entry["file"]), entry), replacements)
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
    board = {"id": spec["id"], "name": spec["name"], "widgets": widgets}
    _check_limits(board)
    return board


def _too_long(what: str, text: str, most: int) -> None:
    if len(text) > most:
        raise BoardError(
            f"The Home board cannot be built: {what} is too long ({len(text)} characters; "
            f"their dashboard keeps {most})."
        )


def _check_widget(widget: Mapping) -> None:
    name = widget["id"]
    _too_long(f"the widget id {name!r}", name, _ID_MAX)
    _too_long(f"the title of {name}", widget["title"], _TITLE_MAX)
    if len(widget["code"]) > DASH_CODE_MAX:
        raise BoardError(
            f"The Home board cannot be built: the code of {name} has {len(widget['code'])} "
            f"characters; their dashboard keeps {DASH_CODE_MAX}."
        )
    if not (DASH_MIN_W <= widget["w"] <= DASH_COLS and DASH_MIN_H <= widget["h"] <= DASH_MAX_H):
        raise BoardError(
            f"The Home board cannot be built: the size of {name} is {widget['w']} by "
            f"{widget['h']}; width runs {DASH_MIN_W} to {DASH_COLS}, height {DASH_MIN_H} to "
            f"{DASH_MAX_H}."
        )
    if widget["every"] not in DASH_EVERY:
        raise BoardError(
            f"The Home board cannot be built: the refresh of {name} is {widget['every']} "
            f"seconds; their dashboard offers {', '.join(map(str, DASH_EVERY))}."
        )


def _check_limits(board: Mapping) -> None:
    _too_long("the board name", board["name"], _NAME_MAX)
    _too_long("the board id", board["id"], _ID_MAX)
    widgets = board["widgets"]
    if len(widgets) > DASH_MAX_WIDGETS:
        raise BoardError(
            f"The Home board cannot be built: it has {len(widgets)} widgets; their dashboard "
            f"keeps {DASH_MAX_WIDGETS}."
        )
    # Their dashboard gives a repeated id a new random one, so a stored widget would lose its id.
    seen = {board["id"]}
    for widget in widgets:
        if widget["id"] in seen:
            raise BoardError(
                f"The Home board cannot be built: two entries share the id {widget['id']!r}."
            )
        seen.add(widget["id"])
        _check_widget(widget)


def board_hash(board: Mapping) -> str:
    text = json.dumps(board, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(text.encode("utf-8")).hexdigest()
