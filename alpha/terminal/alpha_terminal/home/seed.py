"""Put the Home board on the owner's Dashboards, through the running terminal.

Why it is built this way: the dashboards live in the terminal's own store, so we write them with
its HTTP route and never touch its file. The read and the write both name one window, so the
store merges our write with a save another window made in between, and neither is lost. A record
of the last board we wrote tells our copy from one the owner changed: we replace the first and
leave the second.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lse_terminal.engine import config

from alpha_terminal.home.board import HOME_BOARD_ID, board_hash, build_board
from alpha_terminal.terminal_api import TerminalApi

SEED_WINDOW = "alpha-seed-home"
RECORD_FILE = "home-seed.json"
_PATH = "/api/workspace/dashboards"
# The most boards their dashboard keeps (`DASH_MAX_BOARDS` in dash.js).
_MAX_BOARDS = 40

Action = Literal["created", "added", "replaced", "unchanged", "kept-edited"]
_MESSAGES: dict[Action, str] = {
    "created": "Home board added. Open the terminal to see it.",
    "added": "Home board added. Open the terminal to see it.",
    "replaced": "Home board updated to the shipped version.",
    "unchanged": "Home board is already the shipped version.",
    "kept-edited": (
        "Your Home board has changes of your own, so seed-home left it as it is. "
        "Run alpha-terminal seed-home --force to replace it with the shipped board."
    ),
}


class SeedError(RuntimeError):
    """The board cannot be put on the dashboard."""


@dataclass(frozen=True)
class SeedResult:
    action: Action
    message: str


def state_dir() -> Path:
    """Where our own small files live; it only builds a path."""
    override = os.environ.get("ALPHA_TERMINAL_STATE_DIR")
    return Path(override) if override else config.config_dir() / "alpha"


def _recorded_hash(state: Path) -> str | None:
    try:
        record = json.loads((state / RECORD_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return record.get("board_hash") if isinstance(record, dict) else None


def _write_record(state: Path, new_hash: str) -> None:
    state.mkdir(parents=True, exist_ok=True)
    record = {"board_hash": new_hash, "seeded_at": dt.datetime.now(dt.UTC).isoformat()}
    fd, tmp = tempfile.mkstemp(dir=state, prefix=".home-seed-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        os.replace(tmp, state / RECORD_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _place(doc: object, board: dict, forced: bool, recorded: str | None) -> tuple[Action, object]:
    """The action and the document to store; the document is `doc` itself when nothing changes."""
    if not isinstance(doc, dict) or not isinstance(doc.get("boards"), list):
        return "created", {"version": 1, "current": HOME_BOARD_ID, "boards": [board]}
    boards = doc["boards"]
    at = next(
        (i for i, b in enumerate(boards) if isinstance(b, dict) and b.get("id") == HOME_BOARD_ID),
        None,
    )
    if at is None:
        if len(boards) >= _MAX_BOARDS:
            raise SeedError(
                f"You have {_MAX_BOARDS} boards, the most the dashboard keeps. "
                "Delete one, then run alpha-terminal seed-home again."
            )
        return "added", {
            **copy.deepcopy(doc),
            "boards": [*copy.deepcopy(boards), board],
            "current": HOME_BOARD_ID,
        }
    stored = board_hash(boards[at])
    if stored == board_hash(board):
        return "unchanged", doc
    if forced or recorded == stored:
        new_boards = copy.deepcopy(boards)
        new_boards[at] = board
        return "replaced", {**copy.deepcopy(doc), "boards": new_boards}
    return "kept-edited", doc


def seed_home(api: TerminalApi, state: Path | None = None, *, force: bool = False) -> SeedResult:
    board = build_board()
    new_hash = board_hash(board)
    doc = api.get(_PATH, window=SEED_WINDOW)["value"]
    state = state if state is not None else state_dir()
    action, to_store = _place(doc, board, force, _recorded_hash(state))
    if action in ("created", "added", "replaced"):
        api.put(_PATH, to_store, window=SEED_WINDOW)
    if action != "kept-edited":
        _write_record(state, new_hash)
    return SeedResult(action, _MESSAGES[action])
