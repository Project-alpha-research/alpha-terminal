"""Small dated notes about research, kept in append-only files: cards, lessons, the queue.

Why it is built this way: the first wording of an idea is worth keeping, because a claim that was
changed after the test reads differently from one that was not. So nothing here is edited or
deleted: a change is a new line, and a reader takes the newest line and can show the first. One
JSON object per line, written under a lock and flushed, as the run ledger does. A line that cannot
be read is counted and left where it is; the lines around it are still used. The text is the
owner's: it stays in the state folder. Only `agent.start(theme, lessons=True)`, after his yes, sends
some of it to a model provider.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from alpha_terminal.files import locked
from alpha_terminal.paths import state_dir

MAX_TEXT = 2000
NO_NAME = "Nothing is written. Give the idea a name."


class RecordsError(RuntimeError):
    """The notes cannot be written or read; the message says what to do."""


def notes_path(name: str) -> Path:
    return state_dir() / "ideas" / f"{name}.jsonl"


def clean(text: object) -> str:
    """One paragraph of plain text, cut at `MAX_TEXT` characters."""
    return " ".join(str(text or "").split())[:MAX_TEXT]


def key_of(name: str) -> str:
    """The same idea under small differences of case and spaces."""
    return clean(name).casefold()


def damage_lines(damaged: int, what: str = "notes") -> list[str]:
    """The sentence about lines that could not be used, or nothing."""
    if not damaged:
        return []
    return [f"{damaged} line{'' if damaged == 1 else 's'} of the {what} cannot be read."]


def append_note(name: str, values: Mapping, *, now: datetime | None = None) -> dict:
    """Add one line and return it with its number and its UTC time."""
    path = notes_path(name)
    try:
        with locked(path, RecordsError):
            raw = path.read_bytes() if path.exists() else b""
            at = (now or datetime.now(UTC)).astimezone(UTC).isoformat()
            row = {**values, "n": raw.count(b"\n") + 1, "at": at}
            line = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            with path.open("ab") as fh:
                # A line cut short by a crash must not swallow this one.
                fh.write((b"\n" if raw and not raw.endswith(b"\n") else b"") + line.encode())
                fh.flush()
                os.fsync(fh.fileno())
            return row
    except OSError as error:
        raise RecordsError(f"{path} cannot be written: {error}. Nothing was saved.") from None


def read_notes(name: str) -> tuple[list[dict], int]:
    """Every readable line in order, and how many lines could not be read."""
    path = notes_path(name)
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return [], 0
    except OSError as error:
        raise RecordsError(f"{path} cannot be read: {error}.") from None
    rows, damaged = [], 0
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if isinstance(row, dict):
            rows.append(row)
        else:
            damaged += 1
    return rows, damaged
