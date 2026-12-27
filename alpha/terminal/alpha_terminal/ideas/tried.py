"""Which ideas were run by name: a small file beside the ledger, one list of runs for each idea.

Why it is built this way: the ledger does not know the library or the shelf, so the run of an idea
is noted here. Both the search (`find.py`) and the pages of the shelf (`shelf.py`) say "tested" from
this one file.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import filelock

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.paths import state_dir

NOTES_FILE = "idea-runs.json"
LOCK_TIMEOUT = 30  # seconds

Notes = dict[str, list[dict]]


class IdeaNotesError(RuntimeError):
    """The file of tried ideas cannot be read or written; the message says what to do."""


def _unusable(path: Path, error: object) -> IdeaNotesError:
    return IdeaNotesError(
        f"The file of tried ideas {path} cannot be used: {error}. "
        "Move the file aside to start a new one; the run ledger keeps every run."
    )


def read_tried() -> Notes:
    path = state_dir() / NOTES_FILE
    try:
        notes = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise _unusable(path, error) from None
    if not isinstance(notes, dict):
        raise _unusable(path, "it does not hold a list of runs per idea")
    return notes


def note_runs(record_id: str, run_ids: list[int]) -> None:
    path = state_dir() / NOTES_FILE
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(str(path) + ".lock", timeout=LOCK_TIMEOUT):
            notes = read_tried()
            notes.setdefault(record_id, []).extend({"run": n, "day": day} for n in run_ids)
            payload = json.dumps(notes, indent=2, sort_keys=True).encode()
            _write_atomically(path.parent, path, payload)
    except filelock.Timeout:
        raise IdeaNotesError(
            f"The file of tried ideas {path} is held by another program for more than "
            f"{LOCK_TIMEOUT} seconds. Close it, then run again."
        ) from None
    except OSError as error:
        raise _unusable(path, error) from None


def last_try(notes: Notes | None, record_id: str) -> str:
    """The newest run of the idea in words; `notes` is None when the file cannot be read."""
    if notes is None:
        return "tested: not known"
    runs = notes.get(record_id)
    return f"tested: run {runs[-1]['run']} on {runs[-1]['day']}" if runs else "not tested"
