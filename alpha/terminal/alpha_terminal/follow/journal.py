"""The follow journal: one JSON line for each thing seen, chained by hashes, never edited.

Each line holds the SHA-256 of the line before it (`prev`) and of its own content (`sha256`). The
own hash names the changed line itself, also when it is the last one; the chain shows a line that
was removed or put in between. It is a record, not a seal: lines cut off the end leave no trace,
and somebody who works out every hash again can rewrite it.

A line that does not match its hash is reported and not used, and it stays where it is. The lines
around it are still used, because a problem is a sentence here and never a stop.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from alpha_terminal.files import append_whole, locked
from alpha_terminal.paths import state_dir


class JournalError(RuntimeError):
    """The journal cannot be read or written; the message says what to do."""


def journal_path() -> Path:
    return state_dir() / "follow" / "journal.jsonl"


def _text(row: Mapping) -> bytes:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _own_hash(row: Mapping) -> str:
    return sha256(_text({k: v for k, v in row.items() if k != "sha256"})).hexdigest()


def _intact(line: bytes) -> dict | None:
    """The row of a line that is byte for byte as it was written; None for any other."""
    try:
        row = json.loads(line)
        good = isinstance(row, dict) and row.get("sha256") == _own_hash(row) and _text(row) == line
    except ValueError:
        return None
    return row if good else None


def _check(raw: bytes) -> tuple[list[dict], list[str]]:
    """The intact rows in order, and one sentence for each line that is not as it was written."""
    rows: list[dict] = []
    problems: list[str] = []
    before: bytes | None = b""  # the line before; None when it was changed, which is said already
    for number, line in enumerate(raw.removesuffix(b"\n").split(b"\n") if raw else [], start=1):
        row = _intact(line)
        if row is None:
            problems.append(
                f"Line {number} of the follow journal {journal_path()} was changed or cut short "
                "after it was written, so it is not used."
            )
            before = None
            continue
        if before is not None and row.get("prev") != _hash_of(before):
            problems.append(
                f"Line {number} of the follow journal does not follow line {number - 1}: "
                "a line between them was removed, added or written again."
            )
        rows.append(row)
        before = line
    return rows, problems


def _hash_of(line: bytes) -> str:
    return sha256(line).hexdigest() if line else ""


def _read(path: Path) -> bytes:
    return path.read_bytes() if path.exists() else b""


def _unusable(error: OSError) -> JournalError:
    return JournalError(
        f"The follow journal {journal_path()} cannot be used: {error}. "
        "Nothing is added to it until it can."
    )


def read() -> tuple[list[dict], list[str]]:
    path = journal_path()
    try:
        if not path.exists():
            return [], []
        with locked(path, JournalError):
            return _check(_read(path))
    except OSError as error:
        raise _unusable(error) from None


def add(make: Callable[[list[dict]], list[dict]]) -> list[dict]:
    """Append the lines `make` gives for the rows that are there now; the lines that were added.

    `make` runs under the lock: of two updates at the same time, the second one sees the lines of
    the first and gives only what is still missing.
    """
    path = journal_path()
    try:
        with locked(path, JournalError):
            raw = _read(path)
            new = make(_check(raw)[0])
            # A last line cut short by a crash must not swallow the next one.
            text = b"\n" if raw and not raw.endswith(b"\n") else b""
            before = raw.removesuffix(b"\n").rsplit(b"\n", 1)[-1]
            at = datetime.now(UTC).isoformat()
            for values in new:
                row = {**values, "at": at, "prev": _hash_of(before)}
                before = _text({**row, "sha256": _own_hash(row)})
                text += before + b"\n"
            if new:
                append_whole(path, text)
            return new
    except OSError as error:
        raise _unusable(error) from None
