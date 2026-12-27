"""An append-only journal: one JSON line for each thing seen, chained by hashes, never edited.

Each line holds the SHA-256 of the line before it (`prev`) and of its own content (`sha256`). The
own hash names the changed line itself, also when it is the last one; the chain shows a line that
was removed or put in between. It is a record, not a seal: a chain cannot show that lines were cut
from its end, and somebody who works out every hash again can rewrite it.

A line that does not match its hash is reported and not used, and it stays where it is. The lines
around it are still used, because a problem is a sentence here and never a stop.

The paper follows (`follow`) and the dated notes (`notes`) each keep one file of this kind.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from alpha_terminal.files import append_whole, locked


class JournalError(RuntimeError):
    """The journal cannot be read or written; the message says what to do."""


@dataclass(frozen=True)
class Line:
    """One line of the file; `row` is None when it is not as it was written.

    `number` is its place in the file. In a numbered journal it is the number the line was given,
    so it stays right after a removed line; a changed line has the number after the line before it.
    """

    number: int
    row: dict | None
    follows: bool  # False when the line before it is not the one it was written after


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


def _lines(raw: bytes) -> list[Line]:
    found: list[Line] = []
    before: bytes | None = b""  # the line before; None when it was changed, which is said already
    number = 0
    for line in raw.removesuffix(b"\n").split(b"\n") if raw else []:
        row = _intact(line)
        number = number + 1 if row is None else row.get("n", number + 1)
        follows = row is None or before is None or row.get("prev") == _hash_of(before)
        found.append(Line(number, row, follows))
        before = None if row is None else line
    return found


def _rows(lines: list[Line]) -> list[dict]:
    return [line.row for line in lines if line.row is not None]


def _hash_of(line: bytes) -> str:
    return sha256(line).hexdigest() if line else ""


@dataclass(frozen=True)
class Journal:
    """The journal in the file `path`; `name` is what its sentences call it.

    With `numbered`, each new line also holds `n`, the number after that of the last line.
    """

    path: Path
    name: str
    numbered: bool = False

    def lines(self) -> list[Line]:
        try:
            if not self.path.exists():
                return []
            with locked(self.path, JournalError):
                return _lines(self._bytes())
        except OSError as error:
            raise self._unusable(error) from None

    def read(self) -> tuple[list[dict], list[str]]:
        """The intact rows in order, and one sentence for each line that is not as written."""
        lines = self.lines()
        problems = []
        for line in lines:
            if line.row is None:
                problems.append(
                    f"Line {line.number} of the {self.name} {self.path} was changed or cut short "
                    "after it was written, so it is not used."
                )
            elif not line.follows:
                problems.append(
                    f"Line {line.number} of the {self.name} does not follow line "
                    f"{line.number - 1}: a line between them was removed, added or written again."
                )
        return _rows(lines), problems

    def add(self, make: Callable[[list[dict]], list[dict]]) -> list[dict]:
        """Append the lines `make` gives for the rows that are there now; the lines as written.

        `make` runs under the lock: of two updates at the same time, the second one sees the lines
        of the first and gives only what is still missing. A line whose content rests on the time
        brings its own `at`, so that both come from one look at the clock.
        """
        try:
            with locked(self.path, JournalError):
                raw = self._bytes()
                there = _lines(raw)
                new = make(_rows(there))
                last = there[-1].number if there else 0
                # A last line cut short by a crash must not swallow the next one.
                text = b"\n" if raw and not raw.endswith(b"\n") else b""
                before = raw.removesuffix(b"\n").rsplit(b"\n", 1)[-1]
                at = datetime.now(UTC).isoformat()
                written = []
                for number, values in enumerate(new, start=last + 1):
                    row = {"at": at, **values, "prev": _hash_of(before)}
                    if self.numbered:
                        row["n"] = number
                    row["sha256"] = _own_hash(row)
                    written.append(row)
                    before = _text(row)
                    text += before + b"\n"
                if new:
                    append_whole(self.path, text)
                return written
        except OSError as error:
            raise self._unusable(error) from None

    def _bytes(self) -> bytes:
        return self.path.read_bytes() if self.path.exists() else b""

    def _unusable(self, error: OSError) -> JournalError:
        return JournalError(
            f"The {self.name} {self.path} cannot be used: {error}. "
            "Nothing is added to it until it can."
        )
