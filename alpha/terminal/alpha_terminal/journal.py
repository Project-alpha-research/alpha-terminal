"""An append-only journal: one JSON line for each thing seen, chained by hashes, never edited.

Each line holds the SHA-256 of the line before it (`prev`) and of its own content (`sha256`). The
own hash names the changed line itself, also when it is the last one; the chain shows a line that
was removed or put in between. A chain cannot show that lines were cut from its end, so a second
small file beside it, `<name>.end.json`, keeps how many lines there are and the hash of the last
one. A cut that was found is kept there too, because the next line would hide it. It is a record,
not a seal: somebody who changes both files can still hide a cut, and somebody who works out every
hash again can rewrite the journal.

A line that does not match its hash is reported and not used, and it stays where it is. The lines
around it are still used, because a problem is a sentence here and never a stop.

The paper follows (`follow`) and the dated notes (`notes`) each keep one file of this kind.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from alpha_terminal.files import append_whole, locked, write_whole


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


@dataclass(frozen=True)
class End:
    """What the second file holds: where the journal ended when it was last written."""

    lines: int
    sha256: str  # of the last line
    cuts: tuple[dict, ...] = ()  # each cut found before: `day`, lines `before` and lines `after`

    @classmethod
    def of(cls, payload: bytes) -> End:
        """The end as it was stored; ValueError, KeyError or TypeError when it is not one."""
        kept = json.loads(payload)
        found = cls(kept["lines"], kept["sha256"], tuple(kept["cuts"]))
        if found.lines < 1 or any(c["before"] < 1 or c["after"] < 0 for c in found.cuts):
            raise ValueError("a number of lines is not possible")
        return found

    def cut_in(self, raw: bytes) -> tuple[int, int] | None:
        """The number of lines before and now, when the last line of then is not there any more."""
        lines = _split(raw)
        # Looked for in every place: a line removed further up moves it, and the chain says that.
        if any(_hash_of(line) == self.sha256 for line in reversed(lines)):
            return None
        # A line that was changed in its place has its own sentence.
        if len(lines) >= self.lines and _intact(lines[self.lines - 1]) is None:
            return None
        return self.lines, len(lines)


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


def _split(raw: bytes) -> list[bytes]:
    return raw.removesuffix(b"\n").split(b"\n") if raw else []


def _lines(raw: bytes) -> list[Line]:
    found: list[Line] = []
    before: bytes | None = b""  # the line before; None when it was changed, which is said already
    number = 0
    for line in _split(raw):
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

    def lines(self) -> tuple[list[Line], list[str]]:
        """Each line of the file, and one sentence for each time its end was not as written."""
        try:
            if not self.path.exists() and not self._end_path.exists():
                return [], []
            with locked(self.path, JournalError):
                raw = self._bytes()
                end, problem = self._end()
        except OSError as error:
            raise self._unusable(error) from None
        cuts = [(cut["before"], cut["after"]) for cut in end.cuts] if end else []
        if end and (found := end.cut_in(raw)):
            cuts.append(found)
        said = [self._cut_words(before, after) for before, after in cuts]
        return _lines(raw), [*said, *([problem] if problem else [])]

    def read(self) -> tuple[list[dict], list[str]]:
        """The intact rows in order, and one sentence for each thing that is not as written."""
        lines, cuts = self.lines()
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
        return _rows(lines), [*problems, *cuts]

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
                    end, problem = self._end()
                    append_whole(self.path, text)
                    # A file that cannot be read may hold a cut, so it is not written over.
                    if not problem:
                        self._keep_end(end, raw, len(there) + len(written), before)
                return written
        except OSError as error:
            raise self._unusable(error) from None

    @property
    def _end_path(self) -> Path:
        return self.path.with_suffix(".end.json")

    def _end(self) -> tuple[End | None, str]:
        """The second file, None for a journal from before it, and a sentence when it is damaged."""
        try:
            return End.of(self._end_path.read_bytes()), ""
        except FileNotFoundError:
            return None, ""
        except (OSError, ValueError, KeyError, TypeError):
            return None, (
                f"The file {self._end_path} cannot be read, so lines cut from the end of the "
                f"{self.name} are not noticed. Delete it, and the next line makes it again."
            )

    def _keep_end(self, old: End | None, raw: bytes, lines: int, last: bytes) -> None:
        """Write where the journal ends now; a cut in `raw`, the bytes of before, is kept."""
        cuts = old.cuts if old else ()
        if old and (found := old.cut_in(raw)):
            day = datetime.now(UTC).date().isoformat()
            cuts = (*cuts, {"day": day, "before": found[0], "after": found[1]})
        # The lines are stored already, so an error here must not say that they are not. The old end
        # stays true for the lines it knows.
        with contextlib.suppress(OSError):
            write_whole(self._end_path, _text(asdict(End(lines, _hash_of(last), cuts))) + b"\n")

    def _cut_words(self, before: int, after: int) -> str:
        if after >= before:
            return f"The end of the {self.name} is not as it was written."
        gone = before - after
        return (
            f"{gone} {'line was' if gone == 1 else 'lines were'} cut from the end of the "
            f"{self.name} after line {after}."
        )

    def _bytes(self) -> bytes:
        return self.path.read_bytes() if self.path.exists() else b""

    def _unusable(self, error: OSError) -> JournalError:
        return JournalError(
            f"The {self.name} {self.path} cannot be used: {error}. "
            "Nothing is added to it until it can."
        )
