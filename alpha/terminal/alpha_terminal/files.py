"""The one way we store a file: written whole, under a lock when it is shared, checked by its bytes.

Why it is built this way: a file cut short by a crash or a full disk stays damaged until someone
sees it, so the care is taken once, here. Each store keeps its own error class and its own words
for a damaged file, because only the store knows what its reader can do about it.
"""

from __future__ import annotations

import contextlib
import gzip
import os
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import filelock

from alpha_core.atomic import publish

LOCK_TIMEOUT = 30  # seconds


def write_whole(path: Path, payload: bytes) -> None:
    """Replace the file in one step: a reader sees the old file or the new one, never a part."""

    def write(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            # Before the rename: else a power cut can leave the new name on an empty file.
            os.fsync(fh.fileno())

    publish(path, write)


@contextmanager
def locked(
    path: Path, error: Callable[[str], Exception], timeout: float | None = None
) -> Iterator[None]:
    """Hold `<path>.lock`; raise `error(sentence)` when another program keeps it for too long."""
    limit = LOCK_TIMEOUT if timeout is None else timeout
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        held = filelock.FileLock(f"{path}.lock").acquire(timeout=limit)
    except filelock.Timeout:
        raise error(
            f"{path}.lock is held by another program for more than {limit:g} seconds: "
            "close that program, then try again."
        ) from None
    with held:
        yield


def append_whole(path: Path, line: bytes) -> None:
    """Add the bytes whole or not at all: a part of a line would spoil every later record."""
    size = path.stat().st_size if path.exists() else 0
    try:
        with path.open("ab") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        # After the close, because the close tries once more to write the rest of the line.
        with contextlib.suppress(OSError):  # the first error is the one to tell
            os.truncate(path, size)
        raise


def put_by_hash(path: Path, raw: bytes, payload: bytes) -> None:
    """Store `payload`, which unpacks to `raw`, unless a good copy is there; a damaged one goes."""
    if not _holds(path, raw):
        write_whole(path, payload)


def _holds(path: Path, raw: bytes) -> bool:
    try:
        found = path.read_bytes()
        return (gzip.decompress(found) if path.suffix == ".gz" else found) == raw
    except (OSError, EOFError, zlib.error):
        return False
