"""The one way a file is stored: whole or not at all, and one writer at a time."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from alpha_terminal import files
from alpha_terminal.engine.ledger import LedgerError, append_row, ledger_path, read_rows
from alpha_terminal.files import locked, write_whole
from alpha_terminal.ideas import saved, tried
from alpha_terminal.ideas.records import RecordsError, append_note, notes_path
from alpha_terminal.reports import write


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def test_a_file_is_written_in_a_new_folder_and_replaced(tmp_path: Path) -> None:
    path = tmp_path / "new" / "deep" / "file.json"
    write_whole(path, b"one")
    write_whole(path, b"two")
    assert path.read_bytes() == b"two"
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_a_write_that_fails_leaves_the_old_file_and_nothing_else(
    step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "folder" / "file.json"
    write_whole(path, b"old")

    def full(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, step, full)
    with pytest.raises(OSError, match="disk full"):
        write_whole(path, b"new")

    assert path.read_bytes() == b"old"
    assert list(path.parent.iterdir()) == [path]


def test_the_bytes_are_on_the_disk_before_the_name_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps: list[tuple[str, int]] = []
    fsync, replace = os.fsync, os.replace

    def flushed(fd: int) -> None:
        steps.append(("fsync", os.fstat(fd).st_size))
        fsync(fd)

    def renamed(source: Path, target: Path) -> None:
        steps.append(("replace", Path(source).stat().st_size))
        replace(source, target)

    monkeypatch.setattr(os, "fsync", flushed)
    monkeypatch.setattr(os, "replace", renamed)
    write_whole(tmp_path / "file", b"12345")
    assert steps == [("fsync", 5), ("replace", 5)]


@contextmanager
def held_by_another_process(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "import filelock, sys\n"
        "with filelock.FileLock(sys.argv[1]):\n"
        "    print('held', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code, f"{path}.lock"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as other:
        try:
            assert other.stdout.readline() == b"held\n"
            yield
        finally:
            other.stdin.close()


SAVED = {"name": "Gold", "why": ""}
STORES: dict[str, tuple[Callable[[Path], Path], Callable[[], object], type[Exception]]] = {
    "ledger-write": (lambda _: ledger_path(), lambda: append_row({}), LedgerError),
    "ledger-read": (lambda _: ledger_path(), read_rows, LedgerError),
    "notes": (lambda _: notes_path("cards"), lambda: append_note("cards", {}), RecordsError),
    "tried": (
        lambda state: state / tried.NOTES_FILE,
        lambda: tried.note_runs("an-idea", [1]),
        tried.IdeaNotesError,
    ),
    "saved": (
        lambda state: state / "saved-ideas.json",
        lambda: saved._store(SAVED),
        saved.SavedIdeaError,
    ),
    "reports": (
        lambda state: state / write.INDEX,
        lambda: write.write_reports(None),
        write.ReportError,
    ),
}


@pytest.mark.parametrize("store", STORES)
def test_a_held_lock_gives_the_error_of_the_store(
    store: str, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path_in, call, kind = STORES[store]
    path = path_in(state)
    monkeypatch.setattr(files, "LOCK_TIMEOUT", 0.2)
    monkeypatch.setattr(write, "LOCK_TIMEOUT", 0.2)
    with held_by_another_process(path), pytest.raises(kind) as raised:
        call()
    assert type(raised.value) is kind
    assert str(raised.value) == (
        ("Nothing is saved. " if store == "saved" else "")
        + f"{path}.lock is held by another program for more than 0.2 seconds: "
        "close that program, then try again."
    )
    assert not path.exists()


def test_the_lock_is_free_again_after_an_error_inside(tmp_path: Path) -> None:
    path = tmp_path / "new" / "file"
    with pytest.raises(ValueError, match="inside"), locked(path, LedgerError):
        raise ValueError("inside")
    with locked(path, LedgerError, 0):
        pass
