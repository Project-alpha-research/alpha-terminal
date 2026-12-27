"""A cut write, a damaged copy and a folder that cannot be written: each store gets over them.

Each case damages a real file under a temporary state folder and goes back in through the call the
product makes.
"""

from __future__ import annotations

import errno
import os
import resource
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.cli import main
from alpha_terminal.engine.datastore import store_frame
from alpha_terminal.engine.ledger import LedgerError, append_row, ledger_path, read_rows
from alpha_terminal.engine.run_store import (
    RunStoreError,
    load_data,
    load_result,
    load_script,
    store_result,
    store_script,
)

FRAME = pd.DataFrame({"ts": [1, 2, 3], "close": [1.5, 2.5, 3.5]})


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def test_a_line_cut_by_a_failed_flush_is_taken_back(monkeypatch: pytest.MonkeyPatch) -> None:
    append_row({"kind": "run"})
    good = ledger_path().read_bytes()

    def cut(fd: int) -> None:
        os.ftruncate(fd, len(good) + 10)
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", cut)
        with pytest.raises(LedgerError, match="No space left on device"):
            append_row({"kind": "run"})

    assert ledger_path().read_bytes() == good
    assert append_row({"kind": "run"})["run_index"] == 2
    assert [row["run_index"] for row in read_rows()] == [1, 2]


def test_a_line_the_system_cuts_itself_is_taken_back() -> None:
    append_row({"kind": "run"})
    good = ledger_path().read_bytes()
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    # The real failure: the system writes the first bytes of the line and refuses the rest.
    resource.setrlimit(resource.RLIMIT_FSIZE, (len(good) + 10, limits[1]))
    try:
        with pytest.raises(LedgerError, match="cannot be used"):
            append_row({"kind": "run"})
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)

    assert ledger_path().read_bytes() == good
    assert append_row({"kind": "run"})["run_index"] == 2


def test_a_damaged_ledger_is_kept_and_not_started_again() -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    with pytest.raises(LedgerError) as raised:
        read_rows()
    assert str(raised.value).endswith(
        "No run is recorded until it is repaired. Keep this file: a new one would number runs "
        "from 1 again. The daily backups hold older copies."
    )


STORES = {
    "scripts": (lambda: store_script("trades = []"), load_script),
    "results": (lambda: store_result({"returns": [0.1]}), load_result),
    "data": (lambda: store_frame("candles", FRAME)["sha256"], load_data),
}


@pytest.mark.parametrize("damage", [b"", b"\x1f\x8b\x08 cut", None], ids=["empty", "bad", "half"])
@pytest.mark.parametrize("folder", STORES)
def test_a_damaged_copy_is_written_again(folder: str, damage: bytes | None, state: Path) -> None:
    store: Callable[[], str]
    store, load = STORES[folder]
    sha = store()
    (path,) = (state / folder).iterdir()
    good, loaded = path.read_bytes(), load(sha)
    path.write_bytes(good[: len(good) // 2] if damage is None else damage)
    with pytest.raises(RunStoreError):
        load(sha)

    assert store() == sha

    assert load(sha) == loaded
    assert path.read_bytes() == good


@pytest.mark.parametrize("folder", STORES)
def test_a_good_copy_is_not_written_again(folder: str, state: Path) -> None:
    store, _ = STORES[folder]
    store()
    (path,) = (state / folder).iterdir()
    os.utime(path, (1_000_000_000, 1_000_000_000))
    before = path.stat()

    store()

    after = path.stat()
    assert (after.st_mtime_ns, after.st_ino) == (before.st_mtime_ns, before.st_ino)


def test_a_command_that_cannot_write_says_one_sentence(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from alpha_terminal import cli

    def full(_args: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cli, "write_runs_table", full)
    assert main(["runs-table"]) == 1
    assert capsys.readouterr().err == (
        "ALPHA could not read or write a file: [Errno 28] No space left on device. "
        "Check the free disk space, then run the command again.\n"
    )
