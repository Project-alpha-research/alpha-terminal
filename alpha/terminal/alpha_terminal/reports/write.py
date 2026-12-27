"""Write our Notebook pages (idea, saved idea, daily brief), and never touch one the owner wrote on.

Why it is built this way: a Notebook `PUT` replaces the whole page, so the index remembers the
sha256 of each page as we wrote it, and a page is rewritten only while it still has that sha256.
When the owner changed the page or deleted it, the report writes a NEW page and the owner's stays
as it is. `write_reports` does not send a page whose content would not change. The page of a saved
idea and the daily brief are always checked and sent, because the owner was told to open them. The
whole call holds a lock because a Home scan and the `report` command may run together, and two
writers would otherwise each create the first page of an idea.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import filelock

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.notebook import REPORT_FOLDER, create_page, page_sha256, replace_own_page
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.ideas import group_ideas, page_name
from alpha_terminal.reports.page import idea_document
from alpha_terminal.terminal_api import TerminalApi

INDEX = "reports/index.json"
LOCK_TIMEOUT = 60  # seconds
Index = dict[str, list[dict]]


class ReportError(RuntimeError):
    """A report cannot be written; the message says what to do."""


@dataclass(frozen=True)
class ReportReceipt:
    idea: str  # its key in the index: the script's name, the id of a saved idea or `brief-<day>`
    action: str  # "written", "updated" or "unchanged"
    page_id: str | None
    name: str | None


def _load(path: Path) -> Index:
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise _unusable(path, error) from None
    if not isinstance(index, dict):
        raise _unusable(path, "it does not hold a list of pages per idea")
    return index


def _unusable(path: Path, error: object) -> ReportError:
    return ReportError(
        f"The report index {path} cannot be used: {error}. Move the file aside to start a new "
        "index; pages already in your Notebooks stay as they are and new pages are written."
    )


def _save(path: Path, index: Index) -> None:
    # A temporary file in the same folder, then a rename: a reader never sees half an index.
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".index-", suffix=".tmp")
    except OSError as error:
        raise _unusable(path, error) from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except OSError as error:
        Path(tmp).unlink(missing_ok=True)
        raise _unusable(path, error) from None


def _write_page(
    api: TerminalApi,
    path: Path,
    index: Index,
    key: str,
    folder: str,
    blocks: list[dict],
    name_of: Callable[[int], str],
) -> ReportReceipt:
    """Replace the last page of `key` while it is as we wrote it, else write a new page.

    `name_of(n)` names the n-th page of the key.
    """
    entries = index.get(key, [])
    last = entries[-1] if entries else None
    sha, now = page_sha256(blocks), datetime.now(UTC).isoformat()
    if last is not None and replace_own_page(
        api, last["id"], last["name"], folder, blocks, expected_sha=last["sha256"]
    ):
        last.update(sha256=sha, written_at=now)
        _save(path, index)
        return ReportReceipt(key, "updated", last["id"], last["name"])
    name = name_of(len(entries) + 1)
    page_id = create_page(api, name, folder, blocks)
    index.setdefault(key, []).append(
        {"id": page_id, "name": name, "sha256": sha, "written_at": now}
    )
    _save(path, index)
    return ReportReceipt(key, "written", page_id, name)


def _write_idea(
    api: TerminalApi, path: Path, index: Index, idea: str, rows: list[dict]
) -> ReportReceipt:
    blocks = idea_document(idea, rows)
    entries = index.get(idea, [])
    if entries and entries[-1]["sha256"] == page_sha256(blocks):
        return ReportReceipt(idea, "unchanged", entries[-1]["id"], entries[-1]["name"])
    return _write_page(
        api, path, index, idea, REPORT_FOLDER, blocks, lambda copy: page_name(idea, rows, copy)
    )


def _write_ideas(api: TerminalApi, path: Path, idea: str | None) -> list[ReportReceipt]:
    try:
        ideas = group_ideas(read_rows())
    except LedgerError as error:
        raise ReportError(str(error)) from None
    if idea is not None:
        if idea not in ideas:
            raise ReportError(f"No idea named {idea} in the run ledger.")
        ideas = {idea: ideas[idea]}
    index = _load(path)
    return [_write_idea(api, path, index, name, rows) for name, rows in ideas.items()]


def _locked[T](work: Callable[[Path], T]) -> T:
    """Do `work` on the index file while no other writer can."""
    path = state_dir() / INDEX
    lock = filelock.FileLock(str(path) + ".lock", timeout=LOCK_TIMEOUT)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise _unusable(path, error) from None
    try:
        with lock:
            return work(path)
    except filelock.Timeout:
        raise ReportError(
            f"The report lock {lock.lock_file} is held by another program for more than "
            f"{LOCK_TIMEOUT} seconds. Close it, then run again."
        ) from None


def write_reports(api: TerminalApi, *, idea: str | None = None) -> list[ReportReceipt]:
    """Write or update the page of each idea (or of `idea` only); `[]` when there are no runs."""
    return _locked(lambda path: _write_ideas(api, path, idea))


def numbered_name(name: str, copy: int) -> str:
    """The name of the `copy`-th page of a key: the owner kept the earlier ones."""
    return name if copy == 1 else f"{name} (page {copy})"


def write_page(
    api: TerminalApi,
    key: str,
    folder: str,
    blocks: list[dict],
    name_of: Callable[[int], str],
) -> ReportReceipt:
    """Write the page of `key`; `name_of(n)` names its n-th page.

    It always looks at the page itself, also when the content is the same: the owner was told to
    open it, so it must be there.
    """
    return _locked(lambda path: _write_page(api, path, _load(path), key, folder, blocks, name_of))


def write_saved_page(api: TerminalApi, key: str, name: str, blocks: list[dict]) -> ReportReceipt:
    """Write the page of one saved idea; `key` is its own id, so no two saved ideas share a page."""
    return write_page(api, key, REPORT_FOLDER, blocks, lambda copy: numbered_name(name, copy))
