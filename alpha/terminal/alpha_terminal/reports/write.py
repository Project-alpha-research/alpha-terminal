"""Write one Notebook page per idea, and never touch a page the owner wrote on.

Why it is built this way: a Notebook `PUT` replaces the whole page, so the index remembers the
sha256 of each page as we wrote it, and a page is rewritten only while it still has that sha256.
When the owner changed the page or deleted it, the report writes a NEW page and the owner's stays
as it is. A page whose content would not change is not sent at all. The whole call holds a lock
because a Home scan and the `report` command may run together, and two writers would otherwise
each create the first page of an idea.
"""

from __future__ import annotations

import json
import os
import tempfile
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
    idea: str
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


def _write_idea(
    api: TerminalApi, path: Path, index: Index, idea: str, rows: list[dict]
) -> ReportReceipt:
    blocks = idea_document(idea, rows)
    sha = page_sha256(blocks)
    entries = index.get(idea, [])
    last = entries[-1] if entries else None
    if last is not None and last["sha256"] == sha:
        return ReportReceipt(idea, "unchanged", last["id"], last["name"])
    now = datetime.now(UTC).isoformat()
    if last is not None and replace_own_page(
        api, last["id"], last["name"], REPORT_FOLDER, blocks, expected_sha=last["sha256"]
    ):
        last.update(sha256=sha, written_at=now)
        _save(path, index)
        return ReportReceipt(idea, "updated", last["id"], last["name"])
    name = page_name(idea, rows, len(entries) + 1)
    page_id = create_page(api, name, REPORT_FOLDER, blocks)
    index.setdefault(idea, []).append(
        {"id": page_id, "name": name, "sha256": sha, "written_at": now}
    )
    _save(path, index)
    return ReportReceipt(idea, "written", page_id, name)


def _write_locked(api: TerminalApi, path: Path, idea: str | None) -> list[ReportReceipt]:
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


def write_reports(api: TerminalApi, *, idea: str | None = None) -> list[ReportReceipt]:
    """Write or update the page of each idea (or of `idea` only); `[]` when there are no runs."""
    path = state_dir() / INDEX
    lock = filelock.FileLock(str(path) + ".lock", timeout=LOCK_TIMEOUT)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise _unusable(path, error) from None
    try:
        with lock:
            return _write_locked(api, path, idea)
    except filelock.Timeout:
        raise ReportError(
            f"The report lock {lock.lock_file} is held by another program for more than "
            f"{LOCK_TIMEOUT} seconds. Close it, then run again."
        ) from None
