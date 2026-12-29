"""Keep a page of ours in the Notebook up to date, and leave it alone once it is the owner's.

Why it is built this way: a report page that the owner wrote on gets a new page beside it, because
a report has new figures. A page that only explains something has none, so a second copy would be
clutter. The page is therefore written once, brought up to date while it stands as we wrote it, and
left alone when the owner changed or deleted it. The index holds the page's id and the hash of what
we wrote. The page is looked at also when our text is the old one, because the answer to the owner
must not say that a deleted page still stands there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from alpha_terminal.files import locked
from alpha_terminal.notebook import create_page, page_sha256, replace_own_page
from alpha_terminal.reports.write import LOCK_TIMEOUT, ReportError, _load, _save, _unusable
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

Action = Literal["written", "updated", "unchanged", "left"]


def where(action: Action, name: str, folder: str) -> str:
    """The sentence for the owner on a page that was just looked at."""
    if action == "left":
        return f"You changed or deleted the page {name}, so it stays as you left it."
    return f"It stands in your Notebook, in the folder {folder}, as {name}."


def keep_page(
    api: TerminalApi, index: Path, key: str, name: str, folder: str, blocks: list[dict]
) -> Action:
    """Bring the page of `key` up to date; "left" means that the owner changed or deleted it.

    Raises `ReportError` with a plain sentence when the index file cannot be used.
    """
    try:
        # Two sessions, or a scan and a call, may run at once; each would make the first page.
        with locked(index, ReportError, LOCK_TIMEOUT):
            return _keep(api, index, key, name, folder, blocks)
    except OSError as error:
        raise _unusable(index, error) from None


def remember(index: Path, key: str, value: str) -> None:
    """Keep one word of the writer beside its pages; raises as `keep_page` does."""
    try:
        with locked(index, ReportError, LOCK_TIMEOUT):
            _save(index, {**_load(index), key: value})
    except OSError as error:
        raise _unusable(index, error) from None


def _as_written(api: TerminalApi, last: dict) -> bool:
    try:
        page = api.get(f"/api/notebooks/{last['id']}")
    except TerminalApiError as error:
        if error.status == 404:
            return False
        raise
    return page_sha256(page.get("blocks", [])) == last["sha256"]


def _keep(
    api: TerminalApi, path: Path, key: str, name: str, folder: str, blocks: list[dict]
) -> Action:
    index, sha = _load(path), page_sha256(blocks)
    last = index.get(key)
    if last is None:
        page_id, action = create_page(api, name, folder, blocks), "written"
    elif last["sha256"] == sha:
        return "unchanged" if _as_written(api, last) else "left"
    elif replace_own_page(api, last["id"], name, folder, blocks, expected_sha=last["sha256"]):
        page_id, action = last["id"], "updated"
    else:
        return "left"
    index[key] = {"id": page_id, "sha256": sha}
    _save(path, index)
    return action
