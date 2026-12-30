"""Write our Notebook pages, and never touch one the owner wrote on.

The pages are those of an idea, a saved idea, the story of an idea, the daily brief, the charts of a
setup, the page that asks whether a setup is what the owner meant, the pictures of a run, the
research on a market, and the shapes that repeat in a class of markets.

Why it is built this way: a Notebook `PUT` replaces the whole page, so the index remembers the
sha256 of each page as we wrote it, and a page is rewritten only while it still has that sha256.
When the owner changed the page or deleted it, the report writes a NEW page and the owner's stays as
it is. `write_reports` does not send a page whose content and name would not change. The page of a
saved idea, the daily brief, the pages of a setup, the pictures of a run and the shapes are always
checked and sent, because the owner was told to open them. The story of an idea and the research on
a market are always checked too, but sent only when they changed: the same records give the same
page. `written_pages` reads them back for a caller that has to know what stands on them.
The whole call holds a lock because a Home scan and the `report` command may run together, and
two writers would otherwise each create the first page of an idea.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import httpx

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.files import locked, write_whole
from alpha_terminal.notebook import REPORT_FOLDER, create_page, page_sha256, replace_own_page
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.ideas import group_ideas, page_name, tried_names
from alpha_terminal.reports.page import idea_document
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

INDEX = "reports/index.json"
LOCK_TIMEOUT = 60  # seconds
READ_TIMEOUT = 10.0  # seconds; a page of this computer is there at once
Index = dict[str, list[dict]]


class ReportError(RuntimeError):
    """A report cannot be written; the message says what to do."""


@dataclass(frozen=True)
class ReportReceipt:
    # Its key in the index: the script's name, the id of a saved idea, `story-<name>`,
    # `brief-<day>`, `pictures-<run>`, `market-<symbol>`, `mine-shapes|<settings>`,
    # `find-shape|<stretch>` or the name of a setup's page, such as `Setup: <name> on <symbol>`.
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
    write_whole(path, json.dumps(index, indent=2, sort_keys=True).encode())


def _name_to_have(api: TerminalApi, entry: dict, wanted: str) -> str | None:
    """`wanted`, or the name the owner gave the page; None when its content is not ours any more."""
    try:
        page = api.get(f"/api/notebooks/{entry['id']}")
    except TerminalApiError as error:
        if error.status == 404:
            return None
        raise
    if page_sha256(page.get("blocks", [])) != entry["sha256"]:
        return None
    return wanted if page["name"] == entry["name"] else page["name"]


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

    `name_of(n)` names the n-th page of the key. The index keeps the name we gave last, so that a
    name the owner gave the page is seen and stays.
    """
    entries = index.get(key, [])
    last = entries[-1] if entries else None
    sha, now = page_sha256(blocks), datetime.now(UTC).isoformat()
    if last is not None:
        wanted = name_of(len(entries))
        name = _name_to_have(api, last, wanted)
        if name is not None and replace_own_page(
            api, last["id"], name, folder, blocks, expected_sha=last["sha256"]
        ):
            ours = wanted if name == wanted else last["name"]
            same = (last["sha256"], last["name"]) == (sha, ours)
            last.update(sha256=sha, name=ours, written_at=now)
            _save(path, index)
            return ReportReceipt(key, "unchanged" if same else "updated", last["id"], name)
    name = name_of(len(entries) + 1)
    page_id = create_page(api, name, folder, blocks)
    index.setdefault(key, []).append(
        {"id": page_id, "name": name, "sha256": sha, "written_at": now}
    )
    _save(path, index)
    return ReportReceipt(key, "written", page_id, name)


def _write_idea(
    api: TerminalApi,
    path: Path,
    index: Index,
    idea: str,
    rows: list[dict],
    name_of: Callable[[int], str],
) -> ReportReceipt:
    blocks = idea_document(idea, rows)
    entries = index.get(idea, [])
    if entries and entries[-1]["sha256"] == page_sha256(blocks):
        last, wanted = entries[-1], name_of(len(entries))
        # Only a page that is still ours gets a new name; one the owner changed is left alone.
        if last["name"] == wanted or _name_to_have(api, last, wanted) != wanted:
            return ReportReceipt(idea, "unchanged", last["id"], last["name"])
    return _write_page(api, path, index, idea, REPORT_FOLDER, blocks, name_of)


def _write_ideas(api: TerminalApi, path: Path, idea: str | None) -> list[ReportReceipt]:
    try:
        ideas = group_ideas(read_rows())
    except LedgerError as error:
        raise ReportError(str(error)) from None
    if idea is not None:
        if idea not in ideas:
            raise ReportError(f"No idea named {idea} in the run ledger.")
        ideas = {idea: ideas[idea]}
    index, tried = _load(path), tried_names() if ideas else {}
    return [
        _write_idea(api, path, index, name, rows, partial(page_name, name, rows, tried=tried))
        for name, rows in ideas.items()
    ]


def _locked[T](work: Callable[[Path], T]) -> T:
    """Do `work` on the index file while no other writer can."""
    path = state_dir() / INDEX
    try:
        with locked(path, ReportError, LOCK_TIMEOUT):
            return work(path)
    except OSError as error:
        raise _unusable(path, error) from None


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


def write_named_page(
    key: str, name: str, blocks: list[dict], api: TerminalApi | None = None
) -> ReportReceipt:
    """Write the page of `key` among the reports; without `api`, over a connection of its own."""
    client = api or TerminalApi()
    try:
        return write_page(
            client, key, REPORT_FOLDER, blocks, lambda copy: numbered_name(name, copy)
        )
    finally:
        if api is None:
            client.close()


def write_changed_page(
    api: TerminalApi, key: str, name: str, blocks: list[dict], folder: str = REPORT_FOLDER
) -> ReportReceipt:
    """Write the page of `key`, and send nothing when it stands there with the same content."""

    def work(path: Path) -> ReportReceipt:
        index = _load(path)
        last = (index.get(key) or [None])[-1]
        if (
            last is not None
            and last["sha256"] == page_sha256(blocks)
            and _name_to_have(api, last, name) is not None
        ):
            return ReportReceipt(key, "unchanged", last["id"], last["name"])
        return _write_page(
            api, path, index, key, folder, blocks, lambda copy: numbered_name(name, copy)
        )

    return _locked(work)


def written_pages(start: str, api: TerminalApi | None = None) -> Iterator[list[dict]]:
    """The blocks of each page whose key begins with `start`, as it stands in the Notebooks now.

    A page that the owner deleted is passed over, and there is none while the index or the terminal
    cannot be read: the caller has another answer then.
    """
    try:
        index = _load(state_dir() / INDEX)
    except ReportError:
        return
    ids = [one["id"] for key, entries in index.items() if key.startswith(start) for one in entries]
    if not ids:
        return
    client = api or TerminalApi(timeout=READ_TIMEOUT)
    try:
        for page_id in ids:
            try:
                yield client.get(f"/api/notebooks/{page_id}").get("blocks", [])
            except (TerminalApiError, httpx.HTTPError) as error:
                if getattr(error, "status", None) is None:
                    return  # it does not answer, so it will not give the next page either
    finally:
        if api is None:
            client.close()
