"""Our pages in the owner's workspace: they follow their records, and the owner's changes stay.

Why it is built this way: the owner may write on any page, and a page may also be old because its
record changed. The two look the same from outside, so we keep the sha256 of each text we wrote and
rewrite a page only while it still has it. Pages written before this file existed have no hash; they
are known by comparing them with the texts the command could have written then.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.ideas.library import earlier_pages, library_page, load_records
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import broken

HASHES_FILE = "workspace-pages.json"
LINE_LETTERS = 76  # about what is seen of a line in the narrowest place that shows a page


@dataclass(frozen=True)
class WorkspacePage:
    path: str
    text: str
    earlier: tuple[str, ...] = ()  # what the command may have written before hashes were kept


@dataclass
class PagesReport:
    written: int = 0  # new pages, and with refresh every page
    updated: int = 0
    kept: int = 0
    changed: int = 0  # of those kept, the pages that hold a text that is not ours
    trouble: str = ""

    def counts(self) -> str:
        return (
            f"{self.written} written, {self.updated} updated, {self.kept} kept, "
            f"{self.changed} of them changed by you"
        )


def workspace_text(text: str) -> str:
    """A page as it goes into the workspace: their editor does not wrap, so no line is long."""
    return "\n".join(
        broken(line, LINE_LETTERS, "  " if line.startswith("- ") else "")
        for line in text.split("\n")
    )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load(path: Path) -> tuple[dict[str, str], str]:
    """The stored hashes, and a sentence when the file is damaged."""
    try:
        hashes = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, ""
    except (OSError, ValueError) as error:
        problem = str(error)
    else:
        if isinstance(hashes, dict) and all(isinstance(v, str) for v in hashes.values()):
            return hashes, ""
        problem = "it does not hold one hash per page"
    return {}, (
        f"The list of the pages we wrote, {path}, was damaged ({problem}) and is started again: "
        "pages that equal today's text are taken as ours, and the others stay and count as "
        "changed by you, also when they are only old (--refresh rewrites them)."
    )


def _is_ours(present: str, page: WorkspacePage, stored: str | None, damaged: bool) -> bool:
    if present == page.text:
        return True
    if stored is not None:
        return _sha(present) == stored
    return not damaged and present in page.earlier


def write_pages(
    api: TerminalApi, pages: list[WorkspacePage], *, refresh: bool = False
) -> PagesReport:
    """Write the new pages and those of ours that are out of date; `refresh` writes them all."""
    file = state_dir() / HASHES_FILE
    hashes, damage = _load(file)
    report = PagesReport(trouble=damage)
    have = {f["path"] for f in api.get("/api/ws-files")["files"]}
    try:
        for page in pages:
            new = refresh or page.path not in have
            if not new:
                present = api.get("/api/ws-files/read", {"path": page.path})["content"]
                if not _is_ours(present, page, hashes.get(page.path), bool(damage)):
                    report.kept += 1
                    report.changed += 1
                    continue
            if new or present != page.text:
                api.post("/api/ws-files/write", {"path": page.path, "content": page.text})
            if new:
                report.written += 1
            elif present != page.text:
                report.updated += 1
            else:
                report.kept += 1
            hashes[page.path] = _sha(page.text)
    finally:
        # Also when the terminal stops answering half way: the pages written so far are ours.
        try:
            _write_atomically(
                file.parent, file, json.dumps(hashes, indent=2, sort_keys=True).encode()
            )
        except OSError as error:
            unsaved = (
                f"The list of the pages we wrote, {file}, could not be saved ({error}), so a later "
                "run may take some of our pages for yours."
            )
            report.trouble = " ".join(filter(None, [report.trouble, unsaved]))
    return report


def seed_library(api: TerminalApi, tier: str = "checked", *, refresh: bool = False) -> str:
    """Bring the library's pages in the workspace up to date with their records; say how many."""
    pages = []
    for record in load_records(tier):
        folder = "alpha-library/osap" if record.tier == "imported" else "alpha-library"
        path = f"{folder}/{record.id}.md"
        pages.append(
            WorkspacePage(path, workspace_text(library_page(record)), earlier_pages(record))
        )
    report = write_pages(api, pages, refresh=refresh)
    said = (
        f"Library pages: {report.counts()}. "
        "They are in the strategy workspace, folder alpha-library."
    )
    return "\n".join(filter(None, [said, report.trouble]))
