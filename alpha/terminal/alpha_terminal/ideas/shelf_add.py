"""Putting pages on the owner's shelf, and proving that none of them is in the public folder.

Why it is built this way: the checkout is a public repository, so every way in is guarded. All files
are checked before the first one is written, a folder inside the checkout is refused, and after each
addition the sentences of the shelf are looked for in every file that git tracks. That search
compares only letters and digits, so a sentence is also found when it was wrapped as a comment or
written with other signs. It names the file and the page and never repeats the sentence.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator, Mapping
from pathlib import Path

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.ideas.library import Record, earlier_pages, library_page
from alpha_terminal.ideas.shelf import (
    EMPTY,
    Creator,
    Page,
    Section,
    Shelf,
    Study,
    load_shelf,
    page_sections,
    sentences,
    shelf_dir,
)
from alpha_terminal.ideas.workspace_pages import WorkspacePage, write_pages
from alpha_terminal.terminal_api import TerminalApi

CHECKOUT = Path(__file__).resolve().parents[4]
WORKSPACE = "alpha-shelf"
MIN_SENTENCE = 40  # characters; a shorter sentence can stand in any text by chance
NOT_LOOKED_FOR = ("source", "sources", "code")
PUBLIC = "Keep these pages outside the program's folder: it is public."
CLEAN = "0 sentences of the shelf are in the public folder."
NOT_GIT = "Not checked: this is not a git folder."


class ShelfError(RuntimeError):
    """The pages were not added; the message says what to do."""


# --- adding ----------------------------------------------------------------------------------


def _is_public(folder: Path) -> bool:
    # samefile and not a comparison of names: the Mac takes a path in any case.
    path = folder.resolve()
    return any(p.exists() and p.samefile(CHECKOUT) for p in (path, *path.parents))


def _checked(source: Path) -> Shelf:
    """The pages of the folder; raises unless every one of them can go on the shelf."""
    if _is_public(source) or _is_public(shelf_dir()):
        raise ShelfError(PUBLIC)
    pages = load_shelf(source)
    if pages.empty:
        raise ShelfError(
            f"There are no pages in {source}. It needs the folders creators, studies and ideas "
            "with a .toml file for each page."
        )
    there = load_shelf()
    known = {
        "creator": {c.id for c in [*pages.creators, *there.creators]},
        "study": {s.id for s in [*pages.studies, *there.studies]},
    }
    problems = list(pages.problems)
    for idea in pages.ideas:
        for field, ids in known.items():
            wanted = getattr(idea, field)
            if wanted is not None and wanted not in ids:
                problems.append(
                    f"The shelf page ideas/{idea.id}.toml names the {field} {wanted}, "
                    "and there is no such page."
                )
    if problems:
        raise ShelfError("\n".join([*problems, "Nothing was added."]))
    return pages


def _markdown(page: Page) -> str:
    if isinstance(page, Record):
        return library_page(page)
    sections = page_sections(page)
    if isinstance(page, Study):
        title = page.question
    else:
        title = page.name
        sections.append(Section("Sources", page.sources, True))
        sections.append(Section("Ideas from this teacher", [_ideas_call(page)], False))
    blocks = [f"# {title}"]
    for label, parts, listed in sections:
        if listed and parts:
            blocks.append(f"## {label}\n\n" + "\n".join(f"- {part}" for part in parts))
        elif parts:
            blocks.append(f"{label}: {' '.join(parts)}")
    return "\n\n".join(blocks) + "\n"


def _ideas_call(page: Creator) -> str:
    return (
        "in run_python, `from alpha_terminal.ideas.find import find_ideas`, then "
        f'`print(find_ideas(creator="{page.id}"))`'
    )


def add_shelf(api: TerminalApi, source: Path, *, refresh: bool = False) -> str:
    """Copy the pages of the folder to the shelf and to the workspace; say how many."""
    pages = _checked(source)
    # Asked before the first copy, so that a terminal that does not answer leaves nothing half done.
    api.get("/api/ws-files")
    try:
        for kind, group in pages.by_kind().items():
            for page in group:
                name = f"{page.id}.toml"
                folder = shelf_dir() / kind
                _write_atomically(folder, folder / name, (source / kind / name).read_bytes())
    except OSError as error:
        raise ShelfError(f"The pages could not be copied to {shelf_dir()}: {error}.") from None
    ours = [
        WorkspacePage(
            f"{WORKSPACE}/{kind}/{page.id}.md",
            _markdown(page),
            earlier_pages(page) if isinstance(page, Record) else (),
        )
        for kind, group in pages.by_kind().items()
        for page in group
    ]
    report = write_pages(api, ours, refresh=refresh)
    said = (
        f"Shelf: {len(ours)} pages added. Workspace pages: {report.counts()} "
        f"(--refresh writes them all again). "
        f"They are in the strategy workspace, folder {WORKSPACE}."
    )
    return "\n".join(filter(None, [said, report.trouble]))


# --- the privacy check -----------------------------------------------------------------------


def _texts(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, part in value.items():
            if key not in NOT_LOOKED_FOR:
                yield from _texts(part)
    elif isinstance(value, list):
        for part in value:
            yield from _texts(part)


def _plain(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _private_sentences(pages: Shelf) -> list[tuple[str, frozenset[str], str]]:
    """The name of the page, the words of a sentence, and the sentence, for each long sentence."""
    found = []
    for kind, group in pages.by_kind().items():
        for page in group:
            for text in _texts(page.model_dump()):
                for sentence in sentences(text):
                    words = _plain(sentence)
                    if len(sentence) >= MIN_SENTENCE and words:
                        found.append((f"{kind}/{page.id}", frozenset(words), " ".join(words)))
    return found


def _tracked_files() -> list[str] | None:
    """What git tracks in the checkout; None when it is not a git folder."""
    try:
        done = subprocess.run(
            ["git", "ls-files", "-z"], cwd=CHECKOUT, capture_output=True, check=False
        )
    except OSError:
        return None
    if done.returncode:
        return None
    return [name for name in done.stdout.decode("utf-8", "surrogateescape").split("\0") if name]


def check_shelf() -> tuple[list[str], bool]:
    """What to print, and whether the public folder is clean as far as it could be checked."""
    pages = load_shelf()
    if pages.empty:
        return [EMPTY], True
    names = _tracked_files()
    if names is None:
        return [NOT_GIT], True
    private = _private_sentences(pages)
    said = [f"Not checked: {problem}" for problem in pages.problems]
    leaks = []
    for name in names:
        path = CHECKOUT / name
        if not path.is_file():  # deleted in the work tree, or a link to a folder
            continue
        try:
            data = path.read_bytes()
        except OSError as error:
            said.append(f"Not checked: {name} cannot be read ({error.strerror}).")
            continue
        if b"\0" in data:  # not a text file
            continue
        words = _plain(data.decode("utf-8", "replace"))
        # The set of words is a fast first look; the shelf and the checkout are both large.
        have, text = set(words), " ".join(words)
        held = {page for page, needed, line in private if needed <= have and line in text}
        leaks += [f"{name} holds a sentence of the shelf page {page}." for page in sorted(held)]
    return [*said, *(leaks or [CLEAN])], not (said or leaks)
