"""The owner's private shelf: pages on teachers, on his own past studies, and ideas from both.

Why it is built this way: these pages must be at hand beside the public library and must never be in
this public repository, so they are read at run time from the state folder, and nothing here names a
teacher or a result. A page is a TOML file with a strict model, as in `library.py`, but one bad file
becomes one sentence and hides no other page. The shelf measures nothing and writes nothing;
`shelf_add.py` puts pages on it. Every call returns text of under 3,000 characters, because the
assistant reads no more of a printed answer.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, NamedTuple

from pydantic import StringConstraints, ValidationError

from alpha_terminal.ideas.library import Frozen, PageId, Record, library_ids
from alpha_terminal.ideas.tried import IdeaNotesError, last_try, read_tried
from alpha_terminal.paths import state_dir

EMPTY = "The shelf is empty. Run alpha-terminal add-shelf <folder>."
MAX_CHARS = 2900
MAX_PROBLEM = 200  # characters of one sentence about a file
SHOWN_PROBLEMS = 2
SHOWN_STUDIES = 3

# An empty topic or name would match every text.
Filled = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Corrected(Frozen):
    claim: str
    correct: str


class Creator(Frozen):
    id: PageId
    name: Filled
    teaches: list[str]
    how_sure: str
    corrected: list[Corrected]
    gaps: list[str]
    sources: list[str]


class Study(Frozen):
    id: PageId
    question: Filled
    result: str
    dates: str
    markets: str
    tried: list[str]
    limits: list[str]
    topics: list[Filled]
    where: str


Page = Creator | Study | Record
# The subfolder of each kind of page.
MODELS: dict[str, type[Page]] = {"creators": Creator, "studies": Study, "ideas": Record}


@dataclass(frozen=True)
class Shelf:
    creators: list[Creator]
    studies: list[Study]
    ideas: list[Record]
    problems: list[str]  # one sentence for each file that is not used

    @property
    def empty(self) -> bool:
        return not (self.creators or self.studies or self.ideas or self.problems)

    def by_kind(self) -> dict[str, Sequence[Page]]:
        return {"creators": self.creators, "studies": self.studies, "ideas": self.ideas}

    def trouble(self) -> list[str]:
        """The first problems, and how many more there are, to print beside an answer."""
        more = len(self.problems) - SHOWN_PROBLEMS
        rest = [f"{more} more files of the shelf cannot be used."] if more > 0 else []
        return self.problems[:SHOWN_PROBLEMS] + rest


# --- reading ---------------------------------------------------------------------------------


class _BadPage(ValueError):
    """The file is not a page of the shelf; the message is the reason."""


def _load_page(path: Path, model: type[Page], taken: set[str]) -> Page:
    try:
        page = model.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except ValidationError as error:
        first = error.errors()[0]
        place = ".".join(str(part) for part in first["loc"])
        raise _BadPage(f"{place}: {first['msg']}" if place else first["msg"]) from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as error:
        raise _BadPage(str(error)) from None
    if page.id != path.stem:
        raise _BadPage(f"its id {page.id} must be the file name")
    if isinstance(page, Record):
        if page.tier != "private":
            raise _BadPage("an idea of the shelf states the tier private")
        if page.id in taken:
            raise _BadPage("the library has a record with this id; give the idea another one")
    return page


def shelf_dir() -> Path:
    return state_dir() / "shelf"


def load_shelf(folder: Path | None = None) -> Shelf:
    """Every page of the shelf (or of a folder of the same shape), and what cannot be used."""
    root = folder or shelf_dir()
    taken = library_ids() if (root / "ideas").is_dir() else set()
    found: dict[str, list] = {kind: [] for kind in MODELS}
    problems = []
    for kind, model in MODELS.items():
        for path in sorted((root / kind).glob("[!.]*.toml")):
            try:
                found[kind].append(_load_page(path, model, taken))
            except _BadPage as error:
                reason = crop(str(error), MAX_PROBLEM)
                problems.append(f"The shelf page {kind}/{path.name} cannot be used: {reason}.")
    return Shelf(**found, problems=problems)


# --- words -----------------------------------------------------------------------------------


def crop(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def sentences(text: str) -> list[str]:
    """The sentences of a text, each on one line."""
    return re.split(r"(?<=[.!?]) ", " ".join(text.split())) if text.strip() else []


def whole_words(phrase: str) -> re.Pattern[str]:
    """Finds the phrase as whole words, in any case and with any spaces."""
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    return re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE)


def _title(page: Page) -> str:
    return page.question if isinstance(page, Study) else page.name


def named[P: (Creator, Study, Record)](pages: Iterable[P], text: str) -> list[P]:
    """The pages whose id or name is the text; when there is none, those that hold it."""
    wanted = " ".join(text.split()).casefold()
    names = [(page, (page.id, " ".join(_title(page).split()).casefold())) for page in pages]
    exact = [page for page, own in names if wanted in own]
    return exact or [page for page, own in names if any(wanted in name for name in own)]


# --- past studies ----------------------------------------------------------------------------


def study_line(study: Study) -> str:
    question, result = crop(study.question, 200), crop(study.result, 250)
    return f"You studied this before: {question} {result} ({crop(study.dates, 80)})"


def studied_lines(studies: Iterable[Study], text: str, rules: Sequence[str]) -> list[str]:
    """A line for each study with a topic in the text or in a rule: those of the text first."""
    of_text, of_rules = [], []
    for study in studies:
        topics = [whole_words(topic) for topic in study.topics]
        if any(topic.search(text) for topic in topics):
            of_text.append(study)
        elif any(topic.search(rule) for topic in topics for rule in rules):
            of_rules.append(study)
    found = of_text + of_rules
    lines = [study_line(study) for study in found[:SHOWN_STUDIES]]
    if len(found) > SHOWN_STUDIES:
        lines.append(f"{len(found) - SHOWN_STUDIES} more of your studies are on this topic.")
    return lines


# --- printing --------------------------------------------------------------------------------


class Section(NamedTuple):
    label: str
    parts: list[str]
    listed: bool  # one line for each part, or one running text


def page_sections(page: Creator | Study) -> list[Section]:
    """What a page says, in the order it is shown."""
    if isinstance(page, Creator):
        corrected = [f"Claim: {c.claim} Correct: {c.correct}" for c in page.corrected]
        return [
            Section("What they teach", page.teaches, True),
            Section("How sure we are", sentences(page.how_sure), False),
            Section("Corrected claims", corrected, True),
            Section("Gaps", page.gaps, True),
        ]
    return [
        Section("Result", sentences(page.result), False),
        Section("Dates", sentences(page.dates), False),
        Section("Markets", sentences(page.markets), False),
        Section("What was tried", page.tried, True),
        Section("Limits", page.limits, True),
        Section("Where", [page.where], False),
    ]


def _idea_sections(idea: Record) -> list[Section]:
    return [
        Section("Idea", sentences(idea.idea), False),
        Section("Rule", sentences(idea.run.rule) if idea.run else ["No code yet."], False),
        Section("Teacher", [idea.creator] if idea.creator else [], False),
        Section("Study", [idea.study] if idea.study else [], False),
    ]


def _section_text(section: Section, kept: int) -> str:
    parts = [" ".join(part.split()) for part in section.parts[:kept]]
    cut = len(section.parts) - kept
    if cut:
        parts.append(f"{cut} more not shown.")
    if section.listed:
        return "\n".join([f"{section.label}:", *(f"- {part}" for part in parts)])
    return f"{section.label}: {' '.join(parts)}"


def _fitted(title: str, sections: list[Section], room: int) -> str:
    """The page in at most `room` characters: whole sentences go from the end of the longest list.

    A running text loses sentences only when no list has one left.
    """
    sections = [section for section in sections if section.parts]
    kept = [len(section.parts) for section in sections]
    while True:
        shown = [_section_text(*pair) for pair in zip(sections, kept, strict=True)]
        text = "\n".join([title, *shown])
        left = [i for i, count in enumerate(kept) if count]
        if len(text) <= room or not left:
            return text
        lists = [i for i in left if sections[i].listed] or left
        kept[max(lists, key=lambda i: sum(map(len, sections[i].parts[: kept[i]])))] -= 1


def _from_teacher(pages: Shelf, creator: Creator) -> tuple[list[Section], list[str]]:
    """The ideas of the teacher, tested or not, and a sentence when that is not known."""
    unknown = []
    try:
        notes = read_tried()
    except IdeaNotesError as error:
        notes, unknown = None, [str(error)]
    ideas = [f"{r.id} ({last_try(notes, r.id)})" for r in pages.ideas if r.creator == creator.id]
    return [Section("Ideas from this teacher", ideas or ["None yet."], True)], unknown


def _list(pages: Sequence[Page], room: int) -> str:
    kinds = {Creator: "teacher", Study: "study", Record: "idea"}
    lines = [f"{kinds[type(page)]} | {page.id} | {crop(_title(page), 150)}" for page in pages]
    shown = len(lines)
    while True:
        cut = len(lines) - shown
        text = "\n".join([*lines[:shown], *([f"{cut} more pages are not shown."] if cut else [])])
        if len(text) <= room or not shown:
            return text
        shown -= 1


def shelf(name: str = "") -> str:
    """One page of the shelf by its id, its name or a part of either; without a name, the list."""
    pages = load_shelf()
    if pages.empty:
        return EMPTY
    notes = pages.trouble()
    room = MAX_CHARS - len("\n".join(notes))
    if not name.strip():
        everything = [page for kind in pages.by_kind().values() for page in kind]
        return "\n".join(filter(None, [_list(everything, room), *notes]))
    # An idea often has its teacher or its study in its name, so ideas answer only when no other
    # page does.
    found = named([*pages.creators, *pages.studies], name) or named(pages.ideas, name)
    if not found:
        text = f'No page of the shelf has "{crop(name, 80)}" in its id or name. shelf() lists all.'
    elif len(found) > 1:
        text = _list(found, room)
    else:
        (page,) = found
        sections = _idea_sections(page) if isinstance(page, Record) else page_sections(page)
        if isinstance(page, Creator):
            ideas, unknown = _from_teacher(pages, page)
            sections += ideas
            notes = unknown + notes
            room -= sum(len(line) + 1 for line in unknown)
        text = _fitted(f"{crop(_title(page), 300)} ({page.id})", sections, room)
    return "\n".join([text, *notes])
