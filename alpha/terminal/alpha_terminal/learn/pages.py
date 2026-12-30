"""The Notebook pages of the folder `Learn`: the cards, the guide and the six lessons.

Why it is built this way: these pages change only when ALPHA changes, so the daily scan may call
this every day and sends nothing on most of them. A page that the owner changed or deleted is
left alone (`own_pages.keep_page`). The lessons run the engine, so they run only when the engine or
a file they are made from is another one than at the last writing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx

from alpha_core import DataError
from alpha_terminal.engine import ENGINE_VERSION
from alpha_terminal.follow.book import PROBLEMS
from alpha_terminal.learn import guides, lessons
from alpha_terminal.learn.cards import FILES, cards
from alpha_terminal.notebook import EVEN_SIZE, Line, layout
from alpha_terminal.own_pages import Action, keep_page, remember, where
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.write import ReportError, _load
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

FOLDER = "Learn"
INDEX = "learn-pages.json"
MADE_FROM = "made_from"  # beside the pages in the index: what the lessons were made from
CARDS_PAGE = "Reading a result"
GUIDE_PAGE = "Guide to ALPHA"


def _keep(api: TerminalApi, key: str, name: str, blocks: list[dict]) -> Action:
    return keep_page(api, state_dir() / INDEX, key, name, FOLDER, blocks)


def card_blocks() -> list[dict]:
    lines = [
        Line(CARDS_PAGE, 28, bold=True),
        Line('To see one on your own last run, ask: "Explain the worst fall on my last run."'),
    ]
    for card in cards():
        said = (f"Asks: {card.asks}", f"Read it: {card.read}", f"What can fool it: {card.fools}")
        lines.append(Line(card.title, 18, bold=True))
        lines.append(Line("\n".join(said)))
    return layout(lines)[0]


def write_cards(api: TerminalApi) -> str:
    """Keep the page "Reading a result" up to date, with every card, and say where it is."""
    return where(_keep(api, "cards", CARDS_PAGE, card_blocks()), CARDS_PAGE)


def guide_blocks() -> list[dict]:
    """The guide without its marks: a page has no bold words inside a line. A table is a block of
    its own, in letters of one width, so that its columns stay even."""
    head, *found = guides.FILE.read_text(encoding="utf-8").strip().split("\n## ")
    title, _, first = head.partition("\n")
    lines = [Line(title.removeprefix("# "), 28, bold=True), Line(_plain(first))]
    for part in found:
        heading, _, body = part.partition("\n")
        lines.append(Line(heading, 18, bold=True))
        for text in _plain(body).split("\n\n"):
            lines.append(Line(text, EVEN_SIZE, mono=True) if text.startswith("|") else Line(text))
    return layout(lines)[0]


def _plain(text: str) -> str:
    lines = text.strip().replace("**", "").split("\n")
    return "\n".join(line.removeprefix("> ") for line in lines)


def lesson_name(one: lessons.Lesson) -> str:
    return f"Lesson {lessons.LESSONS.index(one) + 1}: {one.title}"


def lesson_blocks(one: lessons.Lesson, text: str) -> list[dict]:
    """The text, one block a paragraph, then what to ask next; a table keeps its columns."""
    head, *rest = text.split("\n\n")
    lines = [Line(head, 20, bold=True), *(Line(part, mono="  " in part) for part in rest)]
    lines.append(Line(lessons.next_words(one)))
    return layout(lines)[0]


def _made_from() -> str:
    """The engine version and every file the guide and the lessons are made from, as one hash."""
    found = hashlib.sha256(str(ENGINE_VERSION).encode())
    titles = [Path(__file__).with_name(name) for name in FILES]  # a lesson names its card
    lesson_files = sorted(Path(lessons.__file__).parent.glob("*.py"))
    for path in (guides.FILE, *titles, *lesson_files):
        found.update(b"\0" + path.name.encode() + b"\0" + path.read_bytes())
    return found.hexdigest()


def write_pages(api: TerminalApi) -> list[str]:
    """Keep the pages of the guide and of the six lessons up to date.

    The answer holds one sentence for each lesson that raised; its page stays as it is, the others
    are written, and the next call tries again.
    """
    index, made_from = state_dir() / INDEX, _made_from()
    if _load(index).get(MADE_FROM) == made_from:
        return []
    _keep(api, "guide", GUIDE_PAGE, guide_blocks())
    problems = []
    for one in lessons.LESSONS:
        try:
            text = lessons.lesson_text(one)
        except (*PROBLEMS, DataError) as error:
            problems.append(f"The lesson {one.id} did not finish ({error}); its page stays.")
            continue
        _keep(api, one.id, lesson_name(one), lesson_blocks(one, text))
    if not problems:
        remember(index, MADE_FROM, made_from)
    return problems


def write_lesson(one: lessons.Lesson, text: str, api: TerminalApi | None = None) -> str:
    """Write the page of one lesson and say where it is, or why it could not be written."""
    client, name = api or TerminalApi(), lesson_name(one)
    try:
        action = _keep(client, one.id, name, lesson_blocks(one, text))
    except (ReportError, TerminalApiError, httpx.HTTPError) as error:
        return f"The page was not written. {str(error)[:300]}"
    finally:
        if api is None:
            client.close()
    return where(action, name)
