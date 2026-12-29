"""Six short lessons that call ALPHA's real functions on made-up prices.

Prompt that leads here: "Teach me why the best of many tests looks good."

Why it is built this way: the owner learns more from a small case that he can run again than from a
definition, and a case that calls the product's own functions cannot drift away from what a report
does. The prices are drawn from a fixed seed, so a lesson always prints the same text. It tests
nothing of the owner's, so it writes no ledger row and adds no try.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

from alpha_terminal.learn.cards import by_words, cards
from alpha_terminal.learn.lessons import (
    costs,
    factor_and_model,
    leaks,
    luck,
    missing_data,
    trends,
)
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import Reading


@dataclass(frozen=True)
class Lesson:
    id: str
    title: str
    question: str
    card: str  # the card of `cards.toml` that belongs to it
    run: Callable[[], str]
    # One more thing to go on with, if there is one: the call, and what the owner can ask instead.
    go_on: str = ""
    ask: str = ""


def _lesson(module: ModuleType) -> Lesson:
    name = module.__name__.rpartition(".")[2].replace("_", "-")
    more = (getattr(module, "GO_ON", ""), getattr(module, "ASK", ""))
    return Lesson(name, module.TITLE, module.QUESTION, module.CARD, module.run, *more)


LESSONS = tuple(
    _lesson(module) for module in (missing_data, factor_and_model, costs, luck, leaks, trends)
)


def find(text: str) -> Lesson | None:
    """The lesson of an id, a title or a question, else the one with the most words in common."""
    said = " ".join(str(text).split()).casefold()
    known = {one.id: one for one in LESSONS}
    for one in LESSONS:
        if said in {one.id, one.id.replace("-", " "), one.title.casefold()}:
            return one
    words = {name: f"{name} {one.title} {one.question}" for name, one in known.items()}
    return known.get(by_words(said, words) or "")


def lesson_text(one: Lesson) -> str:
    """What a lesson teaches; `next_calls` or `next_words` belongs under it."""
    return "\n".join([one.title, one.question, "", one.run()])


def _following(one: Lesson) -> Lesson:
    return LESSONS[(LESSONS.index(one) + 1) % len(LESSONS)]


def next_calls(one: Lesson) -> str:
    """How the assistant goes on after the lesson."""
    last = (
        "To go on: from alpha_terminal.learn import explain, lesson; "
        f'print(explain("{one.card}")); print(lesson("{_following(one).id}"))'
    )
    return "\n".join(filter(None, [one.go_on, last]))


def _inside(title: str) -> str:
    """A title as it stands inside a sentence."""
    return title[0].lower() + title[1:]


def next_words(one: Lesson) -> str:
    """How the owner goes on: what to say, for a page holds no code."""
    title = next(card.title for card in cards() if card.id == one.card)
    # "Deflated Sharpe and the number of tries": the first thing is enough to find the card.
    name = _inside(re.split(r",? and | beside ", title)[0])
    name = name if name.startswith("the ") else f"the {name}"
    last = (
        f'To go on, ask: "Explain {name} on my last run." '
        f'or "Give me the lesson on {_inside(_following(one).title)}."'
    )
    return "\n".join(filter(None, [one.ask, last]))


def _list() -> str:
    lines = ['Six short lessons on made-up prices. Ask for one: print(lesson("luck"))']
    return "\n".join([*lines, *(f"- {one.id}: {one.question}" for one in LESSONS)])


def lesson(text: str = "", as_page: bool = False, *, api: TerminalApi | None = None) -> Reading:
    """The lesson that `text` names, by its id or by words of its title; without text the list.

    `as_page` also writes it as a page of the Notebook.
    """
    if not str(text).strip():
        return Reading(_list(), {})
    one = find(text)
    if one is None:
        return Reading(f"No lesson fits these words.\n{_list()}", {})
    text = lesson_text(one)
    said = f"{text}\n{next_calls(one)}"
    if as_page:
        from alpha_terminal.learn.pages import write_lesson  # that module needs this one

        said = f"{said}\n{write_lesson(one, text, api)}"
    return Reading(said, {"lesson": one.id})
