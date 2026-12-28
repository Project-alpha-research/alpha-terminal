"""The cards that say what a reading means, and a search for the card of a word or a line.

Why it is built this way: a card is text, so it lives in a file and not in code. `cards.toml` holds
the readings of a run's row, `more_cards.toml` the lines of the table "More numbers", where a
reading has no other name than the one printed. A line copied from a report finds its card by what
it begins with. Everything else is found by the word search of the table of checks: no model is
asked, so the same words always give the same card.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from alpha_terminal.checks import Check, search
from alpha_terminal.home.bars import NO_EDGE_LINE
from alpha_terminal.reports.words import CONFIRMATION_LINE, NO_EDGE_FACT, READING_LABELS

FILES = ("cards.toml", "more_cards.toml")
# Sentences of a report page that name no reading, and the card that explains each of them.
SENTENCES = {NO_EDGE_FACT: "sharpe", CONFIRMATION_LINE: "unseen-part", NO_EDGE_LINE: "bars"}


@dataclass(frozen=True)
class Card:
    id: str
    title: str
    words: tuple[str, ...]  # what the owner may type
    readings: tuple[str, ...]  # names in a run's row, or the lines of "More numbers"
    asks: str
    read: str
    fools: str
    next: tuple[str, ...]  # ids of worries in `checks.toml`

    def names(self) -> set[str]:
        """Everything that means exactly this card."""
        said = {self.id, self.id.replace("-", " "), self.title, *self.words, *self.readings}
        return {name.casefold() for name in said}

    def labels(self) -> list[str]:
        """The readings as a report prints them."""
        return [READING_LABELS.get(name, name) for name in self.readings]


@cache
def cards() -> tuple[Card, ...]:
    folder = Path(__file__).parent
    raw = [
        row
        for name in FILES
        for row in tomllib.loads((folder / name).read_text(encoding="utf-8"))["card"]
    ]
    lists = ("words", "readings", "next")
    return tuple(Card(**{**row, **{key: tuple(row[key]) for key in lists}}) for row in raw)


def _by_start(said: str) -> Card | None:
    """The card of a line copied from a report: the longest name of a card the line begins with."""
    sentences = [(line.casefold(), card) for line, card in SENTENCES.items()]
    found = [
        (len(start), card)
        for card in cards()
        for start in [
            *map(str.casefold, card.labels()),
            *card.names(),
            *(line for line, name in sentences if name == card.id),
        ]
        # "Engine version" is no line of the reading "Engine", and "engines" is not one either.
        if said.startswith(start) and not said[len(start) :][:1].isalnum()
    ]
    return max(found, key=lambda item: item[0])[1] if found else None


def by_words(said: str, known: Mapping[str, str]) -> str | None:
    """The id in `known` (id to its words) that has the most words of `said`; None without one."""
    # The search takes entries of the table of checks, so each id stands in it as one.
    entries = [Check(name, words, *[""] * 5, "instant", "any", ()) for name, words in known.items()]
    found = search(said, entries)
    return found[0].id if found else None


def card_for(text: str) -> Card | None:
    """The card that an id, a title, a word, a reading or a line of a report means, else None."""
    said = " ".join(str(text).split()).casefold()
    exact = next((card for card in cards() if said in card.names()), None)
    if exact is not None or (exact := _by_start(said)) is not None:
        return exact
    known = {card.id: " ".join([card.title, *card.words]) for card in cards()}
    # What stands before a colon names the line; the words after it may belong to any card.
    best = by_words(said.partition(":")[0], known) or by_words(said, known)
    return next((card for card in cards() if card.id == best), None)
