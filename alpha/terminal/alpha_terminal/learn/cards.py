"""The cards that say what a reading means, and a search for the card of a word or a line.

Why it is built this way: a card is text, so it lives in a file and not in code. `cards.toml` holds
the readings of a run's row, `more_cards.toml` the lines that a page works out from the stored
result, where a reading has no other name than the one printed. A line copied from a report finds
its card by what it begins with. Other words are found by the word search of the table of checks:
no model is asked, so the same words always give the same card. The search guesses, so `explain`
asks `page_lines.py` first if the text stands on a page of the run, and a text with a figure, which
is a line of some page and no words of the owner, is never searched.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from alpha_terminal.checks import Check, search
from alpha_terminal.engine.clean import CONTRACTS_JOINED, DIVIDENDS_OUT, UNKNOWN_CLASS
from alpha_terminal.markets.bars import NO_EDGE_LINE
from alpha_terminal.reports.page import RUN_HEADER
from alpha_terminal.reports.words import (
    CONFIRMATION_LINE,
    LOST_MONEY,
    NO_EDGE_FACT,
    READING_LABELS,
    SAVED_RUN,
    SPLIT_NOTE,
)

FILES = ("cards.toml", "more_cards.toml")
# The cards of the two shape pages, with the kind of the runs whose page holds their lines.
SHAPE_CARDS = {
    "shape-finds": "find_shape",
    "after-finds": "find_shape",
    "shape-groups": "mine_shapes",
    "groups-apart": "mine_shapes",
}
# What sentences of a report page begin with that name no reading, and the card of each of them.
SENTENCES = {
    NO_EDGE_FACT: "sharpe",
    CONFIRMATION_LINE: "unseen-part",
    NO_EDGE_LINE: "bars",
    LOST_MONEY: "profit",
    SPLIT_NOTE: "earlier-recent",
    f"{SAVED_RUN}:": "record",
    "Last run:": "record",
    "Details:": "record",
    "Runs of this idea:": "record",
    "Runs of this script on this market:": "record",
    " ".join(RUN_HEADER): "record",  # a page can add a column at its end
    "Out-of-sample Sharpe": "unseen-part",
    "fills lie outside their bar's low to high": "fills",
    "Split reading": "earlier-recent",
    "Beside Strategy": "holding",
    "Holding,": "holding",  # its rows in the split reading
    "Equity line": "profit",
    "For pictures, ask:": "profit",
    "Standard error of the yearly Sharpe:": "sharpe",
    "Break-even cost:": "costs",
    "A capture of 1.00 means:": "capture",
    "Shares: no share": "calm-wild",
    # The page of a setup, from here on. `page_lines.py` takes a count or "After 5 bars:" off first.
    "Setup Lab:": "bars",
    "one-day move": "bars",
    "one-day moves": "bars",
    "gap over": "bars",
    "gaps over": "bars",
    "Dropped": "bars",
    UNKNOWN_CLASS: "bars",
    DIVIDENDS_OUT: "bars",
    CONTRACTS_JOINED: "bars",
    "Entry: next bar's open.": "costs",
    "The option commission_pct was": "costs",
    "Matches:": "setup-matches",
    "match is too recent for": "setup-matches",
    "matches are too recent for": "setup-matches",
    "matches overlap": "setup-matches",
    "Bars held": "setup-returns",
    "matches are too few for a range": "setup-returns",
    "one match says nothing about random dates": "random-dates",
    "cannot be told apart from random dates": "random-dates",
    "Share of the days in the market:": "random-dates",
    "Each horizon counted as one try": "random-dates",
    "The same look was made before": "random-dates",
    "lost money after costs": "profit",
    "lost money, not after costs": "profit",
    "Not recorded; not in the try count.": "record",
    # The pictures of a run.
    "Known market fall": "holding",
    "Account beside holding": "holding",
    "Falls from the last peak": "worst-fall",
    "Months and years": "years",
    # The two shape pages. Beginnings that the owner may type too stand in `page_lines.py`.
    "That level comes from the whole library": "shape-finds",
    "Market, days, likeness,": "shape-finds",
    "Returns run from the next open": "after-finds",
    "Went up after": "after-finds",
    "Any stretch has lookalikes": "after-finds",
    "Group | training | unseen": "shape-groups",
    "Unseen part from": "shape-groups",
    "UTC days;": "bars",
    "Recorded as run": "record",
}


@dataclass(frozen=True)
class Card:
    id: str
    title: str
    words: tuple[str, ...]  # what the owner may type
    # Names in a run's row, or lines of "More numbers"; empty for the other lines of a page.
    readings: tuple[str, ...]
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


def flat(text: str) -> str:
    """The text for comparing: without line breaks, repeated spaces and capitals."""
    return " ".join(str(text).split()).casefold()


def _unnumbered(text: str) -> str:
    """The flat text without the number that a page puts before a title, as in "4. Years"."""
    return re.sub(r"^\d+\. ", "", flat(text))


def named(text: str) -> Card | None:
    """The card that has exactly this name, else None."""
    said = _unnumbered(text)
    return next((card for card in cards() if said in card.names()), None)


def by_sentence(text: str) -> Card | None:
    """The card of a line that begins like one of `SENTENCES`; the name of a card is not enough."""
    said = flat(text)
    found = [line for line in SENTENCES if said.startswith(line.casefold())]
    return named(SENTENCES[max(found, key=len)]) if found else None


def by_start(text: str) -> Card | None:
    """The card of a line copied from a report: the longest name of a card the line begins with."""
    said = _unnumbered(text)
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
    if (sure := named(text) or by_start(text)) is not None:
        return sure
    said = flat(text)
    if any(map(str.isdigit, said)):
        return None  # a line of a page, and shared words such as "bars" would give a wrong card
    known = {card.id: " ".join([card.title, *card.words]) for card in cards()}
    # Words such as "find" and "group" are common, so a card of the shapes never takes the place of
    # another one that fits.
    shapes = {name: known.pop(name) for name in SHAPE_CARDS}
    # What stands before a colon names the line; the words after it may belong to any card.
    best = by_words(said.partition(":")[0], known) or by_words(said, known)
    best = best or by_words(said, shapes)
    return next((card for card in cards() if card.id == best), None)
