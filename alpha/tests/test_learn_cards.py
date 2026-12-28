"""Every reading of a report has one card, and every card can be read by a beginner."""

from __future__ import annotations

import tomllib
from importlib.resources import files

from alpha_terminal.reports.words import FORBIDDEN_WORDS, READING_LABELS

CARDS = tomllib.loads((files("alpha_terminal") / "learn" / "cards.toml").read_text())["card"]
PARTS = ("asks", "read", "fools")


def test_every_reading_stands_on_exactly_one_card() -> None:
    named = [name for card in CARDS for name in card["readings"]]
    assert sorted(named) == sorted(set(named))
    assert set(READING_LABELS) - set(named) == set(), "a new reading needs a card"
    assert set(named) - set(READING_LABELS) == set()


def test_each_card_is_whole_and_short() -> None:
    assert len({card["id"] for card in CARDS}) == len(CARDS)
    for card in CARDS:
        assert set(card) == {"id", "title", "words", "readings", *PARTS, "next"}, card["id"]
        assert 1 <= len(card["next"]) <= 2
        for part in PARTS:
            assert card[part].endswith((".", "?")) and len(card[part]) <= 220, (card["id"], part)
            words = card[part].lower().replace(",", " ").replace(".", " ").split()
            assert not set(words) & set(FORBIDDEN_WORDS), (card["id"], part)
