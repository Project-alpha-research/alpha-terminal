"""The one home of printed text: days, tables, one cut line and a text that fits an answer."""

from __future__ import annotations

import pytest
from alpha_terminal.text import MAX_TEXT, Reading, cut, day, fit, minute, table

ITEMS = ["first", "second", "third"]
WHOLE = "head\nfirst\nsecond\nthird\ntail"


def left_out(count: int) -> str:
    return f"{count} left out." if count else ""


def fitted(limit: int = MAX_TEXT) -> str:
    return fit(["head"], ITEMS, ["tail"], left_out=left_out, limit=limit)


def test_a_text_with_room_keeps_every_item() -> None:
    assert fitted() == WHOLE


def test_a_limit_one_character_too_small_drops_exactly_one_item() -> None:
    items = [name * 20 for name in ITEMS]  # so that the sentence is shorter than an item
    whole = "\n".join(["head", *items, "tail"])

    def at(limit: int) -> str:
        return fit(["head"], items, ["tail"], left_out=left_out, limit=limit)

    # A text is shorter than its limit, so this is the smallest limit that keeps all of it.
    assert at(len(whole) + 1) == whole
    assert at(len(whole)) == "\n".join(["head", *items[:2], "1 left out.", "tail"])


def test_when_no_item_fits_the_head_the_sentence_and_the_tail_remain() -> None:
    assert fitted(limit=1) == "head\n3 left out.\ntail"


def test_the_lines_of_the_items_can_depend_on_which_are_shown() -> None:
    def draw(shown: list[str]) -> list[str]:
        widest = max(len(name) for name in shown)
        return [f"{name.ljust(widest)}|" for name in shown]

    got = fit([], ["a", "bc", "a long name"], [], left_out=left_out, limit=30, draw=draw)
    # The column is as wide as the names that are shown, not as the one left out.
    assert got == "a |\nbc|\n1 left out."


def test_days_and_minutes_are_utc() -> None:
    assert day(1_704_067_199) == "2023-12-31"
    assert day(1_704_067_200) == "2024-01-01"
    assert minute(1_704_067_199) == "2023-12-31 23:59"
    assert day(None) == ""


def test_a_table_pads_each_column_to_its_widest_cell() -> None:
    assert table([["Name", "Run"], ["Long name", "1"]]) == "Name       Run\nLong name  1"


@pytest.mark.parametrize(
    ("text", "size", "shown"),
    [("one\n  two", 7, "one two"), ("one two three", 10, "one two..."), (12345, 4, "1...")],
)
def test_a_cut_text_is_one_line_of_the_size(text: object, size: int, shown: str) -> None:
    assert cut(text, size) == shown


def test_a_reading_prints_its_text() -> None:
    assert str(Reading("the text", {"figure": 1})) == "the text"
