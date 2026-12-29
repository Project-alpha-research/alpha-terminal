"""A text that gives no answer counts as none: in the four rows, as the passage and as the link.

The cases call the functions as the assistant's `run_python` does. Every source here is made up.
"""

from __future__ import annotations

import json

import pytest
from alpha_terminal.ideas.card import idea_card
from alpha_terminal.ideas.origin import idea_source, sources, withdraw_source
from alpha_terminal.ideas.records import notes_path
from alpha_terminal.ideas.source import source_of

ROWS = {
    "market": "wheat",
    "dates": "1995-2005",
    "signal": "sell a new 20-day low",
    "costs": "none",
}
SOURCE = "B. Invented"
QUOTE = "We sell each new low in wheat and buy it back later."
NO_PASSAGE = "No passage is kept, so this rests on memory and not on the text."
WOULD_BE_COPY = "this would be a copy, but no passage is kept to check it."
TOO_SHORT_COPY = (
    "By the four rows as they were written, this would be a copy, but the passage kept is too "
    "short to check it. ALPHA did not read the source."
)

LISTED = ["not stated", "unknown", "not known", "not given", "none stated", "none given"]
LISTED += ["not said", "not mentioned", "unclear", "unsure", "n/a", "na", "tbd"]
ADDED = ["not specified", "not reported", "not disclosed", "not clear", "not available"]
ADDED += ["unspecified", "undisclosed", "no information", "no idea", "missing", "see paper"]
NO_TEXT = ["none", "no", "no passage", "no passage is kept", "no quote", "no text", "no link"]
IN_A_ROW = ["not provided", "n.a.", "(not stated)", "see the paper", "not stated in the paper"]
IN_A_ROW += ['"not found"', "[None reported by the author.]", "see their post", "not said here"]
AS_PASSAGE = [*IN_A_ROW, "(none)", "nothing", "not found", "no passage available"]
AS_PASSAGE += ["not given in the post", "paywalled", "link only", "null", "offline"]
AS_PASSAGE += ["no excerpt", "No link given."]
AS_PASSAGE += ["no passage was given", "passage missing", "I have no passage", "no text provided"]
AS_PASSAGE += ["not supplied", "not included", "behind a paywall", "None was supplied."]
AS_PASSAGE += ["no original text was copied", "no quotes were pasted", "Link unavailable."]
AS_PASSAGE += ["not copied", "not pasted", "text was missing"]
NO_LINK = ["not provided", "no link available", "n.a."]
TOO_SHORT = ["Passage not given", "I do not have the passage", "The passage was not shared"]
TOO_SHORT += ["no transcript", "link broken", "not saved", "only the title is known"]
TOO_SHORT += ["from the owner's memory", "Lost", "We sell each new low in wheat every day"]
COUNTS = ["3 words are", "6 words are", "5 words are", "2 words are", "2 words are", "2 words are"]
COUNTS += ["5 words are", "4 words are", "1 word is", "9 words are"]
TRUE_PASSAGES = ["None of the 12 markets lost money.", "No, it does not work on corn."]
TRUE_PASSAGES += ["Not stated is the cost of rolling.", "See the paper trail of each trade."]
TRUE_PASSAGES += ["Not found in any of the 12 markets that we tested."]
TRUE_PASSAGES += ["None of the 9 markets lost money.", "No, it fails on oats."]
TRUE_PASSAGES += ["The text was not supplied by the exchange before 1990, so we used our own."]

pytestmark = pytest.mark.usefixtures("state")


@pytest.mark.parametrize(
    "phrase", [*LISTED, *ADDED, *NO_TEXT, *AS_PASSAGE, "?", "Not stated.", " No  Passage "]
)
def test_a_passage_that_gives_no_answer_is_no_passage(phrase: str) -> None:
    text = idea_source("x", SOURCE, passage=phrase, original=ROWS, ours=ROWS)
    for shown in (text, idea_card("x")):
        assert NO_PASSAGE in shown and WOULD_BE_COPY in shown
        assert "A passage is kept" not in shown
        assert f'"{" ".join(phrase.split())}"' not in shown


@pytest.mark.parametrize("phrase", ["not stated", "none"])
def test_a_stored_passage_and_link_stay_and_the_other_fields_count(phrase: str) -> None:
    link = "https://example.org/p"
    first = idea_source("x", SOURCE, link, QUOTE, original=ROWS, ours=ROWS)
    before = notes_path("cards").read_bytes()
    assert f'"{QUOTE}" ({SOURCE})' in first and f"Link: {link}" in first
    assert idea_source("x", link=phrase, passage=phrase) == first
    assert notes_path("cards").read_bytes() == before
    text = idea_source("x", link=phrase, passage=phrase, ours={"market": "corn"})
    assert f'"{QUOTE}" ({SOURCE})' in text and f"Link: {link}" in text
    assert "This is an adaptation: market differs." in text
    written = json.loads(notes_path("cards").read_bytes().splitlines()[-1])
    assert "passage" not in written and "link" not in written


@pytest.mark.parametrize("passage", ["The author gives n/a for small lots", *TRUE_PASSAGES])
def test_a_passage_that_only_holds_such_a_phrase_is_kept(passage: str) -> None:
    assert f'"{passage}" ({SOURCE})' in idea_source("x", SOURCE, passage=passage)
    card, words = idea_card("x"), len(passage.split())
    if words < 10:
        assert f'Only {words} words are kept as the passage: "{passage}".' in card
    else:
        assert f'A passage is kept: "{passage}"' in card


@pytest.mark.parametrize(("phrase", "words"), zip(TOO_SHORT, COUNTS, strict=True))
def test_a_few_words_are_kept_and_make_no_copy(phrase: str, words: str) -> None:
    text = idea_source("x", SOURCE, passage=phrase, original=ROWS, ours=ROWS)
    card = idea_card("x")
    assert f'"{phrase}" ({SOURCE})' in text
    begins, ends = f"Only {words} kept as the passage: ", "That is too little to check the idea"
    assert f'{begins}"{phrase}". {ends} against.' in card
    for shown in (text, card):
        assert TOO_SHORT_COPY in shown
        assert "A passage is kept" not in shown and "this is a copy" not in shown


def test_ten_words_are_a_passage() -> None:
    passage = "We sell each new low in wheat every single day."
    idea_source("x", SOURCE, passage=passage, original=ROWS, ours=ROWS)
    card = idea_card("x")
    assert f'A passage is kept: "{passage}"' in card and "this is a copy." in card


def test_the_card_shows_only_the_beginning_of_a_long_passage() -> None:
    passage = "".join(f"{number:04d} " for number in range(100)).strip() + "."
    idea_source("x", SOURCE, passage=passage)
    (line,) = [line for line in idea_card("x").split("\n") if line.startswith("A passage is kept")]
    shown = line.removeprefix('A passage is kept: "').removesuffix('"')
    assert len(passage) == 500 and len(shown) <= 80
    assert shown.endswith("...") and passage.startswith(shown[:-3]) and len(shown) > 70


@pytest.mark.parametrize("phrase", ["not stated", "N/A.", "no link", "none", *NO_LINK])
def test_two_papers_without_a_true_link_are_two_origins(phrase: str) -> None:
    idea_source("one", "C. Paper of wheat", phrase)
    assert "Link: " not in idea_source("two", "D. Post on corn", phrase)
    last = sources().split("\n")[-1]
    assert last == "2 ideas rest on 2 origins, so they are 2 pieces of support."
    marked = withdraw_source("C. Paper of wheat", "retracted").split("\n")
    assert marked[1:] == ["Marked: one."]
    assert "withdrawn" in idea_card("one")
    assert "withdrawn" not in idea_card("two")


def test_a_line_that_is_in_the_notes_already_is_read_by_the_same_rule() -> None:
    line = {"type": "source", "key": "x", "name": "x", "source": SOURCE, "at": "2026-12-01"}
    path = notes_path("cards")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**line, "passage": "not stated", "link": "n/a"}) + "\n")
    before = path.read_bytes()
    found = source_of("x")
    assert found is not None and found.origin == "name b. invented"
    assert NO_PASSAGE in idea_source("x") and "1 idea rests on 1 origin" in sources()
    assert path.read_bytes() == before
    assert NO_PASSAGE in idea_card("x")
    # The first look at a card adds the line of the card itself; the old line stays.
    assert path.read_bytes().startswith(before)


@pytest.mark.parametrize("phrase", [*ADDED, *IN_A_ROW])
def test_a_usual_phrase_in_a_row_on_both_sides_is_no_copy(phrase: str) -> None:
    both = {**ROWS, "costs": phrase}
    text = idea_source("x", SOURCE, passage=QUOTE, original=both, ours=both)
    assert "This cannot be called a copy: costs are not stated." in text


@pytest.mark.parametrize("costs", ["none", "(none)", "nothing"])
def test_costs_of_none_are_still_an_answer(costs: str) -> None:
    both = {**ROWS, "costs": costs}
    text = idea_source("x", SOURCE, passage=QUOTE, original=both, ours=both)
    assert "this is a copy." in text
