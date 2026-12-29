"""The page of a saved idea says of its source what the card says, and two papers stay two.

The page is read back through the terminal's own notebook routes. Every source here is made up.
"""

from __future__ import annotations

import json

import pytest
from alpha_terminal.engine.ledger import append_row
from alpha_terminal.ideas.card import idea_card
from alpha_terminal.ideas.origin import idea_source, sources, withdraw_source
from alpha_terminal.ideas.records import notes_path
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.story import idea_story
from alpha_terminal.launcher import build_app
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

R = {
    "market": "wheat",
    "dates": "1995-2005",
    "signal": "sell a new 20-day low",
    "costs": "none",
}
ELSEWHERE = {**R, "market": "corn", "dates": "2010-2020"}
SOURCE = "A. Invented"
QUOTE = "We sold each new 21-day low in tin and bought it back four days later."
ADAPTATION = "This is an adaptation: market and dates differ."
ROWS_COUNT = 'The card says "copy", but the rows differ, so the rows count.'
NO_PASSAGE = "No passage is kept, so this rests on memory and not on the text."
NOBODY = "No source and no passage are kept, so nobody can check this."
TWO_ORIGINS = "2 ideas rest on 2 origins"
# Each begins like a copy, or holds the word, and says that something is not the same.
CHANGED_COPIES = ["copy but exit on day 6", "copy with a wider stop", "a tweaked copy"]
CHANGED_COPIES += ["an adapted copy", "modified copy", "partial copy", "copy, long side only"]
CHANGED_COPIES += ["copy except the exit", "copy? no, an adaptation", "isn't copy", "a zzz copy"]
COPIES = ["copy", "A copy.", "An exact copy.", "faithful copy", "1:1 copy", "word-for-word copy"]
COPIES += ["copy of the paper", "a true copy of their post", '"An exact copy"']
UNCHANGED = ["the same", "identical", "Unchanged.", "no change", "no changes", "not changed"]
UNCHANGED += ["not adapted", "No adaptation"]

pytestmark = pytest.mark.usefixtures("state")


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def save(api: TerminalApi, name: str = "x") -> None:
    append_row(
        {"source": "setup_lab", "kind": "setup_lab", "market": "SPY|1d", "symbol": "SPY"}
        | {"costs": {"on": True, "pct": 0.1, "from": "default"}, "bar_count": 300}
        | {"bars_from": 1262304000, "bars_to": 1288137600, "options": {"seed": 0}}
    )
    save_idea(name, run=1, code="def rule(df): ...", api=api)


def blocks(api: TerminalApi, name: str = "x") -> list[dict]:
    (found,) = [page for page in api.get("/api/notebooks") if page["name"] == name]
    return api.get(f"/api/notebooks/{found['id']}")["blocks"]


def page(api: TerminalApi, name: str = "x") -> str:
    return "\n".join(block.get("text", "") for block in blocks(api, name))


# --- the page ------------------------------------------------------------------------------------


def test_the_page_says_of_the_source_what_the_card_says(api: TerminalApi) -> None:
    idea_card("x", claim="Wheat falls on", adapted="copy", api=api)
    idea_source("x", SOURCE, original=R, ours=ELSEWHERE, api=api)
    save(api)
    said, card = page(api), idea_card("x")
    lines = [f"Source: {SOURCE}", ADAPTATION, ROWS_COUNT, "Result: unknown.", NO_PASSAGE]
    assert "\n".join(lines) in said and "\n".join(lines) in card
    assert "this is a copy" not in said
    idea_source("x", passage=QUOTE, ours=R, api=api)
    said = page(api)
    assert "this is a copy." in said and f'A passage is kept: "{QUOTE}"' in said
    assert ADAPTATION not in said and NO_PASSAGE not in said


def test_a_source_that_is_given_after_the_save_comes_on_the_page(api: TerminalApi) -> None:
    save(api)
    before = page(api)
    assert "Source: " not in before
    text = idea_source("x", SOURCE, original=R, ours=ELSEWHERE, api=api)
    assert "Open Workspace, Notebook, x." in text
    said = page(api)
    for line in (f"Source: {SOURCE}", ADAPTATION, NO_PASSAGE):
        assert line in said


def test_the_page_of_an_idea_without_a_source_holds_the_card_alone(api: TerminalApi) -> None:
    save(api)
    bare = blocks(api)
    idea_source("other", SOURCE, api=api)
    save_idea("x", api=api)
    assert blocks(api) == bare
    assert "The idea" not in [block.get("text") for block in bare]
    idea_card("x", claim="Wheat falls on", api=api)
    texts = [block.get("text") for block in blocks(api)]
    assert texts[texts.index("The idea") + 1] == "Claim: Wheat falls on"


def test_the_story_says_it_once(api: TerminalApi) -> None:
    idea_card("x", claim="Wheat falls on", adapted="copy", api=api)
    idea_source("x", SOURCE, original=R, ours=ELSEWHERE, api=api)
    save(api)
    idea_story("x", api=api)
    (printed,) = (state_dir() / "stories").glob("*.html")
    for said in (printed.read_text(), page(api, "Story: x")):
        assert said.count("This is an adaptation") == 1
        assert said.count(f"Source: {SOURCE}") == 1


# --- a card that calls itself a copy --------------------------------------------------------------


def test_a_copy_without_a_source_says_that_nobody_can_check_it(api: TerminalApi) -> None:
    save(api)
    assert NOBODY not in idea_card("x", claim="Wheat falls on", api=api)
    assert NOBODY not in page(api)
    assert f"Copy or adaptation: copy\n{NOBODY}" in idea_card("x", adapted="copy", api=api)
    assert NOBODY in page(api)
    idea_source("x", SOURCE, api=api)
    assert NOBODY not in idea_card("x") and NOBODY not in page(api)


@pytest.mark.parametrize(
    ("adapted", "quoted"),
    [
        ("exact copy", "exact copy"),
        ("A copy.", "a copy"),
        ("An exact copy of the GLD rule", "an exact copy of the GLD rule"),
        ("Copy, other market", "copy, other market"),
    ],
)
def test_each_way_to_say_copy_is_set_beside_the_rows(adapted: str, quoted: str) -> None:
    idea_card("x", adapted=adapted)
    text = idea_source("x", SOURCE, original=R, ours={**R, "market": "corn"})
    assert f'The card says "{quoted}", but the rows differ, so the rows count.' in text


@pytest.mark.parametrize("adapted", ["copied the signal only", "adaptation", "not a copy"])
def test_other_words_are_not_taken_for_copy(adapted: str) -> None:
    idea_card("x", adapted=adapted)
    text = idea_source("x", SOURCE, original=R, ours={**R, "market": "corn"})
    assert "so the rows count." not in text


@pytest.mark.parametrize(
    "adapted",
    [
        "adaptation: a stop was added",
        "our own version, changed",
        "not a copy",
        "changed: we hold 9 days",
        *CHANGED_COPIES,
    ],
)
def test_equal_rows_do_not_make_a_copy_of_what_the_card_calls_changed(
    api: TerminalApi, adapted: str
) -> None:
    idea_source("x", SOURCE, passage=QUOTE, original=R, ours=R, api=api)
    card = idea_card("x", claim="Wheat falls on", adapted=adapted, api=api)
    save(api)
    idea_story("x", api=api)
    said = (
        "The four rows are the same as they were written, but the card says "
        f'"{adapted}", so this is an adaptation. ALPHA did not read the source.'
    )
    for shown in (card, idea_source("x"), page(api), page(api, "Story: x")):
        assert said in shown and "this is a copy" not in shown
        assert "so the rows count" not in shown
    (printed,) = (state_dir() / "stories").glob("*.html")
    assert "so this is an adaptation" in printed.read_text()
    assert "this is a copy" not in printed.read_text()


@pytest.mark.parametrize("adapted", [None, *COPIES, *UNCHANGED])
def test_equal_rows_are_a_copy_when_the_card_does_not_say_otherwise(adapted: str | None) -> None:
    idea_source("x", SOURCE, passage=QUOTE, original=R, ours=R)
    text = idea_card("x", claim="Wheat falls on", adapted=adapted)
    assert "By the four rows as they were written, this is a copy." in text
    for shown in (text, idea_source("x")):
        # "Copy or adaptation:" is the card's name for the field, so the verdict is cut out first.
        assert "adaptation" not in shown.partition("By the four rows")[2]


@pytest.mark.parametrize("adapted", ["no copy", "Not copy", "a long text on why we changed it"])
def test_a_no_before_copy_is_no_copy(adapted: str) -> None:
    idea_source("x", SOURCE, passage=QUOTE, original=R, ours=R)
    assert "so this is an adaptation." in idea_card("x", adapted=adapted)


@pytest.mark.parametrize("adapted", ["faithful copy", "1:1 copy"])
def test_one_word_before_copy_is_set_beside_the_rows(adapted: str) -> None:
    idea_card("x", adapted=adapted)
    text = idea_source("x", SOURCE, original=R, ours={**R, "market": "corn"})
    assert "This is an adaptation: market differs." in text
    assert f'The card says "{adapted}", but the rows differ, so the rows count.' in text


@pytest.mark.parametrize("adapted", UNCHANGED)
def test_a_word_for_no_change_is_set_beside_the_rows(adapted: str) -> None:
    idea_card("x", adapted=adapted)
    text = idea_source("x", SOURCE, original=R, ours={**R, "market": "corn"})
    quoted = adapted.casefold().rstrip(".")
    assert "This is an adaptation: market differs." in text
    assert f'The card says "{quoted}", but the rows differ, so the rows count.' in text


def test_a_copy_with_a_change_reads_as_before_when_the_rows_are_not_equal() -> None:
    idea_card("x", adapted="copy but exit on day 6")
    text = idea_source("x", SOURCE, passage=QUOTE, original=R, ours={**R, "market": "corn"})
    said = 'The card says "copy but exit on day 6", but the rows '
    assert "This is an adaptation: market differs." in text
    assert f"{said}differ, so the rows count." in text
    text = idea_source("x", ours={**R, "costs": "not stated"})
    assert "This cannot be called a copy: costs are not stated." in text
    assert f"{said}are not all stated, so the rows count." in text


def test_an_adaptation_with_a_row_not_stated_reads_as_before() -> None:
    idea_card("x", adapted="adaptation")
    text = idea_source("x", SOURCE, original={**R, "costs": "not stated"}, ours=R)
    assert "This cannot be called a copy: costs are not stated." in text
    assert "so this is an adaptation" not in text


def test_an_adaptation_without_a_passage_would_not_be_a_copy() -> None:
    idea_card("x", adapted="adaptation")
    text = idea_source("x", SOURCE, original=R, ours=R)
    assert "so this is an adaptation." in text and NO_PASSAGE in text
    assert "would be a copy" not in text


# --- two papers are two origins -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("one", "two"),
    [
        ("https://forum.example/t/9#post-3", "https://forum.example/t/9#post-8"),
        ("https://forum.example/t/9#3", "https://forum.example/t/9#8"),
        ("https://forum.example/t/9#msg3", "https://forum.example/t/9#msg8"),
        ("https://forum.example/t/9#comment_3", "https://forum.example/t/9"),
        ("https://forum.example/#/t/3", "https://forum.example/#/t/8"),
        ("https://forum.example/#!t/3", "https://forum.example/#!t/8"),
        ("https://vid.example/w?v=QqRr", "https://vid.example/w?v=qQrR"),
        ("https://vid.example/QqRr", "https://vid.example/qQrR"),
    ],
)
def test_two_posts_and_two_videos_are_two_origins(one: str, two: str) -> None:
    idea_source("one", SOURCE, one)
    idea_source("two", "B. Invented", two)
    assert TWO_ORIGINS in sources()
    assert withdraw_source(one, "deleted").split("\n")[1:] == ["Marked: one."]
    assert "withdrawn" in idea_card("one") and "withdrawn" not in idea_card("two")


@pytest.mark.parametrize("part", ["#top", "#page=4", "#post-about-3", "#posts"])
def test_a_place_on_a_page_names_no_other_page(part: str) -> None:
    idea_source("one", SOURCE, f"https://a.example/p/7{part}")
    idea_source("two", SOURCE, "https://www.A.example/p/7")
    assert "2 ideas rest on 1 origin," in sources()


def test_an_older_withdrawal_still_marks_its_idea_and_the_file_stays() -> None:
    def source(name: str, link: str, at: str) -> dict:
        return {"type": "source", "key": name, "name": name, "source": SOURCE, "link": link} | {
            "at": at
        }

    older = {"type": "withdrawn", "why": "deleted", "whole_link": True, "at": "2026-12-02"}
    lines = [
        source("video", "https://vid.example/w?v=QqRr", "2026-12-01"),
        source("post", "https://forum.example/t/9#post-3", "2026-12-01"),
        {**older, "origin": "link vid.example/w?v=qqrr"},
        {**older, "origin": "link forum.example/t/9"},
        source("later", "https://vid.example/w?v=qQrR", "2026-12-03"),
    ]
    path = notes_path("cards")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    before = path.read_bytes()
    said = "The source was withdrawn on 2026-12-02: deleted."
    assert idea_source("video").split("\n")[0] == said
    assert idea_source("post").split("\n")[0] == said
    assert "withdrawn" not in idea_source("later")
    assert "3 origins; 2 are withdrawn" in sources()
    assert path.read_bytes() == before
