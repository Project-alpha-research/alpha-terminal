"""The page of a saved idea says of its source what the card says, and two papers stay two.

The page is read back through the terminal's own notebook routes. Every source here is made up.
"""

from __future__ import annotations

import ast
import json
import re
from html import unescape
from pathlib import Path

import alpha_terminal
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
SAME_ROWS = (
    "The four rows are the same as they were written. A stop, a delay or a time to hold has no row "
    "of its own. ALPHA did not read the source, so it does not say whether this version copies it."
)
JUDGED = re.compile(r"\b(is|be) a copy\b", re.IGNORECASE)
NO_PASSAGE = "No passage is kept, so this rests on memory and not on the text."
NOBODY = "No source and no passage are kept, so nobody can check this."
TWO_ORIGINS = "2 ideas rest on 2 origins"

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
    lines = [f"Source: {SOURCE}", ADAPTATION, 'The card says: "copy".']
    lines += ["Result: unknown.", NO_PASSAGE]
    assert "\n".join(lines) in said and "\n".join(lines) in card
    idea_source("x", passage=QUOTE, ours=R, api=api)
    said = page(api)
    assert SAME_ROWS in said and f'Kept as the passage: "{QUOTE}"' in said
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


# --- the card's own words -------------------------------------------------------------------------


def test_a_copy_without_a_source_says_that_nobody_can_check_it(api: TerminalApi) -> None:
    save(api)
    assert NOBODY not in idea_card("x", claim="Wheat falls on", api=api)
    assert NOBODY not in page(api)
    assert f"Copy or adaptation: copy\n{NOBODY}" in idea_card("x", adapted="copy", api=api)
    assert NOBODY in page(api)
    idea_source("x", SOURCE, api=api)
    assert NOBODY not in idea_card("x") and NOBODY not in page(api)


@pytest.mark.parametrize(
    "adapted",
    [
        None,
        "copy",
        "An exact copy.",
        "No. Adaptation.",
        "copy but exit on day 6",
        "adaptation: a stop was added",
    ],
)
def test_equal_rows_are_stated_and_never_judged(api: TerminalApi, adapted: str | None) -> None:
    idea_source("x", SOURCE, passage=QUOTE, original=R, ours=R, api=api)
    card = idea_card("x", claim="Wheat falls on", adapted=adapted, api=api)
    save(api)
    idea_story("x", api=api)
    (printed,) = (state_dir() / "stories").glob("*.html")
    places = [
        card,
        idea_source("x"),
        page(api),
        page(api, "Story: x"),
        unescape(printed.read_text()),
    ]
    for shown in places:
        assert SAME_ROWS in shown and f'Kept as the passage: "{QUOTE}"' in shown
        assert not JUDGED.search(shown) and "This is an adaptation" not in shown
        assert shown.count("The card says: ") == (adapted is not None)
        assert adapted is None or shown.count(f'The card says: "{adapted}".') == 1


def test_the_words_of_the_card_stand_beside_rows_that_are_not_equal() -> None:
    idea_card("x", adapted="faithful copy")
    text = idea_source("x", SOURCE, original=R, ours={**R, "market": "corn"})
    quoted = 'The card says: "faithful copy".'
    assert f"This is an adaptation: market differs.\n{quoted}\n" in text
    text = idea_source("x", ours={**R, "costs": "not stated"})
    assert f"This cannot be called a copy: costs are not stated.\n{quoted}\n" in text


def test_long_words_of_the_card_are_cut_at_80_characters() -> None:
    idea_card("x", adapted="z" * 200)
    text = idea_source("x", SOURCE, original=R, ours=R)
    assert f'The card says: "{"z" * 77}...".' in text


def test_no_sentence_of_the_product_says_that_an_idea_is_a_copy() -> None:
    package = Path(alpha_terminal.__file__).parent
    texts = [
        (path.name, path.read_text())
        for kind in ("md", "toml", "html", "js", "json")
        for path in package.rglob(f"*.{kind}")
    ]
    for path in package.rglob("*.py"):
        nodes = list(ast.walk(ast.parse(path.read_text())))
        # A text that stands alone is a docstring, and the owner does not read it.
        alone = {id(node.value) for node in nodes if isinstance(node, ast.Expr)}
        texts += [
            (path.name, node.value)
            for node in nodes
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in alone
        ]
    assert len(texts) > 1000
    assert [(name, text) for name, text in texts if JUDGED.search(text)] == []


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


# --- another paper under the same idea ------------------------------------------------------------

A, A_LINK = "A. Fictive (2010)", "https://made.example/a?id=2"
B, B_LINK = "B. Fictive (2015)", "https://other.example/b"
KEPT = f'Kept as the passage: "{QUOTE}"'
NOT_STATED = "This cannot be called a copy: market, dates, signal and costs are not stated."
LINK_STAYS = (
    "The link, the passage and the rows of the source before stay. "
    "If this is another paper, give its link too."
)


def paper_a(api: TerminalApi, link: str | None) -> None:
    save(api)
    text = idea_source(
        "x", A, link, QUOTE, original=R, ours=R, result="repeated here", run=1, api=api
    )
    assert KEPT in text and SAME_ROWS in text and "You say that run 1 repeats it." in text


def shown_everywhere(api: TerminalApi) -> list[str]:
    idea_story("x", api=api)
    (printed,) = (state_dir() / "stories").glob("*.html")
    return [
        idea_card("x", api=api),
        idea_source("x"),
        page(api),
        page(api, "Story: x"),
        unescape(printed.read_text()),
    ]


@pytest.mark.parametrize("passage", ["n/a", None])
@pytest.mark.parametrize(("old_link", "new_link"), [(A_LINK, B_LINK), (None, None), (None, B_LINK)])
@pytest.mark.parametrize("withdrawn", [False, True])
def test_the_words_of_one_paper_never_stand_under_another(
    api: TerminalApi,
    old_link: str | None,
    new_link: str | None,
    passage: str | None,
    withdrawn: bool,
) -> None:
    paper_a(api, old_link)
    if withdrawn:
        withdraw_source(A, "retracted", api=api)
        assert "The source was withdrawn" in page(api)
    said = idea_source("x", B, new_link, passage, api=api)
    assert LINK_STAYS not in said
    for shown in shown_everywhere(api):
        for line in (f"Source: {B}", NO_PASSAGE, NOT_STATED, "Result: unknown."):
            assert line in shown
        for gone in (QUOTE, "The four rows are the same", "repeats it", "was withdrawn"):
            assert gone not in shown
    rows = [re.split(r"  +", line) for line in said.split("\n")]
    assert [row for row in rows if row[0] in R] == [
        [name, "not stated", text] for name, text in R.items()
    ]


def test_what_the_same_call_gives_counts_for_the_new_paper(api: TerminalApi) -> None:
    paper_a(api, A_LINK)
    oats = {**R, "market": "oats"}
    text = idea_source("x", B, B_LINK, "We sold oats in May.", original=oats)
    assert 'Kept as the passage: "We sold oats in May."' in text
    assert "This is an adaptation: market differs.\n" in text


def test_the_same_result_can_be_given_for_the_new_paper(api: TerminalApi) -> None:
    paper_a(api, A_LINK)
    idea_source("x", B, B_LINK, original=R, result="repeated here", run=1)
    assert "You say that run 1 repeats it." in idea_source("x")


def test_a_row_of_the_new_paper_does_not_bring_back_the_others(api: TerminalApi) -> None:
    paper_a(api, A_LINK)
    text = idea_source("x", B, B_LINK, original={"market": "oats"})
    said = "This is an adaptation: market differs. Dates, signal and costs are not stated."
    assert said in text


def test_a_first_link_beside_the_same_name_is_the_same_paper(api: TerminalApi) -> None:
    paper_a(api, None)
    text = idea_source("x", A, A_LINK)
    assert KEPT in text and SAME_ROWS in text and "You say that run 1 repeats it." in text
    assert LINK_STAYS not in text


def test_a_new_name_beside_the_old_link_keeps_all_and_asks_for_the_link(api: TerminalApi) -> None:
    paper_a(api, A_LINK)
    assert LINK_STAYS not in idea_source("x", A, passage=f"{QUOTE} Twice.")
    assert LINK_STAYS not in idea_source("x", "A. Fictive (2011)", A_LINK, QUOTE)
    text = idea_source("x", "A. Fictive (2012)")
    assert KEPT in text and SAME_ROWS in text and "You say that run 1 repeats it." in text
    assert text.count(LINK_STAYS) == 1


def test_the_second_of_two_equal_calls_writes_no_line(api: TerminalApi) -> None:
    paper_a(api, A_LINK)
    first = idea_source("x", B, B_LINK, "n/a", api=api)
    before = notes_path("cards").read_bytes()
    assert first.startswith(idea_source("x", B, B_LINK, "n/a", api=api))
    assert notes_path("cards").read_bytes() == before


def test_stored_lines_that_copied_the_result_of_the_paper_before_are_read_right() -> None:
    line = {"type": "source", "key": "x", "name": "x", "at": "2026-12-01"}
    result = {"asked": "repeated here", "result": "repeated here", "run": 7, "facts": "SPY"}
    result["reason"] = ""
    lines = [
        {**line, "source": A, "link": A_LINK, "passage": QUOTE, "original": R, "ours": R, **result},
        {**line, "source": B, "link": B_LINK, **result},
        {**line, "ours": {"market": "corn"}, **result, "result": "unknown", "reason": "Run 7 no."},
    ]
    path = notes_path("cards")
    path.parent.mkdir(parents=True, exist_ok=True)
    for many in (2, 3):
        path.write_text("".join(json.dumps(one) + "\n" for one in lines[:many]))
        before = path.read_bytes()
        text = idea_source("x")
        for said in (f"Source: {B}", NO_PASSAGE, NOT_STATED, "Result: unknown."):
            assert said in text.split("\n")
        assert path.read_bytes() == before
    # A result of its own counts, but no rows of the new paper are there to repeat.
    path.write_text("".join(json.dumps(one) + "\n" for one in [lines[0], {**lines[1], "run": 8}]))
    assert "Run 8 cannot repeat it: market, dates, signal and costs are not stated." in (
        idea_source("x")
    )
