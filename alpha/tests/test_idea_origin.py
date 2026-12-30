"""Where an idea came from: the source beside the owner's version, and one origin counted once.

The cases call the functions as the assistant's `run_python` does. Every source here is made up.
"""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import append_row, ledger_path
from alpha_terminal.ideas.card import idea_card
from alpha_terminal.ideas.origin import idea_source, sources, withdraw_source
from alpha_terminal.ideas.records import append_note, notes_path, read_notes
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

NAME = "Gold in January"
SOURCE = "Author, Title, 2019"
LINK = "https://example.org/p"
THERE = {
    "market": "gold futures",
    "dates": "1980 to 2015",
    "signal": "buy on the last day of December",
    "costs": "none",
}
HERE = {
    "market": "GLD",
    "dates": "2016 to today",
    "signal": "buy at the open of the first day of January",
    "costs": "0.10% a side",
}
NO_PASSAGE = "No passage is kept, so this rests on memory and not on the text."
SAME_ROWS = "The four rows are the same as they were written."

pytestmark = pytest.mark.usefixtures("state")


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def ledger_rows(count: int) -> None:
    for _ in range(count):
        append_row(
            {"source": "setup_lab", "kind": "setup_lab", "market": "SPY|1d", "symbol": "SPY"}
            | {"costs": {"on": True, "pct": 0.1, "from": "default"}, "bar_count": 300}
            | {"bars_from": 1262304000, "bars_to": 1288137600, "options": {"seed": 0}}
        )


def notes() -> list[dict]:
    return read_notes("cards")[0]


def withdrawn(why: str) -> str:
    return f"The source was withdrawn on {notes()[-1]['at'][:10]}: {why}."


def pages(api: TerminalApi) -> dict[str, dict]:
    listed = api.get("/api/notebooks")
    return {page["name"]: api.get(f"/api/notebooks/{page['id']}") for page in listed}


def all_text(page: dict) -> str:
    return "\n".join(block.get("text", "") for block in page["blocks"])


# --- side by side --------------------------------------------------------------------------------


def test_the_example_is_an_adaptation_with_four_differences() -> None:
    text = idea_source(NAME, SOURCE, LINK, "Gold went up.", original=THERE, ours=HERE)
    lines = text.split("\n")
    assert lines[0] == NAME
    assert 'Kept as the passage: "Gold went up."' in lines
    table = lines.index("        original                         ours")
    assert lines[table + 1].split("  ")[0] == "market"
    assert [line.split()[0] for line in lines[table + 1 : table + 5]] == list(THERE)
    assert [line for line in lines if line.startswith("Different ")] == [
        "Different market: gold futures there, GLD here.",
        "Different dates: 1980 to 2015 there, 2016 to today here.",
        "Different signal: buy on the last day of December there, "
        "buy at the open of the first day of January here.",
        "Different costs: none there, 0.10% a side here.",
    ]
    assert "This is an adaptation: market, dates, signal and costs differ." in lines
    assert "Result: unknown." in lines


def test_case_and_spaces_make_no_difference_between_rows() -> None:
    ours = {row: f" {text.upper()}  " for row, text in THERE.items()}
    text = idea_source(NAME, SOURCE, original=THERE, ours=ours)
    assert SAME_ROWS in text
    assert "Different" not in text


@pytest.mark.parametrize(
    ("there", "here", "differs"),
    [
        ("the 1M chart", "the 1m chart", True),
        ("1 M", "1 m", True),
        ("high of the 1-M chart", "high of the 1-m chart", True),
        ("1-D", "1-d", False),
        ("1M, then 1m", "1m, then 1M", True),
        ("the 1M chart", "The 1M Chart", False),
        ("1D", "1d", False),
        ("Sugar Futures", "sugar futures", False),
        ("a 10 MA cross", "a 10 ma cross", False),
        ("hold 1 Month", "hold 1 month", False),
    ],
)
def test_a_month_and_a_minute_are_not_the_same(there: str, here: str, differs: bool) -> None:
    original, ours = {**THERE, "signal": there}, {**THERE, "signal": here}
    text = idea_source(NAME, SOURCE, original=original, ours=ours)
    assert ("This is an adaptation: signal differs." in text) == differs
    assert (SAME_ROWS in text) != differs


NO_ANSWER = ["not stated", "Not stated.", "unknown", "not known", "not given", "none stated"]
NO_ANSWER += ["none given", "not said", "not mentioned", "Unclear.", "unsure", "n/a", "N/A.", "na"]
NO_ANSWER += ["TBD", "?", "-", "..."]


@pytest.mark.parametrize("blank", [None, "", *NO_ANSWER])
def test_a_row_that_is_not_stated_is_never_called_the_same(blank: str | None) -> None:
    for original, ours in (
        (THERE, {**THERE, "costs": blank}),
        ({**THERE, "costs": blank}, THERE),
        ({**THERE, "costs": blank}, {**THERE, "costs": blank}),
    ):
        text = idea_source(f"{NAME} {len(notes())}", SOURCE, original=original, ours=ours)
        assert "This cannot be called a copy: costs are not stated." in text
        assert SAME_ROWS not in text
    nothing = idea_source("Bare", SOURCE)
    assert "a copy: market, dates, signal and costs are not stated." in nothing


@pytest.mark.parametrize("phrase", NO_ANSWER)
def test_a_phrase_without_an_answer_is_shown_as_not_stated(phrase: str) -> None:
    for row, verb in (("costs", "are"), ("market", "is")):
        both = {**THERE, row: phrase}
        text = idea_source(row, SOURCE, passage="Gold went up.", original=both, ours=both)
        assert f"This cannot be called a copy: {row} {verb} not stated." in text
        (shown,) = [line for line in text.split("\n") if line.startswith(f"{row} ")]
        assert shown.split(maxsplit=1)[1].split("  ")[0] == "not stated"
        assert shown.endswith("  not stated")


@pytest.mark.parametrize(
    "costs", ["none", "0", "0.1% a side", "The author gives n/a for small lots"]
)
def test_equal_stated_rows_are_the_same_only_as_they_were_written(costs: str) -> None:
    both = {**THERE, "costs": costs}
    text = idea_source(NAME, SOURCE, original=both, ours=both)
    assert SAME_ROWS in text and SAME_ROWS in idea_card(NAME)
    text = idea_source(NAME, ours={"signal": "buy in May"})
    assert "This is an adaptation: signal differs." in text and SAME_ROWS not in text


def test_no_change_of_a_row_leads_to_the_word_copy() -> None:
    ledger_rows(1)
    changes = [some for size in range(1, 5) for some in combinations(THERE, size)]
    assert len(changes) == 15
    for rows in changes:
        ours = {**THERE, **{row: HERE[row] for row in rows}}
        name = " ".join(rows)
        text = idea_source(name, SOURCE, original=THERE, ours=ours, result="repeated here", run=1)
        assert "copy" not in text.casefold(), rows
        assert "This is an adaptation: " in text
        assert text.count("Different ") == len(rows)
        assert "copy" not in idea_card(name).casefold(), rows


def test_the_rows_win_over_the_word_on_the_card() -> None:
    idea_card(NAME, adapted="Copy")
    said = 'The card says: "Copy".'
    text = idea_source(NAME, SOURCE, original=THERE, ours={**THERE, "market": "GLD"})
    assert "This is an adaptation: market differs." in text
    assert said in text and said in idea_card(NAME)


def test_a_difference_and_a_missing_row_are_both_said() -> None:
    ours = {**THERE, "market": "GLD", "costs": None}
    text = idea_source(NAME, SOURCE, original=THERE, ours=ours)
    assert "This is an adaptation: market differs. Costs are not stated." in text


def test_an_unknown_row_names_the_four_and_writes_nothing() -> None:
    said = idea_source(NAME, SOURCE, ours={"venue": "x"})
    assert said == (
        'Nothing is written: "venue" is not a row of ours. '
        "The rows are market, dates, signal and costs."
    )
    assert "market, dates, signal and costs" in idea_source(NAME, SOURCE, original="gold")
    assert idea_source(" ", SOURCE) == "Nothing is written. Give the idea a name."
    assert "Name the source" in idea_source(NAME, link=LINK)
    assert "reported, repeated here, changed or unknown" in idea_source(NAME, SOURCE, result="yes")
    assert not notes_path("cards").exists()


def test_the_newest_value_counts_and_the_first_stays_in_the_file() -> None:
    idea_source(NAME, SOURCE, LINK, original=THERE, ours={**THERE, "costs": 0})
    first = notes_path("cards").read_bytes()
    assert b'"costs": "0"' in first
    text = idea_source(NAME.upper(), ours={"costs": "none"})
    assert SAME_ROWS in text  # the other rows were kept
    assert SOURCE in text
    after = notes_path("cards").read_bytes()
    assert after.startswith(first)
    assert idea_source(NAME) == idea_source(NAME, SOURCE, ours={"costs": "none"})
    assert notes_path("cards").read_bytes() == after


# --- the result and the passage ------------------------------------------------------------------


def test_a_reported_result_is_theirs() -> None:
    text = idea_source(NAME, SOURCE, result="reported")
    assert "Result: reported. " in text
    assert "Their figure, not ours." in text
    assert "Their figure, not ours." in idea_card(NAME)


def test_repeated_here_needs_a_run_and_the_same_rows() -> None:
    ledger_rows(2)
    same = {"original": THERE, "ours": THERE, "result": "repeated here"}
    text = idea_source("No run", SOURCE, **same)
    assert notes()[-1]["result"] == "unknown"
    assert "Result: unknown. No run is given: add run= with its number in the ledger." in text
    text = idea_source("Neither", SOURCE, result="repeated here")
    assert "ledger. The four rows are not all stated and the same either." in text
    text = idea_source("Bad run", SOURCE, **same, run=99)
    assert notes()[-1]["result"] == "unknown"
    assert "Result: unknown. There is no run 99 in the ledger." in text
    text = idea_source(
        "Adapted",
        SOURCE,
        **{**same, "ours": {**HERE, "signal": THERE["signal"], "costs": THERE["costs"]}},
        run=2,
    )
    assert notes()[-1]["result"] == "unknown"
    assert (
        "Result: unknown. Run 2 shows it in our version, which differs in market and dates." in text
    )
    text = idea_source("Same", SOURCE, **same, run=2)
    assert notes()[-1]["result"] == "repeated here"
    assert "Result: repeated here. You say that run 2 repeats it. Run 2 was: SPY, " in text


def test_a_result_names_the_market_the_days_and_the_cost_of_its_run() -> None:
    append_row(
        {"source": "setup_lab", "kind": "setup_lab", "market": "TEST|1d", "symbol": "TEST"}
        | {"costs": {"on": True, "pct": 0.1, "from": "default"}}
        | {"bars_from": 1262304000, "bars_to": 1288137600}
    )
    was = (
        "Run 1 was: TEST, 2010-01-01 to 2010-10-27, commission 0.10% a side. "
        "Check these against your four rows; ALPHA does not compare them."
    )
    repeated = f"Result: repeated here. You say that run 1 repeats it. {was}"
    rows = {"original": THERE, "ours": THERE}
    assert repeated in idea_source(NAME, SOURCE, **rows, result="repeated here", run=1)
    changed = f"Result: changed. Run 1 tested it here, with another result. {was}"
    assert changed in idea_source("Other", SOURCE, **rows, result="changed", run=1)
    ledger_path().unlink()
    assert repeated in idea_source(NAME)
    assert repeated in idea_card(NAME)
    assert changed in idea_source("Other")


def test_a_run_that_lacks_a_fact_says_so() -> None:
    append_row({"source": "look", "kind": "look", "market": "TEST|1d", "bars_from": None})
    text = idea_source(NAME, SOURCE, result="changed", run=1)
    assert "Run 1 was: TEST, days not on record, commission not on record." in text


def test_an_older_note_without_the_facts_shows_none() -> None:
    note = {"type": "source", "key": NAME.casefold(), "name": NAME, "source": SOURCE, "run": 1}
    append_note("cards", {**note, "asked": "repeated here", "result": "repeated here"})
    assert idea_source(NAME).endswith("Result: repeated here. You say that run 1 repeats it.")


def test_a_wrong_run_number_leaves_the_stored_run() -> None:
    ledger_rows(1)
    rows = {"original": THERE, "ours": THERE}
    first = idea_source(NAME, SOURCE, **rows, result="repeated here", run=1)
    before = notes_path("cards").read_bytes()
    said = "There is no run 99 in the ledger, so run 1 stays."
    assert idea_source(NAME, run=99) == f"{first}\n{said}"
    assert idea_source(NAME, result="changed", run=99) == f"{first}\n{said}"
    assert notes_path("cards").read_bytes() == before
    assert idea_source(NAME) == first
    text = idea_source(NAME, passage="Gold went up.", run=99)  # the rest of the call still counts
    assert "Gold went up." in text and said in text
    assert notes()[-1]["run"] == 1


def test_a_result_follows_a_later_change_of_the_rows() -> None:
    ledger_rows(1)
    idea_source(NAME, SOURCE, original=THERE, ours=THERE, result="repeated here", run=1)
    text = idea_source(NAME, ours={"market": "GLD"})
    assert notes()[-1]["result"] == "unknown"
    assert "Run 1 shows it in our version, which differs in market." in text
    text = idea_source(NAME, ours={"market": "not stated"})
    assert "Result: unknown. Run 1 cannot repeat it: market is not stated." in text


def test_a_changed_result_needs_a_run() -> None:
    ledger_rows(1)
    assert "Result: unknown. No run is given" in idea_source(NAME, SOURCE, result="changed")
    text = idea_source(NAME, result="changed", run=1)
    assert "Result: changed. Run 1 tested it here, with another result." in text
    text = idea_source(NAME, result="reported")
    assert "Run 1" not in text


def test_a_run_without_a_word_says_what_is_missing() -> None:
    ledger_rows(1)
    text = idea_source(NAME, SOURCE, run=1)
    assert 'Result: unknown. Say what run 1 showed: "repeated here" or "changed".' in text


def test_the_passage_is_kept_at_1000_and_shown_at_300() -> None:
    assert NO_PASSAGE in idea_source(NAME, SOURCE)
    assert NO_PASSAGE in idea_card(NAME)
    text = idea_source(NAME, passage="x" * 5000)
    assert notes()[-1]["passage"] == "x" * 1000
    assert f'Kept as the passage: "{"x" * 297}..."' in text
    assert NO_PASSAGE not in text
    card = idea_card(NAME)
    assert f'Kept as the passage: "{"x" * 77}..."' in card
    assert "x" * 78 not in card


# --- one origin ----------------------------------------------------------------------------------


def test_links_that_differ_only_in_form_are_one_origin() -> None:
    assert sources() == "No sources yet."
    idea_source("One", SOURCE, "https://www.example.org/p/?utm_source=a", result="reported")
    assert sources().split("\n")[-1] == ("1 idea rests on 1 origin, so it is one piece of support.")
    idea_source("Two", "Another name", "http://example.org/p")
    idea_source("Three", SOURCE, "HTTPS://Example.org/p#part")
    lines = sources().split("\n")
    assert len(lines) == 3
    assert "One, Two, Three" in lines[1]
    assert lines[1].endswith("reported, unknown")
    assert lines[2] == "3 ideas rest on 1 origin, so they are one piece of support."
    idea_source("Four", SOURCE)  # no link, so its name is its origin
    idea_source("Five", SOURCE.upper())
    lines = sources().split("\n")
    assert len(lines) == 4
    assert lines[-1] == "5 ideas rest on 2 origins, so they are 2 pieces of support."


def test_two_papers_on_one_site_are_two_origins() -> None:
    page = "https://papers.example.org/abstract.cfm?id="
    idea_source("One", SOURCE, f"{page}1111")
    idea_source("Two", "Another, Paper, 2020", f"{page}2222")
    assert sources().split("\n")[-1].startswith("2 ideas rest on 2 origins")
    assert withdraw_source(f"{page}2222", "deleted").split("\n")[1:] == ["Marked: Two."]
    assert "withdrawn" not in idea_source("One")


@pytest.mark.parametrize(
    ("one", "two", "origins"),
    [
        ("/p?utm_source=a&id=1", "/p?id=1", 1),
        ("/p?fbclid=a&gclid=b&mc_cid=c&mc_eid=d&UTM_Medium=e", "/p", 1),
        ("/p?a=1&b=2", "/p?b=2&a=1", 1),
        ("/p/?id=1#part", "/p?id=1", 1),
        ("/p?id=Ab", "/p?id=aB", 2),  # capitals tell two videos apart
        ("/p?1111", "/p?2222", 2),  # some sites give the paper without a name for the number
        ("/p?id=1", "/p", 2),
    ],
)
def test_the_part_of_a_link_that_names_the_page_counts(one: str, two: str, origins: int) -> None:
    idea_source("One", SOURCE, f"https://www.example.org{one}")
    idea_source("Two", SOURCE, f"http://example.org{two}")
    assert f"2 ideas rest on {origins} origin" in sources()


def test_a_link_that_is_no_address_is_still_kept() -> None:
    assert "Link: https://[x" in idea_source("One", SOURCE, "https://[x")
    assert "Marked: One." in withdraw_source("https://[x", "deleted")
    assert "Link: http://http://[x" in idea_source("Two", SOURCE, "http://http://[x")
    assert sources().split("\n")[-1].startswith("2 ideas rest on 2 origins")


# --- a withdrawn source --------------------------------------------------------------------------


def test_withdrawing_marks_every_card_on_the_origin_and_no_other() -> None:
    for name in ("One", "Two", "Three"):
        idea_card(name, claim="a")
        idea_source(name, SOURCE, LINK)
    idea_source("Other", "Somebody, a post, 2020", "https://example.org/q")
    other, plain = idea_card("Other"), idea_card("One")
    text = withdraw_source("http://www.example.org/p/", "retracted by its author.")
    line = withdrawn("retracted by its author")
    assert text.split("\n")[:2] == [line, "Marked: One, Two, Three."]
    assert idea_card("One") == f"{line}\n{plain}"
    for name in ("Two", "Three"):
        assert idea_card(name).split("\n")[0] == line
        assert idea_source(name).split("\n")[0] == line
    assert idea_card("Other") == other
    before = notes_path("cards").read_bytes()
    withdraw_source(SOURCE, "retracted by its author")
    assert notes_path("cards").read_bytes() == before


def test_the_list_leaves_a_withdrawn_origin_out_of_the_support() -> None:
    idea_source("One", SOURCE, LINK, result="reported")
    idea_source("Two", SOURCE, LINK)
    idea_source("Three", "Somebody, a post, 2020", "https://example.org/q")
    withdraw_source(LINK, "retracted by its author")
    head, *rows, last = sources().split("\n")
    assert head.split() == ["Name", "Link", "Ideas", "Result"]
    today = datetime.now(UTC).date().isoformat()
    (marked,) = [row for row in rows if "One, Two" in row]
    assert marked.endswith(f"  withdrawn {today}: retracted by its author")
    assert last == "3 ideas rest on 2 origins; 1 is withdrawn, so 1 piece of support is left."
    withdraw_source("https://example.org/q", "deleted")
    assert sources().endswith("; 2 are withdrawn, so no support is left.")


def test_a_withdrawal_that_names_no_single_origin_writes_nothing() -> None:
    idea_source("One", SOURCE, LINK)
    idea_source("Two", SOURCE, "https://example.org/q")
    before = notes_path("cards").read_bytes()
    assert "2 origins have this name" in withdraw_source(SOURCE, "deleted")
    assert "No card rests on this source" in withdraw_source("nobody", "deleted")
    assert "Say why" in withdraw_source(LINK, " ")
    assert notes_path("cards").read_bytes() == before


def test_a_card_without_a_link_can_be_withdrawn_beside_one_with_a_link() -> None:
    idea_source("One", SOURCE, LINK)
    idea_source("Two", SOURCE)
    lines = withdraw_source(SOURCE, "deleted").split("\n")
    line = withdrawn("deleted")
    assert lines == [
        line,
        "Marked: Two.",
        "Not marked: One. The source has the same name there, and a link: "
        "withdraw it by that link too.",
    ]
    assert idea_source("Two").split("\n")[0] == line
    assert "withdrawn" not in idea_source("One")
    assert withdraw_source(LINK, "deleted").split("\n")[1:] == ["Marked: One."]
    assert "withdrawn" in idea_source("One")
    assert "Not marked" not in withdraw_source(SOURCE, "deleted")


def test_an_address_given_as_the_name_is_withdrawn_with_the_same_link() -> None:
    idea_source("One", SOURCE, LINK)
    idea_source("Two", LINK)  # the address stands in the name, so only that text can mark it
    assert "Marked: One, Two." in withdraw_source(LINK, "deleted")
    for name in ("One", "Two"):
        assert idea_source(name).split("\n")[0] == withdrawn("deleted")


def test_a_link_added_later_keeps_the_day_of_the_withdrawal() -> None:
    idea_source("One", SOURCE)
    note = {"type": "withdrawn", "origin": f"name {SOURCE.casefold()}", "why": "deleted"}
    append_note("cards", note, now=datetime(2020, 3, 1, tzinfo=UTC))
    line = "The source was withdrawn on 2020-03-01: deleted."
    assert idea_source("One").split("\n")[0] == line
    assert idea_source("One", link=LINK).split("\n")[0] == line
    assert idea_card("One").split("\n")[0] == line


def test_a_link_added_later_does_not_lose_the_withdrawal() -> None:
    idea_source("One", SOURCE)
    withdraw_source(SOURCE, "deleted")
    line = withdrawn("deleted")
    assert idea_source("One", link=LINK).split("\n")[0] == line
    # Another paper on the same card is another origin.
    assert "withdrawn" not in idea_source("One", "Somebody else, 2021", "https://example.org/r")


def test_a_withdrawal_saved_before_the_query_counted_still_marks_its_cards() -> None:
    page = "https://papers.example.org/abstract.cfm"
    idea_source("One", SOURCE, f"{page}?id=1111")
    idea_source("Other", SOURCE, "https://example.org/q?id=1111")
    note = {"type": "withdrawn", "origin": "link papers.example.org/abstract.cfm", "why": "deleted"}
    append_note("cards", note, now=datetime(2020, 3, 1, tzinfo=UTC))
    line = "The source was withdrawn on 2020-03-01: deleted."
    assert idea_source("One").split("\n")[0] == line
    assert idea_card("One").split("\n")[0] == line
    assert "withdrawn" not in idea_source("Other")
    # A card that joins the paper later has the mark; another paper or the bare page has not.
    assert idea_source("Two", SOURCE, f"{page}?id=1111").split("\n")[0] == line
    assert "withdrawn" not in idea_source("Three", SOURCE, f"{page}?id=2222")
    assert "withdrawn" not in idea_source("Four", SOURCE, page)


def test_a_new_withdrawal_of_a_page_does_not_spread_to_its_papers() -> None:
    idea_source("Paper", "Another, Paper, 2020", f"{LINK}?id=1")
    idea_source("Page", SOURCE, LINK)
    assert "Marked: Page." in withdraw_source(LINK, "deleted")
    assert "withdrawn" not in idea_source("Paper")
    # The same for a mark that is carried to a link.
    idea_source("Named", "By name, 2021")
    idea_source("Q paper", "Another, Paper, 2020", "https://example.org/q?id=1")
    withdraw_source("By name, 2021", "deleted")
    assert "withdrawn" in idea_source("Named", link="https://example.org/q")
    assert "withdrawn" not in idea_source("Q paper")


def test_the_saved_page_shows_the_withdrawal_and_an_edited_page_stays(api: TerminalApi) -> None:
    ledger_rows(1)
    save_idea("One", run=1, code="def rule(df): ...", api=api)
    save_idea("Two", run=1, code="def rule(df): ...", api=api)
    idea_card("One", claim="a", api=api)
    for name in ("One", "Two"):  # the second has a source and no card
        idea_source(name, SOURCE, LINK, api=api)
    edited = pages(api)["Two"]
    edited["blocks"][0]["text"] = "my own words"
    api.put(f"/api/notebooks/{edited['id']}", edited)
    edited = pages(api)["Two"]
    text = withdraw_source(LINK, "retracted", api=api)
    line = withdrawn("retracted")
    assert "Open Workspace, Notebook, Two (page 2)." in text
    found = pages(api)
    assert f"{line}\nClaim: a" in all_text(found["One"])
    assert line in all_text(found["Two (page 2)"])
    assert found["Two"] == edited
    # A card that joins the origin later gets the line on its page too.
    save_idea("Three", run=1, code="def rule(df): ...", api=api)
    idea_source("Three", SOURCE, LINK, api=api)
    assert line in all_text(pages(api)["Three"])


# --- what stays as it was ------------------------------------------------------------------------


def test_a_card_without_a_source_prints_what_it_printed() -> None:
    idea_source("Other", SOURCE, LINK)
    assert idea_card(NAME, claim="Gold rises", adapted="copy") == (
        f"{NAME}\nClaim: Gold rises\nCopy or adaptation: copy\n"
        "No source and no passage are kept, so nobody can check this.\n"
        "What would show it wrong?\nHow long is it held?\n"
        "The card is optional. Any test runs without it.\n"
        "This card has no page yet. To make one, save the idea under this name."
    )


def test_a_source_call_adds_nothing_to_the_ledger() -> None:
    ledger_rows(1)
    before = ledger_path().read_bytes()
    idea_source(NAME, SOURCE, LINK, original=THERE, ours=THERE, result="repeated here", run=1)
    withdraw_source(LINK, "deleted")
    sources()
    assert ledger_path().read_bytes() == before


def test_every_text_stays_under_3000_characters() -> None:
    long = "word " * 400
    rows = dict.fromkeys(THERE, long)
    name = "name " * 300
    ledger_rows(9)
    fields = ("claim", "why", "wrong_if", "hold", "rivals", "baseline", "lookback", "decision")
    idea_card(name, **dict.fromkeys(fields, long), delay=long, checks_a_week=long, adapted="copy")
    idea_card(name, **dict.fromkeys(fields, "new " + long))
    ours = dict.fromkeys(THERE, "new " + long)
    text = idea_source(name, long, long, long, original=rows, ours=ours, result="changed", run=9)
    assert len(text) < 3000
    for number in range(60):
        idea_source(f"{number} {long}", long, LINK if number % 2 else f"{LINK}{number}")
    assert len(withdraw_source(LINK, long)) < 3000
    withdraw_source(long, long)
    assert len(sources()) < 3000
    assert sources().split("\n")[-1].startswith("61 ideas rest on ")
    assert "older origins are not shown" in sources()
    assert len(idea_card(name)) < 3000


def test_damaged_and_unwritable_notes_are_a_sentence(state: Path) -> None:
    idea_source(NAME, SOURCE)
    with notes_path("cards").open("ab") as fh:
        fh.write(b'{"type": "source", "key": 3}\n')
        fh.write(b'{"type": "source", "key": "a", "link": 3, "at": "2026-12-01"}\n')
    said = "2 lines of the notes cannot be read."
    assert said in idea_source(NAME)
    assert said in sources()
    assert idea_card(NAME).count(said) == 1
    ledger_rows(1)
    ledger_path().write_text("not json\n")
    assert "is damaged at line 1" in idea_source(NAME, result="changed", run=1)
    notes_path("cards").unlink()
    notes_path("cards").mkdir()
    for text in (idea_source(NAME, SOURCE), withdraw_source(LINK, "a"), sources()):
        assert "cannot be read" in text


def test_the_owner_finds_each_call_in_the_panel() -> None:
    prompts = {tool.call: tool.prompt for tool in load_tools()}
    for name in ("idea_source", "withdraw_source", "sources"):
        prompt = prompts[f"alpha_terminal.ideas.origin:{name}"]
        assert f"{name} from alpha_terminal.ideas.origin" in prompt
