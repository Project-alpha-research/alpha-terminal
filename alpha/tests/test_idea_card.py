"""The idea card: what is claimed and what would show it wrong, written before the test.

The cases call `idea_card` and `add_run` as the assistant's `run_python` does. Runs, statistics and
Notebook pages go through the app.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.ideas.card import add_run, cards, idea_card, runs_of
from alpha_terminal.ideas.records import append_note, notes_path, read_notes
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

NAME = "Gold in January"
SCRIPT = 'trades = [{"entry_i": 2, "exit_i": 5}]'
OPTIONAL = "The card is optional. Any test runs without it."
NO_PAGE = "This card has no page yet. To make one, save the idea under this name."
MAIN = {
    "claim": "Gold rises in January",
    "why": "Jewellers buy",
    "wrong_if": "no better than random dates",
    "hold": "20 days",
}
EXTRAS = {
    "rivals": "a weak dollar",
    "baseline": "buy and hold",
    "lookback": "one year",
    "decision": "at the close",
    "delay": "one night",
    "adapted": "copy",
    "checks_a_week": "1",
}
ASKED = {
    "wrong_if": "What would show it wrong?",
    "hold": "How long is it held?",
    "why": "Why should it work?",
    "rivals": "What else could cause the same result?",
}


@pytest.fixture
def client(f10) -> TestClient:
    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs):  # type: ignore[no-untyped-def]
            return f10()

    app = build_app()
    app.state.registry.register(Bars())
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def backtest(client: TestClient, script: str = SCRIPT) -> dict:
    body = {"provider": "lse", "symbol": "SPY", "timeframe": "1d", "script": script}
    return client.post("/api/backtest", json=body).json()


def ledger_rows(count: int) -> None:
    for _ in range(count):
        append_row({"source": "engine", "kind": "run", "market": "SPY|1d", "labels": []})


def questions(text: str) -> list[str]:
    return [question for question in ASKED.values() if question in text]


def lines_in_file() -> list[dict]:
    return read_notes("cards")[0]


def page_of(api: TerminalApi, name: str = NAME) -> dict:
    found = {page["name"]: page["id"] for page in api.get("/api/notebooks")}
    return api.get(f"/api/notebooks/{found[name]}")


def texts(page: dict) -> list[str]:
    return [block.get("text", "") for block in page["blocks"]]


# --- the card ------------------------------------------------------------------------------------


def test_a_card_shows_its_fields_and_is_one_line_with_only_what_was_given() -> None:
    text = idea_card(f" {NAME} ", claim="Gold rises\n in January", why="unknown")
    assert text.split("\n")[0] == NAME
    assert "Claim: Gold rises in January" in text
    assert "Why it should work: unknown" in text
    (row,) = lines_in_file()
    del row["n"], row["at"]
    assert row == {
        "type": "card",
        "name": NAME,
        "key": "gold in january",
        "claim": "Gold rises in January",
        "why": "unknown",
    }


def test_at_most_two_questions_in_the_order_of_need() -> None:
    text = idea_card(NAME)
    assert questions(text) == [ASKED["wrong_if"], ASKED["hold"]]
    assert text.index(ASKED["wrong_if"]) < text.index(ASKED["hold"])
    assert text.endswith(f"{OPTIONAL}\n{NO_PAGE}")
    text = idea_card(NAME, wrong_if="unknown")
    assert questions(text) == [ASKED["hold"], ASKED["why"]]


def test_unknown_is_an_answer_and_a_full_card_asks_nothing() -> None:
    text = idea_card(NAME, **{**MAIN, "why": "unknown", "hold": "unknown"})
    assert questions(text) == [ASKED["rivals"]]
    assert text.endswith(f"{OPTIONAL}\n{NO_PAGE}")
    text = idea_card(NAME, **EXTRAS)
    assert "?" not in text
    assert text.endswith(f"{OPTIONAL}\n{NO_PAGE}")
    assert all(value in text for value in EXTRAS.values())


def test_the_same_call_again_writes_nothing_and_small_differences_are_the_same_card() -> None:
    first = idea_card(NAME, **MAIN)
    before = notes_path("cards").read_bytes()
    assert idea_card(NAME, **MAIN) == first
    assert idea_card(" gold  in january ", claim=MAIN["claim"]) == first
    assert idea_card(NAME) == first
    assert notes_path("cards").read_bytes() == before


def test_a_changed_claim_keeps_the_first_wording_and_says_after_which_run() -> None:
    ledger_rows(14)
    when = datetime(2026, 12, 1, 9, tzinfo=UTC)
    first = {"type": "card", "name": NAME, "key": "gold in january", "claim": "Gold rises"}
    append_note("cards", {**first, "hold": "5 days"}, now=when)
    line = notes_path("cards").read_bytes()
    text = idea_card(NAME, hold="20 days")
    assert "How long to hold: 20 days (first wording, 2026-12-01: 5 days)" in text
    assert "was changed after" not in text  # no run was there yet
    add_run(NAME, 14, reason="the first look")
    text = idea_card(NAME, claim="Gold rises in January")
    assert "Claim: Gold rises in January (first wording, 2026-12-01: Gold rises)" in text
    assert "The claim was changed after run 14." in text
    assert text.count("was changed after") == 1
    assert notes_path("cards").read_bytes().startswith(line)


def test_a_card_needs_a_name() -> None:
    ledger_rows(1)
    assert idea_card("  ", claim="a") == "Nothing is written. Give the idea a name."
    assert add_run(" ", 1) == "Nothing is written. Give the idea a name."
    assert not notes_path("cards").exists()


def test_a_damaged_line_is_counted_and_the_other_cards_are_shown() -> None:
    idea_card(NAME, **MAIN)
    with notes_path("cards").open("ab") as fh:
        fh.write(b'{"type": "ca\n')
    said = "1 line of the notes cannot be read."
    assert said in idea_card(NAME)
    assert MAIN["claim"] in idea_card(NAME)
    assert said in cards()
    assert NAME in cards()
    # A line that is JSON but no card is as little use.
    with notes_path("cards").open("ab") as fh:
        fh.write(b'{"type": "run", "key": 3}\n')
    assert "2 lines of the notes cannot be read." in cards()


def test_every_text_stays_under_3000_characters(client: TestClient, api: TerminalApi) -> None:
    long = "word " * 400
    name = "name " * 300
    backtest(client)
    ledger_rows(9)
    save_idea(name, run=1, api=api)
    fields = {key: "old " + long for key in MAIN}
    idea_card(name, **fields, **dict.fromkeys(EXTRAS, long), api=api)
    for run in range(1, 11):
        assert len(add_run(name, run, reason=long, api=api)) < 3000
    text = idea_card(name, **dict.fromkeys(MAIN, long), api=TerminalApi("http://127.0.0.1:9"))
    assert "The page was not updated." in text
    assert "first wording" in text
    assert len(text) < 3000
    for number in range(60):
        idea_card(f"{number} {long}", claim=long)
    assert len(cards()) < 3000
    assert "older cards are not shown" in cards()


def test_cards_written_at_once_are_all_kept() -> None:
    def write(who: str) -> None:
        for number in range(10):
            idea_card(f"{who}{number}", claim="a")

    threads = [threading.Thread(target=write, args=(who,)) for who in "ab"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert {row["name"] for row in lines_in_file()} == {f"{w}{n}" for w in "ab" for n in range(10)}


# --- the runs of a card, and the list ------------------------------------------------------------


def test_a_run_keeps_its_last_reason() -> None:
    ledger_rows(3)
    idea_card(NAME, **MAIN)
    add_run(NAME, 2, reason="the first look")
    add_run(NAME, 1, reason="without costs")
    text = add_run(" gold in  january", 2, reason="longer hold")
    assert runs_of(NAME) == [(2, "longer hold"), (1, "without costs")]
    assert "Run 2: longer hold" in text
    assert "the first look" not in text
    before = notes_path("cards").read_bytes()
    add_run(NAME, 2, reason="longer hold")
    assert notes_path("cards").read_bytes() == before


def test_a_run_number_sent_as_text_is_that_run() -> None:
    ledger_rows(2)
    add_run(NAME, "2", reason="a")
    assert runs_of(NAME) == [(2, "a")]
    assert add_run(NAME, "two") == (
        "Nothing is written. run= takes the number of a run, such as 2."
    )


def test_a_run_that_is_not_in_the_ledger_is_one_sentence() -> None:
    assert add_run(NAME, 1) == "Nothing is written: there are no runs yet."
    ledger_rows(2)
    said = add_run(NAME, 14, reason="a")
    assert said == "Nothing is written: there is no run 14, and the newest run is 2."
    assert not notes_path("cards").exists()
    ledger_path().write_text("not json\n")
    assert "is damaged at line 1" in add_run(NAME, 1)


def test_a_run_without_a_card_waits_for_the_card() -> None:
    ledger_rows(1)
    said = add_run(NAME, 1, reason="the first look")
    assert said == f'Run 1 is written down for "{NAME}". That idea has no card yet.\n{OPTIONAL}'
    assert cards() == "No idea cards yet."
    assert runs_of(NAME) == [(1, "the first look")]
    assert "Run 1: the first look" in idea_card(NAME)


def test_the_cards_are_one_line_each_the_last_changed_first() -> None:
    assert cards() == "No idea cards yet."
    ledger_rows(2)
    idea_card(NAME, claim="x" * 80)
    idea_card("Oil")
    assert [line.split()[0] for line in cards().split("\n")] == ["Name", "Oil", "Gold"]
    add_run(NAME, 1)
    add_run(NAME, 2)
    head, gold, oil = cards().split("\n")
    today = lines_in_file()[0]["at"][:10]
    assert head.split() == ["Name", "Claim", "Runs", "Last", "change"]
    assert oil.split() == ["Oil", "0", today]
    assert gold.startswith(NAME)
    assert gold.split()[-3:] == ["x" * 57 + "...", "2", today]


def test_notes_that_cannot_be_written_are_a_sentence(state: Path) -> None:
    state.mkdir()
    (state / "ideas").write_text("a file in the way")
    assert "cannot be read" in idea_card(NAME)
    assert "cannot be read" in cards()


# --- no test looks at a card ---------------------------------------------------------------------


def test_a_backtest_is_the_same_with_and_without_a_card(client: TestClient, state: Path) -> None:
    def stats() -> dict:
        found = backtest(client)["stats"]
        # The count of tries on the market grows with each run, with or without a card.
        ledger_path().unlink()
        return found

    empty = stats()
    assert empty
    idea_card(NAME, **MAIN, **EXTRAS)
    assert stats() == empty
    notes_path("cards").write_bytes(b"\xff{not json")
    assert stats() == empty


def test_the_test_modules_do_not_load_the_card() -> None:
    code = (
        "import sys, pkgutil, importlib\n"
        "import alpha_terminal.engine.runner, alpha_terminal.sweep\n"
        "for name in ('engine', 'setup_lab', 'research'):\n"
        "    folder = importlib.import_module('alpha_terminal.' + name)\n"
        "    for found in pkgutil.iter_modules(folder.__path__, folder.__name__ + '.'):\n"
        "        importlib.import_module(found.name)\n"
        "print('alpha_terminal.setup_lab' in sys.modules)\n"
        "print('alpha_terminal.ideas.card' in sys.modules)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.stdout.split() == ["True", "False"], done.stderr


def test_card_calls_add_nothing_to_the_ledger(client: TestClient, api: TerminalApi) -> None:
    backtest(client)
    save_idea(NAME, run=1, api=api)
    before = ledger_path().read_bytes()
    idea_card(NAME, **MAIN, api=api)
    add_run(NAME, 1, reason="a", api=api)
    cards()
    runs_of(NAME)
    assert ledger_path().read_bytes() == before
    assert len(read_rows()) == 1


# --- the page of a saved idea --------------------------------------------------------------------


def test_only_a_card_without_a_saved_idea_says_how_to_get_a_page(api: TerminalApi) -> None:
    assert idea_card(NAME, claim="Gold rises", api=api).endswith(f"\n{NO_PAGE}")
    save_idea(NAME, api=api)
    assert NO_PAGE not in idea_card(NAME, claim="Gold falls", api=api)
    long = {key: "word " * 400 for key in (*MAIN, *EXTRAS)}
    text = idea_card("Another idea", **long, api=api)
    assert len(text) < 3000
    assert text.endswith(NO_PAGE)


def test_a_card_and_its_reasons_are_on_the_page_at_once(
    client: TestClient, api: TerminalApi
) -> None:
    backtest(client)
    backtest(client)
    backtest(client, SCRIPT + "  # another")
    save_idea(NAME, run=1, api=api)
    plain = texts(page_of(api))
    assert "The idea" not in plain
    text = idea_card(NAME.upper(), claim="Gold rises", hold="20 days", api=api)
    assert f"Open Workspace, Notebook, {NAME}." in text
    shown = texts(page_of(api))
    assert shown[:3] == [NAME, "The idea", "Claim: Gold rises\nHow long to hold: 20 days"]
    # Everything else is as it was.
    assert shown[:1] + shown[3:] == plain

    add_run(NAME, 1, reason="the first look", api=api)
    add_run(NAME, 3, reason="another script", api=api)
    idea_card(NAME, claim="Gold falls", api=api)
    shown = texts(page_of(api))
    today = lines_in_file()[0]["at"][:10]
    assert shown[2].split("\n") == [
        f"Claim: Gold falls (first wording, {today}: Gold rises)",
        "How long to hold: 20 days",
        "The claim was changed after run 3.",
        "Run 3: another script",  # not a run of this script, so it is not in the table
    ]
    table = next(text for text in shown if text.startswith("Run  ")).split("\n")
    assert table[0].endswith("Reason")
    assert [line.split()[0] for line in table[1:]] == ["2", "1"]
    assert table[2].endswith("the first look")
    # A new save of the idea keeps the card on its page.
    save_idea(NAME, run=1, api=api)
    assert texts(page_of(api)) == shown


def test_a_page_without_a_card_stays_as_it_was(client: TestClient, api: TerminalApi) -> None:
    backtest(client)
    save_idea(NAME, run=1, api=api)
    before = page_of(api)["blocks"]
    add_run(NAME, 1, reason="the first look", api=api)
    idea_card("Another idea", claim="a", api=api)
    save_idea(NAME, run=1, api=api)
    assert page_of(api)["blocks"] == before


def test_what_was_said_about_the_code_stays_on_the_page(
    client: TestClient, api: TerminalApi
) -> None:
    backtest(client)
    save_idea(NAME, run=1, code="something else", api=api)
    idea_card(NAME, claim="a", api=api)
    said = "The code you sent was not used: run 1 keeps its own script."
    assert texts(page_of(api)).count(said) == 1


def test_an_idea_saved_before_this_order_gets_its_card_too(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    backtest(client)
    save_idea(NAME, run=1, api=api)
    path = state / "saved-ideas.json"
    ideas = json.loads(path.read_text())
    del ideas[0]["about"]
    path.write_text(json.dumps(ideas))
    idea_card(NAME, claim="Gold rises", api=api)
    assert "Claim: Gold rises" in texts(page_of(api))


def test_a_setup_lab_page_holds_the_card_and_every_reason(api: TerminalApi) -> None:
    append_row(
        {"source": "setup_lab", "kind": "setup_lab", "market": "SPY|1d", "symbol": "SPY"}
        | {"costs": {"on": True, "pct": 0.1, "from": "default"}, "bar_count": 300}
        | {"bars_from": 1262304000, "bars_to": 1288137600, "options": {"seed": 0}}
    )
    save_idea(NAME, run=1, code="def rule(df): ...", api=api)
    idea_card(NAME, claim="Gold rises", api=api)
    add_run(NAME, 1, reason="the first look", api=api)
    assert texts(page_of(api))[1:3] == ["The idea", "Claim: Gold rises\nRun 1: the first look"]


def test_a_page_the_owner_changed_is_kept(client: TestClient, api: TerminalApi) -> None:
    backtest(client)
    save_idea(NAME, run=1, api=api)
    page = page_of(api)
    page["blocks"][0]["text"] = "my own words"
    api.put(f"/api/notebooks/{page['id']}", page)
    text = idea_card(NAME, claim="Gold rises", api=api)
    assert f"Open Workspace, Notebook, {NAME} (page 2)." in text
    assert texts(page_of(api))[0] == "my own words"
    assert "Claim: Gold rises" in texts(page_of(api, f"{NAME} (page 2)"))


def test_a_terminal_that_does_not_answer_leaves_the_card_stored(
    client: TestClient, api: TerminalApi
) -> None:
    backtest(client)
    save_idea(NAME, run=1, api=api)
    gone = TerminalApi("http://127.0.0.1:9")
    text = idea_card(NAME, claim="Gold rises", api=gone)
    assert "The page was not updated. ALPHA Terminal does not answer." in text
    assert "Claim: Gold rises" in text
    assert "The page was not updated." in add_run(NAME, 1, reason="a", api=gone)
    assert [row["type"] for row in lines_in_file()] == ["card", "run"]


def test_a_slow_terminal_is_not_called_one_that_does_not_answer(
    client: TestClient, api: TerminalApi
) -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    backtest(client)
    save_idea(NAME, run=1, api=api)
    late = httpx.Client(transport=httpx.MockTransport(slow), base_url="http://127.0.0.1")
    text = idea_card(NAME, claim="Gold rises", api=TerminalApi(client=late))
    assert "The page was not updated. The terminal is running but did not answer /api/" in text
    assert "does not answer" not in text


def test_a_saved_run_that_left_the_ledger_leaves_the_page(
    client: TestClient, api: TerminalApi
) -> None:
    backtest(client)
    save_idea(NAME, run=1, api=api)
    before = page_of(api)
    ledger_path().unlink()
    text = idea_card(NAME, claim="Gold rises", api=api)
    assert "The page was not updated. Run 1 is not in the run ledger." in text
    assert page_of(api) == before


def test_the_owner_finds_each_call_in_the_panel() -> None:
    prompts = {tool.call: tool.prompt for tool in load_tools()}
    for name in ("idea_card", "add_run", "cards"):
        # The rules do not name these functions, so the prompt has to.
        prompt = prompts[f"alpha_terminal.ideas.card:{name}"]
        assert f"{name} from alpha_terminal.ideas.card" in prompt
