"""Saving an idea: one call gives it the owner's name, a stored entry and its own Notebook page.

Every case drives `save_idea` as the assistant's `run_python` does, after real runs through the app,
and reads the page back through the terminal's own notebook routes.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.ideas.saved import save_idea, saved_idea, saved_ideas
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.write import write_reports
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

DAY = 86400
SCRIPT = 'trades = [{"entry_i": 2, "exit_i": 5}]'
NAME = "Turn of the month on SPY"


class Bars:
    """The `lse` provider, with a different price path for each market."""

    name = "lse"

    def __init__(self, first: pd.DataFrame) -> None:
        self.first = first

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
        if symbol == "SPY":
            return self.first.copy()
        # Every price falls by 3 a bar, so the same script loses money here.
        prices = self.first[["open", "high", "low", "close"]].sub(4.0 * self.first.index, axis=0)
        return self.first.assign(**prices)


@pytest.fixture
def client(f10) -> TestClient:
    app = build_app()
    app.state.registry.register(Bars(f10()))
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def backtest(client: TestClient, symbol: str = "SPY", script: str = SCRIPT) -> int:
    """One run through the app; its number in the ledger."""
    body = {"provider": "lse", "symbol": symbol, "timeframe": "1d", "script": script}
    client.post("/api/backtest", json=body)
    return read_rows()[-1]["run_index"]


def stored(state: Path) -> list[dict]:
    path = state / "saved-ideas.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def pages(api: TerminalApi) -> dict[str, dict]:
    """Every page of the Notebook by its name, whole."""
    return {p["name"]: api.get(f"/api/notebooks/{p['id']}") for p in api.get("/api/notebooks")}


def texts(page: dict) -> list[str]:
    return [block.get("text", "") for block in page["blocks"]]


def block_starting(page: dict, start: str) -> str:
    return next(text for text in texts(page) if text.startswith(start))


# --- an engine run -------------------------------------------------------------------------------


def test_an_engine_run_is_stored_under_the_owners_name_with_its_own_page(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    run = backtest(client)
    said = save_idea(NAME, run=run, why="Month ends look strong.", api=api)
    assert said == (
        f'Saved "{NAME}" from run {run}. Open Workspace, Notebook, Turn of the month on SPY.'
    )
    (idea,) = stored(state)
    assert idea["id"]
    assert (idea["name"], idea["why"], idea["run"]) == (NAME, "Month ends look strong.", run)
    assert (idea["kind"], idea["symbol"], idea["timeframe"]) == ("run", "SPY", "1d")
    assert idea["idea"] == "script-" + read_rows()[0]["script_hash"][:8]
    assert idea["code"] == SCRIPT
    assert datetime.fromisoformat(idea["saved_at"]).utcoffset() == timedelta(0)
    page = pages(api)[NAME]
    assert page["folder"] == "ALPHA reports"
    assert texts(page)[:2] == [NAME, f"Saved run: run {run}, Backtest, SPY 1d."]
    assert "Why: Month ends look strong." in texts(page)


def test_the_page_keeps_the_saved_runs_figures_after_later_runs_and_a_scan(
    client: TestClient, api: TerminalApi
) -> None:
    first = backtest(client)
    again = backtest(client)
    other = backtest(client, "QQQ")
    save_idea(NAME, run=first, api=api)
    before = pages(api)[NAME]
    write_reports(api)
    found = pages(api)
    assert len(found) == 2  # the scan's own page of the script is a second page
    assert found[NAME] == before
    shown = texts(before)
    assert not [text for text in shown if text.startswith("Last run")]
    assert "Lost money after costs." not in shown  # QQQ lost, SPY did not
    assert f"All readings of run {first}" in shown
    assert "Runs of this script on this market: 2 (0 with an error)." in shown
    numbers = [line.split()[0] for line in block_starting(before, "Run  ").split("\n")[1:]]
    assert numbers == [str(again), str(first)]
    # The other run did lose, so the page would differ if it showed the newest run.
    save_idea("The loser", run=other, api=api)
    assert "Lost money after costs." in texts(pages(api)["The loser"])


def test_a_monte_carlo_run_is_saved_as_an_engine_run(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    body = {"provider": "lse", "symbol": "SPY", "timeframe": "1d", "script": SCRIPT, "runs": 20}
    assert client.post("/api/backtest/montecarlo", json=body).status_code == 200
    assert save_idea(NAME, run=1, api=api).startswith(f'Saved "{NAME}" from run 1. Open ')
    assert (stored(state)[0]["kind"], stored(state)[0]["code"]) == ("montecarlo", SCRIPT)
    assert texts(pages(api)[NAME])[1] == "Saved run: run 1, Monte Carlo, SPY 1d."


def test_a_run_that_ended_with_an_error_is_saved_and_says_so(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    run = backtest(client, script="raise ValueError('no')")
    said = save_idea(NAME, run=run, api=api)
    sentence = f"Run {run} ended with an error, so it has no figures."
    assert sentence in said
    assert stored(state)[0]["code"] == "raise ValueError('no')"
    shown = texts(pages(api)[NAME])
    assert shown[1:3] == [f"Saved run: run {run}, Backtest, SPY 1d.", sentence]
    assert not [text for text in shown if text.startswith("Split reading")]


def test_an_old_run_without_its_script_needs_code(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    run = backtest(client)
    shutil.rmtree(state / "scripts")
    asked = save_idea(NAME, run=run, api=api)
    assert asked == (
        f"The script of run {run} is not in the run store. Send code= with the text of the script, "
        "so that the idea can be run again."
    )
    assert stored(state) == []
    said = save_idea(NAME, run=run, code=SCRIPT, api=api)
    assert not_compared(run) in said
    assert stored(state)[0]["code"] == SCRIPT
    assert texts(pages(api)[NAME]).count(not_compared(run)) == 1


def test_code_sent_for_a_run_that_keeps_its_script_is_not_used_and_that_is_said(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    run = backtest(client)
    said = save_idea(NAME, run=run, code="something else", api=api)
    assert f"The code you sent was not used: run {run} keeps its own script." in said
    assert stored(state)[0]["code"] == SCRIPT


# --- a Setup Lab run -----------------------------------------------------------------------------

RULE = "def rule(df):\n    return df.close > df.close.rolling(3).mean()"
# True on few days, so that each horizon has too few matches and a note that says so.
CHEAT = "def rule(df):\n    return (df.close.shift(-1) > df.close) & (df.index % 60 == 8)"


# How a page names a horizon, for each way the printed note does.
BARS_IN_WORDS = {
    "h=1: ": "After 1 bar: ",
    "h=3: ": "After 3 bars: ",
    "h=5: ": "After 5 bars: ",
    "h=10: ": "After 10 bars: ",
    "h=20: ": "After 20 bars: ",
}


def on_the_page(note: str) -> str:
    """A printed note in the words that a page must show for it."""
    for printed, words in BARS_IN_WORDS.items():
        if note.startswith(printed):
            return words + note.removeprefix(printed)
    if note.startswith("1 match too recent for h="):
        return note.replace("match too", "match is too").replace("h=", "") + " bars"
    if note.startswith("Share of the days"):
        note = re.sub(r"h=1 (?=\d+%)", "held 1 bar ", note)
        return re.sub(r"h=(\d+) (?=\d+%)", r"held \1 bars ", note)
    return note


def not_compared(run: int) -> str:
    return (
        "The rule text was sent when the idea was saved. "
        f"It was not compared with the rule that run {run} tested."
    )


def study(code: str = RULE, **options):  # type: ignore[no-untyped-def]
    """One Setup Lab run on 300 seeded daily bars from 2010-01-01."""
    names: dict = {}
    exec(code, names)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, 300)))
    opened = np.r_[close[0], close[:-1]]
    bars = pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(300) * DAY,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
        }
    )
    bars.attrs["note"] = "Dropped 1 unfinished bar."
    return setup_lab(bars, names["rule"], symbol="SPY", warmup=3, **options)


def test_a_setup_lab_run_without_its_rule_stores_nothing(api: TerminalApi, state: Path) -> None:
    study()
    asked = (
        "This run came from Setup Lab. Send code= with the text of the rule, "
        "so that the idea can be run again."
    )
    assert save_idea(NAME, run=1, api=api) == asked
    assert save_idea(NAME, run=1, code="  \n", api=api) == asked
    assert stored(state) == []
    assert pages(api) == {}


def test_a_setup_lab_run_gets_a_page_from_its_ledger_row(api: TerminalApi, state: Path) -> None:
    result = study()
    said = save_idea(NAME, run=1, code=RULE, api=api)
    assert said == (
        f'Saved "{NAME}" from run 1. {not_compared(1)} Open Workspace, Notebook, {NAME}.'
    )
    (idea,) = stored(state)
    assert idea["code"] == RULE
    assert idea["idea"] == "setup-" + hashlib.sha256(RULE.encode()).hexdigest()[:8]
    assert (idea["kind"], idea["symbol"], idea["timeframe"]) == ("setup_lab", "SPY", "1d")
    page = pages(api)[NAME]
    shown = texts(page)
    assert shown[:2] == [NAME, "Saved run: run 1, Setup Lab, SPY 1d."]
    assert RULE in shown
    assert shown.count(not_compared(1)) == 1
    assert (
        "Setup Lab: SPY daily bars 2010-01-01 to 2010-10-27 (300 bars). "
        "UTC days; stock lists hold survivors only." in shown
    )
    assert "Entry: next bar's open. Costs: 0.10% a side (default)." in shown
    counted = f"{result.data['match_days']} bars met the rule, in {result.data['match_runs']} "
    assert counted + "separate runs of days" in block_starting(page, "Matches:")
    notes = result.data["notes"]
    for horizon in ("h=3: ", "h=5: ", "h=10: ", "h=20: "):
        assert [note for note in notes if note.startswith(horizon)]
    for note in ("Dropped 1 unfinished bar.", *notes):
        assert on_the_page(note) in shown
    assert not [text for text in shown if re.search(r"\b[hn]=\d", text)]
    table = block_starting(page, "Bars held").split("\n")
    assert [line.split()[0] for line in table[1:]] == ["1", "3", "5", "10", "20"]
    assert "Random dates" in table[0]
    five = result.data["horizons"][5]
    assert f"{five['random_mean'] * 100:+.2f}%" in table[3]
    parts = block_starting(page, "Split reading").split("\n")
    assert f"{five['recent']['mean'] * 100:+.2f}%" in parts[3]


def test_a_rule_that_reads_the_next_bar_shows_the_look_ahead_sentences_first(
    api: TerminalApi,
) -> None:
    result = study(CHEAT)
    save_idea(NAME, run=1, code=CHEAT, api=api)
    shown = texts(pages(api)[NAME])
    found = [note for note in result.data["notes"] if note.startswith("Look-ahead suspected")]
    others = [note for note in result.data["notes"] if note not in found]
    assert found
    assert others
    first = shown.index(found[0])
    assert shown[first : first + len(found)] == found
    for horizon in BARS_IN_WORDS:
        assert [note for note in others if note.startswith(horizon)]
    assert all(shown.index(on_the_page(note)) > first for note in others)
    assert read_rows()[0]["labels"] == ["lookahead-suspected"]


def test_a_horizon_with_no_match_and_a_free_run_are_said_on_the_page(api: TerminalApi) -> None:
    never = "def rule(df):\n    return df.close < 0"
    study(never, commission_pct=0, horizons=(1,))
    save_idea(NAME, run=1, code=never, api=api)
    page = pages(api)[NAME]
    assert block_starting(page, "Bars held").split("\n")[1].split()[:3] == ["1", "0", "none"]
    assert "Entry: next bar's open. Costs: 0.00% a side (as sent), not after costs." in texts(page)


def test_an_old_setup_lab_row_says_to_run_it_again(api: TerminalApi) -> None:
    study()
    row = read_rows()[0]
    del row["readings"]
    ledger_path().unlink()
    append_row(row)
    save_idea(NAME, run=1, code=RULE, api=api)
    page = pages(api)[NAME]
    assert "Run it again to see its table." in block_starting(page, "This run")
    assert not [text for text in texts(page) if text.startswith("Bars held")]


def test_two_saved_setups_have_two_pages(api: TerminalApi, client: TestClient) -> None:
    study()
    save_idea("One", run=1, code=RULE, api=api)
    (first,) = api.get("/api/notebooks")
    before = client.get(f"/api/notebooks/{first['id']}").content
    save_idea("Two", run=1, code=RULE, api=api)
    assert sorted(pages(api)) == ["One", "Two"]
    assert client.get(f"/api/notebooks/{first['id']}").content == before


# --- the same name again, and pages the owner changed --------------------------------------------


def test_the_same_name_again_updates_the_idea_and_its_page(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    first, second = backtest(client), backtest(client, "QQQ")
    save_idea(NAME, run=first, why="A reason.", api=api)
    (before,) = stored(state)
    said = save_idea(f" {NAME} ", run=second, api=api)
    assert said == (
        f'"{NAME}" was saved before; it now holds run {second}. Open Workspace, Notebook, {NAME}.'
    )
    (after,) = stored(state)
    assert after["id"] == before["id"]
    assert (after["run"], after["symbol"], after["why"]) == (second, "QQQ", "A reason.")
    (page,) = pages(api).values()
    assert texts(page)[1] == f"Saved run: run {second}, Backtest, QQQ 1d."


@pytest.mark.parametrize("deleted", [False, True])
def test_a_page_the_owner_changed_stays_and_a_new_page_is_made(
    client: TestClient, api: TerminalApi, state: Path, deleted: bool
) -> None:
    run = backtest(client)
    save_idea(NAME, run=run, api=api)
    page = pages(api)[NAME]
    url = f"/api/notebooks/{page['id']}"
    if deleted:
        client.delete(url)
    else:
        page["blocks"][0]["text"] = "my own words"
        api.put(url, page)
    left = client.get(url).content
    # The same run again: the content would not change, and the page must still be there to open.
    said = save_idea(NAME, run=run, api=api)
    assert said.endswith(f"Open Workspace, Notebook, {NAME} (page 2).")
    assert client.get(url).content == left
    assert texts(pages(api)[f"{NAME} (page 2)"])[0] == NAME
    assert len(stored(state)) == 1


def test_a_name_in_other_capitals_is_the_same_idea(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    first, second = backtest(client), backtest(client, "QQQ")
    save_idea("Stone trend", run=first, api=api)
    said = save_idea("stone trend", run=second, api=api)
    assert said.startswith(f'"Stone trend" was saved before; it now holds run {second}.')
    (idea,) = stored(state)
    assert (idea["name"], idea["run"]) == ("Stone trend", second)
    assert list(pages(api)) == ["Stone trend"]


def test_the_exact_name_goes_before_one_in_other_capitals(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    first, second = backtest(client), backtest(client, "QQQ")
    save_idea("Stone", run=first, api=api)
    # An older file may hold two names that differ only in capitals.
    path = state / "saved-ideas.json"
    (idea,) = stored(state)
    path.write_text(json.dumps([idea, {**idea, "id": "saved-2", "name": "STONE"}]))
    save_idea("Stone", run=second, api=api)
    assert [(one["name"], one["run"]) for one in stored(state)] == [
        ("Stone", second),
        ("STONE", first),
    ]
    assert saved_idea("Stone")["run"] == second


def test_a_run_number_sent_as_text_is_that_run(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    for _ in range(5):
        backtest(client)
    assert save_idea("X", run="5", api=api).startswith('Saved "X" from run 5.')
    assert stored(state)[0]["run"] == 5
    assert save_idea("Y", run="five", api=api) == (
        "Nothing is saved. run= takes the number of a run, such as 2."
    )


def test_a_long_name_is_cut_in_the_list(client: TestClient, api: TerminalApi) -> None:
    save_idea("n" * 41, run=backtest(client), api=api)
    assert f"\n{'n' * 37}...  SPY 1d" in saved_ideas()


# --- nothing to save, and things that go wrong ---------------------------------------------------


def test_an_unknown_run_names_the_newest_one(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    assert save_idea(NAME, run=1, api=api) == (
        "Nothing is saved. There are no runs yet. Test the idea first."
    )
    run = backtest(client)
    assert save_idea(NAME, run=99, api=api) == (
        f"Nothing is saved. There is no run 99. The newest run is {run}."
    )
    assert stored(state) == []


def test_another_kind_of_run_is_named_and_not_saved(api: TerminalApi, state: Path) -> None:
    append_row({"source": "setup_lab", "kind": "panel", "market": "PANEL:stock|1d", "labels": []})
    assert save_idea(NAME, run=1, code=RULE, api=api) == (
        "Nothing is saved. Run 1 is of the kind panel. The runs that can be saved are backtests, "
        "Monte Carlo runs, walk-forward runs and Setup Lab runs."
    )
    assert stored(state) == []


def test_an_idea_needs_a_name(client: TestClient, api: TerminalApi, state: Path) -> None:
    run = backtest(client)
    assert save_idea("  ", run=run, api=api) == "Nothing is saved. Give the idea a name."
    assert stored(state) == []


def test_a_terminal_that_does_not_answer_still_leaves_the_idea_saved(
    client: TestClient, state: Path
) -> None:
    run = backtest(client)
    said = save_idea(NAME, run=run, api=TerminalApi("http://127.0.0.1:9"))
    assert said.startswith(f'Saved "{NAME}" from run {run}. ')
    assert "The idea is saved, but its Notebook page could not be written: " in said
    assert "does not answer" in said
    assert stored(state)[0]["name"] == NAME


def test_a_damaged_file_is_a_sentence_and_stays_as_it_is(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    run = backtest(client)
    path = state / "saved-ideas.json"
    for text in ("{not json", "{}"):
        path.write_text(text)
        assert "saved-ideas.json cannot be used" in save_idea(NAME, run=run, api=api)
        assert "saved-ideas.json cannot be used" in saved_ideas()
        assert path.read_text() == text
    path.unlink()
    ledger_path().write_text("not json\n")
    assert "is damaged at line 1" in save_idea(NAME, run=run, api=api)
    assert stored(state) == []


def test_ideas_saved_at_once_are_all_stored(
    client: TestClient, api: TerminalApi, state: Path
) -> None:
    run = backtest(client)
    said: list[str] = []
    # Eight, not two: two threads often miss each other, and a lost lock would go unseen.
    names = [f"Idea {number}" for number in range(1, 9)]
    together = threading.Barrier(len(names))

    def save(name: str) -> None:
        together.wait(timeout=60)
        said.append(save_idea(name, run=run, api=api))

    threads = [threading.Thread(target=save, args=(name,)) for name in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(said) == len(names)
    assert sorted(idea["name"] for idea in stored(state)) == names
    assert sorted(pages(api)) == names


def test_the_saved_ideas_are_a_printable_table(client: TestClient, api: TerminalApi) -> None:
    assert saved_ideas() == "No saved ideas yet."
    run = backtest(client)
    study()
    save_idea("One", run=run, api=api)
    save_idea("Two", run=run + 1, code=RULE, api=api)
    head, one, two = (line.split() for line in saved_ideas().split("\n"))
    assert head == ["Name", "Market", "Kind", "Run", "Saved"]
    assert one[:-1] == ["One", "SPY", "1d", "Backtest", str(run)]
    assert two[:-1] == ["Two", "SPY", "1d", "Setup", "Lab", str(run + 1)]
    assert datetime.strptime(one[-1], "%Y-%m-%d")


def test_many_saved_ideas_keep_the_newest_and_count_the_rest(state: Path) -> None:
    first = datetime(2024, 1, 1)
    ideas = [
        {
            "id": f"saved-{number}",
            "name": f"Idea {number:03}",
            "why": "",
            "run": number + 1,
            "kind": "run",
            "symbol": "SPY",
            "timeframe": "1d",
            "saved_at": (first + timedelta(days=number)).isoformat(),
        }
        for number in range(200)
    ]
    # The first idea was saved again last, so it is the newest.
    ideas[0]["saved_at"] = (first + timedelta(days=200)).isoformat()
    state.mkdir(exist_ok=True)
    (state / "saved-ideas.json").write_text(json.dumps(ideas))

    text = saved_ideas()

    assert len(text) < 3000
    _, *rows, last = text.split("\n")
    names = [row[:8] for row in rows]
    hidden = 200 - len(rows)
    assert 0 < hidden < 200
    # The order of the file stays: the idea saved again first, then the newest of the others.
    assert names == ["Idea 000", *(f"Idea {number:03}" for number in range(hidden + 1, 200))]
    assert last == f"{hidden} older saved ideas are not shown."
