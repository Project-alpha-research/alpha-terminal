"""The owner's yes and no to each picture is kept, and a changed rule is checked against it.

The market is flat and its volume carries the plan: 8 plus one bit for each condition that is met.
So a planted 15 meets all three conditions, 14, 13 and 11 miss exactly one, and 8 misses them all.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.setup_lab import answer_setup, confirm_setup
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import day
from fastapi.testclient import TestClient

START, DAY = 1577836800, 86400  # 2020-01-01
UP, LOW, GAP = "above the 200-day average", "3 lower closes in a row", "a gap down"
RULE = {
    UP: lambda d: d.volume.astype(int) & 1 > 0,
    LOW: lambda d: d.volume.astype(int) & 2 > 0,
    GAP: lambda d: d.volume.astype(int) & 4 > 0,
}
WITHOUT_UP = {LOW: RULE[LOW], GAP: RULE[GAP]}
# The page: 1 to 5 are the matches, newest first; 6, 7 and 8 miss UP, LOW and GAP; 9 to 12 are
# ordinary dates.
PLAN = dict.fromkeys([300, 400, 500, 600, 700], 15) | {800: 14, 900: 13, 1000: 11}
ALL = "1 2 3 4 yes, 5 no, 6 7 YES, 8 no, 9 yes, 10, 11 and 12 No"
FILE = "setup-answers.json"


@pytest.fixture(autouse=True)
def own_state(state: Path) -> Path:
    return state


@pytest.fixture
def ask():
    """Calls `confirm_setup` as the owner's assistant does, with pages in a temporary app."""
    api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))

    def call(rule=RULE, df=None, name="pullback", symbol="SPY", warmup=200) -> str:
        bars = market() if df is None else df
        return confirm_setup(rule, bars, symbol=symbol, name=name, warmup=warmup, api=api)

    return call


def market(count: int = 1500) -> pd.DataFrame:
    volume = pd.Series(8.0, index=range(count))
    volume.update(pd.Series(PLAN, dtype=float))
    flat = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}
    stamps = [START + DAY * i for i in range(count)]
    return pd.DataFrame({"ts": stamps}).assign(**flat, volume=volume)


def marks(state: Path, name: str = "pullback") -> dict[int, dict]:
    pages = json.loads((state / "setup-pages.json").read_text())
    return {mark["number"]: mark for mark in pages["SPY"][name]["marks"]}


def stored(state: Path, name: str = "pullback") -> dict:
    return json.loads((state / FILE).read_text())["SPY"][name]


def test_the_answers_are_stored_and_read_back(ask, state) -> None:
    ask()
    said = answer_setup("pullback", "9 YES, 1 yes 2 no", symbol="SPY")
    entry = stored(state)
    assert entry["conditions"] == [UP, LOW, GAP]
    assert pd.Timestamp(entry["time"]).tzinfo is not None
    page = marks(state)
    assert sorted(entry["answers"], key=lambda a: -a["ts"]) == sorted(
        [
            {k: page[n][k] for k in ("ts", "group", "missed")} | {"yes": yes}
            for n, yes in ((1, True), (2, False), (9, True))
        ],
        key=lambda a: -a["ts"],
    )
    assert "Matches with a yes: 1 of 2 answered." in said
    assert "Near misses with a yes: 0 of 0 answered." in said
    assert "Ordinary dates with a yes: 1 of 1 answered." in said
    assert "Without an answer: 3, 4, 5, 6, 7, 8, 10, 11, 12." in said
    assert said.endswith("Now ask for the numbers with setup_lab.")


def test_the_text_counts_each_group_and_names_what_was_missed(ask) -> None:
    ask()
    said = answer_setup("pullback", ALL, symbol="SPY")
    assert "Matches with a yes: 4 of 5 answered." in said
    assert "Near misses with a yes: 2 of 3 answered." in said
    assert f"1 near miss you want missed only '{UP}'." in said
    assert f"1 near miss you want missed only '{LOW}'." in said
    assert f"'{GAP}'" not in said
    assert "Ordinary dates with a yes: 1 of 4 answered." in said
    assert "Every chart has an answer." in said
    assert len(said) < 3000


def test_a_later_answer_replaces_the_earlier_one_and_says_so(ask, state) -> None:
    ask()
    answer_setup("pullback", "1 2 yes", symbol="SPY")
    said = answer_setup("pullback", "no: 2, 3", symbol="SPY")
    assert "Replaced the earlier answer to 2 (was yes)." in said
    assert "Matches with a yes: 1 of 3 answered." in said
    page = marks(state)
    given = {a["ts"]: a["yes"] for a in stored(state)["answers"]}
    assert given == {page[1]["ts"]: True, page[2]["ts"]: False, page[3]["ts"]: False}


@pytest.mark.parametrize(
    ("text", "sentence"),
    [
        ("1 yes 1 no", "Both yes and no for 1, so nothing was stored."),
        ("2 yes, 99 yes, 0 no", "Not on the page: 99, 0, so nothing was stored."),
        ("", 'There is no answer in the text: write for example "1 2 3 yes, 4 no".'),
        ("1 yes, 2", 'No yes or no for 2: write for example "1 2 3 yes, 4 no".'),
        ("1 yes no", 'A "no" has no number: write for example "1 2 3 yes, 4 no".'),
        ("1-3 yes", '"1-3" is not a number, yes or no: write for example "1 2 3 yes, 4 no".'),
    ],
)
def test_a_mistake_in_the_text_stores_nothing(ask, state, text, sentence) -> None:
    ask()
    assert answer_setup("pullback", text, symbol="SPY") == sentence
    assert not (state / FILE).exists()


def test_without_a_page_there_is_nothing_to_answer(ask) -> None:
    said = answer_setup("pullback", "1 yes", symbol="RIVER")
    assert said == 'No page of the setup "pullback" on RIVER is kept. Ask to see the setup first.'
    ask()
    ask(name="other")
    kept = 'The kept pages are: "other" on SPY, "pullback" on SPY. Ask to see the setup first.'
    for name, symbol in (("pullback", "RIVER"), ("third", "SPY")):
        said = answer_setup(name, "1 yes", symbol=symbol)
        assert said == f'No page of the setup "{name}" on {symbol} is kept. {kept}'


def test_a_changed_rule_is_checked_against_the_answers(ask, state) -> None:
    assert "earlier answer" not in ask()
    ninth = day(marks(state)[9]["ts"])
    answer_setup("pullback", ALL, symbol="SPY")
    before = (state / FILE).read_bytes()
    said = ask(WITHOUT_UP).splitlines()
    # Without UP the rule is True on 1 to 6. The owner said no to 5, and yes to 7 and 9.
    assert said[0] == "The new rule agrees with 9 of your 12 earlier answers."
    assert set(said[1:4]) == {
        f"{day(START + DAY * 900)}: you said yes; False there: '{LOW}'.",
        f"{day(START + DAY * 300)}: you said no; the rule still marks this day.",
        f"{ninth}: you said yes; False there: '{LOW}', '{GAP}'.",
    }
    assert said[1:4] == sorted(said[1:4], reverse=True)  # the newest first
    assert said[4].startswith("Marked bars: SPY")
    assert (state / FILE).read_bytes() == before
    # A setup with another name, or on another market, has answers of its own.
    assert "earlier answer" not in ask(name="other") + ask(symbol="QQQ")


def test_at_most_five_differences_are_listed(ask) -> None:
    ask()
    answer_setup("pullback", "no 1 2 3 4 5, yes 6 7 8 9 10 11 12", symbol="SPY")
    said = ask()
    assert said.startswith("The new rule agrees with 0 of your 12 earlier answers.\n12 answers")
    assert said.count("you said") == 5


def test_other_bars_in_the_data_do_not_move_the_answers(ask) -> None:
    ask()
    answer_setup("pullback", ALL, symbol="SPY")
    longer = market(1600)
    longer.loc[1500:, "volume"] = 15.0
    # The first bars are gone, so each answered bar has another position too.
    shifted = longer.iloc[30:].reset_index(drop=True)
    first, *_ = ask(WITHOUT_UP).split("Marked bars:")
    assert ask(WITHOUT_UP, longer).split("Marked bars:")[0] == first
    assert ask(WITHOUT_UP, shifted, warmup=170).split("Marked bars:")[0] == first


def test_a_bar_that_left_the_data_is_counted(ask) -> None:
    ask()
    answer_setup("pullback", ALL, symbol="SPY")
    said = ask(WITHOUT_UP, market().drop(index=[700]).reset_index(drop=True)).splitlines()
    assert said[0] == "The new rule agrees with 8 of your 12 earlier answers."
    assert said[1] == "1 answered bar is no longer in the data."


def test_two_threads_keep_the_answers_of_both_setups(ask, state) -> None:
    names = ("pullback", "other")
    for name in names:
        ask(name=name)
    for _ in range(20):
        (state / FILE).unlink(missing_ok=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda name: answer_setup(name, "1 yes", symbol="SPY"), names))
        assert [len(stored(state, name)["answers"]) for name in names] == [1, 1]


@pytest.mark.parametrize("damage", ["{", "[]", '{"SPY": {"pullback": {"answers": 3}}}'])
def test_a_damaged_file_is_named_and_left_alone(ask, state, damage) -> None:
    ask()
    path = state / FILE
    path.write_text(damage)
    said = answer_setup("pullback", "1 yes", symbol="SPY")
    assert said == (
        f"{path} is damaged, so it was left as it is: move the file aside, then try again."
    )
    again = ask()
    assert again.startswith("The rule was not checked against your earlier answers. ")
    assert said in again
    assert "5 separate matches" in again
    assert path.read_text() == damage


def test_a_damaged_file_of_marks_is_named(ask, state) -> None:
    ask()
    (state / "setup-pages.json").write_text("{")
    assert "setup-pages.json is damaged" in answer_setup("pullback", "1 yes", symbol="SPY")
    assert not (state / FILE).exists()


def test_neither_call_adds_a_row_to_the_ledger(ask) -> None:
    before = len(read_rows())
    ask()
    answer_setup("pullback", ALL, symbol="SPY")
    ask(WITHOUT_UP)
    assert len(read_rows()) == before


def test_many_long_conditions_still_fit_in_one_answer(ask) -> None:
    def ahead(d):
        return RULE[UP](d) & (d.close.shift(-1) > 0)

    long = {f"condition {i} {'with a long name ' * 12}".strip(): ahead for i in range(12)}
    ask()
    answer_setup("pullback", "no 1 2 3 4 5, yes 6 7 8 9 10 11 12", symbol="SPY")
    df = market()
    df.attrs["note"] = "A note about the bars that were dropped, as long as such a note is. " * 5
    said = ask(long, df)
    assert said.startswith("The new rule agrees with ")
    assert said.count("you said") == 5
    assert "left out here" in said
    assert len(said) < 3000
