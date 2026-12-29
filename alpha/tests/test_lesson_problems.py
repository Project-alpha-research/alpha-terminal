"""`lessons()` shows the known problem of a run below each lesson that rests on it."""

from __future__ import annotations

from pathlib import Path

import pytest
from alpha_terminal.engine.ledger import append_row, ledger_path
from alpha_terminal.ideas.memory import lessons, note_lesson
from alpha_terminal.ideas.records import notes_path

AHEAD = "Look-ahead suspected in this run: the figures may use future prices."
OUTSIDE = "Some fills of this run lie outside their bar: nobody could trade them."


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


def run(*labels: str) -> int:
    row = {"kind": "run", "market": "GLD|1d", "readings": {"sharpeRatio": 6.1}}
    return append_row({**row, "costs": {"pct": 0.1}, "labels": list(labels)})["run_index"]


def test_a_known_problem_stands_below_the_lesson_that_rests_on_it() -> None:
    note_lesson("Ahead", runs=[run("lookahead-suspected")])
    note_lesson("Outside", runs=[run("fills-outside-bar")])
    note_lesson("Sound", runs=[run()])
    stored = notes_path("lessons").read_bytes()
    sound, outside, outside_said, ahead, ahead_said = lessons().split("\n")
    assert sound.startswith("Lesson 3,") and outside.startswith("Lesson 2,")
    assert outside_said == f"Run 2: {OUTSIDE}"
    assert ahead.startswith("Lesson 1,")
    assert ahead_said == f"Run 1: {AHEAD}"
    assert notes_path("lessons").read_bytes() == stored


def test_only_the_runs_with_the_problem_are_named_and_the_sentence_stands_once() -> None:
    run(), run("lookahead-suspected"), run("lookahead-suspected")
    note_lesson("One of two", runs=[1, 2])
    assert lessons().split("\n")[1:] == [f"Run 2: {AHEAD}"]
    note_lesson("Two of three", runs=[1, 2, 3])
    assert lessons().split("\n")[1] == f"Run 2 and 3: {AHEAD}"


def test_a_long_list_stays_short_and_each_lesson_shown_keeps_its_sentence() -> None:
    run("lookahead-suspected", "fills-outside-bar")
    for number in range(60):
        note_lesson(f"{number} " + "word " * 100, runs=[1])
    text = lessons()
    shown = text.count("Lesson ")
    assert len(text) < 3000 and shown > 5
    assert text.count(AHEAD) == text.count(OUTSIDE) == shown
    assert f"{60 - shown} older lessons not shown." in text


def test_a_ledger_that_cannot_be_read_is_said_and_the_lessons_stay() -> None:
    note_lesson("Ahead", runs=[run("lookahead-suspected")])
    ledger_path().write_text("damaged")
    first, last = lessons().split("\n")
    assert first.startswith("Lesson 1,") and "Ahead" in first
    assert last == (
        "The run ledger cannot be read, so known problems of the runs are not shown; "
        "what_do_we_know() says what is wrong with it."
    )
