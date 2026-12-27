"""The append-only notes: nothing is lost, nothing is edited, a damaged line does no harm."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alpha_terminal.ideas.records import (
    RecordsError,
    append_note,
    clean,
    key_of,
    notes_path,
    read_notes,
)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


def test_a_note_is_added_and_the_first_stays() -> None:
    assert read_notes("cards") == ([], 0)
    now = datetime(2026, 12, 1, 9, tzinfo=UTC)
    first = append_note("cards", {"claim": "Gold rises"}, now=now)
    assert first == {"claim": "Gold rises", "n": 1, "at": "2026-12-01T09:00:00+00:00"}
    before = notes_path("cards").read_bytes()
    append_note("cards", {"claim": "Gold rises in January"})
    assert notes_path("cards").read_bytes().startswith(before)
    rows, damaged = read_notes("cards")
    assert [row["claim"] for row in rows] == ["Gold rises", "Gold rises in January"]
    assert damaged == 0


def test_a_damaged_line_is_counted_and_the_next_note_is_whole() -> None:
    append_note("cards", {"claim": "a"})
    with notes_path("cards").open("ab") as fh:
        fh.write(b'{"claim": "cut sh')
    append_note("cards", {"claim": "b"})
    rows, damaged = read_notes("cards")
    assert [row["claim"] for row in rows] == ["a", "b"]
    assert damaged == 1


def test_forty_notes_from_two_threads_are_all_there() -> None:
    def add(who: str) -> None:
        for number in range(20):
            append_note("queue", {"who": who, "number": number})

    threads = [threading.Thread(target=add, args=(who,)) for who in "ab"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    rows, _ = read_notes("queue")
    assert sorted(row["n"] for row in rows) == list(range(1, 41))


def test_text_is_one_paragraph_and_names_match_loosely() -> None:
    assert clean("  two\n lines ") == "two lines"
    assert len(clean("x" * 5000)) == 2000
    assert key_of(" Turn  of the Month ") == key_of("turn of the month")


def test_a_folder_that_cannot_be_written_is_a_plain_sentence(state: Path) -> None:
    state.mkdir()
    (state / "ideas").write_text("a file in the way")
    with pytest.raises(RecordsError, match="Nothing was saved"):
        append_note("cards", {"claim": "a"})
