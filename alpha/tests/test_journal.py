"""`Journal` alone: lines cut from its end are noticed, and the finding stays.

Every case writes a real file in a temporary folder and changes it the way somebody with an editor
could. What the readers print about it is tested in `test_follow.py` and `test_notes.py`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from alpha_terminal.journal import Journal

CUT = "2 lines were cut from the end of the test journal after line 3."
OTHER_END = "The end of the test journal is not as it was written."


@pytest.fixture
def journal(tmp_path: Path) -> Journal:
    """A journal of five lines."""
    made = Journal(tmp_path / "journal.jsonl", "test journal")
    add(made, 5)
    return made


def add(journal: Journal, count: int) -> None:
    for _ in range(count):
        journal.add(lambda rows: [{"value": len(rows)}])


def end(journal: Journal) -> Path:
    return journal.path.with_name("journal.end.json")


def raw(journal: Journal) -> list[bytes]:
    return journal.path.read_bytes().splitlines(keepends=True)


def cut(journal: Journal, count: int) -> None:
    journal.path.write_bytes(b"".join(raw(journal)[:-count]))


def exchange_the_last(journal: Journal) -> None:
    """Another whole line in its place, with the right `prev` and a right hash of its own."""
    *kept, last = raw(journal)
    row = json.loads(last) | {"value": 99}
    del row["sha256"]
    text = json.dumps(row, sort_keys=True, separators=(",", ":"))
    row["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    new = json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    journal.path.write_bytes(b"".join([*kept, new]))


def test_a_whole_journal_has_no_problem_and_its_end_is_kept_beside_it(journal: Journal) -> None:
    rows, problems = journal.read()
    assert (len(rows), problems) == (5, [])
    kept = json.loads(end(journal).read_bytes())
    last = raw(journal)[-1].removesuffix(b"\n")
    assert (kept["lines"], kept["sha256"]) == (5, hashlib.sha256(last).hexdigest())


def test_a_cut_is_said_at_once_and_stays_said_once_after_later_lines(journal: Journal) -> None:
    cut(journal, 2)
    assert journal.read()[1] == [CUT]
    add(journal, 1)
    assert len(raw(journal)) == 4
    assert journal.read()[1] == [CUT]
    add(journal, 1)
    assert journal.read()[1] == [CUT]
    (kept,) = json.loads(end(journal).read_bytes())["cuts"]
    assert (kept["before"], kept["after"]) == (5, 3)
    assert kept["day"] == json.loads(raw(journal)[3])["at"][:10]


def test_a_second_cut_has_its_own_sentence(journal: Journal) -> None:
    cut(journal, 2)
    add(journal, 1)
    cut(journal, 1)
    second = "1 line was cut from the end of the test journal after line 3."
    assert journal.read()[1] == [CUT, second]
    add(journal, 1)
    assert journal.read()[1] == [CUT, second]


@pytest.mark.parametrize("removed", [False, True])
def test_a_journal_without_any_line_left_is_a_cut_too(journal: Journal, removed: bool) -> None:
    journal.path.unlink() if removed else journal.path.write_bytes(b"")
    assert journal.read() == (
        [],
        ["5 lines were cut from the end of the test journal after line 0."],
    )


def test_an_add_that_writes_nothing_leaves_the_finding(journal: Journal) -> None:
    cut(journal, 2)
    before = end(journal).read_bytes()
    assert journal.add(lambda _rows: []) == []
    assert end(journal).read_bytes() == before
    assert journal.read()[1] == [CUT]


def test_an_old_journal_says_nothing_and_the_next_add_makes_the_file(journal: Journal) -> None:
    cut(journal, 2)
    end(journal).unlink()
    assert journal.read()[1] == []
    add(journal, 1)
    assert json.loads(end(journal).read_bytes())["lines"] == 4
    assert journal.read()[1] == []


def test_a_crash_between_the_two_writes_is_no_problem(journal: Journal) -> None:
    five = end(journal).read_bytes()
    add(journal, 1)
    end(journal).write_bytes(five)
    assert (len(journal.read()[0]), journal.read()[1]) == (6, [])
    add(journal, 1)
    assert journal.read()[1] == []


def test_another_last_line_is_said_and_stays_said(journal: Journal) -> None:
    exchange_the_last(journal)
    assert journal.read()[1] == [OTHER_END]
    add(journal, 1)
    assert journal.read()[1] == [OTHER_END]


def test_a_changed_last_line_is_named_once(journal: Journal) -> None:
    journal.path.write_bytes(journal.path.read_bytes().replace(b'"value":4', b'"value":5'))
    (said,) = journal.read()[1]
    assert said.startswith("Line 5 of the test journal")


def test_a_line_removed_from_the_middle_is_no_cut_of_the_end(journal: Journal) -> None:
    rows = raw(journal)
    journal.path.write_bytes(b"".join([*rows[:2], *rows[3:]]))
    (said,) = journal.read()[1]
    assert said.startswith("Line 3 of the test journal does not follow line 2")


@pytest.mark.parametrize(
    "text",
    [
        b"",
        b"[]",
        b"{}",
        b"\xff",
        b'{"lines": 0, "sha256": "", "cuts": []}',
        b'{"lines": 5, "sha256": "", "cuts": [{"before": "5", "after": "3"}]}',
    ],
)
def test_an_end_that_cannot_be_read_is_one_sentence_and_the_journal_is_used(
    journal: Journal, text: bytes
) -> None:
    end(journal).write_bytes(text)
    for lines in (5, 6):
        rows, (said,) = journal.read()
        assert len(rows) == lines
        assert str(end(journal)) in said and "cannot be read" in said
        add(journal, 1)
    end(journal).unlink()  # what the sentence asks for
    add(journal, 1)
    assert journal.read()[1] == []


def test_an_end_that_cannot_be_written_does_not_call_a_stored_line_lost(
    journal: Journal, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(_path: Path, _payload: bytes) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("alpha_terminal.journal.write_whole", full)
    assert len(journal.add(lambda _rows: [{"value": 6}])) == 1
    assert (len(journal.read()[0]), journal.read()[1]) == (6, [])
