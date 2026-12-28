"""The store of ideas: one row an idea, one second look for ever, and a copy that saves the rest."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from alpha_terminal.hunt import store as store_module
from alpha_terminal.hunt.store import LOOKED, SEARCHED, WAITING, Idea, Store, StoreError

IDEA = Idea(
    name="12-month momentum, high, 20 days",
    kind="rank",
    body="momentum|high|always",
    ground="stocks",
    family="trend",
    hold=20,
    against="day",
    cost=0.10,
    why="News is priced in slowly.",
    other_side="none of these",
    maker="signals",
)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state" / "hunt"


@pytest.fixture
def store(folder: Path) -> Store:
    made = Store()
    made.new_hunt(ground="stocks", state="searching")
    assert made.put([IDEA, replace(IDEA, hold=60)], 1) == 2
    return made


def test_the_same_idea_is_one_row(store: Store) -> None:
    # Another name or reason is the same test; anything that decides the result is another idea.
    assert store.put([IDEA, replace(IDEA, name="again", why="other words")], 2) == 0
    others = [
        replace(IDEA, kind="when"),
        replace(IDEA, body="calm|low|always"),
        replace(IDEA, ground="funds"),
        replace(IDEA, hold=5),
        replace(IDEA, against="average"),
        replace(IDEA, cost=0.5),
    ]
    assert store.put(others, 2) == 6
    found = store.ideas()
    assert found["number"].tolist() == list(range(1, 9))
    assert set(found["state"]) == {WAITING}
    assert store.ideas(1)["name"].tolist() == [IDEA.name] * 2
    assert len(IDEA.key) == 64


def test_the_search_is_written_once_and_an_error_stays_in_the_list(store: Store) -> None:
    first = {"number": 1, "search_t": 2.5, "search_p": 0.006, "search_days": 700}
    store.write_search([first, {"number": 2, "error": "ValueError: no volume"}])
    assert store.waiting(1, 10) == []
    store.write_search([{**first, "search_t": 9.0}])
    assert store.idea(1)["search_t"] == 2.5
    assert store.idea(2)["error"] == "ValueError: no volume"
    assert set(store.ideas()["state"]) == {SEARCHED}
    assert store.idea(99) is None


def test_a_try_waits_for_the_ledger(store: Store) -> None:
    assert store.uncounted(1) == []  # nothing was read
    store.write_search([{"number": 1, "search_t": 2.5}, {"number": 2, "error": "no volume"}])
    assert [row["number"] for row in store.uncounted(1)] == [1]
    store.write_look(1, {"look_p": 0.03})
    assert [row["number"] for row in store.uncounted(1)] == [1]
    assert store.uncounted(2) == []
    store.set_counted([1])
    assert store.uncounted(1) == []


def test_waiting_ideas_come_in_order_and_no_more_than_asked(store: Store) -> None:
    assert [row["number"] for row in store.waiting(1, 1)] == [1]
    assert [row["number"] for row in store.waiting(1, 9)] == [1, 2]
    assert store.waiting(2, 9) == []


def test_a_second_look_is_written_once(store: Store) -> None:
    store.write_search([{"number": 1, "search_t": 2.5}])
    look = {"look_p": 0.03, "look_last": "2026-12-24", "look_known": '["calm, top third"]'}
    assert store.write_look(1, look)
    assert not store.write_look(1, {**look, "look_p": 0.5})
    assert (store.idea(1)["look_p"], store.idea(1)["state"]) == (0.03, LOOKED)


def test_a_maker_sees_nothing_of_a_second_look(store: Store) -> None:
    store.write_search([{"number": 1, "search_t": 2.5}, {"number": 2, "search_t": 1.0}])
    before = store.search_view()
    store.write_look(1, {"look_p": 0.03})
    view = store.search_view()
    assert not [name for name in view if name.startswith("look_")]
    assert view["search_t"].tolist() == [2.5, 1.0]
    assert view.equals(before)


def test_groups_and_hunts_are_kept(store: Store) -> None:
    store.write_groups({1: 4, 2: 5})
    assert store.ideas()["search_group"].tolist() == [4, 5]
    assert store.new_hunt(ground="funds", state="searching") == 2
    store.set_hunt(2, state="done", note="")
    assert [(h["hunt"], h["ground"], h["state"]) for h in store.hunts()] == [
        (1, "stocks", "searching"),
        (2, "funds", "done"),
    ]


@pytest.mark.parametrize("damage", ["missing", "empty", "damaged", "cut"])
def test_a_lost_file_is_replaced_by_the_copy(store: Store, folder: Path, damage: str) -> None:
    store.write_search([{"number": 1, "search_t": 2.5}])
    store.safe_copy()
    store.write_search([{"number": 2, "search_t": 9.9}])  # after the copy
    path = folder / "hunt.db"
    if damage == "missing":
        path.unlink()
    else:
        left = {"empty": b"", "damaged": b"no database" * 500, "cut": path.read_bytes()[:5000]}
        path.write_bytes(left[damage])
    (folder / "hunt.db-journal").write_bytes(b"the rest of an old write")
    again = Store()
    assert again.told.count(".") == 2
    assert "starts again from its last whole copy" in again.told
    assert again.idea(1)["search_t"] == 2.5
    assert again.idea(2)["state"] == WAITING
    assert Store().told == ""  # said once


def test_a_damaged_file_without_a_copy_is_kept_aside(store: Store, folder: Path) -> None:
    (folder / "hunt.db").write_bytes(b"no database" * 500)
    again = Store()
    assert "starts empty" in again.told
    assert again.ideas().empty
    assert (folder / "hunt-damaged.db").read_bytes().startswith(b"no database")


def test_a_store_from_before_the_flag_gets_the_column_and_keeps_its_rows(
    store: Store, folder: Path
) -> None:
    before = store.ideas().drop(columns="flag")
    with closing(sqlite3.connect(folder / "hunt.db")) as old, old:
        old.execute("ALTER TABLE ideas DROP COLUMN flag")
    again = Store()
    assert again.idea(1)["flag"] is None
    assert again.ideas().drop(columns="flag").equals(before)
    again.set_idea(1, flag="Look-ahead suspected.")
    assert Store().idea(1)["flag"] == "Look-ahead suspected."


def test_a_first_start_says_nothing(folder: Path) -> None:
    first = Store()
    assert first.told == ""
    assert first.hunts() == []
    assert first.search_view().empty


def test_a_busy_file_is_told_in_a_sentence(
    store: Store, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_module, "_WAIT_SECONDS", 0)
    with closing(sqlite3.connect(folder / "hunt.db")) as other:
        other.execute("BEGIN EXCLUSIVE")
        for use in (store.hunts, store.ideas, store.search_view):
            with pytest.raises(StoreError, match="cannot be used"):
                use()
