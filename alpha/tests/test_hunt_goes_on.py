"""The hunt goes on where it should: `start` sets every open hunt to work, a kill at the very end
leaves no old page, and an idea whose data was missing is searched when the data is there."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from alpha.tests import test_hunt_formulas as formula_hunt
from alpha.tests.test_hunt_more import made_up
from alpha.tests.test_hunt_page_words import WEEK, WHY, how_it_did
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.hunt import ask, bred, makers, published, work
from alpha_terminal.hunt.store import Store, hunt_folder
from alpha_terminal.local_data import LocalDataError, MissingFileError
from alpha_terminal.research.bars_store import BarsStoreError
from hunt_world import no_skill, put_in_place

play = formula_hunt.play  # the fixture
FIRST = "Hunt 1 on funds goes on with its second looks first."
BESIDE = "goes on with its second looks first"
OPEN = "not made yet"
END = "The hunt is at its end."


@pytest.fixture
def funds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill(seed=2, markets=30))
    monkeypatch.setattr(makers, "TOSSES", 0)


def to_the_looks(families: list[str]) -> None:
    """Hunt 1 on funds, ended by little memory as soon as its second looks are chosen."""
    hunt.start("funds", families)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(work, "free_memory", lambda: 24 if Store().hunt(1)["chosen"] else 90)
        assert "Only 24% of the memory is free" in work.step()


def add_one(ground: str = "funds") -> int:
    """The number of an own idea that was added just now."""
    assert "Added as idea" in hunt.add("Fresh money", WEEK, ground, 40, *WHY)
    return int(Store().ideas()["number"].max())


def states() -> list[str]:
    return [row["state"] for row in Store().hunts()]


def tried() -> int:
    return sum(row["variants"] for row in read_rows())


def all_steps() -> None:
    assert list(work.steps())[-1].endswith(work.NOTHING)


def looks_open(number: int) -> int:
    ideas = Store().ideas(number).set_index("number")
    return int(ideas.loc[json.loads(Store().hunt(number)["chosen"]), "look_p"].isna().sum())


# --- every open hunt is started --------------------------------------------------------------


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("families", [["volume"], ["your own"]])
def test_the_words_of_the_answer_start_the_own_idea(
    funds: None, families: list[str], stopped: bool
) -> None:
    to_the_looks(["volume"])
    own = add_one()
    if stopped:
        hunt.stop()
    assert states() == ["stopped" if stopped else "searching", "stopped"]
    before = tried()
    said = hunt.start("funds", families)
    assert states() == ["searching", "searching"]
    assert "I have 1 idea for funds" in said and "comes after hunt 1." in said
    assert said.count(FIRST) == 1
    all_steps()
    assert states() == ["done", "done"] and looks_open(1) == 0
    assert pd.notna(Store().idea(own)["search_sharpe"])
    assert tried() == before + 1


def test_new_ideas_start_the_stopped_hunt_at_its_looks_too(funds: None) -> None:
    to_the_looks(["volume"])
    hunt.stop()
    assert looks_open(1) > 0
    said = hunt.start("funds", ["calm"])
    assert states() == ["searching", "searching"] and FIRST in said
    all_steps()
    assert states() == ["done", "done"] and looks_open(1) == 0


def test_a_new_last_day_and_the_night_are_only_for_the_waiting_ideas(
    funds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    to_the_looks(["volume"])
    add_one()
    begun = []
    monkeypatch.setattr(ask, "_start_program", lambda: begun.append(1))
    monkeypatch.setattr(ask, "_SECONDS_TO_BEGIN", 31 * 60)
    hunt.start("funds", ["volume"], until="2999-01-01")
    assert [(row["until"], row["night"]) for row in Store().hunts()] == [
        (None, 0),
        ("2999-01-01", 1),
    ]
    assert begun == [1]  # the looks of hunt 1 are short work and do not wait for the night


def test_an_own_idea_beside_a_finished_formula_search(
    play, monkeypatch: pytest.MonkeyPatch
) -> None:
    play()
    counted = formula_hunt.stopped_at_the_looks(monkeypatch)
    own = add_one("stocks")
    said = hunt.start("stocks", ["formula search"])
    assert states() == ["searching", "searching"]
    assert "I have 1 idea for stocks" in said and "first breeds" not in said
    all_steps()
    assert states() == ["done", "done"] and pd.notna(Store().idea(own)["search_sharpe"])
    rows = [row["variants"] for row in read_rows()]
    assert rows[: len(counted)] == counted and sum(rows) == sum(counted) + 1
    assert not bred.path_of(2).exists()


def test_one_open_hunt_has_no_line_on_another(funds: None) -> None:
    to_the_looks(["volume"])
    said = hunt.start("funds", ["volume"])
    assert "The hunt goes on with its second looks." in said and BESIDE not in said
    assert states() == ["searching"]


# --- a kill at the very end ------------------------------------------------------------------


def killed_at_the_end() -> None:
    to_the_looks(["volume"])

    def kill(store: Store) -> str:
        assert states() == ["done"]
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(work, "write_page", kill)
        with pytest.raises(KeyboardInterrupt):
            work.step()


def test_a_step_without_work_writes_an_old_page_once_more(funds: None) -> None:
    killed_at_the_end()
    page, copy = hunt_folder() / "page.html", hunt_folder() / "hunt-copy.db"
    assert OPEN in page.read_text()
    copy.unlink()
    assert work.step() == work.NOTHING
    assert OPEN not in page.read_text() and copy.exists()
    assert "Second look:" in " ".join(how_it_did(Store()).values())
    written = page.stat().st_mtime_ns, copy.stat().st_mtime_ns
    assert work.step() == work.NOTHING
    assert (page.stat().st_mtime_ns, copy.stat().st_mtime_ns) == written
    page.unlink()
    assert work.step() == work.NOTHING and page.exists()


def test_the_old_page_does_not_wait_for_the_night(
    funds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    killed_at_the_end()
    add_one()
    Store().set_hunt(2, state="searching", night=1)
    monkeypatch.setattr(work, "is_night", lambda: False)
    page = hunt_folder() / "page.html"
    page.unlink()
    assert "works only from 22:00" in work.step() and page.exists()


def test_without_a_hunt_no_page_is_made(funds: None) -> None:
    assert work.step() == work.NOTHING
    assert not (hunt_folder() / "page.html").exists()


# --- missing data ----------------------------------------------------------------------------

NO_IEF = "This idea also reads IEF, and no bars of it are on this computer."
BOND = "def factor(p):\n    return p.close * read_ief()\n"
BROKEN = "def factor(p):\n    if len(p.close) < 1300:\n        raise KeyError('fear')\n"


@pytest.fixture
def without_bonds(funds: None, monkeypatch: pytest.MonkeyPatch) -> dict:
    """One library idea that reads a market without bars; `there` says if they are there."""
    bonds = {"there": False, "error": LocalDataError(NO_IEF)}
    real = published.library_table

    def table(idea: object, panel: object) -> pd.DataFrame:
        if "read_ief" in idea.body:
            if not bonds["there"]:
                raise bonds["error"]
            return panel.close
        return real(idea, panel)

    record = made_up("panel_test", BOND, horizon=4)
    monkeypatch.setattr(published, "load_records", lambda tier: [record])
    monkeypatch.setitem(makers.MAKERS, makers.PUBLISHED, published.library_ideas)
    monkeypatch.setattr("alpha_terminal.hunt.tried.library_table", table)
    return bonds


def broken_idea() -> int:
    """An own idea whose code raises an error in the search and not when it is added."""
    number = add_one()
    row = Store().idea(number)
    Store().set_idea(number, body=f"{row['body'].partition(chr(10))[0]}\n{BROKEN}")
    return number


def test_missing_data_is_no_error_in_the_code(without_bonds: dict) -> None:
    broken = broken_idea()
    hunt.start("funds", ["published"])
    work.step()
    ideas = Store().ideas().set_index("family")
    bond = int(ideas.loc["published", "number"])
    assert Store().idea(broken)["error"] == "KeyError: 'fear'"
    lines = hunt.status().splitlines()
    assert f"Idea {bond} has no number: its data is missing." in lines
    assert f"Idea {broken} has an error in its code." in lines
    words = f"Its data is missing, so there is no number: {NO_IEF}"
    assert words in hunt.idea(bond) and words in how_it_did(Store())[bond]
    assert f"Its data is missing: {NO_IEF}" in (hunt_folder() / "page.html").read_text()
    assert "Its data is missing, so there is no second look." in hunt.look(bond)
    assert "cannot be followed now. Its data is missing: " in hunt.pick(bond)
    assert "Its code raised an error, so there is no number: KeyError" in hunt.idea(broken)
    assert tried() == 0

    # Still missing: the same error once more, no try, and no step takes it up by itself.
    assert "I have 1 idea for funds" in hunt.start("funds", ["published"])
    assert len(Store().hunts()) == 2 and Store().idea(bond)["error"] is None
    all_steps()
    assert Store().idea(bond)["error"] == f"LocalDataError: {NO_IEF}"
    assert tried() == 0 and states() == ["done", "done"]

    without_bonds["there"] = True
    hunt.start("funds", ["published"])
    work.step()
    assert pd.notna(Store().idea(bond)["search_sharpe"]) and Store().idea(bond)["error"] is None
    assert tried() == 1
    assert Store().idea(broken)["error"] == "KeyError: 'fear'"
    assert "All ideas I can make for funds are searched" in hunt.start("funds", ["published"])


@pytest.mark.parametrize("kind", [BarsStoreError, MissingFileError])
def test_other_errors_of_a_missing_file_and_more_than_one(without_bonds: dict, kind: type) -> None:
    without_bonds["error"] = kind("no file")
    hunt.start("funds", ["published"])
    work.step()
    assert "Idea 1 has no number: its data is missing." in hunt.status()
    Store().set_idea(add_one(), state="searched", error="LocalDataError: no file")
    said = "2 ideas have no number: their data is missing; they are at the end of the page."
    assert said in hunt.status()


def test_missing_data_goes_into_the_open_hunt_beside_the_looks(without_bonds: dict) -> None:
    to_the_looks(["volume", "published"])
    without_bonds["there"] = True
    said = hunt.start("funds", ["volume"])
    assert "I have 1 idea for funds" in said and FIRST in said
    all_steps()
    assert states() == ["done", "done"] and Store().ideas()["error"].isna().all()
