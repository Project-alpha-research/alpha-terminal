"""What the hunt says of its own numbers: which Sharpe, when they are final, and one row a look."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.hunt import makers, second, summary, tries, work
from alpha_terminal.hunt.store import Idea, Store
from hunt_world import no_skill, put_in_place

CHANGES = "second looks are made; the corrected numbers change until all are there."


# --- which Sharpe ----------------------------------------------------------------------------


def test_the_text_says_which_sharpe_and_what_to_name_means() -> None:
    lines = summary.can_find(24, 4, (6, 4), True)
    assert len(lines) == 3
    assert lines[0].startswith("Of 100 hunts of this size, about ")
    assert lines[1].endswith("of them would also name something that is only luck.")
    assert lines[2] == (
        "Sharpe means a year, after costs, and only what known effects do not explain; an edge "
        "that is partly a known effect is named less often. To name means a corrected number of "
        "10% or less."
    )
    assert summary.can_find(0, 4, (6, 4), True) == []


# --- when the numbers are final --------------------------------------------------------------


@pytest.fixture
def five(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Store:
    """Five searched ideas in one hunt. The first four are chosen; none has a second look yet."""
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=30))
    store = Store()
    number = store.new_hunt(ground="stocks", state="searching", cut="2022-12-31", night=0)
    fixed = {"kind": "rank", "ground": "stocks", "family": "calm", "hold": 5, "cost": 0.1}
    words = {"against": "day", "why": "x", "other_side": "x", "maker": "signals"}
    store.put([Idea(name=name, body=name, **fixed, **words) for name in "ABCDE"], number)
    sums = {"before": 0.1, "low_cost": 0.08, "high_cost": 0.05, "trips": 3.0, "days": 700}
    found = {f"search_{name}": value for name, value in sums.items()}
    found |= {"search_t": 2.0, "search_sharpe": 0.05, "search_last": "2022-12-30"}
    store.write_search([{"number": n, **found} for n in range(1, 6)])
    store.set_hunt(number, alike=5, chosen="[1, 2, 3, 4]")
    return store


def give_look(store: Store, number: int, p: float) -> None:
    sums = {"before": 0.1, "low_cost": 0.08, "high_cost": 0.05, "trips": 3.0, "days": 700}
    more = {"p": p, "t": 1.0, "explained": 0.1, "by": "calm", "from": -0.1, "to": 0.2}
    facts = {f"look_{name}": value for name, value in {**sums, **more}.items()}
    assert store.write_look(number, facts | {"look_last": "2026-01-02"})


def test_a_corrected_number_says_that_it_still_changes(five: Store) -> None:
    assert f"0 of 4 {CHANGES}" in hunt.status()
    give_look(five, 1, 0.014)
    for said in (hunt.status(), hunt.idea(1)):
        assert "1.4%" in said
        assert said.count(f"1 of 4 {CHANGES}") == 1
    lines = hunt.idea(1).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("Corrected number"))
    assert lines[at + 1] == f"1 of 4 {CHANGES}"
    assert CHANGES not in hunt.idea(2)  # it has no corrected number yet

    give_look(five, 5, 0.90)  # the owner asked for it, and it is not among the chosen
    assert f"1 of 4 {CHANGES}" in hunt.status()
    for number in (2, 3):
        give_look(five, number, 0.90)
    assert f"3 of 4 {CHANGES}" in hunt.status()
    give_look(five, 4, 0.90)
    for said in (hunt.status(), hunt.idea(1)):
        assert "7.0%" in said  # five looks by now: 0.014 x 5 / 1
        assert CHANGES not in said


def test_four_looks_give_the_final_number(five: Store) -> None:
    for number, p in enumerate((0.014, 0.90, 0.90, 0.90), start=1):
        give_look(five, number, p)
    for said in (hunt.status(), hunt.idea(1)):
        assert "5.6%" in said
        assert CHANGES not in said


def test_an_idea_with_an_error_is_not_waited_for(five: Store) -> None:
    for number in (1, 2, 3):
        give_look(five, number, 0.5)
    five.set_idea(4, error="KeyError: 'x'")
    assert CHANGES not in hunt.status()


# --- one row for one look --------------------------------------------------------------------


class Kill(BaseException):
    """A program that ends at this place."""


@pytest.fixture
def small_hunt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(makers, "TOSSES", 0)
    put_in_place(monkeypatch, tmp_path / "state", no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["calm"])


def looks_in_the_ledger() -> list[list[int]]:
    return [row["looks"]["ideas"] for row in read_rows() if row["kind"] == "hunt_look"]


@pytest.mark.parametrize("place", ["before its row", "after its row"])
def test_a_look_the_owner_asks_for_in_between_is_counted_once(
    small_hunt, monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    def stopped(*given, **more):
        raise Kill

    with monkeypatch.context() as patch:
        if place == "after its row":
            patch.setattr(second.Looker, "look", stopped)
        else:
            patch.setattr(work, "count_looks", stopped)
        with pytest.raises(Kill):
            work.step()
    chosen = json.loads(Store().hunts()[0]["chosen"])
    assert len(chosen) > 1
    assert looks_in_the_ledger() == ([chosen] if place == "after its row" else [])

    asked = chosen[1]
    assert "Corrected number" in hunt.look(asked)
    seen = Store().idea(asked)
    assert seen["look_asked"] == 1
    work.step()
    assert Store().hunts()[0]["state"] == "done"
    assert Store().idea(asked) == seen
    assert looks_in_the_ledger() == [chosen]
    assert CHANGES not in hunt.status()

    other = Store().ideas()
    other = int(other.loc[other["look_p"].isna(), "number"].iloc[0])
    hunt.look(other)
    assert looks_in_the_ledger() == [chosen, [other]]


def test_a_chosen_look_without_a_ledger_says_so(
    small_hunt, monkeypatch: pytest.MonkeyPatch
) -> None:
    trouble = "Not recorded; the disk is full."
    with monkeypatch.context() as patch:
        patch.setattr(work, "count_looks", lambda store, hunt: (_ for _ in ()).throw(Kill))
        with pytest.raises(Kill):
            work.step()
    monkeypatch.setattr(tries, "write_look", lambda row: (0, trouble))
    asked = json.loads(Store().hunts()[0]["chosen"])[0]
    assert hunt.look(asked).startswith(trouble)
    assert Store().idea(asked)["look_p"] is not None


# --- the words people type -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "ground"),
    [
        *((word, "funds") for word in ("ETFs", "etf", "ETF", " Funds ")),
        *((word, "stocks") for word in ("US stocks", "stock", "shares", "Stocks")),
        *((word, "small") for word in ("small", "small stocks")),
        ("coins", "coins"),
    ],
)
def test_the_words_people_type_start_the_right_ground(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, typed: str, ground: str
) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=60))
    hunt.start(typed, families=["calm"])
    assert [row["ground"] for row in Store().hunts()] == [ground]


@pytest.mark.parametrize("typed", ["large stocks", "stocks and funds", ""])
def test_a_word_that_is_not_known_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, typed: str
) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=60))
    assert hunt.start(typed).startswith(f"There is no ground named {typed}. The hunt knows: ")
    assert Store().hunts() == []
