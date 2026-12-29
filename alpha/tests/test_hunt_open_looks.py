"""True sentences in four states of the hunt: second looks that are still to come, a look-alike of
an earlier hunt, a hunt that was never started, and the paper days of a timing idea."""

from __future__ import annotations

import pandas as pd
import pytest
from alpha.tests.test_hunt_page import an_idea
from alpha.tests.test_hunt_page_words import MONEY, USED_UP, WEEK, WHY, how_it_did
from alpha_terminal import hunt
from alpha_terminal.follow import followed
from alpha_terminal.follow.book import journal
from alpha_terminal.follow.replay import Seen
from alpha_terminal.hunt import makers, paper, work
from alpha_terminal.hunt.picked import _new_days
from alpha_terminal.hunt.store import Store
from hunt_world import money_leads, no_skill, put_in_place

OWN = "It is chosen for a second look, and this look is not made yet."
OF_ONE = "Its look-alike, idea 1, is chosen for a second look, and this look is not made yet."
OPEN = "not made yet"
SUMS = {"search_before": 0.06, "search_low_cost": 0.05, "search_high_cost": 0.01}


@pytest.fixture(params=["searching", "stopped"])
def five(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path) -> Store:
    """Five searched ideas in three groups; 1 and 3 are chosen and no look is made."""
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=30))
    store = Store()
    store.new_hunt(ground="stocks", state=request.param, cut="2022-12-31", night=0, alike=3)
    store.put([an_idea(name, "calm") for name in "ABCDE"], 1)
    more = {"search_days": 700, "search_trips": 5.0, "search_sharpe": 0.05, "search_last": "x"}
    store.write_search([{"number": n, "search_t": 9.0 - n, **SUMS, **more} for n in range(1, 6)])
    store.write_groups({1: 1, 2: 1, 3: 2, 4: 3, 5: 3})
    store.set_hunt(1, chosen="[1, 3]")
    return store


def look_at(store: Store, number: int) -> None:
    facts = {"p": 0.2, "t": 1.0, "left": 0.0, "explained": 0.2, "by": "calm", "known": "[]"}
    facts |= {"before": 0.06, "low_cost": 0.05, "high_cost": 0.01, "from": 0.01, "to": 0.09}
    facts |= {"trips": 5.0, "days": 800, "last": "2026-01-02"}
    store.write_look(number, {f"look_{name}": value for name, value in facts.items()})


# --- second looks that are still to come -----------------------------------------------------


def test_an_open_look_is_said_by_the_chosen_idea_and_its_look_alikes(five: Store) -> None:
    said = how_it_did(five)
    wanted = {1: OWN, 2: OF_ONE, 3: OWN, 4: USED_UP, 5: USED_UP}
    for number, sentence in wanted.items():
        assert said[number].endswith(f". {sentence}")
        assert said[number] in hunt.idea(number)


def test_each_look_that_is_made_ends_its_own_sentence(five: Store) -> None:
    look_at(five, 1)
    said = how_it_did(five)
    assert "Second look:" in said[1]
    assert "Its look-alike, idea 1, had the second look." in said[2]
    assert OWN in said[3]
    look_at(five, 3)
    assert not [number for number, words in how_it_did(five).items() if OPEN in words]


def test_an_error_and_the_costs_are_said_first(five: Store) -> None:
    five.set_idea(3, error="KeyError: 'fear'")
    five.set_idea(2, search_before=0.01, search_low_cost=-0.01)
    said = how_it_did(five)
    assert "KeyError: 'fear'" in said[3] and OPEN not in said[3]
    assert "Good before costs" in said[2] and OPEN not in said[2]


def test_a_whole_hunt_gives_the_same_reason_before_and_after_its_looks(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill(seed=2, markets=30))
    hunt.start("funds", ["volume"])

    def higher_up() -> int:
        return sum(USED_UP in words for words in how_it_did(Store()).values())

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(work, "free_memory", lambda: 20 if Store().hunt(1)["chosen"] else 90)
        assert "Only 20% of the memory is free" in work.step()
    assert Store().ideas()["look_p"].isna().all()
    assert any(OPEN in words for words in how_it_did(Store()).values())
    before = higher_up()
    assert work.step().endswith("The hunt is at its end.")
    assert before == higher_up() > 0


# --- a look-alike of an earlier hunt, and a hunt that was never started ----------------------


def test_status_names_the_earlier_look_of_a_look_alike(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(makers, "TOSSES", 0)
    put_in_place(monkeypatch, tmp_path / "state", money_leads(markets=60))
    for name, code in (("money", MONEY), ("money again", f"{MONEY}# the same once more\n")):
        hunt.add(name, code, "stocks", 5, *WHY)
        hunt.start("stocks", ["your own"])
        work.step()
    (line,) = [line for line in hunt.status().splitlines() if line.startswith("2. money again")]
    assert line.endswith("; a look-alike of idea 1, which had the second look.")


def test_a_hunt_that_was_never_started_is_not_called_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=1100, markets=30))
    hunt.add("a good week", WEEK, "funds", 5, *WHY)
    said = hunt.status()
    assert "No step of it has worked yet; start it and it goes on." in said
    assert "It was stopped" not in said
    hunt.start("funds", ["your own"])
    work.step(seconds=0)
    hunt.stop()
    said = hunt.status()
    assert "It was stopped; start it again and it goes on." in said
    assert "No step of it" not in said


# --- the paper days of a timing idea ---------------------------------------------------------


def three_paper_days(against: str, slope: float) -> str:
    """What `followed` says of three days of a group and an idea that are written by hand."""
    days = pd.bdate_range("2026-01-05", periods=5)
    gain = pd.Series([0.002754, -0.000537, -0.000087])
    group = pd.Series([-0.000867, 0.004886, 0.004971])
    held = pd.DataFrame({"M001": 1.0}, index=days)
    panel = no_skill(days=300, markets=30)
    idea = an_idea("A", "calm", against=against, body=f"written|0\n{WEEK}")
    plan = paper.plan_of(idea, 1, "A", panel, slope, None)
    plan["start"] = "2026-01-06"
    found = paper._of(plan, paper._Whole(gain, group, held, held))
    lines = [
        {"type": "day", "follow": plan["follow"], "day": day} | Seen.of_names(*one).as_json()
        for day, one in found.items()
    ]
    if against == "average":
        assert [line["return"] for line in lines] == pytest.approx(
            [0.00288, -0.00125, -0.00081], abs=5e-6
        )
    journal().add(lambda rows: [plan, *lines])
    return followed()


@pytest.fixture
def state(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def test_the_paper_return_of_a_timing_idea_names_its_part_of_the_group(state: None) -> None:
    said = three_paper_days("average", 0.145)
    assert "Paper return +0.08% after costs, less 0.15 times what its whole group earned." in said
    assert "beside the same money" not in said


def test_the_paper_return_of_a_ranking_keeps_its_words(state: None) -> None:
    said = three_paper_days("day", 0.0)
    assert "after costs, beside the same money in its whole group." in said
    assert "times what" not in said


@pytest.mark.parametrize("ground", ["funds", "small", "coins"])
def test_a_pick_says_what_is_taken_off_each_day(ground: str) -> None:
    timing = {"slope": 0.145, "of_hunt": {"against": "average"}}
    said = _new_days(makers.GROUNDS[ground], timing)
    assert (
        "less 0.15 times what the whole group earned: so much of the group's moves the idea "
        "carried until now. A day without a position also has a return."
    ) in said
    assert "same money" not in said
    ranking = {"slope": 0.0, "of_hunt": {"against": "day"}}
    assert "beside the same money in the whole group." in _new_days(makers.GROUNDS[ground], ranking)
