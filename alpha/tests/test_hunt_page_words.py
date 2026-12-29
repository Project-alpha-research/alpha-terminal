"""The words on the page of the hunt: what a hunt could find, why an idea stands where it stands,
and which ideas are followed."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from alpha.tests import test_hunt_page as whole_page
from alpha_terminal import hunt
from alpha_terminal.follow.book import journal
from alpha_terminal.hunt import makers, page, second, summary, work
from alpha_terminal.hunt.store import Store, hunt_folder
from alpha_terminal.hunt.tried import idea_of
from hunt_world import money_leads, no_skill, put_in_place

six = whole_page.six  # the fixture
NO_LOOKS = "No hunt has given out its second looks yet."
FIRST_HUNT = "Hunt 1 on stocks: 4 groups of look-alikes, 2 second looks."
WEEK = "def factor(p):\n    return p.close / p.close.shift(5)\n"
MONEY = "def factor(p):\n    return p.volume / p.volume.rolling(60).mean()\n"
WHY = ("Buyers follow a rise.", "too slow or dull")
FOLLOWED = "You follow it on paper."
USED_UP = "No second look yet: the looks went to groups higher up."


def rows_by_number(html: str) -> dict[int, list[str]]:
    return {int(row[0]): row for row in whole_page.rows_of(html)}


def how_it_did(store: Store) -> dict[int, str]:
    return {number: row[7] for number, row in rows_by_number(page.page_html(store)).items()}


# --- what a hunt of this size can find -------------------------------------------------------


def test_a_hunt_without_a_look_leaves_the_answer_to_the_one_before(six: Store) -> None:
    number = six.new_hunt(ground="stocks", state="done", cut="2022-12-31", night=0, split_markets=1)
    six.set_hunt(number, facts=whole_page.FACTS, alike=1, chosen="[]")
    for said in (whole_page.text_of(page.page_html(six)), hunt.status()):
        assert FIRST_HUNT in said
        for line in summary.can_find(4, 2, (6.0, 3.5), True):
            assert line in said
        assert "No hunt has given out" not in said
    six.set_hunt(1, chosen="[]")
    assert NO_LOOKS in whole_page.text_of(page.page_html(six))
    assert FIRST_HUNT not in hunt.status()


def test_one_group_and_one_look_are_said_as_one(six: Store) -> None:
    six.set_hunt(1, alike=1, chosen="[4]")
    assert "Hunt 1 on stocks: 1 group of look-alikes, 1 second look." in hunt.status()


# --- an idea that was just added -------------------------------------------------------------


def test_an_added_idea_is_on_the_page_at_once(six: Store) -> None:
    page.write_page(six)
    path = hunt_folder() / "page.html"
    assert "6 ideas made" in whole_page.text_of(path.read_text())
    assert "Added as idea 8" in hunt.add("a good week", WEEK, "funds", 5, *WHY)
    html = path.read_text()
    rows = rows_by_number(html)
    assert set(rows) == {1, 2, 3, 4, 5, 6, 8}
    assert "It is not searched yet." in rows[8][7]
    assert "7 ideas made" in whole_page.text_of(html)


def test_the_ideas_of_a_start_are_on_the_page_at_once(six: Store) -> None:
    page.write_page(six)
    hunt.start("funds", ["calm"])
    rows = rows_by_number((hunt_folder() / "page.html").read_text())
    assert len(rows) == len(summary.ranked(six.ideas())) > 6


def test_without_a_page_none_is_made(six: Store) -> None:
    hunt.add("a good week", WEEK, "funds", 5, *WHY)
    hunt.start("funds", ["calm"])
    assert not (hunt_folder() / "page.html").exists()


def test_a_page_that_cannot_be_written_stops_no_idea(
    six: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(path, payload):
        raise OSError(28, "No space left on device")

    page.write_page(six)
    monkeypatch.setattr(page, "write_whole", full)
    added = hunt.add("a good week", WEEK, "funds", 5, *WHY)
    assert "Added as idea 8" in added
    started = hunt.start("funds", ["calm"])
    assert "I have" in started
    for said in (added, started):
        assert "could not be written" in said.splitlines()[-1]
    assert six.idea(8)["name"] == "a good week, 5 days"


# --- why an idea had no second look ----------------------------------------------------------


def test_a_look_alike_of_an_earlier_hunt_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(makers, "TOSSES", 0)
    put_in_place(monkeypatch, tmp_path / "state", money_leads(markets=60))
    for name, code in (("money", MONEY), ("money again", f"{MONEY}# the same once more\n")):
        hunt.add(name, code, "stocks", 5, *WHY)
        hunt.start("stocks", ["your own"])
        work.step()
    looks = Store().ideas()["look_p"]
    assert looks.notna().tolist() == [True, False]
    told = "Place 2 of 2. Its look-alike, idea 1, had the second look."
    assert how_it_did(Store())[2] == told
    assert told in hunt.idea(2)


@pytest.fixture
def eight(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Store:
    """Ideas 1 and 2 had their look in hunt 1. Of hunt 2, idea 3 moves like both, and each other
    one like none, so that the last of them finds no look left."""
    put_in_place(monkeypatch, tmp_path / "state", no_skill(days=300, markets=30))
    store = Store()
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=400)
    series = pd.DataFrame(rng.normal(size=(400, 8)), index=days, columns=range(1, 9))
    series[2] = series[3] = series[1]
    for number, names in ((1, "AB"), (2, "CDEFGH")):
        store.new_hunt(ground="stocks", state="done", cut="2022-12-31", night=0)
        store.put([whole_page.an_idea(name, "calm") for name in names], number)
    sums = {"search_before": 0.06, "search_low_cost": 0.05, "search_high_cost": 0.01}
    more = {"search_days": 700, "search_trips": 5.0, "search_sharpe": 0.05}
    store.write_search([{"number": n, "search_t": 9.0 - n, **sums, **more} for n in range(1, 9)])
    for number, p in ((1, 0.2), (2, 0.1)):
        facts = {"p": p, "t": 1.0, "left": 0.0, "explained": 0.2, "by": "calm", "known": "[]"}
        facts |= {"low_cost": 0.05, "from": 0.01, "to": 0.09, "last": "2026-01-02"}
        store.write_look(number, {f"look_{name}": value for name, value in facts.items()})
    second.add_series("looks.parquet", {n: series[n] for n in (1, 2)})
    assert second.choose(store, 2, "stocks", series[list(range(3, 9))]) == (6, [4, 5, 6, 7])
    return store


def test_of_several_earlier_looks_the_smallest_is_named(eight: Store) -> None:
    said = how_it_did(eight)
    assert "Its look-alike, idea 2, had the second look." in said[3]
    assert USED_UP in said[8]  # a group of its own, and no look was left
    # Such an idea stands where it stood, among those without a second look.
    assert 3 in summary.best_of_the_rest(summary.ranked(eight.ideas()))["number"].tolist()
    # That there was a look is nothing a maker of ideas may see.
    assert "look_twin" not in eight.search_view()


def test_a_store_from_before_this_number_keeps_the_old_sentence(eight: Store) -> None:
    with closing(sqlite3.connect(hunt_folder() / "hunt.db")) as old, old:
        old.execute("ALTER TABLE ideas DROP COLUMN look_twin")
    assert USED_UP in how_it_did(Store())[3]


# --- why a good sum has a bad corrected number -----------------------------------------------


def test_a_row_says_what_known_effects_leave(six: Store) -> None:
    six.set_idea(4, look_left=0.0005)
    six.set_idea(2, look_explained=1.0, look_by="money traded, bottom third")
    said = how_it_did(six)
    assert said[4].endswith(
        "This cannot be told apart from nothing. Known effects explain 20% of its moves, most of "
        "it calm. What they leave earned +12.6% a year; the corrected number reads only this."
    )
    assert "It is fully explained by money traded, bottom third." in said[2]
    assert "What they leave" not in said[2]
    assert not [n for n in (1, 3, 5, 6) if "nown effects" in said[n]]


def test_a_year_of_coins_has_365_days(six: Store) -> None:
    six.set_idea(4, look_left=0.001, ground="coins")
    assert "What they leave earned +36.5% a year;" in how_it_did(six)[4]


# --- which ideas are followed ----------------------------------------------------------------


def test_a_row_says_if_its_idea_is_followed(six: Store) -> None:
    plan = {"type": "start", "follow": "ab12cd34", "kind": "hunt", "name": "D"}
    journal().add(lambda rows: [plan | {"of_hunt": asdict(idea_of(six.idea(4)))}])
    html = page.page_html(six)
    rows = rows_by_number(html)
    assert "1 followed" in whole_page.text_of(html)
    assert [number for number, row in rows.items() if FOLLOWED in row[7]] == [4]
    assert rows[4][6] == 'Ask: "What do my followed ideas do?"'
    assert rows[2][6] == (
        "Tell me about idea 2 of the edge hunt. Or: Follow idea 2 of the edge hunt on paper."
    )
    assert rows[1][6] == "Give idea 1 of the edge hunt a second look."


def test_with_a_damaged_journal_no_row_speaks_of_following(six: Store) -> None:
    journal().path.mkdir(parents=True)
    html = page.page_html(six)
    assert "Which ideas are followed is not known now." in whole_page.text_of(html)
    for row in rows_by_number(html).values():
        assert "follow" not in f"{row[6]} {row[7]}".lower()


# --- a narrow screen -------------------------------------------------------------------------


def test_a_narrow_screen_draws_the_page_in_its_own_width(six: Store) -> None:
    head = page.page_html(six).split("</head>")[0]
    line = '<meta name="viewport" content="width=device-width, initial-scale=1">'
    assert head.count(line) == 1
