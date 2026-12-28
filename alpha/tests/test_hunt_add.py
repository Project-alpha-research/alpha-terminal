"""`hunt.add`: ideas of the owner go in, are marked when they come late, and are never refused."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.hunt import makers, summary, work
from alpha_terminal.hunt.page import page_html
from alpha_terminal.hunt.reading import CUT, half
from alpha_terminal.hunt.store import Store
from alpha_terminal.research.panel_test import panel_test
from hunt_world import no_skill, put_in_place

WEEK = "def factor(p):\n    return p.close / p.close.shift(5)\n"
MONTH = "def factor(p):\n    return p.close / p.close.shift(21)\n"
TOMORROW = "def factor(p):\n    return p.close.shift(-1) / p.close\n"
WHY = ("Buyers follow a rise.", "too slow or dull")


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(makers, "TOSSES", 0)
    panel = no_skill(seed=1, markets=30)
    put_in_place(monkeypatch, tmp_path / "state", panel)
    return panel


def last() -> dict:
    return Store().ideas().iloc[-1].to_dict()


def test_an_idea_waits_with_the_others_until_the_hunt_starts(world) -> None:
    said = hunt.add("a good week", WEEK, "funds", 5, *WHY)
    hunt.add("a good month", MONTH, "funds", 20, *WHY)
    assert "Added as idea 1 of the edge hunt: a good week, 5 days, funds." in said
    # One hunt for both: a hunt for each would give each of them a second look.
    assert [h["state"] for h in Store().hunts()] == ["stopped"]
    assert work.step().endswith("nothing to do.")
    assert "I have 2 ideas for funds" in hunt.start("funds", families=["your own"])
    work.step()
    rows = [row for row in read_rows() if row["kind"] == "hunt"]
    assert [row["variants"] for row in rows] == [2]
    assert Store().ideas()["clean"].tolist() == [1, 1]
    assert "it is idea 1" in hunt.add("the same", WEEK, "funds", 5, *WHY)


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ({"why": " "}, "reason (why) and why nobody takes it"),
        ({"other_side": ""}, "reason (why) and why nobody takes it"),
        ({"ground": "moon"}, "knows these grounds: stocks, funds"),
        ({"hold": 0}, "whole number of days from 1 to 60"),
        ({"kind": "guess"}, '"rank" or "when"'),
        ({"name": ""}, "a name"),
        ({"code": "x = 1"}, "def factor(p)"),
        ({"code": "def factor(p) return"}, "does not parse"),
        ({"code": "def factor(p):\n    return p.clse"}, "Its code raised an error: AttributeError"),
    ],
)
def test_what_is_missing_is_asked_for_in_a_sentence(world, given: dict, said: str) -> None:
    whole = {"name": "x", "code": WEEK, "ground": "funds", "hold": 5}
    answer = hunt.add(**{**whole, "why": WHY[0], "other_side": WHY[1], **given})
    assert said in answer and "Nothing was added" in answer
    assert len(Store().ideas()) == 0


def test_a_factor_that_reads_tomorrow_is_flagged_and_not_refused(world) -> None:
    said = hunt.add("tomorrow", TOMORROW, "funds", 5, *WHY)
    assert "Added as idea 1" in said and "Look-ahead suspected" in said
    hunt.start("funds", families=["your own"])
    work.step()
    assert last()["search_sharpe"] > 0.1
    assert "Look-ahead suspected" in hunt.idea(1) and "Look-ahead suspected" in hunt.pick(1)
    # An idea without a flag beside it says nothing about one.
    hunt.add("a good week", WEEK, "funds", 5, *WHY)
    hunt.start("funds", families=["your own"])
    work.step()
    for said in (hunt.idea(2), hunt.pick(2), page_html(Store())):
        assert not re.search(r"\bnan\b", said)  # the map names "financial conditions"


def test_a_long_reason_leaves_the_answer_short_enough_to_quote(world) -> None:
    hunt.add("a good week", WEEK, "funds", 5, "Buyers follow a rise. " * 200, "too dull " * 300)
    hunt.start("funds", families=["your own"])
    work.step()
    hunt.look(1)
    for said in (hunt.idea(1), hunt.pick(1), hunt.idea(1)):
        assert len(said) < 3000 and "This account saw all years" in said


def test_the_code_sees_only_the_search_part(world, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple] = []
    whole = makers.library_ideas  # only to have the module loaded before the patch
    assert whole
    from alpha_terminal.hunt import added

    kept = added.library_table

    def spy(idea: object, panel: object) -> pd.DataFrame:
        seen.append((panel.close.index[-1], {half(name) for name in panel.close}))
        return kept(idea, panel)

    monkeypatch.setattr(added, "library_table", spy)
    hunt.add("a good week", WEEK, "stocks", 5, *WHY)
    assert len(seen) > 1 and all(day <= CUT and halves == {0} for day, halves in seen)


def test_an_idea_written_after_second_looks_stands_in_its_own_list(world) -> None:
    hunt.start("funds", families=["calm"])
    work.step()
    before = summary.ranked(Store().ideas()).set_index("number")["corrected"].dropna()
    assert len(before)
    said = hunt.add("a good week", WEEK, "funds", 5, *WHY)
    assert "written after second looks were known" in said
    number = int(last()["number"])
    hunt.start("funds", families=["your own"])
    work.step()
    hunt.look(number)
    assert last()["clean"] == 0
    after = summary.ranked(Store().ideas()).set_index("number")["corrected"]
    assert after[before.index].tolist() == before.tolist()
    assert after[number] == pytest.approx(last()["look_p"])  # alone in the list of marked ideas
    assert "Written after second looks were known" in hunt.idea(number)
    # The looks on one ground say nothing about another one.
    hunt.add("a good week", WEEK, "stocks", 5, *WHY)
    assert last()["clean"] == 1


@pytest.mark.parametrize("with_source", [True, False])
def test_an_idea_that_a_normal_test_has_read_is_marked(world, with_source: bool) -> None:
    def factor(p):
        return p.close / p.close.shift(21)

    code = "def factor(p):\n        return p.close / p.close.shift(21)\n"
    panel_test(factor, name="a good month", panel=world, source=code if with_source else None)
    hunt.add("a good month", code, "funds", 5, *WHY)
    assert last()["clean"] == (0 if with_source else 1)
