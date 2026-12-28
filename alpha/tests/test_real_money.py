"""The list for the day somebody wants real money: whole, short, and without a number of ours."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.real_money import before_real_money

FIRST = (
    "Nothing in ALPHA sends an order. This list is for the day somebody wants to change that. "
    "Such a change needs the owner's own yes, and this list filled in first."
)
# Each point, and how many empty lines it needs for the owner.
POINTS = {
    "Loss stops": 3,
    "Limits": 4,
    "A stop switch": 1,
    "Matching": 1,
    "Time on paper": 2,
    "What paper showed": 1,
    "A small first amount": 3,
    "Orders": 2,
    "Keys": 1,
    "Who decides": 1,
    "Tax and records": 1,
}


def parts() -> dict[str, str]:
    found = (part.partition("\n") for part in before_real_money().split("\n## ")[1:])
    return {heading: body for heading, _, body in found}


def test_it_starts_with_the_rule_and_is_short() -> None:
    said = before_real_money()
    assert said.split("\n")[0] == FIRST
    assert len(said.split("\n")) <= 90
    assert len(said) < 6_000


def test_every_point_has_its_heading() -> None:
    assert list(parts()) == list(POINTS)


@pytest.mark.parametrize("point", POINTS)
def test_every_point_says_why_and_how_it_is_checked_and_leaves_the_number_empty(point: str) -> None:
    lines = parts()[point].strip().split("\n")
    assert sum(line.startswith("- Why: ") for line in lines) == 1
    assert sum(line.startswith("- Checked: ") for line in lines) == 1
    yours = [line for line in lines if "Yours:" in line]
    assert len(yours) == POINTS[point]
    assert all(line.endswith(" Yours: ____") for line in yours)


def test_it_holds_no_number_of_ours_and_no_advice() -> None:
    said = before_real_money()
    assert not re.search(r"\d\s*%|[$€£¥]|\d\s*(?:USD|EUR|GBP|dollars?|euros?|pounds?)\b", said)
    assert "ALPHA gives no advice here; a licensed adviser can." in said


def test_reading_it_records_no_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    before_real_money()
    assert read_rows() == []


def test_the_panel_has_an_entry() -> None:
    (entry,) = [t for t in load_tools() if t.call == "alpha_terminal.real_money:before_real_money"]
    assert (entry.group, entry.name) == ("Learn", "Before any real money")
    assert entry.prompt.startswith("What must be in place before I use real money?")


def test_the_docs_point_to_the_shipped_page() -> None:
    line = (Path(__file__).parents[1] / "docs" / "before-real-money.md").read_text(encoding="utf-8")
    assert len(line.strip().split("\n")) == 1
    assert "alpha/terminal/alpha_terminal/before_real_money.md" in line
