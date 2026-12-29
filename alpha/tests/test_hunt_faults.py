"""The hunt says which markets of its group have a false price jump or a hole in their bars."""

from __future__ import annotations

import json
import shutil
import sqlite3
from html import unescape
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.hunt import makers, page, work
from alpha_terminal.hunt.store import Store
from hunt_world import no_skill, put_in_place

JUMP = "a one-day move over 50% up or 30% down"
GAP = "a gap over 7 days"
FAULTY, NEAR, LATE = "M000", "M001", "M002"
JUMP_DAY, FRIDAY = "2021-03-10", "2021-06-04"
LINES = [
    f"1 of 60 markets has {JUMP}: {FAULTY} (+60% on {JUMP_DAY}).",
    f"1 of 60 markets has {GAP}: {FAULTY} (10 days, from {FRIDAY}).",
]


def move(panel: SimpleNamespace, name: str, day: str, size: float) -> None:
    """The close of `day` is `size` over the one before it, and all later prices stay there."""
    place = panel.close.index.get_loc(pd.Timestamp(day))
    own = panel.close.columns.get_loc(name)
    factor = (1 + size) * panel.close.iat[place - 1, own] / panel.close.iat[place, own]
    for frame in (panel.open, panel.high, panel.low, panel.close):
        # The day still opens at the close before it.
        frame.iloc[place + (frame is panel.open) :, own] *= factor


def without_bars(panel: SimpleNamespace, name: str, first: str, last: str) -> None:
    for field in ("open", "high", "low", "close", "volume"):
        getattr(panel, field).loc[first:last, name] = np.nan


def group(faulty: bool = True) -> SimpleNamespace:
    """One market at the limits of the rule, one that begins late, and if `faulty` one over them."""
    panel = no_skill(seed=3, markets=60)
    move(panel, NEAR, "2021-03-10", 0.49)
    move(panel, NEAR, "2021-09-08", -0.29)
    without_bars(panel, NEAR, "2021-06-05", "2021-06-10")  # from a Friday to the next one
    without_bars(panel, LATE, "2019-01-01", "2020-02-02")
    if faulty:
        move(panel, FAULTY, JUMP_DAY, 0.60)
        without_bars(panel, FAULTY, "2021-06-05", "2021-06-13")  # a Friday to a Monday
    return panel


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Lets the hunt read a group, in one state folder for the whole test."""
    monkeypatch.setattr(makers, "TOSSES", 0)
    return lambda panel: put_in_place(monkeypatch, tmp_path / "state", panel)


def hunted(ground: str = "stocks", family: str = "calm") -> None:
    hunt.start(ground, families=[family])
    assert work.step().endswith(work.AT_ITS_END)


def page_text() -> str:
    return unescape(page.page_html(Store()))


def answers() -> tuple[str, str, str]:
    return hunt.status(), hunt.idea(1), page_text()


@pytest.fixture(scope="module")
def ended(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder of one hunt on the group with faults that ran to its end."""
    folder = tmp_path_factory.mktemp("ended") / "state"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(makers, "TOSSES", 0)
        put_in_place(patch, folder, group())
        hunted()
    return folder


@pytest.fixture
def faulty(ended: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A copy of that hunt, for one test."""
    monkeypatch.setattr(makers, "TOSSES", 0)
    shutil.copytree(ended, tmp_path / "state")
    put_in_place(monkeypatch, tmp_path / "state", group())


def test_every_answer_names_the_market_with_a_jump_and_a_gap(faulty) -> None:
    for text in answers():
        for line in LINES:
            assert text.count(line) == 1
        assert text.count(JUMP) == text.count(GAP) == 1


def test_no_number_choice_or_place_of_an_idea_moves(faulty) -> None:
    """The figures that the hunt gave on this group before it said a word on the bars."""
    ideas, mine = Store().ideas().set_index("number"), Store().hunt(1)
    assert len(ideas) == 36 and ideas["error"].isna().all()
    assert (json.loads(mine["chosen"]), mine["alike"]) == ([27, 9, 21, 32], 16)
    sharpes = {1: 0.0721237817, 18: -0.0609513946, 36: 0.0036049941}
    assert ideas["search_sharpe"][list(sharpes)].tolist() == pytest.approx([*sharpes.values()])
    assert ideas["search_low_cost"].mean() == pytest.approx(-0.007541789, abs=1e-6)
    looks = ideas["look_low_cost"].dropna()
    wanted = {9: 0.0169922129, 21: 0.0400003064, 27: -0.0039645044, 32: -0.0138925242}
    assert looks.to_dict() == pytest.approx(wanted)
    assert earlier_looks(read_rows(), "PANEL:stock|1d", "another look")[0] == 36


def test_a_hunt_from_before_says_nothing_until_its_next_step(faulty) -> None:
    said = answers()
    base = sqlite3.connect(Store().path)
    with base:
        base.execute("ALTER TABLE hunts DROP COLUMN faults")
    base.close()
    old = answers()
    assert not [text for text in old if JUMP in text or GAP in text]
    for before, after in zip(said[:2], old[:2], strict=True):
        without = [line for line in before.splitlines() if JUMP not in line and GAP not in line]
        assert after.splitlines() == without

    Store().set_hunt(1, state="searching")
    work.step()
    assert answers()[:2] == said[:2]


def test_the_newest_reading_of_the_group_counts(faulty, world) -> None:
    """Bars that were put right have no line; a second look the owner asks for is a reading too."""
    world(group(faulty=False))
    hunted(family="volume")
    assert Store().hunts()[-1]["hunt"] == 2
    assert not [text for text in answers() if JUMP in text or GAP in text]

    world(group())
    assert LINES[0] in hunt.look(1)
    for text in answers():
        assert text.count(LINES[0]) == text.count(LINES[1]) == 1


def test_coins_have_the_counts_and_no_name(world) -> None:
    world(group())
    hunted("coins")
    for text in answers():
        assert text.count(f"1 of 60 markets has {JUMP}.") == 1
        assert text.count(f"1 of 60 markets has {GAP}.") == 1
        assert FAULTY not in text


def test_each_group_has_its_own_lines(faulty, world) -> None:
    clean = group(faulty=False)
    move(clean, "M005", JUMP_DAY, -0.45)
    world(clean)
    hunted("funds")
    fund = f"1 of 60 markets has {JUMP}: M005 (-45% on {JUMP_DAY})."
    for text in (hunt.status(), page_text()):
        assert f"Stocks: {LINES[0]}" in text and f"Funds: {fund}" in text
    of_fund = int(Store().ideas(2)["number"].iloc[0])
    assert LINES[0] in hunt.idea(1) and fund not in hunt.idea(1)
    assert fund in hunt.idea(of_fund) and LINES[0] not in hunt.idea(of_fund)
