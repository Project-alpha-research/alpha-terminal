"""The ideas you follow beside a find: every kind is a column, on days that fit, and said so."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.follow.book import journal
from alpha_terminal.hunt import bred, makers, work
from alpha_terminal.hunt.held import HeldIdeas, onto, script_days
from alpha_terminal.hunt.reading import CUT, part
from alpha_terminal.hunt.signals import Scores
from alpha_terminal.hunt.store import Store
from alpha_terminal.hunt.tried import idea_of, try_idea
from alpha_terminal.research.bars_store import BarsStoreError
from hunt_world import no_skill, put_in_place
from paper_steps import Steps

WEEK = "def factor(p):\n    return p.close / p.close.shift(7)\n"
VOLUME = "def factor(p):\n    return p.volume.rolling(20).mean()\n"
SECONDS = pd.Timedelta(seconds=1)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(makers, "TOSSES", 0)
    # The looks come only when a test asks for them, so each one knows who was followed then.
    monkeypatch.setattr(work, "choose", lambda *args: (1, []))
    panel = no_skill(seed=4, markets=40)
    put_in_place(monkeypatch, tmp_path / "state", panel)
    return panel


def searched(code: str, ground: str = "funds") -> int:
    """Add a ranking held 5 days and let the hunt read it; its number."""
    hunt.add("a ranking", code, ground, 5, "Because.", "none of these")
    hunt.start(ground, families=["your own"])
    work.step()
    return int(Store().ideas()["number"].max())


def looked(number: int) -> dict:
    hunt.look(number)
    return Store().idea(number)


def held_columns(row: dict) -> list[str]:
    return [name for name in json.loads(row["look_known"]) if "followed" in name]


def before_costs(number: int, panel: object) -> pd.Series:
    """The idea's own series after the cut, on funds, which are not split by markets."""
    scores = Scores(part(panel, "look", False, CUT))
    return try_idea(idea_of(Store().idea(number)), scores, after=CUT, cost=0.0).reading.gross


def follow_script(
    days: pd.DatetimeIndex,
    returns: Sequence[float],
    start: str = "",
    name: str = "My script",
    follow: str = "abc",
) -> dict:
    """Put a followed script with these stored returns into the journal."""
    result = {"ts": ((days - pd.Timestamp(0)) // SECONDS).tolist(), "returns": list(returns)}
    plan = {"type": "start", "follow": follow, "idea": "x", "name": name, "run": 7}
    plan |= {"kind": "run", "symbol": "SPY", "options": {"commission_pct": 0.1}}
    plan |= {"start": start or f"{days[-1]:%Y-%m-%d}", "result_sha256": store_result(result)}
    journal().add(lambda rows: [plan])
    return plan


def shifted(series: pd.Series, panel: object, by: int) -> pd.DatetimeIndex:
    calendar = panel.close.index
    return calendar[calendar.get_indexer(series.index) + by]


# --- the columns -----------------------------------------------------------------------------


def test_an_idea_held_on_another_ground_is_a_column(world) -> None:
    """Both grounds are cut in the same halves and hold the same bars: the series are equal."""
    held = searched(WEEK, "small")
    hunt.pick(held, name="Small week")
    row = looked(searched(WEEK, "stocks"))
    assert held_columns(row) == [f"Small week (idea {held}, followed)"]
    assert row["look_explained"] == 1 and row["look_p"] == 1
    said = hunt.idea(row["number"])
    assert f"fully explained by Small week (idea {held}, followed)" in said
    assert "Compared with four known effects and the 1 idea you followed then." in said


def test_a_ground_without_bars_is_named_and_the_look_counts(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    hunt.pick(searched(WEEK, "small"), name="Small week")
    number = searched(WEEK, "stocks")

    def load(ground: object) -> object:
        if ground.name == "small":
            raise BarsStoreError("The bars library is empty.")
        return world

    monkeypatch.setattr(makers.Ground, "load", load)
    row = looked(number)
    assert row["look_p"] < 1 and held_columns(row) == []
    said = hunt.idea(number)
    assert (
        "Compared with four known effects only. "
        'Not compared with "Small week": The bars library is empty.'
    ) in said
    assert "It shares" not in said


@pytest.mark.parametrize("by", [1, 2])
def test_a_followed_script_is_a_column_of_the_day_a_row_begins_and_ends(world, by: int) -> None:
    number = searched(WEEK)
    own = before_costs(number, world)
    follow_script(shifted(own, world, by), own.tolist())
    row = looked(number)
    assert len(held_columns(row)) == 2
    assert all(name.startswith("My script (run 7, followed)") for name in held_columns(row))
    assert row["look_explained"] == 1 and row["look_p"] == 1
    assert "fully explained by My script" in hunt.idea(number)


def test_a_script_of_other_moves_explains_little(world) -> None:
    number = searched(WEEK)
    plain = looked(searched(f"{WEEK}# the same\n"))
    own = before_costs(number, world)
    noise = np.random.default_rng(9).normal(0, 0.01, len(own))
    follow_script(shifted(own, world, 1), noise.tolist())
    row = looked(number)
    assert len(held_columns(row)) == 2
    assert row["look_explained"] - plain["look_explained"] < 0.05
    said = hunt.idea(plain["number"])
    share = said.split('% of its moves are the opposite of "My script", which you follow')[0]
    assert float(share.split()[-1]) < 5


def test_followed_formulas_of_the_search_are_one_question_to_the_lab(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each question starts the lab, so the idea that is looked at is in the same one."""
    asked = []

    def lab_once(program: str, payload: dict, limit: int) -> dict:
        asked.append(payload["texts"])
        return {"tables": [payload["inputs"]["volume_rel"] for _ in payload["texts"]]}

    monkeypatch.setattr(bred, "run_lab", lab_once)
    ground = makers.GROUNDS["funds"]
    state = {"search": {"cache": {"a": 0.3, "b": 0.2, "c": 0.1}}, "random": {}}
    first, second, third = (i for i in bred.ideas_of(ground, state) if i.hold == 5)
    plans = {
        idea.key: {"kind": "hunt", "symbol": "funds", "name": idea.name, "of_hunt": asdict(idea)}
        | {"number": number}
        for number, idea in enumerate((first, second), 1)
    }
    scores = Scores(part(world, "look", False, CUT))
    held = HeldIdeas(plans, [], ground, scores)
    held.make([third])
    assert [sorted(texts) for texts in asked] == [["a", "b", "c"]]
    beside = held.beside(try_idea(third, scores, after=CUT, cost=0.0).reading.gross)
    assert list(beside.columns) == [first.key, second.key] and beside.missing == []
    assert len(asked) == 1


# --- the days --------------------------------------------------------------------------------


def test_two_returns_of_one_day_are_one_and_paper_days_follow_the_start(world) -> None:
    hours = pd.DatetimeIndex(["2024-01-02 10:00", "2024-01-02 15:00", "2024-01-03", "2024-01-04"])
    plan = follow_script(hours, [0.01, 0.02, 0.03, 0.5], start="2024-01-03")
    day = {"type": "day", "follow": "abc", "day": "2024-01-04", "position": "long", "return": 0.04}
    now = {"position": "long", "return": 0.05}
    changed = {"type": "changed", "follow": "abc", "day": "2024-01-04", "was": now, "now": now}
    changed["counts"] = now
    found = script_days(plan, [plan, day, changed])
    assert found.index.tolist() == list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    assert found.tolist() == pytest.approx([0.0302, 0.03, 0.05])
    # `now` also holds what the script wrote afterwards, so the reading in time is the one.
    changed["counts"] = {"position": "none", "return": 0.01}
    assert script_days(plan, [plan, day, changed]).iloc[-1] == pytest.approx(0.01)


def paper_made(name: str) -> float:
    """What the days after the start of a followed script make together."""
    rows = journal().read()[0]
    (plan,) = [row for row in rows if row["type"] == "start" and row["name"] == name]
    days = script_days(plan, rows)
    return float((1 + days[days.index > plan["start"]]).prod() - 1)


def test_paper_days_are_read_in_time(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps = Steps(monkeypatch)
    steps.follow("A", "B", "C")
    steps.each_day()
    assert [paper_made(name) for name in "ABC"] == pytest.approx([0.0, 0.0, 0.10])


def test_a_first_wrong_close_leaves_the_whole_move_as_it_was(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = Steps(monkeypatch)
    steps.follow("Long")
    for sent in ((100,), (100, 110), (100, 100, 110)):
        steps.scan(*sent)
    assert paper_made("Long") == pytest.approx(0.10)


def test_a_weekend_goes_into_the_next_day_and_a_missing_day_is_empty() -> None:
    friday, monday = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")
    week = pd.date_range(friday, monday)
    coin = pd.Series([0.5, 0.01, 0.02, 0.03], index=week)
    assert onto(coin, pd.DatetimeIndex([monday]), friday).tolist() == pytest.approx([0.06])
    stock = pd.Series([0.04, 0.05], index=[friday, monday])
    found = onto(stock, week, pd.Timestamp("2024-01-04"))
    assert found.fillna(0.0).tolist() == [0.04, 0.0, 0.0, 0.05]
    assert found.count() == 2


def test_later_days_move_no_earlier_row() -> None:
    days = pd.bdate_range("2024-01-01", periods=10)
    held = pd.Series(0.01, index=pd.date_range("2024-01-01", "2024-01-20"))
    later = held.where(held.index <= days[5], 9.0)
    before = pd.Timestamp("2023-12-31")
    first, second = (onto(series, days, before) for series in (held, later))
    assert first.iloc[:6].tolist() == second.iloc[:6].tolist()
    assert first.iloc[6] != second.iloc[6]


# --- the words -------------------------------------------------------------------------------


def test_a_script_of_few_days_is_no_column_and_the_text_says_so(world) -> None:
    number = searched(WEEK)
    own = before_costs(number, world)
    follow_script(shifted(own, world, 1)[100:112], own.iloc[100:112].tolist())
    row = looked(number)
    assert held_columns(row) == []
    said = hunt.idea(number)
    why = f"it has returns for 12 of these {row['look_days']:,} days."
    assert f'known effects only. Not compared with "My script": {why}' in said
    assert "known effects explain" in said and "It shares" not in said


def test_the_words_with_no_one_and_a_failing_idea(world) -> None:
    alone = looked(searched(WEEK))["number"]
    assert "Compared with four known effects; you followed no idea then." in hunt.idea(alone)
    old = Store()
    old.set_idea(alone, look_held=None)  # a look from before these words were stored
    assert "Compared with" not in hunt.idea(alone) and "Beside known effects" in hunt.idea(alone)

    hunt.pick(alone, name="Week")
    second = searched(VOLUME)
    looked(second)
    said = hunt.idea(second)
    assert "Compared with four known effects and the 1 idea you followed then." in said
    assert "known effects and the ideas you followed explain " in said

    # An idea whose code fails now is named, and the other one is still a column.
    fails = (
        "def factor(p):\n    import os\n"
        "    if not os.path.exists(MARK):\n        raise ValueError('no mark')\n"
        "    return p.close\n"
    )
    mark = work.hunt_folder() / "mark"
    mark.touch()
    hunt.pick(searched(fails.replace("MARK", repr(str(mark)))), name="Breaks")
    mark.unlink()
    third = searched(f"{VOLUME}# the same\n")
    looked(third)
    said = hunt.idea(third)
    assert "Compared with four known effects and 1 of the 2 ideas you followed then." in said
    assert 'Not compared with "Breaks": its code raised ValueError: no mark.' in said


# --- the pick --------------------------------------------------------------------------------


def test_a_pick_says_how_much_is_held_already(world) -> None:
    first = searched(WEEK)
    assert "It shares" not in hunt.pick(first, name="Week")
    # The idea itself is followed now, and it is never beside itself.
    assert "It shares" not in hunt.idea(first)

    twin, other = searched(f"{WEEK}# the same\n"), searched(VOLUME)
    link = np.corrcoef(before_costs(first, world), before_costs(other, world))[0, 1]
    before, rows = Store().ideas().set_index("number"), read_rows()
    said = hunt.pick(other, name="Volume")
    assert f'It shares {link**2 * 100:.0f}% of its moves with "Week", which you follow' in said
    # The followed idea that shares most is the one that is named.
    said = hunt.pick(twin, name="Twin")
    assert 'It shares 100% of its moves with "Week", which you follow already.' in said
    after = Store().ideas().set_index("number")
    pd.testing.assert_frame_equal(before.drop(columns="state"), after.drop(columns="state"))
    assert read_rows() == rows


def test_a_pick_goes_on_when_a_held_idea_fails(world, monkeypatch: pytest.MonkeyPatch) -> None:
    hunt.pick(searched(WEEK), name="Week")
    number = searched(VOLUME)

    def fails(*args: object, **more: object) -> None:
        raise ValueError("no")

    monkeypatch.setattr("alpha_terminal.hunt.held.try_idea", fails)
    said = hunt.pick(number, name="Volume")
    assert '"Volume" (idea 2) is followed on paper after' in said and "It shares" not in said


def test_a_look_made_before_the_pick_stays_and_its_text_says_the_share(world) -> None:
    first, second = searched(WEEK), searched(VOLUME)
    looked(first)
    before = looked(second)
    assert "It shares" not in hunt.idea(second)
    hunt.pick(first, name="Week")
    assert Store().idea(second) == before
    assert 'with "Week", which you follow already.' in hunt.idea(second)
    assert "you followed no idea then" in hunt.idea(second)
