"""A followed idea that has returns for a part of the look, and one that moves the opposite way."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from alpha.tests import test_hunt_held as held_tests
from alpha_terminal import hunt
from alpha_terminal.hunt import correct
from alpha_terminal.hunt.held import onto
from alpha_terminal.hunt.reading import CUT, part
from alpha_terminal.hunt.signals import Scores
from alpha_terminal.hunt.store import Store
from alpha_terminal.hunt.tried import idea_of, known_columns, try_idea

world = held_tests.world  # the fixture
WEEK = held_tests.WEEK
follow_script, looked = held_tests.follow_script, held_tests.looked
WHOLE = ("look_low_cost", "look_high_cost", "look_before", "look_from", "look_to", "look_days")
ON_THOSE = "What is left is read on those days only."


@pytest.fixture
def find(world) -> tuple[int, pd.Series, pd.DatetimeIndex]:
    """A ranking without a look, what it earned before costs, and the days its rows begin."""
    number = held_tests.searched(WEEK)
    own = held_tests.before_costs(number, world)
    return number, own, held_tests.shifted(own, world, 1)


def without_a_follow() -> dict:
    """The look of the same ranking that no followed idea stands beside."""
    return looked(held_tests.searched(f"{WEEK}# the same\n"))


def is_a_copy(row: dict, plain: dict, days: int) -> None:
    said = hunt.idea(row["number"])
    assert row["look_explained"] == 1 and row["look_p"] == 1
    assert "fully explained by My script" in said
    assert (
        "Compared with four known effects and the 1 idea you followed then. "
        f'"My script" has returns for {days} of these {plain["look_days"]} days. {ON_THOSE}'
    ) in said
    assert {name: row[name] for name in WHOLE} == {name: plain[name] for name in WHOLE}


# --- a part of the days ----------------------------------------------------------------------


def test_a_copy_with_the_last_100_days_is_found(find) -> None:
    number, own, begins = find
    plain = without_a_follow()
    follow_script(begins[-100:], own.iloc[-100:].tolist())
    is_a_copy(looked(number), plain, 100)


def test_a_copy_whose_last_70_days_are_not_written_is_found(find) -> None:
    number, own, begins = find
    plain = without_a_follow()
    follow_script(begins[:-70], own.iloc[:-70].tolist())
    is_a_copy(looked(number), plain, len(own) - 70)


def test_a_copy_that_names_the_day_a_row_ends_is_found(find, world) -> None:
    number, own, _ = find
    plain = without_a_follow()
    ends = held_tests.shifted(own, world, 2)
    follow_script(ends[200:400], own.iloc[200:400].tolist())
    is_a_copy(looked(number), plain, 200)


def test_other_moves_on_a_part_are_0_on_the_other_days(find, world) -> None:
    number, own, begins = find
    noise = pd.Series(np.random.default_rng(9).normal(0, 0.01, 100), index=begins[-100:])
    follow_script(noise.index, noise.tolist())
    row = looked(number)

    scores = Scores(part(world, "look", False, CUT))
    idea = idea_of(row)
    net = try_idea(idea, scores, after=CUT).reading.net
    known = known_columns(scores, idea.hold).loc[net.index]
    ends = held_tests.shifted(own, world, 2)
    begun = onto(noise, begins, own.index[0]).fillna(0.0).to_numpy()
    ended = onto(noise, ends, begins[0]).fillna(0.0).to_numpy()
    line = correct.line(net, known.assign(begun=begun, ended=ended))
    seen = [row[name] for name in ("look_left", "look_t", "look_p", "look_explained")]
    assert seen == pytest.approx(list(line[:4]), rel=1e-6)

    said = hunt.idea(number)
    assert f'"My script" has returns for 100 of these {len(own)} days.' in said
    assert "What is left is read" not in said


def test_a_gap_inside_is_0_and_said_nowhere(find) -> None:
    number, own, begins = find
    there = np.ones(len(own), dtype=bool)
    there[300:310] = False
    follow_script(begins[there], own[there].tolist())
    row = looked(number)
    assert 0.9 < row["look_explained"] < 1  # the ten days are read, and there it earned nothing
    assert "has returns for" not in hunt.idea(number)


def test_of_two_look_alikes_without_a_shared_day_the_stronger_one_decides(find) -> None:
    number, own, begins = find
    noise = np.random.default_rng(3).normal(0, own.std() / 2, 100)
    follow_script(begins[:100], (own.iloc[:100] + noise).tolist(), name="Weaker", follow="one")
    follow_script(begins[-100:], own.iloc[-100:].tolist(), name="Stronger", follow="two")
    row = looked(number)
    assert row["look_explained"] == 1 and row["look_by"].startswith("Stronger")
    said = hunt.idea(number)
    of = f"has returns for 100 of these {len(own)} days."
    assert f'"Weaker" {of} "Stronger" {of} {ON_THOSE}' in said


def test_two_look_alikes_are_read_on_the_days_that_both_have(find) -> None:
    number, own, begins = find
    follow_script(begins[:300], own.iloc[:300].tolist(), name="Early", follow="one")
    follow_script(begins[200:], own.iloc[200:].tolist(), name="Late", follow="two")
    row = looked(number)
    assert row["look_explained"] == 1 and row["look_p"] == 1
    said = hunt.idea(number)
    assert 'What is left is read only on the 100 days that "Early" and "Late" share.' in said
    assert ON_THOSE not in said


def test_a_look_from_before_these_words_keeps_its_own(find) -> None:
    number, own, begins = find
    follow_script(begins[-100:], own.iloc[-100:].tolist())
    row = looked(number)
    old = {name: json.loads(row["look_held"])[name] for name in ("compared", "missing", "itself")}
    Store().set_idea(number, look_held=json.dumps(old))
    said = hunt.idea(number)
    assert "the 1 idea you followed then." in said and "has returns for" not in said


def test_the_share_is_read_on_the_days_that_both_have(find) -> None:
    number, own, begins = find
    looked(number)
    follow_script(begins[-100:], own.iloc[-100:].tolist())
    assert (
        'It shares 100% of its moves with "My script", which you follow already '
        f"(on the 100 of {len(own)} days that both have)."
    ) in hunt.idea(number)


# --- the direction ---------------------------------------------------------------------------


def test_the_line_names_the_opposite_way() -> None:
    series = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0]
    other = pd.DataFrame({"calm": [-value for value in series]})
    against, along = correct.line(series, other), correct.line(series, -other)
    assert (against.by, along.by) == ("the opposite of calm", "calm")
    assert against[:4] == along[:4]


def test_the_texts_say_the_opposite_way(find) -> None:
    number, own, begins = find
    before = without_a_follow()["number"]
    follow_script(begins, (-own).tolist())
    looked(number)
    assert "fully explained by the opposite of My script" in hunt.idea(number)
    said = hunt.idea(before)
    assert '100% of its moves are the opposite of "My script", which you follow already.' in said
    assert "It shares" not in said
