"""The daily watch: its maths by hand, and its false alarms counted on redrawn history."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.watch import LOOKS, drift, limits, watch

from alpha_validation.bootstrap import stationary_bootstrap_indices

SIDES = {"result": ("ret", -1), "more": ("held", 1), "less": ("held", -1)}


def history(seed: int, days: int, gain: float = 0.0006) -> pd.DataFrame:
    """A rule that is in the market about half the time, for about 20 bars each time."""
    rng = np.random.default_rng(seed)
    held = np.cumsum(rng.random(days) < 0.05) % 2
    return pd.DataFrame({"ret": held * rng.normal(gain, 0.01, days), "held": held * 1.0})


def redrawn(past: pd.DataFrame, rng: np.random.Generator, length: int) -> pd.DataFrame:
    rows = stationary_bootstrap_indices(
        len(past), mean_block=60, n_resamples=1, rng=rng, length=length
    )
    return past.iloc[rows[0]].reset_index(drop=True)


def test_drift_by_hand():
    days = [0.0, 0.0, -1.0, -1.0, 1.0]
    assert drift(days, 0.0, 1.0, -1).tolist() == [0, 0, 1, 2, 1]
    assert drift(days, 0.0, 1.0, 1).tolist() == [0, 0, 0, 0, 1]
    assert drift([3.0, 3.0], 1.0, 2.0, 1).tolist() == [1, 2]


def test_false_alarms_over_a_whole_watch_are_as_rare_as_stated():
    past, alarms = history(1, 1000), 0
    for trial in range(100):
        rng = np.random.default_rng(trial)
        test, now = redrawn(past, rng, 1000), redrawn(past, rng, LOOKS)
        found = limits(test, SIDES, block=60, seed_text=str(trial))
        assert found is not None and found.rate <= 0.05
        alarms += int(watch(now, SIDES, found)["first"].notna().any())
    assert 1 <= alarms <= 10


def test_a_planted_change_is_found_after_it_begins_and_in_its_own_measure():
    past = history(1, 2000)
    found = limits(past, SIDES, block=60, seed_text="a")
    now = pd.concat([history(3, 60), history(4, 190, gain=-0.008)], ignore_index=True)
    seen = watch(now, SIDES, found)
    assert seen.loc["result", "first"] > 60
    assert seen.loc[["more", "less"], "first"].isna().all()


def test_a_later_day_never_moves_an_earlier_finding():
    found = limits(history(1, 2000), SIDES, block=60, seed_text="a")
    now = pd.concat([history(3, 60), history(4, 190, gain=-0.008)], ignore_index=True)
    first = int(watch(now, SIDES, found).loc["result", "first"])
    assert pd.isna(watch(now[:first], SIDES, found).loc["result", "first"])
    assert watch(now[: first + 1], SIDES, found).loc["result", "first"] == first


def test_after_a_full_watch_the_next_one_begins_at_zero():
    found = limits(history(1, 2000), SIDES, block=60, seed_text="a")
    now = history(5, LOOKS + 1)
    assert watch(now[:LOOKS], SIDES, found)["days"].tolist() == [LOOKS] * 3
    assert watch(now, SIDES, found)["days"].tolist() == [1] * 3


def test_an_earlier_watch_can_be_read_again_after_a_new_one_began():
    found = limits(history(1, 2000), SIDES, block=60, seed_text="a")
    loss = pd.concat([history(3, 60), history(4, 190, gain=-0.008)], ignore_index=True)
    first = watch(loss, SIDES, found).loc["result", "first"]
    quiet = history(5, 100)
    now = pd.concat([loss, quiet], ignore_index=True)
    present = watch(now, SIDES, found)
    assert present["days"].tolist() == [100] * 3
    assert present["first"].isna().all()
    alone = watch(quiet, SIDES, found)
    assert present["height"].tolist() == alone["height"].tolist()  # nothing is carried over
    pd.testing.assert_frame_equal(present, watch(now, SIDES, found, 2))
    earlier = watch(now, SIDES, found, 1)
    assert earlier.loc["result", "first"] == first > 60
    pd.testing.assert_frame_equal(earlier, watch(loss, SIDES, found))


def test_a_measure_that_does_not_vary_is_left_out_and_a_short_test_has_no_limits():
    always = history(1, 2000).assign(held=1.0)
    assert list(limits(always, SIDES, block=60, seed_text="a").level) == ["result"]
    assert limits(always.assign(ret=0.0), SIDES, block=60, seed_text="a") is None
    assert limits(history(1, 249), SIDES, block=60, seed_text="a") is None


def test_the_same_question_gives_the_same_limits():
    past = history(1, 600)
    one, two = (limits(past, SIDES, block=20, seed_text="x") for _ in range(2))
    assert one == two
    assert limits(past, SIDES, block=20, seed_text="y").level != pytest.approx(one.level)
