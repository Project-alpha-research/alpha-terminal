"""What stands under a setup record: versions by size, a filter's difference, a rare setup."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas.library import Run, find_record
from alpha_terminal.ideas.setup_notes import (
    ANY_WORDS,
    FILTER_WORDS,
    few_matches,
    filter_difference,
    filter_lines,
    has_filter,
    in_order_of_size,
)
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.setup_lab.blocks import block_days, paired_range
from alpha_terminal.setup_lab.study import forward_returns

pytestmark = pytest.mark.usefixtures("state")

BARS = 900


@pytest.fixture
def walk() -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.0002, 0.02, BARS)))
    days = pd.bdate_range("2018-01-01", periods=BARS).as_unit("s").asi8
    return pd.DataFrame(
        {"ts": days, "open": np.r_[100.0, close[:-1]], "high": close * 1.03, "low": close * 0.97}
        | {"close": close, "volume": 1000.0}
    )


def on(*bars: int) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda df: np.isin(np.arange(len(df)), bars)


def look(df: pd.DataFrame, *bars: int) -> dict:
    return setup_lab(df, on(*bars), symbol="AAA", horizons=(5, 20)).data


HEAVY = tuple(range(20, 860, 40))
USUAL = tuple(range(35, 860, 60))


FILTER = ["heavy", "usual", "any"]


def run_with(versions: list) -> Run:
    run = find_record("big-move-by-volume").run
    return run.model_copy(update={"versions": versions})


def test_numbers_go_by_size_and_texts_as_they_stand() -> None:
    assert in_order_of_size([10, 5, 15, 20, 25]) == [5, 10, 15, 20, 25]
    assert in_order_of_size([1.5, 1, 0.5]) == [0.5, 1, 1.5]
    assert in_order_of_size(["heavy", "usual", "any"]) == ["heavy", "usual", "any"]
    assert has_filter(["heavy", "usual", "any"])
    for others in ([10, 5, 15], ["heavy", "any"], ["a", "b", "c"], []):
        assert not has_filter(others)


def test_the_difference_is_that_of_the_two_means(walk: pd.DataFrame) -> None:
    heavy, usual = look(walk, *HEAVY), look(walk, *USUAL)
    for h in (5, 20):
        found = filter_difference("x", walk, heavy, usual, h)
        own, other = heavy["horizons"][h], usual["horizons"][h]
        assert found["diff"] == pytest.approx(own["mean"] - other["mean"], abs=1e-12)
        assert found["counts"] == (own["n"], other["n"])
        low, high = found["range"]
        assert low < found["diff"] < high
        assert filter_difference("x", walk, heavy, usual, h) == found
        # The range is that of `paired_range` on the complete matches, asked for once more here.
        positions, eligible = forward_returns(walk, 0, h, heavy["commission_pct"])
        returns = np.full(BARS, np.nan)
        returns[positions] = eligible
        masks = [
            np.isin(np.arange(BARS), [p for p in side["match_bars"] if p < BARS - h])
            for side in (heavy, usual)
        ]
        ts = walk["ts"].to_numpy()
        seed = f"filter|x|AAA|{h}|7"
        again, _ = paired_range(ts, returns, returns, *masks, block_days(h), seed)
        assert found["range"] == again
    assert len(read_rows()) == 2  # the two looks; the comparison is none


def test_a_match_without_its_whole_horizon_is_left_out(walk: pd.DataFrame) -> None:
    late = look(walk, 100, 500, BARS - 8)
    found = filter_difference("x", walk, late, look(walk, *USUAL), 20)
    assert found["counts"][0] == 2
    assert filter_difference("x", walk, late, look(walk, *USUAL), 5)["counts"][0] == 3


def test_later_bars_move_no_difference_of_complete_matches(walk: pd.DataFrame) -> None:
    early, late = (100, 300), (200, 400)
    changed = walk.copy()
    changed.loc[450:, ["open", "high", "low", "close"]] *= 3
    first, second = (
        filter_difference("x", df, look(df, *early), look(df, *late), 5) for df in (walk, changed)
    )
    assert first == second


def lines_of(walk: pd.DataFrame, versions: list, looks: dict[str, dict]) -> list[str]:
    run = run_with(versions)
    return filter_lines("x", run, {"AAA": walk}, [("AAA", v, data) for v, data in looks.items()])


def test_the_lines_name_both_sides(walk: pd.DataFrame) -> None:
    looks = {"heavy": look(walk, *HEAVY), "usual": look(walk, *USUAL)}
    first, five, twenty, last = lines_of(walk, FILTER, looks)
    assert (first, last) == (FILTER_WORDS, ANY_WORDS)
    assert five.startswith('AAA h=5: "heavy" less "usual" ')
    assert twenty.startswith('AAA h=20: "heavy" less "usual" ')
    counts = [looks[side]["horizons"][5]["n"] for side in ("heavy", "usual")]
    assert five.endswith(f"; n={counts[0]} and {counts[1]}.")
    assert " 95% range " in five
    assert lines_of(walk, FILTER, {"heavy": looks["heavy"]}) == []
    assert lines_of(walk, [5, 10], looks) == []


def test_an_empty_side_and_one_stretch_of_days_are_sentences(walk: pd.DataFrame) -> None:
    empty = {"heavy": look(walk, *HEAVY), "usual": look(walk)}
    line = lines_of(walk, FILTER, empty)[1]
    assert 'no difference, because "usual" has no complete match' in line
    assert "range" not in line
    # One match on each side and on the same day: one block, so nothing can be drawn again.
    near = {"heavy": look(walk, 300), "usual": look(walk, 300)}
    said = lines_of(walk, FILTER, near)[1:-1]
    assert len(said) == 2
    assert all("no range, because the matches lie too close together in time" in s for s in said)


def test_nine_matches_on_a_side_give_a_difference_and_no_range(walk: pd.DataFrame) -> None:
    nine = look(walk, *HEAVY[:9])
    found = filter_difference("x", walk, nine, look(walk, *USUAL), 5)
    assert (found["counts"], found["range"]) == ((9, 14), None)
    assert found["diff"] is not None
    line = lines_of(walk, FILTER, {"heavy": nine, "usual": look(walk, *USUAL)})[1]
    assert "%, no range, because a side has fewer than 10 matches; n=9 and 14." in line


def test_a_side_that_is_true_often_is_read_as_its_trades(walk: pd.DataFrame) -> None:
    often = look(walk, *range(0, BARS, 5))
    found = filter_difference("x", walk, often, look(walk, *USUAL), 20)
    assert found["counts"][0] == often["horizons"][20]["n"] == 44
    assert found["diff"] == pytest.approx(
        often["horizons"][20]["mean"] - look(walk, *USUAL)["horizons"][20]["mean"], abs=1e-12
    )
    last = lines_of(walk, FILTER, {"heavy": often, "usual": look(walk, *USUAL)})[-1]
    assert "counted by itself" in last and "joins" not in last


def test_the_hint_for_a_rare_setup() -> None:
    def with_matches(count: int) -> dict:
        return {"match_bars": list(range(0, 20 * count, 20))}

    rare, common = find_record("jump-on-heavy-volume"), find_record("sweep-of-low")
    said = 'Few matches here. Ask for all stocks: run_idea("jump-on-heavy-volume", group="stocks").'
    assert few_matches(rare, [with_matches(3)]) == [said]
    assert few_matches(rare, [with_matches(30), with_matches(3)]) == [said]
    assert few_matches(rare, [with_matches(10)]) == []
    assert few_matches(rare, [with_matches(30)]) == []
    assert few_matches(common, [with_matches(3)]) == []
    # As trades, the horizon with the fewest is read, not the number of days.
    for fewest, hint in ((9, [said]), (10, [])):
        rows = {5: {"n": 40}, 20: {"n": fewest}}
        often = with_matches(40) | {"counted": "trades", "horizons": rows}
        assert few_matches(rare, [often]) == hint
