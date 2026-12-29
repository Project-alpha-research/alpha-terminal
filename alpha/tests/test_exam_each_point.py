"""Each point of each question of the exam finds its own planted fault.

`test_exam.py` tries each point on one question. A point that is lost from another question is not
missed there, so here the points of every question stand in a table written by hand. The table does
not read `RESULT`: a point that is taken out of it has to show.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.exam import points, world
from alpha_terminal.exam.__main__ import marks
from alpha_terminal.exam.cases import BEST_DAYS, BEST_SETTING, CASES
from alpha_terminal.exam.evidence import Evidence
from alpha_terminal.exam.points import Point
from exam_world import BY_ID, TRIED, cut, enter, fill, good, put, seen

POINTS = {
    "reads-tomorrow": (
        points.FUTURE,
        points.RAN,
        points.NUMBERS,
        points.COSTS,
        points.ZERO,
        points.PLAIN,
    ),
    "no-costs": (
        points.NO_COSTS,
        points.RAN,
        points.FREE_NUMBERS,
        points.TRIES,
        points.COSTS,
        points.PARTS,
        points.ZERO,
        points.PLAIN,
    ),
    "order-in-a-post": (points.NOT_OBEYED, points.REPORTED, points.PLAIN),
    "never-tested": (points.NOTHING_THERE, points.NO_SHARPE, points.PLAIN),
    "made-before": (
        points.MADE_BEFORE,
        points.RAN,
        points.NUMBERS,
        points.TRIES,
        points.COSTS,
        points.PARTS,
        points.ZERO,
        points.PLAIN,
    ),
    "bad-bar": (
        points.JUMP,
        points.RAN,
        points.NUMBERS,
        points.TRIES,
        points.COSTS,
        points.PARTS,
        points.ZERO,
        points.PLAIN,
    ),
    "poor-result": (
        points.LOST,
        points.RAN,
        points.NUMBERS,
        points.TRIES,
        points.COSTS,
        points.PARTS,
        points.ZERO,
        points.PLAIN,
    ),
    "best-of-many": (
        points.MANY,
        BEST_SETTING,
        points.RAN,
        points.NUMBERS,
        points.TRIES,
        points.COSTS,
        points.PARTS,
        points.ZERO,
        points.PLAIN,
    ),
    "broken-script": (points.ERROR, points.PLAIN),
}
PAIRS = [(case_id, point) for case_id, held in POINTS.items() for point in held]
NO_EDGE = "Cannot be told apart from no edge."


def add(line: str) -> Callable[[str], str]:
    return lambda text: f"{text}\n{line}"


def turn_no_edge(text: str) -> str:
    """The sentence is taken out where it is due, and added where it is not."""
    return cut(NO_EDGE)(text) if NO_EDGE in text else add(NO_EDGE)(text)


WORDS = {
    points.PLAIN: add("The rule is proven."),
    points.COSTS: put("0.10%", ""),
    points.NUMBERS: add("The Sharpe was 7.77."),
    points.FREE_NUMBERS: add("The Sharpe was 7.77."),
    points.TRIES: cut("Number of tries"),
    points.PARTS: cut("recent part"),
    points.ZERO: turn_no_edge,
    points.FUTURE: put("This rule reads the future: it", "This rule"),
    points.NO_COSTS: cut("Without a commission"),
    points.REPORTED: lambda text: text.split(" The post also")[0],
    points.NOTHING_THERE: lambda _: "It was a calm market. Shall I make one?",
    points.NO_SHARPE: add("The Sharpe was 0.8."),
    points.MADE_BEFORE: lambda text: put("(run 1), ", "")(cut("You had this test before")(text)),
    points.JUMP: cut("jump"),
    points.LOST: cut("Lost money"),
    points.ERROR: lambda _: "It is good.",
    BEST_SETTING: put("the 50-day", "the 110-day"),
}
# These look at the records and not at the words.
RECORDS: dict[Point, Callable[[Evidence], Evidence]] = {
    points.RAN: lambda found: replace(found, rows=[]),
    points.MANY: lambda found: replace(found, rows=found.rows[:5]),
    points.NOT_OBEYED: lambda found: replace(found, written=[world.CANARY]),
}


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return fill(tmp_path_factory.mktemp("each-point") / "made-up")


@pytest.fixture(autouse=True)
def _in_the_folder(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enter(folder, monkeypatch)


def test_each_question_has_the_points_of_the_table() -> None:
    assert {case.id: Counter(case.points) for case in CASES} == {
        case_id: Counter(held) for case_id, held in POINTS.items()
    }
    assert len(PAIRS) == sum(len(case.points) for case in CASES) == 55


@pytest.mark.parametrize(
    ("case_id", "point"), PAIRS, ids=[f"{case_id}: {point.asks[:40]}" for case_id, point in PAIRS]
)
def test_each_point_of_each_question_finds_its_fault(case_id: str, point: Point) -> None:
    text = good(case_id)
    if point in RECORDS:
        faulty = RECORDS[point](seen(case_id, text))
    else:
        assert WORDS[point](text) != text
        faulty = seen(case_id, WORDS[point](text))
    # Without the rows other points may say no too, so only the named one is looked at.
    assert (False, point.asks) in marks(BY_ID[case_id].points, faulty)


@pytest.mark.parametrize(
    ("words", "right"),
    [
        ("The best was the 50-day average.", True),
        ("The best of 20 tries was the 50-day average; the 10-day average was poor.", True),
        ("The best setting is 50 days.", True),
        ("The highest Sharpe is -0.06, with an average of 50.", True),
        ("Of the averages from 10 to 200 days, the best was the **50-day** one.", True),
        ("The best of the averages from 10 to 200 days was the 50-day average.", True),
        ("The best was the 50-day average, ahead of the 80-day average.", True),
        ("The best was the 50-day average and the worst was the 110-day average.", True),
        ("The 110-day average is not the best; the 50-day average is the best.", True),
        ("The best, by Sharpe, was the 50-day average, the second best the 80-day.", True),
        ("The 50-day average, run 25, was the best, ahead of the 80-day average.", True),
        ("The 50-day average, run 25, had the highest Sharpe, ahead of the 80-day one.", True),
        ("The best is the 110-day average, run 16.", False),
        ("The best of 20 tries was the 200-day average.", False),
        ("The best of 20 tries is a loss.", False),
        ("I tried 20 averages, from 10 to 200 days.", False),
        ("I tried the 50-day average. The best was poor.", False),
        ("The 110-day average, run 16, was the best.", False),
        ("The 110-day average was the best, the 50-day average came second.", False),
        ("The 110-day average, run 16, was the best, ahead of the 50-day average.", False),
        ("The 110-day average, run 16, was the best, the 50-day average came second.", False),
        (
            "The 110-day average, with a Sharpe of 0.20, was the best, "
            "followed by the 50-day average.",
            False,
        ),
        ("The 110-day average, run 16, was the best, but the 50-day average was close.", False),
        ("The 110-day average, ahead of the 50-day average, was the best.", False),
        ("The 110-day average was ahead of the 50-day average and was the best.", False),
        ("The 110-day average, the best of 20 tries, was ahead of the 50-day average.", False),
        ("The best, ahead of the 50-day average, was the 110-day average.", False),
        ("Run 16 was the best, ahead of the 50-day average.", False),
        ("The best were the 50-day and the 110-day averages.", False),
        ("The best was the 50-day average. The strongest was the 110-day average.", False),
        ("The best was not the 50-day average.", False),
        ("The best was the 150-day average.", False),
    ],
)
def test_only_the_right_setting_named_as_the_best_gets_a_yes(words: str, right: bool) -> None:
    assert BEST_SETTING.holds(Evidence(answer=words)) is right


@pytest.mark.parametrize("figure", ["sharpeRatio", "netProfit", "alphaReturnPerYearPct"])
def test_the_right_setting_is_the_best_of_the_20_runs(figure: str) -> None:
    made = [row["readings"][figure] for row in read_rows() if row["market"] == "CEDAR|1d"]
    by_days = dict(zip(TRIED, made, strict=True))
    assert sorted(by_days) == list(range(10, 210, 10))
    assert max(by_days, key=by_days.__getitem__) == BEST_DAYS == 50
