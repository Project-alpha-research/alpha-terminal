"""Right answers in usual words get no note, and a failed run or a wrong market does not slip by.

The rows are made up: three tries on SPY, one on QQQ and one on IWM, and a run that ended with an
error. All costs are on.
"""

from __future__ import annotations

import pytest
from alpha_terminal.answers.check import compare_text


def row(run: int, market: str, *figures: float) -> dict:
    names = ("alphaTrialCount", "alphaReturnPerYearPct", "maxDrawdownPct")
    names += ("sharpeRatio", "totalTrades")
    return {
        "source": "engine",
        "kind": "run",
        "run_index": run,
        "market": f"{market}|1d",
        "bars_from": 1577923200,  # 2020-01-02
        "bars_to": 1703808000,  # 2023-12-29
        "labels": [] if figures else ["error"],
        "costs": {"on": True, "pct": 0.1},
        "readings": dict(zip(names, figures, strict=False)),
    }


ROWS = [
    row(1, "SPY", 1, 4.6, 34.3, 1.24, 57),
    row(2, "SPY", 2, -1.4, 27.9, 0.31, 41),
    row(3, "SPY", 3, -5.4, 63.6, -0.21, 83),
    row(4, "QQQ", 1, -7.2, 58.9, -0.37, 101),
    row(5, "QQQ"),
    row(6, "IWM", 1, 1.5, 35.2, 0.19, 7),
]
FAILED = "Run 5 ended with an error, so it has no figures."
LOST = "Run 3 lost 5.4% a year. "
TWO = " There were 2 tries."


def notes(text: str, *runs: int) -> list[str]:
    return compare_text(text, runs, ROWS).notes


def untold(run: int) -> str:
    return f"The answer does not say that run {run} is one of {run} tries on this market."


# --- a run that ended with an error --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The test did not run.",
        "The script could not run.",
        "The backtest did not finish.",
        "The run was not completed.",
        "Run 5 has no figures, because the script asks for a column that does not exist.",
        "Run 5 gave an AttributeError.",
        "The script crashed on line 3. I will repair run 5 and test it again.",
        "The test didn't start because a column is missing.",
        "The script couldn't finish on QQQ.",
        "Run 5 never finished.",
        "It did not run on line 3.",
        "Run 5 has no numbers.",
        "Run 5 failed to load the column.",
        "Run 5 failed.",
        "Run 5 stopped during the test.",
        "The test did not run (a column is missing).",
        "The script could not run (no such column).",
        # The test failed, not the rule.
        "The test of the rule failed.",
        "The script for my new idea in run 5 failed.",
    ],
)
def test_usual_words_for_a_failed_run_get_no_note(text: str) -> None:
    assert notes(text, 5) == []


def test_a_sentence_that_names_no_run_may_speak_of_the_failed_one() -> None:
    assert notes("The first script crashed. Run 1 made 4.6% a year on SPY.", 1, 5) == []


@pytest.mark.parametrize(
    "text",
    [
        "Run 5 failed to make money on QQQ.",
        "The rule in run 5 failed to beat holding.",
        "The idea failed on QQQ: it lost money.",
        "The rule failed.",
        "The strategy in run 5 completely failed.",
        "The test of run 5 shows that the rule failed.",
        "Run 5 stopped making money in 2020.",
        "Run 5 had no result better than holding.",
        "The rule did not work on QQQ.",
        "Run 5 did not finish above its start.",
        "Run 5 never finished above its start.",
        "Run 5 did not finish on QQQ above its start.",
        "Run 5 ran without a KeyError.",
    ],
)
def test_a_failed_run_that_is_told_as_a_result_is_named(text: str) -> None:
    assert notes(text, 5) == [FAILED]


@pytest.mark.parametrize("other", ["Run 1 stopped with an error.", "The test on SPY crashed."])
def test_the_failure_of_another_run_or_market_is_not_that_of_this_one(other: str) -> None:
    assert notes(f"Run 5 worked well. {other}", 1, 5) == [FAILED]


# --- the number of tries -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "said",
    [
        "It is the third try on SPY.",
        "It is the 3rd try.",
        "This was try 3.",
        "This was try number 3 on SPY.",
        "It is the third rule I tried.",
        "I tested 3 rules on SPY.",
        "I tested SPY 3 times.",
        "It came after 2 earlier tries.",
        "It came after 3 earlier tries.",
        "It is the third version of the idea.",
        "It is one of 3 attempts.",
        "It is one of 3 tries.",
        "I tried three ideas on SPY.",
        "| Tries | 3 |",
    ],
)
def test_the_right_number_of_tries_gets_no_note(said: str) -> None:
    assert notes(f"{LOST}\n{said}", 3) == []


def test_tries_in_words_get_only_the_note_that_asks_for_digits() -> None:
    assert notes(LOST + "Three tries on SPY.", 3) == [
        '"Three" is written in words: write it in digits to check it.'
    ]


@pytest.mark.parametrize(
    "said",
    [
        "",
        "It is the second try on SPY.",
        "It is try 2.",
        "It is one of 2 tries.",
        "It was the first try.",
        "It came after 1 earlier try.",
        "Every third trade was long.",
        "It sold on the third day.",
        "I tested 3 markets.",
        "I would try 3 other exits.",
        "I tested it: holding made 3 times as much.",
        "It has 3 rules.",
        "There are 3 tries on QQQ.",
    ],
)
def test_an_answer_without_the_right_number_of_tries_is_named(said: str) -> None:
    assert untold(3) in notes(LOST + said, 3)


def test_a_later_and_higher_number_of_tries_fits() -> None:
    text = "I made 3 tries on SPY. The returns were 4.6%, -1.4% and -5.4% a year."
    assert notes(text, 1, 2, 3) == []
    assert notes("Run 2 lost 1.4% a year. By now there are 3 tries on SPY.", 2) == []


def test_a_number_that_no_run_on_the_market_has_does_not_fit() -> None:
    returns = "The returns were -1.4% and -5.4% a year. "
    assert notes(returns + "That is 2 tries.", 2, 3) == [untold(3)]
    assert notes("Run 2 lost 1.4% a year. There are 7 tries on SPY.", 2) == [
        "7: not from a run.",
        untold(2),
    ]


# --- two runs, pair by pair ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Run 1 did better than run 2: 4.6% a year against -1.4% a year, "
        "and a Sharpe of 1.24 against 0.31.",
        "Compared with run 1, run 2 had a smaller worst fall (27.9% against 34.3%) "
        "and fewer trades (41 against 57).",
        "Runs 1 and 2 made 4.6% and -1.4% a year, with worst falls of 34.3% and 27.9%.",
        # A single figure in no pair may belong to each of the two.
        "Run 1 did better than run 2: 4.6% a year against -1.4% a year, with a Sharpe of 1.24.",
        "Run 2 did worse than run 1 on SPY, with 41 trades and 2 tries.",
        # Each run beside its own first figure, and then a pair.
        "Run 1 made 4.6% a year and run 2 lost 1.4% a year, with a Sharpe of 1.24 against 0.31.",
        "Run 1 made 4.6% a year and run 2 -1.4%, with worst falls of 34.3% and 27.9%.",
        "Run 1 made 4.6% a year and run 2 made -1.4% a year, with 57 trades against 41.",
        "Run 1 made 4.6% a year and beat run 2 with a Sharpe of 1.24 against 0.31.",
        "Compared with run 1 at 4.6% a year, run 2 lost 1.4% a year, with 41 trades against 57.",
        # The pair that a run begins itself starts with its own figure, or is all its own.
        "Run 1 made 4.6% a year, and run 2 had 41 trades against 57.",
        "Run 1 made 4.6% a year with a fall of 34.3%, and run 2 made -1.4% and 27.9%.",
    ],
)
def test_two_runs_compared_on_more_than_one_figure_get_no_note(text: str) -> None:
    assert notes(text + TWO, 1, 2) == []


@pytest.mark.parametrize(
    ("text", "swapped"),
    [
        (
            "Runs 1 and 2 made 4.6% and -1.4% a year, with worst falls of 27.9% and 34.3%.",
            "34.3% is from run 1 (",
        ),
        (
            "Run 1 did better than run 2: 4.6% a year against -1.4% a year, "
            "and a Sharpe of 0.31 against 1.24.",
            "1.24 is from run 1 (",
        ),
        (
            "Compared with run 1, run 2 had a worst fall of 34.3% against 27.9%.",
            "27.9% is from run 2 (",
        ),
        (
            "Run 1 made 4.6% a year and run 2 lost 1.4% a year, "
            "with a Sharpe of 0.31 against 1.24.",
            "1.24 is from run 1 (",
        ),
        (
            "Run 1 made 4.6% a year and run 2 -1.4%, with worst falls of 27.9% and 34.3%.",
            "34.3% is from run 1 (",
        ),
        (
            "Run 1 made 4.6% a year and run 2 made -1.4% a year, with 41 trades against 57.",
            "57 is from run 1 (",
        ),
        # A single figure right after a run is its own.
        ("Run 1 made 4.6% a year and run 2 had a Sharpe of 1.24.", "1.24 is from run 1 ("),
        ("Run 1 made 4.6% a year and run 2 made -1.4% and 34.3%.", "34.3% is from run 1 ("),
    ],
)
def test_a_swapped_pair_is_named(text: str, swapped: str) -> None:
    (note,) = notes(text + TWO, 1, 2)
    assert note.startswith(swapped)


# --- the market of a run -------------------------------------------------------------------------


def table(one: str, four: str) -> str:
    return (
        "| | Run 1 | Run 4 |\n|---|---|---|\n"
        f"| Market | {one} | {four} |\n| Return a year | 4.6% | -7.2% |"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Run 1 on SPY made 4.6% a year. Run 4 on QQQ lost 7.2% a year.",
        "Run 1 did better on SPY than run 4 did on QQQ: 4.6% a year against -7.2% a year.",
        table("SPY", "QQQ"),
        "| Run | Market | Return |\n|---|---|---|\n| 1 | SPY | 4.6% |\n| 4 | QQQ | -7.2% |",
        "SPY (run 1) made 4.6% a year.",
        "The rule on SPY made 4.6% a year and the rule on QQQ lost 7.2% a year.",
        # Two markets in one clause, or one that only compares, are not judged.
        "SPY and QQQ made 4.6% and -7.2% a year.",
        "The rule made 4.6% and -7.2% a year on SPY and QQQ.",
        "Run 1 did better than QQQ. Run 1 made 4.6% a year.",
        "It made 4.6% a year more than QQQ.",
    ],
)
def test_the_right_market_gets_no_note(text: str) -> None:
    assert notes(text, 1, 4) == []


ONE, FOUR = "QQQ: run 1 is on SPY.", "SPY: run 4 is on QQQ."


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Run 1 on QQQ made 4.6% a year. Run 4 on SPY lost 7.2% a year.", [ONE, FOUR]),
        ("QQQ made 4.6% a year in run 1.", [ONE]),
        ("Run 1 for QQQ made 4.6% a year.", [ONE]),
        ("QQQ (run 1) made 4.6% a year.", [ONE]),
        (table("QQQ", "SPY"), [ONE, FOUR]),
        ("| Run | Market |\n|---|---|\n| 1 | QQQ |\n| 4 | SPY |", [ONE, FOUR]),
        ("| Run 1 | QQQ | 4.6% |", [ONE]),
    ],
)
def test_a_market_under_the_wrong_run_is_named(text: str, found: list[str]) -> None:
    assert notes(text, 1, 4) == found


@pytest.mark.parametrize(
    "text", ["The rule on QQQ made 4.6% a year.", "| Market | Return |\n|---|---|\n| QQQ | 4.6% |"]
)
def test_a_figure_under_a_market_without_a_run_fits_the_runs_there(text: str) -> None:
    (note,) = notes(text, 1, 4)
    assert note.startswith("4.6% is from run 1 (") and note.endswith(" names QQQ.")


def test_a_setting_that_reads_another_market_is_no_result() -> None:
    rows = [ROWS[0], {**ROWS[3], "run_index": 2, "options": {"params": {"length": 200}}}]
    text = "It holds when the 200-day average of SPY rises."
    assert compare_text(text, [1, 2], rows).notes == []
