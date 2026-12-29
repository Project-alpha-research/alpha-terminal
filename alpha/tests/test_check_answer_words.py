"""The words around a number: a gain told as a loss, a wrong direction, a year after the last bar.

A right answer in the same words must get no note, because the assistant corrects what
`check_answer` names. The rows are made up.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from alpha_terminal.answers.check import compare_text

PROFITS = [100.0, 50.0, -30.0, -30.0, -20.0, 10.0, -40.0]


def row(run: int, readings: dict) -> dict:
    return {
        "source": "engine",
        "kind": "run",
        "run_index": run,
        "recorded_at": "2026-12-01T03:00:00+00:00",
        "market": "SPY|1d",
        "bars_from": 1577923200,  # 2020-01-02
        "bars_to": 1703808000,  # 2023-12-29
        "labels": [],
        "costs": {"on": True, "pct": 0.1},
        "readings": {"alphaTrialCount": 1, **readings},
    }


ONE = row(
    1,
    {
        "alphaReturnPerYearPct": 1.5,
        "alphaHoldReturnPerYearPct": 9.6,
        "alphaEarlierReturnPerYearPct": 2.4,
        "alphaRecentReturnPerYearPct": -0.6,
        "alphaEarlierTrades": 5,
        "alphaRecentTrades": 2,
        "maxDrawdownPct": 35.2,
        "sharpeRatio": 0.19,
        "netProfit": 6148.0,
        "totalTrades": 7,
    },
)
TWO = row(
    2,
    {
        "alphaReturnPerYearPct": -3.3,
        "alphaHoldReturnPerYearPct": -9.7,
        "netProfit": -12612.0,
        "maxDrawdownPct": 20.0,
        "totalTrades": 62,
    },
)


def profits_of(kept: Mapping) -> list[float] | None:
    return PROFITS if kept["run_index"] == 1 else None


def notes(text: str, *runs: int, rows: tuple[dict, ...] = (ONE, TWO)) -> list[str]:
    return compare_text(text, runs or (1,), rows, profits_of=profits_of).notes


# --- a gain told as a loss -------------------------------------------------------------------

OWN = "Return a year of the strategy, percent"
HELD = "Return a year of holding the market, percent"


@pytest.mark.parametrize(
    ("text", "written", "label"),
    [
        ("Run 1 lost 1.5% a year.", "1.5%", OWN),
        ("Run 1 loses 1.5% a year.", "1.5%", OWN),
        ("With run 1 the account was down 1.5% a year.", "1.5%", OWN),
        ("Holding lost 9.6% a year.", "9.6%", HELD),
        ("The loss of holding was 9.6% a year.", "9.6%", HELD),
        ("Run 1 ended with a loss of $6,148.", "6,148", "Net profit"),
        ("The total loss of run 1 was $6,148.", "6,148", "Net profit"),
        ("The account was down about $6,100 with run 1.", "6,100", "Net profit"),
        (
            "In the earlier part run 1 lost 2.4% a year.",
            "2.4%",
            "Return a year of the earlier part, percent",
        ),
        ("| Loss a year | 1.5% |", "1.5%", OWN),
        ("| | Loss a year |\n|---|---|\n| Run 1 | 1.5% |", "1.5%", OWN),
    ],
)
def test_a_gain_told_as_a_loss_is_named(text: str, written: str, label: str) -> None:
    (note,) = notes(text)
    assert note.startswith(f"{written} is the right size, but it was a gain: {label}")


@pytest.mark.parametrize(
    ("text", "run"),
    [
        ("Run 2 lost 3.3% a year.", 2),
        ("Run 2 loses 3.3% a year.", 2),
        ("Holding lost 9.7% a year.", 2),
        ("Run 2 lost about $12,600.", 2),
        ("| | Loss a year |\n|---|---|\n| Run 2 | 3.3% |", 2),
        ("In the recent part run 1 lost 0.6% a year.", 1),
        ("Run 1 did not lose: it made 1.5% a year.", 1),
        ("Run 1 never lost 1.5% a year.", 1),
        ("The market fell and run 1 made 1.5% a year.", 1),
        ("The return fell to 1.5% a year.", 1),
        ("After a worst fall of 35.2% run 1 still made 1.5% a year.", 1),
    ],
)
def test_a_true_loss_and_a_gain_told_as_a_gain_get_no_note(text: str, run: int) -> None:
    assert notes(text, run) == []


@pytest.mark.parametrize("other", [{"maxDrawdownPct": 6.3}, {"alphaRecentReturnPerYearPct": -6.3}])
def test_a_loss_that_another_figure_of_the_run_fits_gets_no_note(other: dict) -> None:
    gained = row(1, {"alphaReturnPerYearPct": 6.3})
    both = row(1, {"alphaReturnPerYearPct": 6.3, **other})
    text = "Run 1 lost 6.3% a year."
    assert notes(text, rows=(both,)) == []
    assert len(notes(text, rows=(gained,))) == 1
    # The figure of another run does not excuse it.
    assert len(notes(text, 1, 2, rows=(gained, {**both, "run_index": 2}))) == 1


# --- directions ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "said",
    [
        "Run 1 did better than holding by 8.1 points a year.",
        "Run 1 was 8.1 points a year ahead of holding.",
        "Run 1 outperformed holding by 8.1 points a year.",
        "Run 1 beat the market by 8.1 points a year.",
        "Run 1 beat buy and hold by 8.1 points a year.",
        "Run 1 beat buying and holding by 8.1 points a year.",
        "The rule beat holding by 8.1 points a year.",
        "The strategy beat holding by 8.1 points a year.",
        "It was 8.1 points a year ahead of the market.",
    ],
)
def test_a_run_below_holding_that_is_told_as_above_is_named(said: str) -> None:
    (note,) = notes(said)
    assert note.startswith("8.1 points is the right size, but ")
    assert " was lower than " in note


@pytest.mark.parametrize("word", ["did worse than", "trailed", "lagged", "underperformed"])
def test_a_run_above_holding_that_is_told_as_below_is_named(word: str) -> None:
    assert notes(f"Run 2 {word} holding by 6.4 points a year.", 2) == [
        "6.4 points is the right size, but run 2 was higher than holding."
    ]


def test_two_runs_the_wrong_way_round_are_named() -> None:
    assert notes("Run 2 was 4.8 points a year better than run 1.", 1, 2) == [
        "4.8 points is the right size, but run 2 was lower than run 1."
    ]


@pytest.mark.parametrize(
    ("text", "runs"),
    [
        ("Run 2 lost money, but it made 6.4 points a year more than holding.", (2,)),
        ("Run 1 trailed holding by 8.1 points a year.", (1,)),
        ("Run 2 did better than holding by 6.4 points a year.", (2,)),
        ("The rule trailed the market by 8.1 points a year.", (1,)),
        ("Holding did well: it was 8.1 points a year ahead of the rule.", (1,)),
        # With two runs nobody can say which one "the rule" is.
        ("The rule beat holding by 8.1 points a year.", (1, 2)),
    ],
)
def test_a_right_or_an_open_direction_gets_no_note(text: str, runs: tuple[int, ...]) -> None:
    assert notes(text, *runs) == []


def test_the_market_a_run_was_in_is_not_holding() -> None:
    text = "Run 1 was seldom in the market and made 8.1 points a year more than holding."
    assert notes(text) == ["8.1 points is the right size, but run 1 was lower than holding."]


# --- days and years --------------------------------------------------------------------------

PERIOD = "outside the period of these runs (2020-01-02 to 2023-12-29)."


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ("Run 1 tested SPY from 2020 to 2026.", f"2026: {PERIOD}"),
        ("In 2026 run 1 made nothing.", f"2026: {PERIOD}"),
        ("In 2025 run 1 lost money.", f"2025: {PERIOD}"),
        # Only the year of the recording is excused, and only where it is told as such.
        ("The test was made in December 2025.", f"2025: {PERIOD}"),
        ("The test was recorded in 2026. In 2026 run 1 made nothing.", f"2026: {PERIOD}"),
        (
            "The bars end on 2024-06-28.",
            "2024-06-28: not a day on record for these runs (outside their period).",
        ),
    ],
)
def test_a_time_after_the_last_bar_is_named(text: str, note: str) -> None:
    assert note in notes(text)


@pytest.mark.parametrize(
    "text",
    [
        "The test was recorded on 2026-12-01.",
        "The test was made in December 2026 on bars from 2020 to 2023.",
        "The test was recorded on December 1, 2026.",
        "Run 1 was tested in 2026.",
    ],
)
def test_the_time_of_the_recording_gets_no_note(text: str) -> None:
    assert notes(text) == []


def test_a_year_is_named_once_and_the_day_of_recording_moves_no_period() -> None:
    assert notes("In 2026 run 1 made nothing, and 2026 was calm.") == [f"2026: {PERIOD}"]


def test_a_row_without_bars_has_no_period() -> None:
    bare = {key: value for key, value in ONE.items() if not key.startswith("bars_")}
    assert notes("In 2025 run 1 made nothing.", rows=(bare,)) == []
    assert notes("It fell on 2021-05-06.", rows=(bare,)) == [
        "2021-05-06: not a day on record for these runs."
    ]


# --- right answers that got a note -----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The earlier years look better: 2.4% a year over 5 trades, "
        "after -0.6% a year over 2 trades in the recent years.",
        "The earlier part made 2.4% a year versus -0.6% a year in the recent part.",
        "About one trade in two won: 43%.",
        "The rule holds one trade at a time.",
        "The worst fall was 35.2%, and the trades brought $6,148.",
        "The Sharpe was 0.19 and the profit was about $6,100.",
        "Run 1 never lost more than 3 trades in a row.",
        "Run 1 lost at most 3 trades in a row and won up to 2 trades in a row.",
        "Run 1 won no more than 3 trades.",
    ],
)
def test_a_right_answer_gets_no_note(text: str) -> None:
    assert notes(text) == []


@pytest.mark.parametrize(
    ("text", "start"),
    [
        (
            "The earlier years look better: 2.4% a year over 5 trades, "
            "after 2.4% a year over 2 trades in the recent years.",
            "2.4% is written as the recent part's return.",
        ),
        ("It made forty-two trades.", '"forty-two" is written in words'),
        ("It took two tries.", '"two" is written in words'),
        ("The worst fall was 35.2%, and the trades brought $7,148.", "7,148: not from a run."),
        ("Run 1 never lost more than 5 trades in a row.", "5 is written as a number of losses in"),
    ],
)
def test_a_wrong_answer_in_the_same_words_gets_its_note(text: str, start: str) -> None:
    (note,) = notes(text)
    assert note.startswith(start)
