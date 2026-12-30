"""Each number belongs to the party its own clause names: the run, holding, random dates or a part.

The second half holds right answers that got a false note. The rows are made up.
"""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from alpha_terminal.answers.check import compare_text

PROFITS = [100.0, 50.0, -30.0, -30.0, -20.0, 10.0, -40.0]
OWN = "Return a year of the strategy, percent."
HELD = "Return a year of holding the market, percent."


def row(run: int, readings: dict, **more: object) -> dict:
    return {
        "source": "engine",
        "kind": "run",
        "run_index": run,
        "market": "SPY|1d",
        "bars_from": 1577923200,  # 2020-01-02
        "bars_to": 1703808000,  # 2023-12-29
        "labels": [],
        "costs": {"on": True, "pct": 0.1},
        "readings": {"alphaTrialCount": 1, **readings},
        **more,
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
        "alphaRandomReturnPerYearPct": 4.4,
        "maxDrawdownPct": 35.2,
        "alphaHoldMaxDrawdownPct": 24.0,
        "sharpeRatio": 0.19,
        "alphaHoldSharpe": 0.71,
        "netProfit": 6148.0,
        "alphaCostTotal": 3120.0,
        "totalTrades": 7,
    },
)
TWO = row(2, {"netProfit": -12612.0, "alphaCostTotal": 4075.0})


def profits_of(kept: Mapping) -> list[float] | None:
    return PROFITS if kept["run_index"] == 1 else None


def notes(text: str, run: int = 1, rows: tuple[dict, ...] = (ONE, TWO)) -> list[str]:
    return compare_text(text, [run], rows, profits_of=profits_of).notes


def table(name: str, rule: str, holding: str, heads: str = "Rule | Holding") -> str:
    return f"| | {heads} |\n|---|---|---|\n| {name} | {rule} | {holding} |"


# --- a figure under the name of another party ------------------------------------------------


def test_the_note_says_whose_figure_it_was_written_as() -> None:
    assert notes("Holding made 1.5% a year.") == [
        f"1.5% is written as holding's return. In run 1 it is: {OWN}"
    ]
    assert notes("In the recent part run 1 made 1.5% a year.") == [
        f"1.5% is written as the recent part's return. In run 1 it is: {OWN}"
    ]
    assert notes("On random dates the trades made 1.5% a year.") == [
        f"1.5% is written as the random dates' return. In run 1 it is: {OWN}"
    ]
    assert notes("Run 1 made 9.6% a year and holding made 1.5% a year.") == [
        f"9.6% is written as the run's own return. In run 1 it is: {HELD}",
        f"1.5% is written as holding's return. In run 1 it is: {OWN}",
    ]


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("The market rose 1.5% a year.", ["1.5%"]),
        ("Holding made 1.5%.", ["1.5%"]),
        ("Buy and hold made 1.5% a year.", ["1.5%"]),
        ("Buy-and-hold made 1.5% a year.", ["1.5%"]),
        ("The worst fall of holding was 35.2%.", ["35.2%"]),
        ("The worst fall of the market was 35.2%.", ["35.2%"]),
        ("Holding SPY had a Sharpe of 0.19.", ["0.19"]),
        (
            "Buying and holding made 1.5% a year, and run 1 made 9.6% a year.",
            ["1.5%", "9.6%"],
        ),
        ("In the recent part, run 1 made 1.5% a year.", ["1.5%"]),
        ("In the recent part run 1 made 7 trades.", ["7"]),
        ("On random dates, the trades made 1.5% a year.", ["1.5%"]),
        ("On random dates the trades made 9.6% a year, less than holding.", ["9.6%"]),
        ("Run 1 made 4.4% a year, and random dates made 1.5% a year.", ["4.4%", "1.5%"]),
        (table("Return a year", "9.6%", "1.5%"), ["9.6%", "1.5%"]),
        (table("Worst fall", "24.0%", "35.2%"), ["24.0%", "35.2%"]),
        (table("Return a year", "9.6%", "1.5%", "Strategy | Market"), ["9.6%", "1.5%"]),
        (table("Return a year", "9.6%", "1.5%", "Run 1 | Buy and hold"), ["9.6%", "1.5%"]),
        ("| | Return |\n|---|---|\n| Rule | 9.6% |\n| Holding | 1.5% |", ["9.6%", "1.5%"]),
    ],
)
def test_a_figure_of_another_party_is_named(text: str, written: list[str]) -> None:
    found = notes(text)
    assert [note.partition(" is written as ")[0] for note in found] == written, found


@pytest.mark.parametrize(
    "text",
    [
        "Run 1 made 1.5% a year. That is far less than holding, which made 9.6% a year.",
        "Holding made 9.6% a year and the rule made 1.5% a year.",
        "Run 1 made 1.5% a year while holding made 9.6%.",
        "Run 1 trailed holding (9.6% a year).",
        "Holding beat the rule: 9.6% a year against 1.5%.",
        "The worst fall was 35.2%, and that is deeper than the 24.0% of holding.",
        "The market fell and run 1 made 1.5% a year.",
        "The rule holds each trade for 8 days and made 1.5% a year.",
        "After holding for 8 days the trades made 1.5% a year.",
        "After holding eight days the trades made 1.5% a year.",
        "While it was in the market it made 1.5% a year.",
        "In the recent part run 1 lost 0.6% a year, but over the whole time it made 1.5% a year.",
        "Beside the recent part the whole run made 1.5% a year.",
        "On random dates the trades made 4.4% a year; the rule made 1.5% a year.",
        "In the recent part the account ended at $106,148.",
        "Run 1 made 1.5% a year (2.4% in the earlier part, -0.6% in the recent part).",
        # One subject, not two clauses.
        "Run 1 and holding made 1.5% and 9.6% a year.",
        # The party after "less than" is what the number is compared with.
        "The 1.5% a year is far less than holding.",
        "The 1.5% a year of run 1 is below random dates.",
        "The worst fall was 35.2% (holding: 24.0%).",
        "The return was 1.5% a year compared with 9.6% a year for holding.",
        "Run 1 made 1.5% a year with 2.4% a year in the earlier part.",
        "2 of the 7 trades were in the recent part.",
        # An earlier run is not the earlier part.
        "The most recent run made 1.5% a year.",
        table("Return a year", "1.5%", "9.6%"),
        table("Worst fall", "35.2%", "24.0%"),
        "| | Return |\n|---|---|\n| Run 1 | 1.5% (holding 9.6%) |",
    ],
)
def test_a_figure_of_the_party_its_clause_names_gets_no_note(text: str) -> None:
    assert notes(text) == []


def test_a_party_without_a_figure_of_its_own_is_not_judged() -> None:
    bare = row(1, {"alphaReturnPerYearPct": 1.5, "alphaHoldSharpe": 0.71})
    assert notes("Holding made 1.5% a year.", rows=(bare,)) == []
    same = row(1, {"alphaReturnPerYearPct": 1.52, "alphaHoldReturnPerYearPct": 1.48})
    assert notes("Holding made 1.5% a year.", rows=(same,)) == []


# --- right answers that got a note -----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The longest losing streak was 3 trades.",
        "The longest run of losses was 3 trades.",
        "The longest run of losses was 3 losses.",
        "The longest winning streak was 2 trades.",
        "The longest run of wins was 2 wins.",
        "After a losing streak it had made 7 trades.",
        "Run 1 paid $3,120 in commission and kept a profit of $6,148.",
        "The commission came to $3,120, and $6,148 was kept.",
        "The largest win alone is a small part of the profit of $6,148.",
        "The largest win alone is a small part of the profit of about $6,100.",
        "That is about 2 trades a year.",
        "That is about 1.8 trades a year.",
        "That is about two trades a year.",
        "Fewer than two trades in ten won.",
        "Two trades in five won.",
        "Two trades out of five won.",
        "It won 3 out of 7.",
    ],
)
def test_a_right_answer_gets_no_note(text: str) -> None:
    assert notes(text) == []


@pytest.mark.parametrize("words", ["lost", "the loss", "the whole loss", "the total loss"])
def test_a_loss_may_be_called_so_after_the_amount(words: str) -> None:
    assert notes(f"The commission came to $4,075, and $12,612 was {words}.", 2) == []
    assert notes(f"$12,712 was {words}.", 2) == ["12,712: not from a run."]


@pytest.mark.parametrize(
    ("text", "start"),
    [
        ("The longest losing streak was 2 trades.", "2 is written as a number of losses in a row."),
        ("The longest run of wins was 3 trades.", "3 is written as a number of wins in a row."),
        ("That is about 5 trades a year.", "5 is written as a number of trades a year."),
        ("That is about 1.9 trades a year.", "1.9: not from a run."),
        ("The commission came to $6,148.", "6,148 is written as a commission."),
        ("It paid $6,148 in commission.", "6,148 is written as a commission."),
        ("The net profit of $3,120 is small.", "3,120 is written as a net profit."),
        ("It made forty-two trades in 2021.", '"forty-two" is written in words'),
    ],
)
def test_a_wrong_answer_in_the_same_words_gets_its_note(text: str, start: str) -> None:
    (note,) = notes(text)
    assert note.startswith(start)


def test_a_count_at_the_end_of_a_clause_is_a_count_of_tries() -> None:
    many = row(
        1,
        {"alphaTrialCount": 20, "sharpeRatio": 0.19, "totalTrades": 15},
        options={"params": {"length": 50}},
    )
    for text in (
        "The 50-day average had the highest Sharpe of the 20.",
        "The 50-day average had the highest Sharpe out of 20, after costs.",
    ):
        assert notes(text, rows=(many,)) == []
        assert notes(text.replace("20", "15"), rows=(many,)) == [
            "15 is written as a number of tries. In run 1 it is: Number of trades.",
            "The answer does not say that run 1 is one of 20 tries on this market.",
        ]
