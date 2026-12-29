"""An answer that gives a right figure a wrong owner: holding, random dates, a part, a column."""

from __future__ import annotations

from pathlib import Path

import pytest
from alpha_terminal.answers.check import check_answer, compare_text
from alpha_terminal.answers.tables import cell_at
from alpha_terminal.engine.ledger import append_row


def row(run: int, readings: dict) -> dict:
    return {
        "source": "engine",
        "kind": "run",
        "run_index": run,
        "market": "SPY|1d",
        "bars_from": 1577923200,  # 2020-01-02
        "bars_to": 1703808000,  # 2023-12-29
        "bar_count": 1006,
        "labels": [],
        "costs": {"on": True, "pct": 0.1},
        "readings": readings,
    }


ONE = row(
    1,
    {
        "alphaReturnPerYearPct": 1.5,
        "alphaHoldReturnPerYearPct": 9.6,
        "sharpeRatio": 0.19,
        "alphaHoldSharpe": 0.57,
        "maxDrawdownPct": 35.2,
        "alphaHoldMaxDrawdownPct": 41.0,
        "alphaRandomReturnPerYearPct": 1.8,
        "alphaEarlierSharpe": -0.42,
        "alphaRecentSharpe": 1.35,
        "netProfit": 14917.0,
        "totalTrades": 86,
        "alphaTrialCount": 1,
    },
)
TWO = row(2, {"totalTrades": 62, "sharpeRatio": 0.05, "alphaTrialCount": 2})
HEAD = "| | Run 1 | Run 2 |\n|---|---|---|\n"
RIGHT = HEAD + "| Trades | 86 | 62 |\n| Sharpe | 0.19 | 0.05 |\n| Tries | 1 | 2 |"
PARTS = "| | Rule | Holding | Earlier part | Recent part |\n|---|---|---|---|---|\n"


def notes(text: str, *runs: int) -> list[str]:
    return compare_text(text, runs or (1,), [ONE, TWO]).notes


@pytest.mark.parametrize(
    ("text", "note"),
    [
        (
            "Run 1 made 9.6% a year.",
            "9.6% is written as the run's own return. In run 1 it is: "
            "Return a year of holding the market, percent.",
        ),
        (
            "Run 1 has a Sharpe of 0.57.",
            "0.57 is written as the run's own Sharpe ratio. In run 1 it is: "
            "Sharpe of holding the market.",
        ),
        (
            "The worst fall of run 1 was 41.0%.",
            "41.0% is written as the run's own worst fall. In run 1 it is: "
            "Worst fall of holding the market, percent.",
        ),
        (
            "Run 1 made 1.8% a year.",
            "1.8% is written as the run's own return. In run 1 it is: "
            "Return a year on random dates, middle draw, percent.",
        ),
        (
            "The recent part of run 1 had a Sharpe of -0.42.",
            "-0.42 is written as the recent part's Sharpe ratio. In run 1 it is: "
            "Sharpe of the earlier part.",
        ),
        (
            "The earlier part had a Sharpe of 1.35 and the recent part 1.35.",
            "1.35 is written as the earlier part's Sharpe ratio. In run 1 it is: "
            "Sharpe of the recent part.",
        ),
        # The word stands in another sentence.
        (
            "Holding did better. Run 1 made 9.6% a year.",
            "9.6% is written as the run's own return. In run 1 it is: "
            "Return a year of holding the market, percent.",
        ),
        (
            PARTS + "| Sharpe | 0.57 | 0.57 | -0.42 | 1.35 |",
            "0.57 is written as the run's own Sharpe ratio. In run 1 it is: "
            "Sharpe of holding the market.",
        ),
        (
            PARTS + "| Sharpe | 0.19 | 0.57 | -0.42 | -0.42 |",
            "-0.42 is written as the recent part's Sharpe ratio. In run 1 it is: "
            "Sharpe of the earlier part.",
        ),
    ],
)
def test_the_figure_of_another_side_is_named(text: str, note: str) -> None:
    assert notes(text) == [note]


@pytest.mark.parametrize(
    "text",
    [
        "Run 1 made 1.5% a year, against 9.6% for buying and holding.",
        "Sharpe 0.19 beside 0.57 for holding",
        "The market made 9.6% a year.",
        "The earlier part had a Sharpe of -0.42 and the recent part 1.35.",
        "The Sharpe was -0.42 in the earlier part.",
        "Random dates made 1.8% a year in the middle",
        PARTS + "| Sharpe | 0.19 | 0.57 | -0.42 | 1.35 |",
        "| | Sharpe |\n|---|---|\n| Rule | 0.19 |\n| Buy and hold | 0.57 |\n| Recent | 1.35 |",
    ],
)
def test_a_figure_beside_the_word_of_its_side_gets_no_note(text: str) -> None:
    assert notes(text) == []


def test_a_figure_that_is_also_the_runs_own_gets_no_note() -> None:
    same = row(1, {"sharpeRatio": 0.57, "alphaHoldSharpe": 0.57})
    assert compare_text("The Sharpe is 0.57.", [1], [same]).notes == []
    # Another run's own figure does not excuse it.
    other = row(2, {"sharpeRatio": 0.57})
    (note,) = compare_text("Run 1 has a Sharpe of 0.57.", [1, 2], [ONE, other]).notes
    assert note.endswith("In run 1 it is: Sharpe of holding the market.")


# --- tables of two runs ----------------------------------------------------------------------


def test_the_right_table_gets_no_note_and_swapped_columns_do() -> None:
    assert notes(RIGHT, 1, 2) == []
    assert notes(RIGHT.replace("86 | 62", "62 | 86"), 1, 2) == [
        "62 is from run 2 (Number of trades). The table names run 1.",
        "86 is from run 1 (Number of trades). The table names run 2.",
    ]


def test_the_run_may_stand_in_the_first_cell_of_the_row() -> None:
    table = (
        "| | Trades | Sharpe | Tries |\n|:--|--:|--:|--:|\n"
        "| Run 1 | 86 | 0.19 | 1 |\n| Run 2 | 62 | 0.05 | 2 |"
    )
    assert notes(table, 1, 2) == []
    assert notes(table.replace("0.05", "0.19"), 1, 2) == [
        "0.19 is from run 1 (Sharpe ratio, a year). The table names run 2."
    ]


def test_the_tries_of_a_table_are_read_by_its_columns() -> None:
    missing = "The answer does not say that run 2 is one of 2 tries on this market."
    assert missing in notes(RIGHT.replace("| 1 | 2 |", "| 2 | 1 |"), 1, 2)
    assert missing in notes(RIGHT.replace("| Tries | 1 | 2 |", ""), 1, 2)
    assert notes("| Runs 1 and 2 | Sharpe 0.05 | 2 tries |", 1, 2) == []


def test_a_cell_knows_its_row_and_its_column() -> None:
    cell = cell_at(RIGHT, RIGHT.index("62"))
    assert cell is not None
    assert (cell.row_head, cell.column_head) == ("Trades", "Run 2")
    top = cell_at(RIGHT, RIGHT.index("Run 2"))
    assert top is not None
    assert top.column_head == ""
    assert cell_at("Trades: 62", 8) is None
    # A row that is longer than the head, and rows without a head.
    longer = HEAD + "| Trades | 86 | 62 | 7 |"
    assert cell_at(longer, longer.index("7")).column_head == ""
    assert cell_at("| Trades | 86 |", 11).column_head == ""


# --- rounded amounts -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Run 1 made about 15,000 dollars.",
        "The net profit was about 15,000.",
        "The net profit was about 14,900.",
        "The account ended at about 114,900.",
    ],
)
def test_a_rounded_amount_gets_no_note(text: str) -> None:
    assert notes(text) == []


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("Run 1 made about 16,000 dollars.", "16,000"),
        ("Run 1 made about 10,000 dollars.", "10,000"),  # one digit before the zeros
        ("Run 1 made about 90 trades.", "90"),
        ("Run 1 ran on 1,010 bars.", "1,010"),
        ("Run 1 read about 1,010 days.", "1,010"),  # no name, and near a number of bars only
        ("Run 1 has a Sharpe of 15,000.", "15,000"),
    ],
)
def test_a_wrong_amount_and_a_rounded_count_get_a_note(text: str, written: str) -> None:
    assert notes(text) == [f"{written}: not from a run."]


# --- what was not compared -------------------------------------------------------------------


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    append_row({k: v for k, v in ONE.items() if k != "run_index"})


@pytest.mark.usefixtures("ledger")
def test_small_counts_without_a_name_are_listed() -> None:
    assert check_answer("Sharpe 0.19. It lost money in 7 of its years.", [1]) == (
        "Checked 1 numbers against run 1: all others are on record.\n"
        "Not compared: 7 (small counts without a name)."
    )
    text = check_answer("Sharpe 0.18. It lost money in 7 of its years, in 7.", [1])
    assert text.startswith("Checked 1 numbers against run 1. To look at:\n- 0.18: ")
    assert text.endswith("\nNot compared: 7 (small counts without a name).")
    many = check_answer("In 1 and 2 and 3 and 4 and 5 and 6 and 7 of them.", [1])
    assert many.endswith("Not compared: 1, 2, 3, 4, 5 and 2 more (small counts without a name).")
    assert "Not compared" not in check_answer("Sharpe 0.19 in 2021.", [1])


# --- the parts of holding --------------------------------------------------------------------

HELD = row(
    1,
    {
        "alphaRecentReturnPerYearPct": 2.0,
        "alphaHoldEarlierReturnPerYearPct": 9.0,
        "alphaHoldRecentReturnPerYearPct": 6.0,
    },
)


@pytest.mark.parametrize(
    "text",
    [
        "Holding made 6.0% a year in the recent part.",
        "In the recent part the rule made 4.0 points less than holding.",
    ],
)
def test_the_parts_of_holding_are_on_record(text: str) -> None:
    assert compare_text(text, [1], [HELD]).notes == []


def test_a_part_of_holding_under_the_name_of_the_rule_is_named() -> None:
    (note,) = compare_text("The rule made 6.0% a year in the recent part.", [1], [HELD]).notes
    assert note.endswith("Return a year of holding the market in the recent part, percent.")
