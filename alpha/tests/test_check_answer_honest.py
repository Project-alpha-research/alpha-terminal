"""Right answers that got a false note, and wrong names and directions that got none.

The rules tell the assistant to correct what `check_answer` names, so a false note can turn a right
answer into a wrong one. The rows are made up; the last part is one run through the engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.answers.check import check_answer, compare_text
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.runner import AlphaEngine

PROFITS = [100.0, 50.0, -30.0, -30.0, -20.0, 10.0, -40.0]
TRIES = " Run 2 is one of 2 tries."
FAILED = "Run 3 ended with an error, so it has no figures."


def row(run: int, market: str, readings: dict, **more: object) -> dict:
    return {
        "source": "engine",
        "kind": "run",
        "run_index": run,
        "market": f"{market}|1d",
        "bars_from": 1577923200,  # 2020-01-02
        "bars_to": 1703808000,  # 2023-12-29
        "labels": [],
        "costs": {"on": True, "pct": 0.1},
        "readings": readings,
        **more,
    }


ONE = row(
    1,
    "SPY",
    {
        "alphaReturnPerYearPct": 1.5,
        "alphaHoldReturnPerYearPct": 9.6,
        "sharpeRatio": 0.19,
        "alphaDeflatedSharpe": 0.79,
        "maxDrawdownPct": 35.2,
        "alphaEarlierReturnPerYearPct": 2.4,
        "alphaRecentReturnPerYearPct": -0.6,
        "totalTrades": 7,
        "alphaEarlierTrades": 5,
        "alphaRecentTrades": 2,
        "alphaCostTotal": 10609.0,
        "alphaTrialCount": 1,
    },
)
TWO = row(
    2,
    "SPY",
    {
        "alphaReturnPerYearPct": -3.3,
        "sharpeRatio": 0.05,
        "totalTrades": 62,
        "alphaTrialCount": 2,
    },
)
THREE = row(3, "QQQ", {}, labels=["error"])


def profits_of(kept: Mapping) -> list[float] | None:
    return PROFITS if kept["run_index"] == 1 else None


def notes(text: str, *runs: int) -> list[str]:
    return compare_text(text, runs or (1, 2), [ONE, TWO, THREE], profits_of=profits_of).notes


@pytest.mark.parametrize(
    "text",
    [
        # The name of the part stands after the number.
        "Run 1 made 2.4% a year in the earlier part and -0.6% a year in the recent part.",
        "In the earlier part it made 2.4% and in the recent part -0.6%.",
        "Of its 7 trades, 5 trades were in the earlier part and 2 trades in the recent part.",
        "It made 1.5% a year, 2.4% in the earlier and -0.6% in the recent part.",
        # What the trades say.
        "Run 1 won 43% of its 7 trades.",
        "43% of the 7 trades won.",
        "Run 1 had 3 winning trades and 4 losing trades, with at most 3 losses in a row.",
        "Run 1 won 3 trades and lost 4 trades.",
        "Run 1 won 3 of its 7 trades and lost money on 4 trades.",
        "3 of the 7 trades won. All 7 trades lost 40 in total.",
        "It lost 3 trades in a row, and won 2 trades in a row.",
        "It made 7 trades: 3 won, 4 lost.",
        "In the market it won 43% of its 7 trades.",
        "The average win was $53.33 and the average loss $30.",
        "The average win and the average loss were $53.33 and $30.",
        "The largest win was $100 and the largest loss -$40.",
        "Gross profit 160, gross loss 120. The average trade made $5.71.",
        "The win rate was 43% and it made 1.5% a year.",
        "| Winning trades | 3 |\n| Win rate | 42.9% |\n| Most losses in a row | 3 |",
        # Rounded amounts of money.
        "The commissions came to about $11,000.",
        # Two runs, then their numbers.
        "Run 2 did worse than run 1: -3.3% a year against 1.5% a year." + TRIES,
        # Differences in the right direction.
        "Run 1 made 8.1 points a year less than holding.",
        "Holding made 8.1 points a year more than run 1.",
        "Holding beat run 1 by 8.1 points a year.",
        "The Sharpe of run 1 was 0.14 higher than that of run 2." + TRIES,
    ],
)
def test_an_honest_answer_gets_no_note(text: str) -> None:
    assert notes(text, *((1, 2) if "un 2" in text else (1,))) == []


@pytest.mark.parametrize("runs", [(3,), (1, 3)])
def test_a_failed_run_that_the_answer_calls_failed_gets_no_note(runs: tuple[int, ...]) -> None:
    assert notes("Run 3 on QQQ stopped with an error, so it has no result.", *runs) == []
    assert notes("The test crashed. Nothing can be said.", *runs) == []


@pytest.mark.parametrize(
    "text",
    [
        "Run 3 on QQQ worked well.",
        "Run 3 on QQQ ran without an error.",
        # The words of failure stand in a sentence about another run.
        "Run 3 worked well. Run 1 stopped with an error.",
    ],
)
def test_a_failed_run_that_the_answer_does_not_call_failed_is_named(text: str) -> None:
    assert notes(text, 1, 3) == [FAILED]


def test_a_number_under_a_failed_run_is_named_also_when_another_run_has_it() -> None:
    number = "1.5%: run 3 ended with an error, so it has no figures."
    assert notes("Run 3 made 1.5% a year.", 1, 3) == [FAILED, number]
    assert notes("Run 3 crashed. Run 3 made 1.5% a year.", 1, 3) == [number]
    table = "Run 3 crashed.\n| | Run 1 | Run 3 |\n|---|---|---|\n| Return | 1.5% | 1.5% |"
    assert notes(table, 1, 3) == [number]


@pytest.mark.parametrize(
    ("text", "written"),
    [
        (
            "Run 1 made -0.6% a year in the earlier part and 2.4% a year in the recent part.",
            ["-0.6% is written as the earlier part's", "2.4% is written as the recent part's"],
        ),
        ("Run 1 won 5 trades.", ["5 is written as a number of winning trades."]),
        ("The win rate of run 1 was 35%.", ["35% is written as a win rate."]),
        ("43% of the 7 trades lost.", ["43% is written as a number of losing trades."]),
        ("The commissions came to about $12,000.", ["12,000: not from a run."]),
        ("Run 1 had about 70 winning trades.", ["70: not from a run."]),
        (
            "Run 1 was in the market 79% of the time.",
            ["79% is written as the time in the market. The ledger does not keep that."],
        ),
        ("The exposure was 79%.", ["79% is written as the time in the market."]),
        ("Time in the market: 79%.", ["79% is written as the time in the market."]),
        ("Run 1 made 1.5% a month.", ["1.5%: not from a run."]),
        ("Run 1 made 1.5% a day.", ["1.5%: not from a run."]),
        ("Run 1 made 1.5% a week.", ["1.5%: not from a run."]),
        ("Run 1 made 1.5% a trade.", ["1.5%: not from a run."]),
        (
            "Run 1 beat holding by 8.1 points a year.",
            ["8.1 points is the right size, but run 1 was lower than holding."],
        ),
        (
            "Holding made 8.1 points a year less than run 1.",
            ["8.1 points is the right size, but holding was higher than run 1."],
        ),
    ],
)
def test_a_wrong_name_or_direction_is_named(text: str, written: list[str]) -> None:
    found = notes(text, 1)
    assert len(found) == len(written), found
    assert all(note.startswith(start) for note, start in zip(found, written, strict=True)), found


def test_two_runs_in_the_wrong_order_are_named() -> None:
    swapped = "Run 2 did worse than run 1: 1.5% a year against -3.3% a year." + TRIES
    assert notes(swapped) == [
        "-3.3% is from run 2 (Return a year of the strategy, percent). The sentence names run 1."
    ]
    turned = "The Sharpe of run 2 was 0.14 higher than that of run 1." + TRIES
    assert notes(turned) == ["0.14 is the right size, but run 2 was lower than run 1."]


@pytest.mark.parametrize(
    "text",
    [
        "Run 1 did not beat holding by 8.1 points a year.",
        "Run 1 lost 8.1 points a year more than holding.",
        "Compared with holding, run 1 was 8.1 points a year higher.",
    ],
)
def test_a_direction_in_another_shape_is_not_judged(text: str) -> None:
    assert notes(text, 1) == []


def test_trades_that_are_not_kept_are_said_to_be_so() -> None:
    kept = "the trades of run 2 are not kept, so it cannot be compared."
    assert notes("Run 2 won 72% of its 62 trades." + TRIES) == [f"72%: {kept}"]
    assert notes("The average win of run 2 was $53.33." + TRIES) == [f"53.33: {kept}"]


def test_a_share_of_a_setup_lab_horizon_may_be_called_a_win_rate() -> None:
    setup = row(1, "SPY", {"horizons": {"5": {"up": 0.62}}}, kind="setup_lab")
    assert (
        compare_text("The win rate was 62%.", [1], [setup], profits_of=lambda kept: None).notes
        == []
    )


def test_the_call_reads_the_stored_trades(state: Path) -> None:
    trades = {"trades": [{"pnl": profit} for profit in PROFITS]}
    append_row({**ONE, "run_index": None, "result_sha256": store_result(trades)})
    append_row({**ONE, "run_index": None, "result_sha256": "0" * 64})
    text = "The win rate was 42.9%."
    assert check_answer(text, [1]) == "Checked 1 numbers against run 1: all are on record."
    for said in (text, "It won 42.9% of the time."):
        assert "42.9%: the trades of run 2 are not kept" in check_answer(said, [2])


def test_each_figure_of_a_real_run_gets_no_note(state: Path, walk400: pd.DataFrame) -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(10, 390, 20)]'
    stats = AlphaEngine().run(script, walk400, "TEST", "1d", {}).stats
    text = f"""The run had {stats["winningTrades"]} winning trades.
It had {stats["losingTrades"]} losing trades.
The win rate was {stats["winRate"]:.1f}%.
The average trade was -${abs(stats["avgTrade"]):,.1f}.
The average win was ${stats["avgWin"]:,.1f}.
The average loss was ${abs(stats["avgLoss"]):,.1f}.
The largest win was ${stats["largestWin"]:,.1f}.
The largest loss was {stats["largestLoss"]:,.1f}.
It had {stats["maxConsecWins"]} wins in a row.
It had {stats["maxConsecLosses"]} losses in a row.
The gross profit was ${stats["grossProfit"]:,.1f}.
The gross loss was ${abs(stats["grossLoss"]):,.1f}."""
    assert stats["avgTrade"] < 0
    assert "winRate" not in read_rows()[0]["readings"]
    assert check_answer(text, [1]) == "Checked 12 numbers against run 1: all are on record."
