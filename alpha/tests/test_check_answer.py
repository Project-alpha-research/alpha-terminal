"""Twenty-five drafted answers against made-up runs: planted faults are named, honest ones pass."""

from __future__ import annotations

import pytest
from alpha_terminal.answers.check import check_answer, compare_text
from alpha_terminal.engine.ledger import append_row

RUN = {
    "source": "engine",
    "kind": "run",
    "run_index": 1,
    "recorded_at": "2026-12-01T03:00:00+00:00",
    "market": "SPY|1d",
    "bars_from": 1577923200,  # 2020-01-02
    "bars_to": 1703808000,  # 2023-12-29
    "bar_count": 1006,
    "variants": 1,
    "labels": [],
    "options": {"params": {"fast": 20, "slow": 200}},
    "costs": {"on": True, "pct": 0.1, "total": 142.0},
    "readings": {
        "sharpeRatio": 0.843,
        "netProfit": 12345.6,
        "totalTrades": 42,
        "maxDrawdownPct": 18.27,
        "profitFactor": 1.61,
        "alphaDeflatedSharpe": 0.412,
        "alphaTrialCount": 14,
        "alphaSharpeLow": -0.21,
        "alphaSharpeHigh": 1.93,
        "alphaReturnPerYearPct": 8.36,
        "alphaHoldReturnPerYearPct": 11.9,
        "alphaSplitDate": "2022-09-02",
        "alphaEarlierReturnPerYearPct": 12.4,
        "alphaRecentReturnPerYearPct": -2.46,
        "alphaCostPct": 0.1,
        "alphaCostTotal": 142.0,
    },
}
FAILED = {**RUN, "run_index": 2, "market": "GLD|1d", "labels": ["error"], "readings": {}}
FREE = {**RUN, "run_index": 3, "costs": {"on": False, "pct": 0.0, "total": 0.0}}
FREE["readings"] = {"sharpeRatio": 1.1, "totalTrades": 30, "alphaTrialCount": 1}
SETUP = {
    "source": "setup_lab",
    "kind": "setup_lab",
    "run_index": 4,
    "market": "QQQ|1d",
    "bars_from": 1577923200,
    "bars_to": 1703808000,
    "bar_count": 1006,
    "labels": [],
    "options": {"horizons": [1, 5]},
    "costs": {"on": True, "pct": 0.1},
    "readings": {"horizons": {"5": {"n": 24, "mean": 0.0124, "random_mean": 0.0031}}},
}
ROWS = [RUN, FAILED, FREE, SETUP]
TRIES = " It is one of 14 tries on this market."

HONEST = [
    "Run 1: Sharpe 0.84 a year after costs of 0.10% a side, 42 trades." + TRIES,
    "The return was 8.4% a year; holding SPY made 11.9% a year." + TRIES,
    "The return was about 8% a year." + TRIES,
    "The worst fall was 18%." + TRIES,
    "The Sharpe range is -0.21 to 1.93, so it cannot be told apart from no edge." + TRIES,
    "Deflated Sharpe 41%." + TRIES,
    "Net profit $12,346 over 1,006 bars, from 2020-01-02 to 2023-12-29." + TRIES,
    "Earlier part 12.4% a year, recent part -2.5% a year, split on 2022-09-02." + TRIES,
    "In the recent part it lost 2.5% a year." + TRIES,
    "The rule buys when the 20-day average is above the 200-day average.",
    "Next I would look at 3 things:\n1. costs\n2. the exit\n3. another market",
    "`stress(99)` is the next call. The profit factor was 1.6." + TRIES,
]


@pytest.mark.parametrize("text", HONEST)
def test_an_honest_answer_gets_no_note(text: str) -> None:
    found = compare_text(text, [1], ROWS, lambda row: "m = df.close.rolling(20).mean()")
    assert found.notes == []


PLANTED = [
    ("Sharpe 1.84 a year." + TRIES, [1], "1.84: not from a run."),
    ("The return was 9.4% a year." + TRIES, [1], "9.4%: not from a run."),
    ("It made 57 trades." + TRIES, [1], "57: not from a run."),
    (
        "The Sharpe was 1.61." + TRIES,
        [1],
        "1.61 is written as a Sharpe ratio. In run 1 it is: "
        "Profit factor (gross profit divided by gross loss).",
    ),
    (
        "The worst fall was 12.4%." + TRIES,
        [1],
        "12.4% is written as a worst fall. In run 1 it is: "
        "Return a year of the earlier part, percent.",
    ),
    (
        "The return was 8.36 a year after 42 tries.",
        [1],
        "42 is written as a number of tries. In run 1 it is: Number of trades.",
    ),
    (
        "Sharpe 0.84 a year, 42 trades.",
        [1],
        "The answer does not say that run 1 is one of 14 tries on this market.",
    ),
    ("Run 2 made 8.4% a year on GLD.", [2], "Run 2 ended with an error, so it has no figures."),
    ("Sharpe 1.10 a year after costs.", [3], "Run 3 had no costs: its result is not after costs."),
    ("QQQ made 8.4% a year." + TRIES, [1], "QQQ: not a market of these runs (SPY)."),
    (
        "From 2015 on it made 8.4% a year." + TRIES,
        [1],
        "2015: outside the period of these runs (2020-01-02 to 2023-12-29).",
    ),
    ("Run 9 has a Sharpe of 0.84." + TRIES, [1], "There is no run 9. The newest run is run 4."),
    (
        "It made forty-two trades at a Sharpe of 0.84." + TRIES,
        [1],
        '"forty-two" is written in words: write it in digits to check it.',
    ),
]


@pytest.mark.parametrize(("text", "runs", "note"), PLANTED)
def test_a_planted_fault_is_named(text: str, runs: list[int], note: str) -> None:
    assert note in compare_text(text, runs, ROWS).notes


def test_there_are_twenty_five_answers() -> None:
    assert len(HONEST) + len(PLANTED) == 25


def test_ordinary_words_around_a_result_get_no_note() -> None:
    for text in (
        "The Sharpe is 0.84 a year (95% range -0.21 to 1.93).",
        "Sharpe range (95% block-bootstrap interval): -0.21 to 1.93 a year.",
        "Sharpe range: -0.21 to 1.93 a year. This is a 95% range, made by drawing the days of "
        "this test again many times, in blocks.",
        "On the S&P 500 (SPY) it made 8.4% a year at 0.1% commission a side.",
        "100,000 became 112,346 after costs.",
    ):
        assert compare_text(text + TRIES, [1], ROWS).notes == []
    # The 95% of a range is a name; any other 95% is a figure.
    assert compare_text("It made 95% a year." + TRIES, [1], ROWS).notes == ["95%: not from a run."]


def test_a_table_is_read_like_a_sentence() -> None:
    table = (
        "| Reading | Value |\n|---|---|\n| Sharpe | 0.84 |\n| Worst fall | 18.3% |\n| Tries | 14 |"
    )
    assert compare_text(table, [1], ROWS).notes == []
    assert compare_text(table.replace("18.3", "13.8"), [1], ROWS).notes == [
        "13.8%: not from a run."
    ]


def test_a_setup_lab_answer_is_read_from_its_horizons() -> None:
    honest = "After 5 bars the mean was +1.24% against 0.31% on random dates (24 matches)."
    assert compare_text(honest, [4], ROWS).notes == []
    assert compare_text("The mean was +1.94%.", [4], ROWS).notes == ["+1.94%: not from a run."]


def test_the_call_reads_the_ledger_and_changes_nothing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    assert check_answer("Sharpe 0.84", [1]).startswith("Nothing to check against")
    append_row({k: v for k, v in RUN.items() if k != "run_index"})
    ledger = tmp_path / "state" / "ledger" / "runs.jsonl"
    before = ledger.read_bytes()
    assert check_answer(HONEST[0], [1]) == "Checked 4 numbers against run 1: all are on record."
    many = " ".join(f"Sharpe {n}.77." for n in range(100, 160)) + TRIES
    text = check_answer(many, [1])
    assert "- and 48 more." in text
    assert len(text) < 3000
    assert ledger.read_bytes() == before
