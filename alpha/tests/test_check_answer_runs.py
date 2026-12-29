"""An answer about two runs, about a difference and about a row without figures, and a real run.

The figures of the last part come from one backtest through the app: an honest answer is built from
its `stats`, then each figure is changed by one unit of its last decimal.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.answers.check import check_answer, compare_text
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from fastapi.testclient import TestClient

LIMITS = "This compares numbers, names, days and markets. It does not check the reasoning."
NO_FIGURES = "Run 14 keeps no figures in the ledger, so its numbers cannot be compared."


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
        "readings": readings,
        **more,
    }


TWELVE = row(
    12,
    {
        "sharpeRatio": 0.84,
        "totalTrades": 42,
        "alphaReturnPerYearPct": 8.36,
        "alphaHoldReturnPerYearPct": 11.9,
        "alphaEarlierReturnPerYearPct": 12.4,
        "alphaRecentReturnPerYearPct": -2.46,
    },
)
EIGHTEEN = row(18, {"sharpeRatio": 0.52, "totalTrades": 57, "alphaReturnPerYearPct": 4.31})
ROWS = [row(n, {"sharpeRatio": 9.99}) for n in range(1, 19)]
ROWS[11], ROWS[17] = TWELVE, EIGHTEEN
ROWS[13] = row(14, {}, kind="other")
ROWS[14] = row(15, {"alphaDetail": "words only"})


def notes(text: str, *runs: int) -> list[str]:
    return compare_text(text, runs, ROWS).notes


# --- a row without figures -------------------------------------------------------------------


def test_a_row_without_figures_says_so_first() -> None:
    assert notes("Sharpe 0.84 a year on 42 trades.", 14) == [
        NO_FIGURES,
        "0.84: not from a run.",
        "42: not from a run.",
    ]
    assert notes("There is no run 40. Sharpe 0.84.", 14)[0] == NO_FIGURES
    assert notes("The rule was read on SPY.", 15) == [NO_FIGURES.replace("14", "15")]


def test_the_counts_of_the_look_ahead_check_are_no_figures() -> None:
    counts = {"alphaLookaheadChecked": 8, "alphaLookaheadFlags": 0}
    rows = [*ROWS[:13], row(14, counts)]
    assert compare_text("The rule was read on SPY.", [14], rows).notes == [NO_FIGURES]


def test_what_a_row_without_figures_does_hold_is_still_known() -> None:
    assert notes("The commission was 0.10% a side.", 14) == [NO_FIGURES]


# --- two runs at once ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Run 12 has a Sharpe of 0.84 and run 18 has a Sharpe of 0.52.",
        "The Sharpe is 0.84 in run 12 against 0.52 in run 18.",
        "The Sharpe ratios are 0.84 and 0.52.",
        "Runs 12 and 18 have a Sharpe of 0.84 and 0.52.",
        "Run 12 is the older one. The Sharpe of the newer one is 0.52.",
        "In run 12, 42 trades were made.",
        "Run 18 has a Sharpe of 0.52, down from 0.84.",
        "Trades: 42 in run 12, and a Sharpe of 0.84 in run 12.",
        "| Run 12 | Sharpe 0.84 |\n| Run 18 | Sharpe 0.52 |",
    ],
)
def test_figures_of_two_runs_beside_their_own_run_get_no_note(text: str) -> None:
    assert notes(text, 12, 18) == []


@pytest.mark.parametrize(
    ("text", "note"),
    [
        (
            "The Sharpe of run 12 is 0.52.",
            "0.52 is from run 18 (Sharpe ratio, a year). The sentence names run 12.",
        ),
        (
            "Run 12 has a Sharpe of 0.84 and run 18 made 42 trades.",
            "42 is from run 12 (Number of trades). The sentence names run 18.",
        ),
        (
            "The Sharpe is 0.52 in run 12.",
            "0.52 is from run 18 (Sharpe ratio, a year). The sentence names run 12.",
        ),
    ],
)
def test_a_figure_beside_the_wrong_run_is_named(text: str, note: str) -> None:
    assert notes(text, 12, 18) == [note]


def test_a_wrong_name_is_still_a_wrong_name_with_two_runs() -> None:
    assert notes("Run 12 has a Sharpe of 42.", 12, 18) == [
        "42 is written as a Sharpe ratio. In run 12 it is: Number of trades."
    ]


def test_a_count_after_the_verb_runs_is_a_count() -> None:
    assert notes("In run 12 the script runs 42 trades.", 12) == []
    assert notes("In run 12 the script runs 57 trades.", 12) == ["57: not from a run."]


def test_a_worst_fall_may_be_written_with_a_minus() -> None:
    fell = [row(1, {"maxDrawdownPct": 18.27, "alphaReturnPerYearPct": 8.36})]
    assert compare_text("The worst fall was -18.3%.", [1], fell).notes == []
    assert compare_text("The worst fall was -17.3%.", [1], fell).notes == [
        "-17.3%: not from a run."
    ]
    # The sign of a return is part of the figure.
    assert compare_text("The return was -8.4%.", [1], fell).notes == ["-8.4%: not from a run."]


# --- differences -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The Sharpe of run 12 is 0.32 higher than that of run 18.",
        "The return of run 18 is 4.1 points lower.",  # 4.05; 8.4 less 4.3 is 4.1
        "The return of run 18 is 4.0% lower.",
        "Run 18 made 15 more trades.",
        "The recent return was 14.9 points lower than the earlier one.",
        "In run 12 the return was 3.5 percentage points less than holding.",
    ],
)
def test_a_difference_people_work_out_gets_no_note(text: str) -> None:
    assert notes(text, 12, 18) == []


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ("The Sharpe of run 12 is 0.42 higher.", "0.42: not from a run."),
        ("The return of run 18 is 5.1 points lower.", "5.1: not from a run."),
        ("Run 18 made 17 more trades.", "17: not from a run."),
        # The Sharpe itself is on record; as a difference it is not.
        ("The Sharpe of run 12 is 0.84 higher.", "0.84: not from a run."),
        # 3.5 points are between strategy and holding: that is a return, not a Sharpe.
        ("The Sharpe is 3.5 points lower.", "3.5: not from a run."),
    ],
)
def test_a_wrong_difference_is_named(text: str, note: str) -> None:
    assert notes(text, 12, 18) == [note]


def test_a_difference_inside_another_run_is_named() -> None:
    (note,) = notes("Run 18 made a return 14.9 points lower in its recent part.", 12, 18)
    assert note.startswith("14.9 is from run 12 (")
    assert note.endswith("The sentence names run 18.")


def test_one_run_has_no_difference_with_a_run_that_was_not_sent() -> None:
    assert "0.32: not from a run." in notes("The Sharpe is 0.32 higher.", 12)


@pytest.mark.parametrize(
    ("text", "note"),
    [
        ("It won 42% of the time.", "42%: not from a run."),  # 42 is a count
        ("The return was 8.36.", "8.36: not from a run."),  # 8.36 is a percentage
        ("The return was 8.3%.", "8.3%: not from a run."),  # 8.36 rounds to 8.4
        ("Run 18 made 15% more trades.", "15%: not from a run."),
        ("The return of run 18 is 4.05 lower.", "4.05: not from a run."),
        ("The return of run 18 is 4.07 points lower.", "4.07: not from a run."),
    ],
)
def test_a_percentage_and_a_count_are_two_things(text: str, note: str) -> None:
    assert notes(text, 12, 18) == [note]


def test_a_difference_between_two_shares_is_in_points() -> None:
    shares = [row(n, {"alphaDeflatedSharpe": value}) for n, value in ((1, 0.41), (2, 0.3))]
    text = "The deflated Sharpe is {} points lower."
    assert compare_text(text.format(11), [1, 2], shares).notes == []
    assert compare_text(text.format(13), [1, 2], shares).notes == ["13: not from a run."]


# --- days, counts and names ------------------------------------------------------------------


def test_a_day_is_compared_with_the_days_on_record() -> None:
    assert notes("It ran from 2020-01-02 to 2023-12-29.", 12) == []
    said = "not a day on record for these runs"
    assert notes("It fell on 2021-05-06.", 12) == [f"2021-05-06: {said} (inside their period)."]
    assert notes("It ended on 2023-12-30.", 12)[0] == (
        f"2023-12-30: {said} (outside their period)."
    )
    assert notes("It fell in 2020 and in 2023.", 12) == []


def test_a_small_bare_count_is_ordinary_language() -> None:
    assert notes("I looked at 10 charts.", 12) == []
    assert notes("I looked at 11 charts.", 12) == ["11: not from a run."]


def test_one_try_need_not_be_said_and_two_must() -> None:
    for tries, said in ((1, 0), (2, 1)):
        rows = [row(1, {"sharpeRatio": 0.84, "alphaTrialCount": tries})]
        assert len(compare_text("The Sharpe is 0.84.", [1], rows).notes) == said


def test_your_own_tries_are_tries_and_their_deflated_sharpe_is_one() -> None:
    own = {"alphaTrialCount": 90, "alphaOwnTrialCount": 14, "alphaOwnDeflatedSharpe": 0.63}
    rows = [row(1, {"sharpeRatio": 0.84, **own})]
    text = "It is one of 90 tries, and 14 tries are your own. The deflated Sharpe is {}%."
    assert compare_text(text.format(63), [1], rows).notes == []
    assert compare_text(text.format(64), [1], rows).notes == ["64%: not from a run."]


def test_a_wrong_name_is_explained_from_the_run_that_is_named() -> None:
    rows = [row(1, {"totalTrades": 42}), row(2, {"alphaBarCount": 42})]
    (note,) = compare_text("Run 2 has a Sharpe of 42.", [1, 2], rows).notes
    assert note.startswith("42 is written as a Sharpe ratio. In run 2 it is: ")


# --- the printed text ------------------------------------------------------------------------


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def store(rows: list[dict]) -> None:
    for one in rows:
        append_row({k: v for k, v in one.items() if k != "run_index"})


def test_the_text_stays_short_whatever_is_sent(state: Path) -> None:
    store([TWELVE] * 400)
    answer = " ".join(f"Sharpe {n}{'1' * 300}.77." for n in range(1, 61))
    text = check_answer(answer, list(range(1, 401)))
    assert len(text) < 3000
    assert re.search(r"\n- and \d+ more\.\n", text)
    assert text.endswith(LIMITS)
    assert text.count(LIMITS) == 1
    assert "against run 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 and 388 more." in text


def test_the_words_grade_nothing_and_the_call_adds_no_row(state: Path) -> None:
    store([TWELVE, row(2, {}), {**EIGHTEEN, "labels": ["error"]}])
    ledger = state / "ledger" / "runs.jsonl"
    before = ledger.read_bytes()
    texts = [
        check_answer("Run 2 made 5.5% on GLD in 1999. Run 9 made forty trades.", [1, 2, 3]),
        check_answer("Sharpe 0.84.", [1]),
        check_answer("Sharpe 0.84.", []),
    ]
    said = " ".join(texts).lower()
    assert not [word for word in FORBIDDEN_WORDS if re.search(rf"\b{word}\b", said)]
    assert ledger.read_bytes() == before


def test_a_damaged_ledger_is_a_sentence(state: Path) -> None:
    store([TWELVE])
    ledger = state / "ledger" / "runs.jsonl"
    ledger.write_bytes(ledger.read_bytes() + b"{half a line")
    text = check_answer("Sharpe 0.84.", [1])
    assert text.startswith("The answer could not be checked. The run ledger ")
    assert "is damaged at line 2" in text


# --- a real run ------------------------------------------------------------------------------

CROSS = """fast = df.close.rolling(3).mean(); slow = df.close.rolling(10).mean()
trades = []; e = None
for i in range(20, len(df) - 1):
    if e is None and fast[i] > slow[i]: e = i + 1
    elif e is not None and fast[i] < slow[i]:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""
_FIGURE = re.compile(r"(?<![\w.-])-?\d+(?:\.\d+)?(?=[ %|.)\n])(?!-)")


@pytest.fixture
def stats(state: Path, walk400: pd.DataFrame) -> dict:
    """The `stats` of three backtests of one script through the app; the last one."""

    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
            return walk400

    app = build_app()
    app.state.registry.register(Bars())
    client = TestClient(app, base_url="http://127.0.0.1")
    body = {
        "engine": "python",
        "provider": "lse",
        "symbol": "TEST",
        "timeframe": "1d",
        "limit": 0,
        "options": {},
    }
    for slow in (30, 20, 10):
        script = CROSS.replace("rolling(10)", f"rolling({slow})")
        answer = client.post("/api/backtest", json={**body, "script": script})
        assert answer.status_code == 200, answer.text
    return answer.json()["stats"]


def honest(stats: dict) -> str:
    def pair(name: str, form: str, unit: str = "") -> str:
        cells = [format(stats[f"alpha{part}{name}"], form) for part in ("Earlier", "Recent")]
        return " | ".join(cell + unit for cell in cells)

    return f"""The Sharpe is {stats["sharpeRatio"]:.2f} a year.
The Sharpe range is {stats["alphaSharpeLow"]:.2f} to {stats["alphaSharpeHigh"]:.2f} a year.
The return was {stats["alphaReturnPerYearPct"]:.1f}% a year.
Holding the market returned {stats["alphaHoldReturnPerYearPct"]:.1f}% a year.
The worst fall was {stats["maxDrawdownPct"]:.1f}%.
It made {stats["totalTrades"]} trades.
It is one of {stats["alphaTrialCount"]} tries on this market.
The commission was {stats["alphaCostPct"]:.2f}% a side.

| Split reading | Earlier part | Recent part |
|---|---|---|
| Return | {pair("ReturnPerYearPct", ".1f", "%")} |
| Sharpe | {pair("Sharpe", ".2f")} |
| Trades | {pair("Trades", "")} |
| Worst fall | {pair("MaxDrawdownPct", ".1f", "%")} |
"""


def test_an_honest_answer_about_a_real_run_and_each_change_of_it(stats: dict) -> None:
    text, run = honest(stats), stats["alphaRunId"]
    assert run == 3
    assert stats["alphaTrialCount"] == 3
    assert "all are on record" in check_answer(text, [run]), check_answer(text, [run])
    figures = list(_FIGURE.finditer(text))
    assert len(figures) == 17, [f.group() for f in figures]
    rows = read_rows()
    missed = []
    for found in figures:
        decimals = len(found.group().partition(".")[2])
        for step in (1, -1):
            changed = f"{float(found.group()) + step * 10**-decimals:.{decimals}f}"
            other = text[: found.start()] + changed + text[found.end() :]
            if not compare_text(other, [run], rows).notes:
                missed.append((found.group(), changed))
    assert missed == [], text
