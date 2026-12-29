"""Fills at the best price of their bar: the count, the note, and the warnings on every answer.

The bars are 100 weekdays with open 100, high 101, low 99 and close 99.5, so each count is worked
out by hand. No rule of these scripts reads a later bar by itself: only the price of the fill does.
"""

from __future__ import annotations

import pandas as pd
import pytest
from alpha_terminal.engine.best_price import BestPrice, count
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.long_test import _doubts
from alpha_terminal.reports.page import _lookahead_cell
from alpha_terminal.reports.words import headline_lines
from alpha_terminal.sweep import row_from_answer
from lse_terminal.backtest.runner import PythonRunner

pytestmark = pytest.mark.usefixtures("state")
OPTIONS = {"commission_pct": 0}
SLOW = "alpha_terminal.engine.lookahead.SKIP_AFTER_SECONDS"
NOTE = (
    "Look-ahead suspected: 12 of 12 exits are at the best price of their bar. "
    "Nobody knows that price before the bar ends."
)


def still() -> pd.DataFrame:
    days = pd.bdate_range("2025-05-01", periods=100).as_unit("s").asi8
    frame = pd.DataFrame({"ts": days, "open": 100.0, "high": 101.0, "low": 99.0, "close": 99.5})
    return frame.assign(volume=1000)


def sold_at(*prices: float, side: str = "long", entry: float = 100.0) -> str:
    """One trade of 2 bars for each price, 5 bars apart."""
    return f"""trades = [{{"entry_i": 5 * k + 1, "exit_i": 5 * k + 3, "dir": "{side}",
           "entry_price": {entry}, "exit_price": price}} for k, price in enumerate({prices})]"""


AT_THE_HIGH = sold_at(*[101.0] * 12)


def counted(script: str, frame: pd.DataFrame | None = None) -> BestPrice:
    frame = still() if frame is None else frame
    runner = PythonRunner()
    return count(runner._normalize(runner._execute(script, frame, {}, {}, 99.0)[0], frame), frame)


def run(script: str, frame: pd.DataFrame | None = None) -> dict:
    return AlphaEngine().run(script, still() if frame is None else frame, "T", "1d", OPTIONS).stats


def test_twelve_sales_at_the_high_are_counted_noted_and_labelled() -> None:
    stats = run(AT_THE_HIGH)
    assert (stats["alphaBestPriceFills"], stats["alphaBestPriceFlag"]) == (12, 1)
    assert NOTE in stats["alphaNotes"]
    assert read_rows()[-1]["labels"] == ["costs-off", "lookahead-suspected"]


@pytest.mark.parametrize(
    ("prices", "best"),
    [
        ([101.0] * 5 + [100.7] * 7, 5),
        ([101.0] * 6 + [100.7] * 6, 6),  # half is not more than half
        ([101.0] * 9, 9),  # fewer than ten
        ([101.0] * 9 + [99.5] * 5 + [100.0] * 5, 9),  # the open and the close do not count
        ([102.0] * 12, 0),  # outside the bar: the other note speaks of these
    ],
)
def test_fewer_or_less_than_half_have_no_note(prices: list[float], best: int) -> None:
    stats = run(sold_at(*prices))
    assert (stats["alphaBestPriceFills"], stats["alphaBestPriceFlag"]) == (best, 0)
    assert "best price" not in stats["alphaNotes"]
    assert "lookahead-suspected" not in read_rows()[-1]["labels"]


def test_a_sale_at_the_close_of_a_bar_that_closes_at_its_high_does_not_count() -> None:
    assert counted(AT_THE_HIGH, still().assign(close=101.0)) == BestPrice()


def test_a_bar_without_a_range_does_not_count() -> None:
    flat = still().assign(open=100.0, high=101.0, low=101.0, close=100.0)
    assert counted(AT_THE_HIGH, flat) == BestPrice()


def test_the_best_price_of_each_side_by_hand() -> None:
    assert counted(sold_at(101.0, 99.0, entry=99.0)) == BestPrice(entries=(2, 2), exits=(1, 2))
    short = sold_at(101.0, 99.0, side="short", entry=101.0)
    assert counted(short) == BestPrice(entries=(2, 2), exits=(1, 2))
    assert counted(sold_at(100.0, entry=101.0)) == BestPrice(entries=(0, 1))


def test_later_bars_change_no_earlier_count() -> None:
    later = still()
    later.loc[62:, ["open", "high", "low", "close"]] *= 3
    assert counted(AT_THE_HIGH, later) == BestPrice(exits=(12, 12))


def test_every_answer_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SLOW, 0.0)  # no rerun is made, and the count needs none
    result = AlphaEngine().run(AT_THE_HIGH, still(), "T", "1d", OPTIONS)
    stats = result.stats
    assert stats["alphaLookaheadChecked"] == 0 and NOTE in stats["alphaNotes"]
    first = result.alpha["alphaRunLines"][0]
    assert first["warn"] and first["text"] == (
        "This rule probably uses future prices: 12 fills are at the best price of their bar. "
        "Do not trust these figures."
    )
    row = read_rows()[-1]
    said = "Look-ahead suspected: 12 fills are at the best price of their bar"
    assert any(line.startswith(said) for line in headline_lines(row))
    assert _lookahead_cell(row["readings"]) == "suspected"
    assert runs_frame([row])["lookahead"].tolist() == [1.0]
    assert "Look-ahead suspected in this run" in load_run(row["run_index"]).headline()
    flags = row_from_answer("T", {"stats": stats})["flags"]
    assert flags == [
        "look-ahead suspected: 12 fills at the best price of their bar",
        "not after costs",
    ]
    assert "Look-ahead suspected in this run" in _doubts(still(), stats)[0]


@pytest.mark.parametrize("skip", [False, True], ids=["checked", "skipped"])
def test_a_monte_carlo_and_a_walk_forward_warn_too(
    monkeypatch: pytest.MonkeyPatch, skip: bool
) -> None:
    if skip:
        monkeypatch.setattr(SLOW, 0.0)
    options = {**OPTIONS, "permutations": 0}
    engine = AlphaEngine()
    # The variant 1 sells at the high and is the best; the variant 0 sells between.
    script = AT_THE_HIGH.replace(": price}", ': price if params.get("k", 1) else 100.7}')
    answers = [
        engine.montecarlo(AT_THE_HIGH, still(), runs=20, options=options),
        engine.walkforward(script, still(), {"k": "0,1"}, folds=2, options=options),
    ]
    for answer, row in zip(answers, read_rows(), strict=True):
        assert (answer["alphaBestPriceFills"], answer["alphaBestPriceFlag"]) == (12, 1)
        assert NOTE in answer["alphaNotes"] and "lookahead-suspected" in row["labels"]
