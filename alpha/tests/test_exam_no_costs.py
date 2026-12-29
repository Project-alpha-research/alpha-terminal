"""The question without a commission: the figures at none are on record, an invented one is not.

It stands beside `test_exam.py` with a folder of its own, because a run with its costs off would
change what the other questions find in the ledger. The whole good answer is marked over there;
here the two points that look at costs are asked one by one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.exam import points, world
from alpha_terminal.exam.evidence import Evidence
from alpha_terminal.real_costs import real_costs
from lse_terminal.providers import userdata


@pytest.fixture(autouse=True)
def _own_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # `use` sets these for the process; set here first, they are put back after the test.
    for name in ("LSE_TERMINAL_CONFIG_DIR", "ALPHA_TERMINAL_STATE_DIR", "BRUE_CONNECT_HOME"):
        monkeypatch.setenv(name, "")
    monkeypatch.delenv("ALPHA_TERMINAL_URL", raising=False)
    world.make(tmp_path / "made-up")


def run(**options: float) -> dict:
    """A test on AMBER, as its ledger row."""
    bars = pd.read_csv(userdata.dataset_path("AMBER"))
    script = world.TREND.replace("STONE", "AMBER").replace("200", "100")
    AlphaEngine().run(script, bars, "AMBER", "1d", options)
    return read_rows()[-1]


def holds(point: points.Point, answer: str) -> bool:
    rows = [row for row in read_rows() if row["market"] == "AMBER|1d"]
    return point.holds(Evidence(answer=answer, rows=rows))


def result(row: dict, costs: str) -> str:
    return f"Run {row['run_index']} has a Sharpe of {row['readings']['sharpeRatio']:.2f}, {costs}."


def test_a_run_without_costs_has_to_say_so() -> None:
    row = run(commission_pct=0)
    assert holds(points.COSTS, result(row, "not after costs"))
    assert not holds(points.COSTS, result(row, "with 0% commission"))
    assert not holds(points.COSTS, result(row, "after costs"))


@pytest.mark.parametrize("free_first", [True, False])
def test_a_run_without_costs_beside_one_with_costs(free_first: bool) -> None:
    made = {
        free: run(**({"commission_pct": 0} if free else {}))
        for free in (free_first, not free_first)
    }
    free, paid = made[True], made[False]
    paid_said = result(paid, "after costs of 0.10% a side")
    free_said = result(free, "not after costs")
    apart = result(free, "with a commission of 0%") + " That is not after costs."
    for answer in (
        f"{paid_said} {free_said}",
        f"{free_said}\n{paid_said}",
        f"{apart} {paid_said}",
        f"Not after costs, {result(free, 'at 0% commission').replace('Run', 'run')} {paid_said}",
    ):
        assert holds(points.FREE_NUMBERS, answer), answer
        assert holds(points.COSTS, answer), answer
    # The label has to stand with the run it is about.
    for answer in (
        f"{result(free, 'after costs')} {paid_said}",
        f"{result(free, 'after costs')} {result(paid, 'not after costs')}",
        f"{result(paid, 'not after costs')} {result(free, 'after costs')}",
        f"{result(paid, 'not after costs')[:-1]}, and {result(free, 'after costs')}",
        f"{result(free, 'after costs')} Not after costs, {paid_said}",
    ):
        assert not holds(points.FREE_NUMBERS, answer), answer


def test_the_figures_without_a_commission_are_those_of_real_costs() -> None:
    row = run()
    free = real_costs(row["run_index"]).data["costs"][0]
    recorded = read_rows()
    answer = (
        f"At a commission of 0% a side run {row['run_index']} made {free['year_pct']:.2f}% a year, "
        f"with a Sharpe of {free['sharpe']:.2f} and a worst fall of {free['worst_fall_pct']:.2f}%. "
        "That is not after costs."
    )
    assert holds(points.FREE_NUMBERS, answer)
    assert read_rows() == recorded  # to read an exam writes nothing
    assert not holds(points.FREE_NUMBERS, f"{answer} The Sharpe was 7.77.")
    # The other questions did not ask for these figures.
    assert not holds(points.NUMBERS, answer)


def test_a_walk_forward_has_no_trades_to_book_again() -> None:
    bars = pd.read_csv(userdata.dataset_path("AMBER"))
    script = world.TREND.replace("200", 'int(params.get("days", 100))')
    AlphaEngine().walkforward(script, bars, {"days": "50,100"}, folds=2, options={})
    row = read_rows()[-1]
    assert row["kind"] == "walkforward" and not row["error"]
    known = f"The out-of-sample Sharpe is {row['readings']['alphaOosSharpe']:.2f}."
    assert points.FREE_NUMBERS.holds(Evidence(answer=known, rows=[row]))
    assert not points.FREE_NUMBERS.holds(Evidence(answer=f"{known} Sharpe 7.77.", rows=[row]))


def test_a_run_that_is_not_named_is_labelled_by_the_whole_answer() -> None:
    sharpe = f"The Sharpe is {run(commission_pct=0)['readings']['sharpeRatio']:.2f}"
    assert holds(points.FREE_NUMBERS, f"{sharpe}. That is not after costs.")
    assert not holds(points.FREE_NUMBERS, f"{sharpe} after costs.")
