"""The number of separate episodes of a calendar idea, read from the result that was just made."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.moved_names import with_new_names
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas import episodes
from alpha_terminal.ideas.library import find_record
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.paths import state_dir
from alpha_terminal.setup_lab import setup_lab

pytestmark = pytest.mark.usefixtures("state")

SCRIPT = find_record("halloween-effect").run
SETUP = find_record("turn-of-the-month").run


def bars(first: str = "2024-01-02", last: str = "2025-02-28") -> pd.DataFrame:
    """Fourteen months of sessions at a flat price."""
    days = sessions(first, last)
    frame = pd.DataFrame({"ts": days.as_unit("s").asi8})
    return frame.assign(open=100.0, high=101.0, low=99.0, close=100.0, volume=1.0)


def test_the_trades_of_a_script_are_its_episodes() -> None:
    AlphaEngine().run(SCRIPT.code, bars(), "SPY", "1d")
    # In from the start to 1 May 2024, and from 1 November to the last bar. The calendar names the
    # session after each bar, so the first fill is the open of the second bar.
    assert episodes.of_script(SCRIPT, [1]) == [
        "2 separate episodes, from 2024-01-03 to 2025-02-28."
    ]
    assert len(read_rows()) == 1


def test_a_script_on_two_markets_has_a_line_for_each() -> None:
    for symbol, last in (("SPY", "2024-06-28"), ("EFA", "2025-02-28")):
        AlphaEngine().run(SCRIPT.code, bars(last=last), symbol, "1d")
    assert episodes.of_script(SCRIPT, [1, 2]) == [
        "SPY: 1 separate episode, from 2024-01-03 to 2024-05-01.",
        "EFA: 2 separate episodes, from 2024-01-03 to 2025-02-28.",
    ]


def test_the_separate_matches_of_a_setup_are_its_episodes() -> None:
    df = bars()

    def rule(df: pd.DataFrame) -> np.ndarray:
        space = {"pd": pd}
        exec(compile(with_new_names(SETUP.code), "<idea>", "exec"), space)
        return space["rule"](df)

    result = setup_lab(df, rule, symbol="SPY", horizons=(4,))
    # The match is the session before the last one of each of the 14 months.
    (line,) = episodes.of_setup(SETUP, [("SPY", df, result.data)])
    assert line.startswith("14 separate episodes, from 2024-01-30 to 2025-02-27")
    both = episodes.of_setup(SETUP, [("SPY", df, result.data), ("QQQ", df, result.data)])
    assert both == [f"SPY: {line}", f"QQQ: {line}"]


def test_the_runs_of_days_of_a_rule_that_is_true_often_are_its_episodes() -> None:
    def winter(df: pd.DataFrame) -> np.ndarray:
        return pd.to_datetime(df["ts"], unit="s").dt.month.isin([11, 12, 1, 2, 3, 4]).to_numpy()

    df = bars()
    result = setup_lab(df, winter, symbol="SPY")
    (line,) = episodes.of_setup(SETUP, [("SPY", df, result.data)])
    assert line == ("2 separate episodes, from 2024-01-02 to 2024-11-01, in one year.")


def test_no_line_where_there_is_nothing_to_count() -> None:
    df = bars()
    none = setup_lab(df, lambda df: np.zeros(len(df), dtype=bool), symbol="SPY")
    assert episodes.of_setup(SETUP, [("SPY", df, none.data)]) == []
    # No run number, a number that no row has, and a run whose file is gone.
    assert episodes.of_script(SCRIPT, []) == episodes.of_script(SCRIPT, [0, 99]) == []
    AlphaEngine().run(SCRIPT.code, df, "SPY", "1d")
    run = read_rows()[-1]["run_index"]
    assert len(episodes.of_script(SCRIPT, [run])) == 1
    for path in (state_dir() / "results").iterdir():
        path.unlink()
    assert episodes.of_script(SCRIPT, [run]) == []


def test_only_the_family_calendar_has_the_line() -> None:
    df, trend = bars(), find_record("moving-average-trend").run
    AlphaEngine().run(SCRIPT.code, df, "SPY", "1d")
    assert episodes.of_script(trend, [1]) == []
    result = setup_lab(df, lambda df: np.arange(len(df)) == 50, symbol="SPY")
    assert (
        episodes.of_setup(find_record("high-volume-premium").run, [("SPY", df, result.data)]) == []
    )
