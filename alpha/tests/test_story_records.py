"""Which records belong to the story of an idea, and which test tells its newest result."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.compare_runs import compare
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas.card import add_run, idea_card
from alpha_terminal.ideas.origin import idea_source, withdraw_source
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.story import story_parts
from alpha_terminal.terminal_api import TerminalApi
from lse_terminal.backtest.contract import BacktestError

NAME = "Gold in January"
EVERY = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, len(df) - 6, 7)]'


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def quick(frame: pd.DataFrame, script: str = EVERY) -> int:
    AlphaEngine().run(script, frame, "XAU/USD", "1d", {})
    return len(read_rows())


def part(heading: str, name: str = NAME) -> list:
    return next(list(p.items) for p in story_parts(name) if p.heading == heading)


def broken(frame: pd.DataFrame, options: dict) -> int:
    """A run that ends with an error, so its row does not hold the rate it paid."""
    with pytest.raises(BacktestError):
        AlphaEngine().run("raise ValueError('no bars')", frame, "XAU/USD", "1d", options)
    return len(read_rows())


def changes() -> list[str]:
    """What the steps say has changed since the step before."""
    told = [item for item in part("What was done") if isinstance(item, str)]
    return [text for text in told if not text.startswith(("Step ", "Reason: "))]


def test_a_look_that_only_names_the_run_as_the_other_one_is_a_step(walk400: pd.DataFrame) -> None:
    add_run(NAME, quick(walk400))
    quick(walk400, "trades = []")
    compare(1, 2)  # its row is a look at run 2, which is of another idea
    assert [i.split(",")[0] for i in part("What was done") if i.startswith("Step")] == [
        "Step 1: run 1",
        "Step 2: run 3",
    ]


def test_the_days_seen_reach_from_the_first_to_the_last_of_all_tests(
    walk400: pd.DataFrame,
) -> None:
    add_run(NAME, quick(walk400.iloc[100:300].reset_index(drop=True)))
    quick(walk400.iloc[50:200].reset_index(drop=True), "trades = []")
    quick(walk400.iloc[200:390].reset_index(drop=True), "trades = []")
    days = [pd.to_datetime(walk400["ts"][bar], unit="s").strftime("%Y-%m-%d") for bar in (50, 389)]
    assert f"the days from {days[0]} to {days[1]} (3 tries)." in part("Days already seen")[0]


@pytest.mark.parametrize("readings", [None, {"alphaLookaheadChecked": 8, "alphaLookaheadFlags": 0}])
def test_a_test_without_figures_does_not_hide_the_newest_result(
    walk400: pd.DataFrame, readings: dict | None
) -> None:
    add_run(NAME, quick(walk400))
    kept = ("symbol", "timeframe", "market", "bars_from", "bars_to", "bar_count", "costs")
    row = {key: read_rows()[0][key] for key in kept}
    row |= {"source": "setup_trade", "kind": "setup_trade", "labels": [], "error": None}
    append_row(row if readings is None else row | {"readings": readings})
    add_run(NAME, 2)
    add_run("Only trades", 2)
    known = [i for i in part("What is known") if isinstance(i, str)]
    assert any(i.startswith("Newest finished run with figures: run 1") for i in known)
    alone = part("What is known", "Only trades")
    assert alone[0].startswith("Newest run: run 2, Setup trade")
    looked = [] if readings is None else ["Look-ahead: none found at 8 cut points."]
    assert alone[1:] == [*looked, "The ledger keeps no figures of a test of this kind."]
    assert not [i for i in alone if "Split reading" in i]


def test_the_days_seen_hold_the_old_name_of_a_market_and_the_edge_hunt(
    walk400: pd.DataFrame,
) -> None:
    AlphaEngine().run(EVERY, walk400, "SPY", "1d", {})
    add_run(NAME, 1)
    row = {**read_rows()[0], "script_hash": "other", "variants": 1}
    day, old = 86400, {"symbol": "SPY_LONG", "market": "SPY_LONG|1d"}
    append_row({**row, **old, "look_key": "a", "bars_from": 0})
    late = {"look_key": "b", "bars_to": 20000 * day, "variants": 5}
    group = {"kind": "hunt", "symbol": "", "market": "GROUP|1d", "symbols": ["SPY", "QQQ"]}
    append_row({**row, **late, **group})
    other = {"symbol": "QQQ", "market": "QQQ|1d"}
    append_row({**row, **other, "look_key": "c", "bars_to": 30000 * day})
    assert "the days from 1970-01-01 to 2024-10-04 (7 tries)." in part("Days already seen")[0]


def test_the_source_of_a_card_and_its_withdrawal_are_told(walk400: pd.DataFrame) -> None:
    silent = TerminalApi("http://127.0.0.1:9")
    add_run(NAME, quick(walk400))
    idea_card(NAME, claim="Gold rises in January", api=silent)
    link = "https://example.org/gold"
    idea_source(NAME, source="A. Writer, Gold and the calendar", link=link, api=silent)
    assert "Source: A. Writer, Gold and the calendar" in part("The idea")
    withdraw_source(link, "the data was wrong", api=silent)
    assert any(i.startswith("The source was withdrawn on ") for i in part("The idea"))


def test_two_saved_ideas_that_differ_in_capitals_are_two_stories(
    walk400: pd.DataFrame, state: Path
) -> None:
    silent = TerminalApi("http://127.0.0.1:9")
    save_idea("gold", run=quick(walk400), why="the first", api=silent)
    save_idea("Silver", run=quick(walk400, "trades = []"), why="the second", api=silent)
    # `save_idea` makes one idea of such names now; an older file may hold both.
    path = state / "saved-ideas.json"
    path.write_text(path.read_text().replace('"Silver"', '"GOLD"'))
    assert "Why it was saved: the first" in part("The rule", "gold")
    assert "Why it was saved: the second" in part("The rule", "GOLD")


def test_a_changed_setting_is_told_and_an_odd_one_does_not_stop_the_story(
    walk400: pd.DataFrame,
) -> None:
    for options in ({"params": {"hold": 5}}, {"params": {"hold": 9}}, {"params": {"hold": 9}}):
        AlphaEngine().run(EVERY, walk400, "XAU/USD", "1d", options)
    add_run(NAME, 1)
    row = read_rows()[2]
    append_row({**row, "options": {**row["options"], "capital": "much"}, "bars_from": None})
    same = "the code, the market, the dates, the commission and the settings of the script are the"
    assert changes() == [
        "Setting hold: 5 in run 1, 9 in run 2.",
        f"Since run 2 {same} same.",
        "First bar: 2010-01-01 in run 3, not on record in run 4.",
    ]


def test_a_commission_changed_between_two_errors_is_told(walk400: pd.DataFrame) -> None:
    for options in ({}, {"commission_pct": 0}, {"commission_pct": 0}):
        broken(walk400, options)
    add_run(NAME, 1)
    assert [row["costs"]["pct"] for row in read_rows()] == [None] * 3
    told = changes()
    assert told[0] == "Commission: 0.10% a side in run 1, 0.00% a side in run 2."
    assert told[1].startswith("Since run 2 the code, the market, the dates, the commission and")
    assert len(told) == 2


def test_a_commission_changed_around_an_error_is_told(walk400: pd.DataFrame) -> None:
    add_run(NAME, quick(walk400))
    add_run(NAME, broken(walk400, {}))
    AlphaEngine().run(EVERY, walk400, "XAU/USD", "1d", {"commission_pct": 0})
    told = [text for text in changes() if not text.startswith("Changed since run ")]
    assert told == ["Commission: 0.10% a side in run 2, 0.00% a side in run 3."]


def test_a_commission_the_engine_cannot_read_is_its_default(walk400: pd.DataFrame) -> None:
    broken(walk400, {"commission_pct": "much"})
    broken(walk400, {"commission_pct": 0.2})
    add_run(NAME, 1)
    assert changes() == ["Commission: 0.10% a side in run 1, 0.20% a side in run 2."]


def test_a_commission_that_no_row_holds_is_not_called_the_same(walk400: pd.DataFrame) -> None:
    add_run(NAME, quick(walk400))
    row = {**read_rows()[0], "source": "elsewhere", "costs": None}
    append_row(row)
    append_row(row)
    assert changes() == [
        "Commission: 0.10% a side in run 1, not on record in run 2.",
        "Commission: not on record in run 2, not on record in run 3.",
    ]
