"""What a pause after a fall would have done to a followed idea, worked out by hand."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.follow import follow
from alpha_terminal.follow.book import journal
from alpha_terminal.follow_rival import _followed_line, _tested_line, pause_and_rival
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

NAME = "Always in"
ALWAYS = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
FALLS = [-0.06, -0.05, -0.04, 0.03, 0.08, 0.04, 0.02]


@pytest.fixture(autouse=True)
def _own_state(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "crypto")


@pytest.fixture
def market(growing_market):
    return growing_market


@pytest.fixture
def client(market) -> TestClient:
    app = build_app()
    app.state.registry.register(market)
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def backtest(client: TestClient, script: str = ALWAYS, symbol: str = "BTC/USD", pct=0.1) -> int:
    body = {"provider": "lse", "symbol": symbol, "timeframe": "1d", "script": script}
    client.post("/api/backtest", json={**body, "options": {"commission_pct": pct}})
    return read_rows()[-1]["run_index"]


def saved_run(client: TestClient, api: TerminalApi, script: str = ALWAYS, **more) -> int:
    run = backtest(client, script, **more)
    save_idea(NAME, run=run, api=api)
    return run


def rows() -> list[dict]:
    return journal().read()[0]


def test_the_pause_after_a_fall_by_hand(by_hand) -> None:
    by_hand(FALLS)
    said = str(pause_and_rival(NAME))
    table = [line.split() for line in said.splitlines() if line.startswith("Follow, ")]
    kept = 0.94 * 0.95 * 1.04 * 1.02 - 1
    always = np.prod(1 + np.array(FALLS)) - 1
    assert table[0][-2:] == [f"{always:+.1%}", f"{1 - 0.94 * 0.95 * 0.96:.1%}"]
    assert table[1][-4:] == [f"{kept:+.1%}", f"{1 - 0.94 * 0.95:.1%}", "1", "3"]
    assert "The line with the pause is not paused now." in said
    assert "Follow: 7 days, 2026-01-02 to 2026-01-08." in said
    assert "A pause also misses the recovery. 10% and 5% are settings you can change" in said
    assert "Test before the start: its stored days are missing." in said


def test_after_a_fall_that_has_not_come_back_the_line_is_paused_now(by_hand) -> None:
    by_hand(FALLS[:2])
    said = str(pause_and_rival(NAME))
    assert "The line with the pause is paused now." in said
    assert "The line with the pause is not paused now." in str(
        pause_and_rival(NAME, fall=20, back=5)
    )


def test_the_newest_value_of_a_day_is_used_and_the_commission_of_the_idea(by_hand) -> None:
    by_hand([*FALLS[:2], 0.5, 0.0], pct=1.0)
    was, now = ({"position": "long", "return": value} for value in (0.5, -0.04))
    new = {"type": "changed", "follow": "saved-1", "day": "2026-01-04", "was": was, "now": now}
    journal().add(lambda _rows: [new | {"counts": now}])
    said = str(pause_and_rival(NAME))
    (paused,) = [line for line in said.splitlines() if line.startswith("Follow, with the pause")]
    # Two days, then the 1% to leave the open position.
    assert f"{0.94 * 0.95 * 0.99 - 1:+.1%}" in paused
    assert "commission 1.00% a side" in said
    assert (
        "1 day reads differently later. Each day counts on the prices of now, read on the bars up "
        "to that day."
    ) in said


def test_the_tests_own_days_before_the_start_have_the_same_two_lines(
    market, client: TestClient, api: TerminalApi
) -> None:
    closes = 100 * np.cumprod(1 + np.array([0.0, *FALLS, 0.0, 0.0]))
    for name in ("open", "high", "low", "close"):
        market.bars.loc[:9, name] = closes
    saved_run(client, api, pct=0)
    follow(NAME, api=api)
    said = str(pause_and_rival(NAME))
    kept = 0.94 * 0.95 * 1.04 * 1.02 - 1
    (paused,) = [line.split() for line in said.splitlines() if line.startswith("Test, with")]
    assert paused[-4:] == [f"{kept:+.1%}", f"{1 - 0.94 * 0.95:.1%}", "1", "3"]
    assert "Test before the start: 9 days, 2020-01-02 to 2020-01-10." in said
    assert "Follow: no paper day yet." in said
    assert "not after costs" in said


def test_leaving_costs_only_a_position_that_was_carried_into_the_day(
    market, client: TestClient, api: TerminalApi
) -> None:
    for name in ("open", "high", "low", "close"):
        market.bars.loc[:9, name] = [100.0, 94.0, *[89.3] * 8]
    # Held over the closes of bars 0 to 2 and sold at bar 3's open, the first day of the pause.
    saved_run(client, api, 'trades = [{"entry_i": 0, "exit_i": 3}]', pct=1.0)
    follow(NAME, api=api)
    (paused,) = [
        line.split()
        for line in str(pause_and_rival(NAME)).splitlines()
        if line.startswith("Test, with")
    ]
    # The account after the 1% entry fee is 0.99, and 0.883 two closes later; then 1% to leave.
    assert paused[-4:] == [f"{0.883 / 0.99 * 0.99 - 1:+.1%}", "11.7%", "1", "7"]


def test_a_setup_lab_idea_uses_the_returns_of_its_rerun(
    market, client: TestClient, api: TerminalApi
) -> None:
    rule = "def rule(df):\n    return df.index % 12 == 2"
    setup_lab(market.plain_bars(10), lambda df: df.index % 12 == 2, symbol="BTC/USD")
    save_idea(NAME, run=1, code=rule, api=api)
    follow(NAME, hold=4, api=api)
    said = str(pause_and_rival(NAME))
    assert "Test before the start: 9 days" in said
    (plain,) = [line.split() for line in said.splitlines() if line.startswith("Test, as it is")]
    assert plain[-2] == f"{(1 - 0.001 + 4 / 103 - 0.001 * 107 / 103) - 1:+.1%}"


def test_a_setup_trade_that_is_open_at_the_start_counts_as_held(market, api: TerminalApi) -> None:
    rule = "def rule(df):\n    return df.index == 3"
    setup_lab(market.plain_bars(10), lambda df: df.index == 3, symbol="BTC/USD")
    save_idea(NAME, run=1, code=rule, api=api)
    follow(NAME, hold=20, api=api)
    (plan,) = rows()
    # In at the open of bar 4, so it is carried into bars 5 to 9; the first return is that of bar 1.
    assert _tested_line(plan).held.tolist() == [False] * 4 + [True] * 5


def test_wrong_settings_and_names_are_one_sentence_each(by_hand) -> None:
    assert str(pause_and_rival("x")).startswith("No idea is followed yet.")
    by_hand(FALLS)
    assert str(pause_and_rival("x")) == f'"x" is not followed. Followed ideas: "{NAME}".'
    for fall, back in ((0, 0), (100, 5), ("ten", 5), (10, 10), (10, -1), (True, 0)):
        said = str(pause_and_rival(NAME, fall=fall, back=back))
        assert said.startswith(("fall must be", "back must be"))
        assert "\n" not in said


def test_a_later_day_changes_no_earlier_day_of_the_pause_line(by_hand) -> None:
    returns = np.random.default_rng(3).normal(0, 0.03, 60)
    by_hand(returns)
    by_hand([*returns[:40], *np.full(20, 0.2)], key="saved-2")
    first, second = (_followed_line(rows(), key) for key in ("saved-1", "saved-2"))
    pd.testing.assert_series_equal(first.returns.iloc[:40], second.returns.iloc[:40])
    assert first.held[:40].tolist() == second.held[:40].tolist()
    assert not first.held[0]
