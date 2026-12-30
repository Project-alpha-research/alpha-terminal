"""A challenger beside a followed idea, on bars that grow by a day."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.follow import follow, followed, unfollow, update_follows
from alpha_terminal.follow.book import active, challenger_of, journal
from alpha_terminal.follow.table import follows_frame
from alpha_terminal.follow_rival import _followed_line, pause_and_rival
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from paper_steps import Steps

NAME = "Always in"
ALWAYS = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
SHORT = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1, "dir": "short"}]'
ON_NOW = "Each day counts on the prices of now, read on the bars up to that day."
FINISHED_ONLY = "Finished trades only, and not all of their days."
STAYS = "Nothing changes by itself. The followed idea stays the followed idea."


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


def let_days_come(market, api: TerminalApi, count: int) -> list[str]:
    said = []
    for _ in range(count):
        market.today += 1
        said += update_follows(api, Pacer(clock=lambda: 0.0, sleep=lambda _s: None))
    return said


def rows() -> list[dict]:
    return journal().read()[0]


def of(key: str, kind: str = "day") -> list[dict]:
    """The lines of one kind of the idea or challenger with this id."""
    follows = {row["follow"] for row in rows() if row["type"] == "start" and row["idea"] == key}
    return [row for row in rows() if row["follow"] in follows and row["type"] == kind]


# --- the challenger ------------------------------------------------------------------------------


def test_idea_and_challenger_have_their_lines_in_one_whole_chain(
    market, client: TestClient, api: TerminalApi
) -> None:
    saved_run(client, api)
    rival = backtest(client, SHORT, pct=0)
    follow(NAME, api=api)
    said = follow(NAME, challenger=rival, api=api)
    assert (
        f"Run {rival} (BTC/USD daily bars, commission 0, not after costs) is followed beside it "
        "after 2020-01-10." in said
    )
    assert len(let_days_come(market, api, 3)) == 6  # one sentence for each of the two, each day
    (idea,) = active(rows())
    assert [r["position"] for r in of(idea["idea"])] == ["long"] * 3
    beside = of(f"{idea['idea']}~{rival}")
    assert [r["position"] for r in beside] == ["short"] * 3
    assert {r["beside"] for r in beside} == {idea["idea"]}
    assert not any("beside" in r for r in of(idea["idea"]))
    assert journal().read()[1] == []
    text = followed()
    assert text.count("3 days followed") == 1
    assert f"Beside it since 2020-01-10: run {rival}." in text
    assert len(follows_frame(rows())) == 1
    before = journal().path.read_bytes()
    market.today -= 1
    let_days_come(market, api, 1)  # the same day once more
    assert journal().path.read_bytes() == before


def test_follow_with_a_challenger_starts_the_idea_as_well(
    market, client: TestClient, api: TerminalApi
) -> None:
    saved_run(client, api)
    rival = backtest(client, SHORT)
    said = follow(NAME, challenger=rival, api=api)
    assert "is followed on paper after 2020-01-10" in said
    assert (
        f"Run {rival} (BTC/USD daily bars, commission 0.10% a side) is followed beside it" in said
    )


def test_a_second_challenger_ends_the_first_and_keeps_its_lines(
    market, client: TestClient, api: TerminalApi
) -> None:
    run = saved_run(client, api)
    first, second = backtest(client, SHORT), backtest(client, "trades = []")
    follow(NAME, challenger=first, api=api)
    let_days_come(market, api, 1)
    before = journal().path.read_bytes()
    assert f"Run {first} is followed beside it since 2020-01-10." in follow(
        NAME, challenger=first, api=api
    )
    assert journal().path.read_bytes() == before
    said = follow(NAME, challenger=second, api=api)
    assert f"Run {first} is no longer followed; its lines stay." in said
    assert journal().path.read_bytes().startswith(before)
    let_days_come(market, api, 1)
    (idea,) = active(rows())
    assert len(of(f"{idea['idea']}~{first}")) == 1
    assert len(of(f"{idea['idea']}~{second}")) == 1
    assert "2 challengers were followed beside this idea so far." in str(pause_and_rival(NAME))
    save_idea("Newer", run=run, api=api)
    follow(NAME, challenger="Newer", api=api)  # by the name of a saved idea
    assert challenger_of(rows(), idea)["idea"] == f"{idea['idea']}~{run}"
    assert "3 challengers were followed" in str(pause_and_rival(NAME))
    follow(NAME, challenger=first, api=api)  # the same version once more is no new one
    assert "3 challengers were followed" in str(pause_and_rival(NAME))


def test_an_idea_that_ends_while_the_challenger_starts_leaves_no_line_behind(
    market, client: TestClient, api: TerminalApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alpha_terminal.follow import start

    saved_run(client, api)
    follow(NAME, api=api)
    real = start.read_bars

    def slow(*args):
        unfollow(NAME)
        return real(*args)

    monkeypatch.setattr(start, "read_bars", slow)
    said = follow(NAME, challenger=backtest(client, SHORT), api=api)
    assert "No challenger is followed" in said
    assert "is followed beside it after" not in said
    assert rows()[-1]["type"] == "end"


def test_unfollow_ends_both_and_a_plain_follow_has_no_challenger(
    market, client: TestClient, api: TerminalApi
) -> None:
    saved_run(client, api)
    follow(NAME, challenger=backtest(client, SHORT), api=api)
    assert "no longer followed" in unfollow(NAME)
    let_days_come(market, api, 1)
    assert not [row for row in rows() if row["type"] == "day"]
    follow(NAME, api=api)
    said = str(pause_and_rival(NAME))
    assert "No challenger is followed beside it." in said
    assert STAYS in said
    assert "1 challenger was followed beside this idea so far." in said


@pytest.mark.parametrize("wrong", [99, "No such idea", "setup", "hourly"])
def test_a_challenger_that_cannot_be_followed_is_a_sentence_and_the_idea_goes_on(
    market, client: TestClient, api: TerminalApi, wrong: object
) -> None:
    saved_run(client, api)
    if wrong == "setup":
        setup_lab(market.plain_bars(10), lambda df: df.index == 3, symbol="BTC/USD")
        wrong = read_rows()[-1]["run_index"]
    elif wrong == "hourly":
        from alpha_terminal.engine.ledger import append_row

        hourly = {"timeframe": "1h", "market": "BTC/USD|1h"}
        wrong = append_row({**read_rows()[0], **hourly})["run_index"]
    said = follow(NAME, challenger=wrong, api=api)
    assert "is followed on paper after 2020-01-10" in said
    assert len([row for row in rows() if row["type"] == "start"]) == 1
    assert "No challenger is followed. " in said


def test_a_challenger_that_breaks_costs_the_idea_nothing(
    market, client: TestClient, api: TerminalApi
) -> None:
    saved_run(client, api)
    rival = backtest(client, ALWAYS + "\nif len(df) > 11: raise RuntimeError('no')")
    follow(NAME, challenger=rival, api=api)
    said = let_days_come(market, api, 1)
    assert said[0] == f'Follow of "{NAME}": 1 new day written.'
    assert said[1].startswith(f'Challenger "run {rival}": no day was added.') and "no (" in said[1]
    (idea,) = active(rows())
    assert len(of(idea["idea"])) == 1
    (error,) = of(f"{idea['idea']}~{rival}", "error")
    assert error["beside"] == idea["idea"]
    assert "RuntimeError: no" in str(pause_and_rival(NAME))
    assert "RuntimeError" not in followed()


def test_a_journal_from_before_challengers_is_read_as_it_was(
    market, client: TestClient, api: TerminalApi
) -> None:
    saved_run(client, api)
    follow(NAME, api=api)
    let_days_come(market, api, 2)
    assert b"beside" not in journal().path.read_bytes()
    assert journal().read()[1] == []
    assert "2 days followed: too few" in followed()
    assert "Beside it" not in followed()


# --- side by side --------------------------------------------------------------------------------


@pytest.mark.parametrize(("days", "enough"), [(60, True), (59, False)])
def test_the_idea_beside_itself_cannot_be_told_apart(days: int, enough: bool, by_hand) -> None:
    returns = np.random.default_rng(1).normal(0.001, 0.01, days)
    by_hand(returns)
    by_hand(returns, key="saved-1~1", beside="saved-1")
    said = str(pause_and_rival(NAME))
    if enough:
        assert "is +0.00, with a 95% range from +0.00 to +0.00." in said
        assert "These days cannot tell the two apart." in said
    else:
        assert "Too few common days for a range: 59 of 60." in said
        assert "95% range" not in said
    assert STAYS in said
    assert "1 challenger was followed beside this idea so far. The best of several looks" in said


def test_only_the_days_since_the_challenger_began_count(by_hand) -> None:
    returns = np.random.default_rng(1).normal(0.001, 0.01, 200)
    by_hand([*np.full(30, -0.5), *returns])
    by_hand(returns + 0.01, key="saved-1~7", run=7, start=30, beside="saved-1")
    said = str(pause_and_rival(NAME))
    table = {line.split()[0]: line.split() for line in said.splitlines() if "200 common" in line}
    assert table
    (idea,) = [line.split() for line in said.splitlines() if line.startswith("Idea ")]
    (rival,) = [line.split() for line in said.splitlines() if line.startswith("Run 7 ")]
    assert idea[1] == f"{np.prod(1 + returns) - 1:+.1%}"
    assert rival[2] == f"{np.prod(1.01 + returns) - 1:+.1%}"
    assert "The challenger's Sharpe less the idea's is +" in said  # it made 1% a day more
    assert "The whole range is above 0: on these days the challenger had the higher" in said
    by_hand(returns - 0.01, key="saved-1~8", run=8, start=30, beside="saved-1")
    end = {"type": "end", "follow": "saved-1~7", "beside": "saved-1"}
    journal().add(lambda _rows: [end])
    assert "The whole range is below 0: on these days the idea had the higher" in str(
        pause_and_rival(NAME)
    )


def test_two_markets_are_said_and_a_flat_challenger_has_no_range(by_hand) -> None:
    by_hand(np.random.default_rng(1).normal(0, 0.01, 70))
    by_hand(np.zeros(70), key="saved-1~7", run=7, symbol="SPY", beside="saved-1")
    said = str(pause_and_rival(NAME))
    assert "The two are on two markets (BTC/USD and SPY): only common days count." in said
    assert "One of the two does not vary on these days, so there is no range." in said
    assert said.count("survivors only") == 1


# --- each day as it read in time -----------------------------------------------------------------


def row_of(name: str, begins: str) -> list[str]:
    """The figures of one row of the printed tables."""
    (line,) = [one for one in str(pause_and_rival(name)).splitlines() if one.startswith(begins)]
    return line.removeprefix(begins).split()


def test_a_trade_that_was_written_afterwards_is_no_paper_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = Steps(monkeypatch)
    steps.follow("A", "B")
    steps.follow("C", challenger="A")
    steps.each_day()
    assert row_of("A", "Follow, as it is") == ["+0.0%", "0.0%"]
    assert row_of("B", "Follow, as it is") == ["+0.0%", "0.0%"]
    assert row_of("B", "Follow, with the pause") == ["+0.0%", "0.0%", "0", "0"]
    assert "The line with the pause is not paused now." in str(pause_and_rival("B"))
    assert row_of("C", "Follow, as it is")[0] == "+10.0%"
    assert row_of("C", "Idea ")[0] == "+10.0%"
    assert row_of("C", "Run 4 ") == ["+0.0%", "not", "defined", "0.0%"]
    said = str(pause_and_rival("C"))
    assert f"Challenger: 3 days read differently later. {ON_NOW}" in said
    assert "newest value" not in said


def test_the_pause_takes_the_position_that_was_held_in_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = Steps(monkeypatch)
    steps.follow("B", "Long")
    steps.each_day()
    held = {
        row["name"]: _followed_line(rows(), row["follow"]).held.tolist() for row in active(rows())
    }
    assert held == {"B": [False] * 12, "Long": [False] + [True] * 11}


def test_a_first_wrong_close_leaves_the_whole_move_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = Steps(monkeypatch)
    steps.follow("Long")
    for sent in ((100,), (100, 110), (100, 100, 110)):
        steps.scan(*sent)
    assert row_of("Long", "Follow, as it is")[0] == "+10.0%"


def test_an_old_line_without_a_reading_in_time_is_said_as_followed_says_it(by_hand) -> None:
    by_hand([0.1, 0.0])
    was, now = ({"position": "long", "return": made} for made in (0.1, 0.05))
    old = {"type": "changed", "follow": "saved-1", "day": "2026-01-02", "was": was, "now": now}
    journal().add(lambda _rows: [old])
    said = str(pause_and_rival(NAME))
    assert row_of(NAME, "Follow, as it is")[0] == "+10.0%"
    assert "1 day reads differently later. 1 of these days counts as first written: " in said
    assert ON_NOW not in said


def test_a_script_that_hides_its_open_trade_is_said_beside_the_figures(by_hand) -> None:
    by_hand([0.1, 0.0], hides_open=True)
    by_hand([0.1, 0.0], key="saved-1~7", run=7, beside="saved-1", hides_open=True)
    said = str(pause_and_rival(NAME))
    assert f"Follow: 2 days, 2026-01-02 to 2026-01-03. {FINISHED_ONLY}" in said
    assert f"Challenger: {FINISHED_ONLY}" in said
    by_hand([0.1, 0.0], key="saved-2", name="Closes its trade", hides_open=False)
    assert FINISHED_ONLY not in str(pause_and_rival("Closes its trade"))


def test_the_text_is_short_and_plain_and_nothing_is_written(
    market, client: TestClient, api: TerminalApi
) -> None:
    saved_run(client, api, symbol="SPY")
    rival = backtest(client, SHORT, symbol="SPY")
    ledger = ledger_path().read_bytes()
    follow(NAME, challenger=rival, api=api)
    let_days_come(market, api, 6)
    kept = journal().path.read_bytes()
    said = str(pause_and_rival(NAME))
    assert len(said) < 2500
    assert "Paper only: no order is sent." in said
    assert not [word for word in (*FORBIDDEN_WORDS, "winner") if word in said.lower()]
    assert (ledger_path().read_bytes(), journal().path.read_bytes()) == (ledger, kept)


def test_the_longest_text_stays_short_enough_to_quote(by_hand) -> None:
    returns = np.random.default_rng(1).normal(0, 0.01, 300)
    by_hand(returns, name="x" * 200, symbol="SPY", pct=0.25, hides_open=True)
    more = {"run": 1234, "symbol": "BTC/USD", "beside": "saved-1", "pct": 0.25, "hides_open": True}
    by_hand(returns, key="saved-1~1234", **more)
    seen = {"position": "long", "return": 0.0}
    late = {"type": "changed", "day": "2026-01-04", "was": seen, "now": seen}
    error = {"type": "error", "follow": "saved-1~1234", "error": "no " * 200}
    changed = [{**late, "follow": key} for key in ("saved-1", "saved-1~1234")]
    journal().add(lambda _rows: [*changed, error])
    said = str(pause_and_rival("x" * 200))
    assert len(said) < 2500
    assert "Its last error, on " in said
    assert "Challenger: 1 day reads differently later" in said
    assert "The best of several looks better than it is." in said


def test_nothing_here_loads_code_that_talks_to_a_broker() -> None:
    code = (
        "import sys, alpha_terminal.follow_rival; "
        "print([m for m in sys.modules if 'broker' in m or 'brueconnect' in m])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
