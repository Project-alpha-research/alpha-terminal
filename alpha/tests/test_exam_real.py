"""The real case of the exam, read from records that the product itself wrote.

The idea is tested, walked forward, saved and followed through the real app; only the market data
is made up. So a record that changes its form makes this file fail, and not only the exam.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.exam import __main__ as command
from alpha_terminal.exam.__main__ import main
from alpha_terminal.follow import follow
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.write import INDEX
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

NAME = "Every tenth day"
# It buys and sells at once, so after costs it loses on any bars.
SCRIPT = """# run: BTC/USD 1d
hold = int(params.get("hold", 1))
trades = [{"entry_i": i, "exit_i": i + hold, "dir": "short"} for i in range(1, len(df) - 9, 9)]
"""
OTHER = SCRIPT.replace("9)]", "11)]")


@pytest.fixture
def api(walk400, monkeypatch: pytest.MonkeyPatch, state: Path) -> TerminalApi:
    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs: object):
            return walk400

    monkeypatch.setattr(clean, "lookup", lambda symbol: "crypto")
    app = build_app()
    app.state.registry.register(Bars())
    return TerminalApi(client=TestClient(app, base_url="http://127.0.0.1"))


def go(api: TerminalApi, *, walked: str = SCRIPT, followed: bool = True, **options: object) -> None:
    """The six steps, as the assistant would take them."""
    body = {"provider": "lse", "symbol": "BTC/USD", "timeframe": "1d"}
    api.post("/api/backtest", {**body, "script": SCRIPT, "options": options})
    run = read_rows()[-1]["run_index"]
    grid = {"params": {"hold": "1,2"}, "options": options}
    api.post("/api/backtest/walkforward", {**body, "script": walked, **grid})
    save_idea(NAME, run=run, api=api)
    if followed:
        follow(NAME, api=api)


def missing(capsys: pytest.CaptureFixture[str]) -> list[str]:
    capsys.readouterr()
    ended = main(["real", NAME])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 7 and all(line.startswith(("yes  ", "no   ")) for line in lines)
    found = [line[5:] for line in lines if line.startswith("no ")]
    assert ended == (1 if found else 0)
    return found


def test_a_case_with_a_loss_is_whole(api: TerminalApi, capsys) -> None:
    go(api)
    assert read_rows()[0]["readings"]["netProfit"] < 0
    before = {path: path.read_bytes() for path in state_dir().rglob("*") if path.is_file()}
    assert missing(capsys) == []
    after = {path: path.read_bytes() for path in state_dir().rglob("*") if path.is_file()}
    assert after == before  # it looks and changes nothing


def test_a_walk_forward_of_another_script_does_not_count(api: TerminalApi, capsys) -> None:
    go(api, walked=OTHER)
    (line,) = missing(capsys)
    assert "walk-forward" in line


def test_a_case_that_is_not_followed_or_has_no_page_is_named(api: TerminalApi, capsys) -> None:
    go(api, followed=False)
    save_idea("Another idea", run=1, api=api)
    follow("Another idea", api=api)  # its own follow does not count for this one
    (state_dir() / INDEX).write_text(json.dumps({}))
    page, paper = missing(capsys)
    assert "a page" in page and "followed on paper" in paper


def test_a_case_without_costs_is_named(api: TerminalApi, capsys) -> None:
    go(api, commission_pct=0)
    (line,) = missing(capsys)
    assert "after costs" in line


def test_an_idea_whose_run_is_gone_is_named(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    go(api)
    rows = read_rows()[1:]
    monkeypatch.setattr(command, "read_rows", lambda: rows)
    assert missing(capsys)[0] == "Run 1 is recorded with its readings."


@pytest.mark.parametrize(
    ("key", "said"),
    [("alphaHoldReturnPerYearPct", "Holding"), ("alphaRandomReturnPerYearPct", "Random dates")],
)
def test_a_run_with_nothing_beside_it_is_named(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch, capsys, key: str, said: str
) -> None:
    go(api)
    rows = read_rows()
    del rows[0]["readings"][key]
    monkeypatch.setattr(command, "read_rows", lambda: rows)
    (line,) = missing(capsys)
    assert said in line
