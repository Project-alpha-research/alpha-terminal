"""A market the terminal no longer knows: when it is marked as ended, and what stays as it is.

A recorder stands in for the terminal and the state folder is temporary.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.research.bars_store import index, refresh
from alpha_terminal.research.refresh_summary import RefreshSummary
from alpha_terminal.terminal_api import TerminalApi

# Off the list this coin is read on Thursdays: 26 November and 3 December 2026 are two of them.
COIN, OTHER = Market("COIN3/USD", "crypto"), Market("OTHER/USD", "crypto")
LAST = date(2026, 11, 21)
FIVE_DAYS, TWELVE_DAYS = date(2026, 11, 26), date(2026, 12, 3)


def daily(last: date) -> list[list[float]]:
    days = pd.date_range(end=last, periods=320)
    return [[d.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in days]


class Terminal:
    """Gives the bars of a symbol, or the status it is set to; keeps what was asked."""

    def __init__(self) -> None:
        self.gives: dict[str, list | int] = {}
        self.asked: list[str] = []
        client = httpx.Client(transport=httpx.MockTransport(self.answer), base_url="http://x")
        self.api = TerminalApi(client=client)

    def answer(self, request: httpx.Request) -> httpx.Response:
        symbol = request.url.params["symbol"]
        self.asked.append(symbol)
        found = self.gives[symbol]
        if isinstance(found, int):
            return httpx.Response(found, json={"detail": "no"})
        return httpx.Response(200, json={"candles": found})

    def refresh(self, today: date, *markets: Market) -> RefreshSummary:
        self.gives[OTHER.symbol] = daily(today)
        pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
        return refresh(self.api, [OTHER, *markets], pacer, today=today)


def row() -> dict:
    return next(one for one in index() if one["symbol"] == COIN.symbol)


@pytest.fixture()
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


@pytest.fixture()
def terminal(state: Path) -> Terminal:
    """The coin was on the list to 22 November and has daily bars to the 21st."""
    made = Terminal()
    made.gives[COIN.symbol] = daily(LAST)
    made.refresh(LAST + timedelta(days=1), COIN)
    made.asked.clear()
    return made


def test_a_market_the_terminal_no_longer_knows_ends_after_ten_days(
    terminal: Terminal, state: Path
) -> None:
    before, file = row(), state / "bars" / "COIN3%2FUSD.csv.gz"
    stored = file.read_bytes()
    terminal.gives[COIN.symbol] = 404

    summary = terminal.refresh(FIVE_DAYS)
    assert COIN.symbol in terminal.asked and COIN.symbol in summary.failed
    assert row() == before | {"ended": ""}

    summary = terminal.refresh(TWELVE_DAYS)
    assert COIN.symbol in summary.failed
    assert row() == before | {"ended": "2026-11-21"}
    assert file.read_bytes() == stored


@pytest.mark.parametrize("status", [400, 429, 502])
def test_another_error_ends_no_market(terminal: Terminal, status: int) -> None:
    terminal.gives[COIN.symbol] = status
    terminal.refresh(TWELVE_DAYS)
    assert COIN.symbol in terminal.asked
    assert row()["ended"] == ""


def test_bars_that_come_again_clear_the_mark(terminal: Terminal) -> None:
    terminal.gives[COIN.symbol] = 404
    terminal.refresh(TWELVE_DAYS)
    assert row()["ended"] == "2026-11-21"
    terminal.asked.clear()
    # Back on the list, so it is read that day.
    terminal.gives[COIN.symbol] = daily(TWELVE_DAYS)
    terminal.refresh(TWELVE_DAYS + timedelta(days=1), COIN)
    assert (row()["ended"], row()["last"]) == ("", "2026-12-03")


def test_a_market_marked_by_an_empty_answer_keeps_its_mark(terminal: Terminal) -> None:
    terminal.gives[COIN.symbol] = []
    terminal.refresh(LAST + timedelta(days=2), COIN)
    assert row()["ended"] == "2026-11-21"
    terminal.gives[COIN.symbol] = 404
    terminal.refresh(LAST + timedelta(days=3), COIN)
    assert row()["ended"] == "2026-11-21"


def test_an_index_row_of_before_the_field_is_no_error(terminal: Terminal, state: Path) -> None:
    file = state / "bars" / "index.json"
    old = [{k: v for k, v in one.items() if k != "ended"} for one in index()]
    file.write_text(json.dumps({"markets": old}))
    terminal.gives[COIN.symbol] = 404
    terminal.refresh(FIVE_DAYS)
    assert not row().get("ended")
    terminal.refresh(TWELVE_DAYS)
    assert row()["ended"] == "2026-11-21"


def test_a_market_that_was_never_held_gets_no_row(state: Path) -> None:
    terminal = Terminal()
    terminal.gives[COIN.symbol] = 404
    summary = terminal.refresh(TWELVE_DAYS, COIN)
    assert list(summary.failed) == [COIN.symbol]
    assert [one["symbol"] for one in index()] == [OTHER.symbol]
