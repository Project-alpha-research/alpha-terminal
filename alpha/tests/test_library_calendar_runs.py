"""The calendar ideas as the owner asks for them, with the number of their separate episodes."""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

import alpha_terminal.setup_lab.load as load_module
import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.library import PUBLISHED_DIR, load_records
from alpha_terminal.research.us_calendar import sessions
from alpha_terminal.terminal_api import TerminalApi


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def fourteen_months() -> pd.DataFrame:
    days = sessions("2024-01-02", "2025-02-28")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, len(days))))
    open_ = np.r_[100.0, close[:-1]]
    frame = pd.DataFrame({"ts": days.as_unit("s").asi8, "open": open_})
    return frame.assign(
        high=np.maximum(open_, close), low=np.minimum(open_, close), close=close, volume=1.0
    )


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A terminal with fourteen made-up months; its backtest route runs the real engine."""
    bars = fourteen_months()

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"candles": bars.to_numpy().tolist()})

    def fake() -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    def post(path: str, body: dict, *, timeout: float | None = None) -> dict:
        run = AlphaEngine().run(body["script"], bars.copy(), body["symbol"], "1d", body["options"])
        return {"stats": run.stats}

    monkeypatch.setattr(load_module, "TerminalApi", fake)
    sweeper = SimpleNamespace(post=post, close=lambda: None)
    monkeypatch.setattr(sweep_module, "TerminalApi", lambda url: sweeper)
    monkeypatch.setattr(sweep_module, "Pacer", lambda: SimpleNamespace(wait=lambda: None))


def test_the_library_holds_these_eight_calendar_ideas() -> None:
    held = {r.id for r in load_records() if r.run is not None and r.run.family == "calendar"}
    assert held >= {
        "turn-of-the-month",
        "halloween-effect",
        "month-end-bonds",
        "monday",
        "before-a-holiday",
        "option-expiry-week",
        "same-month-market",
        "bitcoin-weekend",
    }


def test_a_setup_says_how_many_episodes_it_has(terminal: None) -> None:
    text = run_idea("turn-of-the-month", symbol="SPY")
    # The session before the last one of each month, from January 2024 to February 2025.
    assert text.count("14 separate episodes, from 2024-01-30 to 2025-02-27") == 1
    assert len(read_rows()) == 1
    assert len(text) < 3000


def test_a_script_says_how_many_trades_it_made(terminal: None) -> None:
    text = run_idea("option-expiry-week", symbol="SPY")
    (row,) = read_rows()
    trades = load_result(row["result_sha256"])["trades"]
    assert len(trades) == 14
    # The weeks of 19 January 2024 and 21 February 2025; Presidents' Day is a Monday, so the last
    # week starts on Tuesday the 18th. Both are left on the first session of the next week.
    assert "14 separate episodes, from 2024-01-16 to 2025-02-24." in text


def test_two_markets_have_a_line_each(terminal: None) -> None:
    text = run_idea("halloween-effect")
    for symbol in ("SPY", "EFA"):
        said = f"{symbol}: 2 separate episodes, from 2024-01-03 to 2025-02-28."
        assert text.count(said) == 1


def test_a_setup_on_two_markets_has_a_line_each(terminal: None) -> None:
    text = run_idea("turn-of-the-month", symbol=["SPY", "QQQ"])
    for symbol in ("SPY", "QQQ"):
        said = "14 separate episodes, from 2024-01-30 to 2025-02-27, in 2 different years."
        assert text.count(f"{symbol}: {said}") == 1


def test_many_markets_keep_the_text_short_enough_to_quote(terminal: None) -> None:
    text = run_idea("halloween-effect", symbol=[f"MARKET{i}" for i in range(40)])
    assert len(text) < 3000
    assert "lines of the result were cut." in text


def test_another_family_has_no_such_line(terminal: None) -> None:
    text = run_idea("high-volume-premium", symbol="SPY")
    assert "Setup Lab: SPY" in text
    assert "separate episode" not in text


@pytest.mark.parametrize(
    ("name", "found_later"),
    [
        ("turn-of-the-month", "McConnell and Xu (2008, Financial Analysts Journal 64(2)"),
        ("halloween-effect", "Andrade, Chhaochharia and Fuerst (2013, Financial Analysts Journal"),
    ],
)
def test_the_code_joined_the_record_and_left_its_words(name: str, found_later: str) -> None:
    record = tomllib.loads((PUBLISHED_DIR / f"{name}.toml").read_text(encoding="utf-8"))
    assert record["decay_evidence"].startswith(found_later)
    assert list(record)[-1] == "run"
