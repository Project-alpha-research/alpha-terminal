"""`health` on days that are missing: every line is unknown, unless the market was closed.

The bars come one a day from Wednesday 2020-01-01; the engine drops the weekends of SPY. A case
brings the journal up to one day and then sets the clock.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.follow import follow, update_follows
from alpha_terminal.follow_health import health
from alpha_terminal.home.bars import Pacer
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.research import bars_store
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

NAME = "Hold it"
SCRIPT = 'trades = [{"entry_i": 1, "exit_i": len(df) - 1}]'
# 2020-02-14 is a Friday, 2020-02-18 a Tuesday.
FRIDAY, TUESDAY, WEDNESDAY, THURSDAY = "2020-02-14", "2020-02-18", "2020-02-19", "2020-02-20"


class Bars:
    """The `lse` provider: the completed bars up to the day `last`."""

    name = "lse"
    last = "2020-02-10"

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        days = pd.date_range("2020-01-01", self.last)
        close = 100 + np.arange(len(days)) % 7 * 0.5
        prices = {"open": close, "high": close + 1, "low": close - 1, "close": close}
        return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": 1000.0})


@pytest.fixture
def ask(state: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str, str, str], object]:
    """`ask(symbol, last, now)`: health when the newest paper day is `last` and the clock `now`."""
    bars = Bars()
    monkeypatch.setattr(clean, "lookup", lambda symbol: "crypto" if "/" in symbol else "etf")
    app = build_app()
    app.state.registry.register(bars)
    client = TestClient(app, base_url="http://127.0.0.1")
    api = TerminalApi(client=client)

    def asked(symbol: str, last: str, now: str) -> object:
        if not read_rows():
            body = {"provider": "lse", "symbol": symbol, "timeframe": "1d", "script": SCRIPT}
            client.post("/api/backtest", json=body)
            save_idea(NAME, run=read_rows()[-1]["run_index"], api=api)
            assert "is followed on paper after" in follow(NAME, api=api)
            bars.last = last
            pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
            assert "new day" in update_follows(api, pacer)[0]
        at = datetime.fromisoformat(now).replace(tzinfo=UTC)
        monkeypatch.setattr(clean, "clock", lambda: at)
        return health(NAME, api=api)

    return asked


def test_missing_days_make_every_line_unknown(ask) -> None:
    text = str(ask("SPY", TUESDAY, "2020-02-21T12:00"))
    assert text.split("\n")[0] == (
        "No paper day since 2020-02-18: 2 days are missing. The scan did not run, the source sent "
        "no bar, or it was a holiday."
    )
    for name in ("data", "costs and fills", "exposure and market", "result"):
        assert f"\nUnknown since 2020-02-19: {name}. Up to 2020-02-18: " in text
    assert "Nothing unusual" not in text


@pytest.mark.parametrize(
    ("symbol", "missing"), [("SPY", []), ("BTC/USD", ["2020-02-15", "2020-02-16"])]
)
def test_a_weekend_is_missing_for_a_coin_and_not_for_a_fund(symbol: str, missing: list, ask):
    found = ask(symbol, FRIDAY, "2020-02-17T12:00")
    assert found.data["missing"] == missing
    assert str(found).startswith("No paper day since") == bool(missing)


def test_yesterday_is_missing_only_after_the_daily_scan(ask) -> None:
    # Only the bar of Wednesday, which is yesterday, is not there.
    early, later = (str(ask("BTC/USD", TUESDAY, f"{THURSDAY}T{at}")) for at in ("01:00", "03:00"))
    assert "Nothing unusual" in early and "missing" not in early
    assert later.startswith("No paper day since 2020-02-18: 1 day is missing.")
    assert "Nothing unusual" not in later


def test_a_holiday_that_spy_shows_is_not_missing(ask, monkeypatch: pytest.MonkeyPatch) -> None:
    def library(*days: str) -> None:
        frame = pd.DataFrame({"ts": pd.DatetimeIndex(days).as_unit("s").asi8})
        monkeypatch.setattr(bars_store, "index", lambda: [{"symbol": "SPY", "last": days[-1]}])
        monkeypatch.setattr(bars_store, "stored_bars", lambda _symbol: frame)

    def missing() -> list[str]:
        return ask("SPY", TUESDAY, f"{THURSDAY}T12:00").data["missing"]

    assert missing() == [WEDNESDAY]  # SPY is not in the library
    library(TUESDAY, THURSDAY)
    assert missing() == []
    # No later bar yet: the hole cannot be told from a day that was not read.
    library(TUESDAY)
    assert missing() == [WEDNESDAY]
