"""Three followed scripts on closes worked by hand, one scan a day.

Script A (short) and script B (long) write a trade of one day only when later bars are there, so
neither knew a trade in time: the paper account of each made 0%. C is always short, and the price
goes from 100 to 90: +10%. The newest rerun of A made 1.04 ** 3 - 1 and that of B 0.96 ** 3 - 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.follow import follow, update_follows
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

CLOSES = (96, 96, 92.16, 92.16, 92.16, 88.4736, 88.4736, 88.4736, 90, 90, 90, 90)
_AFTERWARDS = """n, c = len(df), df.close
trades = [{{"entry_i": i, "exit_i": i + 1, "dir": "{side}"}}
          for i in range(2, n - 3) if c[i] < 0.97 * c[i-1]]"""
_ALWAYS = 'trades = [{{"entry_i": 0, "exit_i": len(df) - 1, "dir": "{side}"}}]'
SCRIPTS = {
    "A": _AFTERWARDS.format(side="short"),
    "B": _AFTERWARDS.format(side="long"),
    "C": _ALWAYS.format(side="short"),
    "Long": _ALWAYS.format(side="long"),
}


class Steps:
    """The `lse` provider: `before` bars up to a close of 100, then the closes it sends now."""

    name = "lse"

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, before: int = 5, wobble: float = 0.0
    ) -> None:
        monkeypatch.setattr(clean, "lookup", lambda symbol: "crypto")
        monkeypatch.setattr(clean, "clock", self.now)
        # `wobble` moves every second bar but the last one, so that the test's own days vary.
        self.start = [100.0 + wobble * (k % 2) for k in reversed(range(before))]
        self.sent: Sequence[float | None] = ()  # None is a day without a bar
        app = build_app()
        app.state.registry.register(self)
        self.client = TestClient(app, base_url="http://127.0.0.1")
        self.api = TerminalApi(client=self.client)

    def now(self) -> datetime:
        """An hour into the day after the newest bar, so no day is missing."""
        days = len(self.start) + len(self.sent)
        return datetime(2020, 1, 1, 1, tzinfo=UTC) + timedelta(days=days)

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        close = pd.Series([*self.start, *self.sent], dtype="float64")
        ts = 1577836800 + np.arange(len(close)) * 86400
        close = close.set_axis(ts).dropna()
        opened = close.shift(1).fillna(close.iloc[0])
        ends = pd.concat([opened, close], axis=1)
        bars = {"open": opened, "high": ends.max(axis=1), "low": ends.min(axis=1), "close": close}
        return pd.DataFrame({**bars, "volume": 1000.0}).rename_axis("ts").reset_index()

    def run(self, name: str) -> int:
        """Test one of the scripts without commission; its number in the ledger."""
        body = {"provider": "lse", "symbol": "BTC/USD", "timeframe": "1d", "script": SCRIPTS[name]}
        self.client.post("/api/backtest", json={**body, "options": {"commission_pct": 0}})
        return read_rows()[-1]["run_index"]

    def follow(self, *names: str, challenger: str | None = None) -> None:
        for name in names:
            save_idea(name, run=self.run(name), api=self.api)
            beside = {} if challenger is None else {"challenger": self.run(challenger)}
            assert "is followed on paper" in follow(name, api=self.api, **beside)

    def scan(self, *sent: float | None) -> None:
        """One scan on which the source sends these closes after the start."""
        self.sent = sent
        assert update_follows(self.api, Pacer(clock=lambda: 0.0, sleep=lambda _s: None))

    def each_day(self) -> None:
        for shown in range(1, len(CLOSES) + 1):
            self.scan(*CLOSES[:shown])
