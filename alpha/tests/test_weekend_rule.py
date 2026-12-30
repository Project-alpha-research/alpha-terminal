"""One rule for bars of closed days: a backtest, Setup Lab and the bars library keep the same days.

One made-up market of each class has a bar on all seven days. The kept days are written out here,
not worked out from the class sets of the code.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal.engine import clean, state
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.research.bars_store import refresh, stored_bars
from alpha_terminal.setup_lab import load_bars
from alpha_terminal.terminal_api import TerminalApi

EVERY_DAY = [f"2026-11-{d}" for d in range(23, 31)] + [f"2026-12-0{d}" for d in range(1, 7)]
WEEKEND = ["2026-11-28", "2026-11-29", "2026-12-05", "2026-12-06"]
THANKSGIVING = "2026-11-26"
SESSIONS = [day for day in EVERY_DAY if day not in [*WEEKEND, THANKSGIVING]]
CANDLES = [[pd.Timestamp(d).timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0] for d in EVERY_DAY]


def days(frame: pd.DataFrame) -> list[str]:
    return [f"{day:%Y-%m-%d}" for day in pd.to_datetime(frame["ts"], unit="s")]


@pytest.mark.parametrize(
    ("asset_class", "category", "expected"),
    [
        ("stock", "Stocks", SESSIONS),
        ("etf", "ETFs", SESSIONS),
        ("crypto", "Crypto", EVERY_DAY),
        ("forex", "Forex", EVERY_DAY),
        ("index", "Indices", EVERY_DAY),
        ("futures", "Futures", EVERY_DAY),
        ("commodity", "Commodities", EVERY_DAY),
        ("volatility", "Volatility", EVERY_DAY),
    ],
)
def test_a_backtest_setup_lab_and_the_library_keep_the_same_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    asset_class: str,
    category: str,
    expected: list[str],
) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[{"symbol": "MADE", "category": category}])
        return httpx.Response(200, json={"candles": CANDLES})

    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1")
    api = TerminalApi(client=client)
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(clean, "lookup", lambda _symbol: asset_class)

    candles = pd.DataFrame(CANDLES, columns=["ts", "open", "high", "low", "close", "volume"])
    with state.call("run"):
        backtest = clean.prepare(candles, "MADE", "")
    lab = load_bars("MADE", api=api, now=datetime(2026, 12, 7, 12, tzinfo=UTC))
    refresh(api, [Market("MADE", asset_class)], Pacer(), today=date(2026, 12, 7))

    assert days(backtest) == expected
    assert days(lab) == expected
    assert days(stored_bars("MADE")) == expected
