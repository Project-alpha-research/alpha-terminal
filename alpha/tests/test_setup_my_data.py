"""Setup Lab on the owner's own files: `load_bars` and `event_days` read My Data when asked.

A stand-in for the terminal records which source each request for bars names. One test runs the
built app instead, because the length of a long file is decided by its own route.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.clean import DIVIDENDS_OUT
from alpha_terminal.launcher import build_app
from alpha_terminal.setup_lab import SetupLabError, event_days, load_bars, setup_lab
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient
from lse_terminal.providers import userdata

DAY = 86400
MONDAY = 1609718400  # 2021-01-04
NOW = datetime(2026, 12, 7, 12, tzinfo=UTC)
BARS = {"lse": 100.0, "userdata": 50.0}  # the price tells which source the bars came from
FROM_FILE = "Data: My Data file '{}', a local file and not LSE market data."
HINT = 'My Data has a file named RIVER: load_bars("RIVER", my_data=True) reads it.'
EVENT_HINT = 'My Data has a file named RIVER: event_days("RIVER", "fed", my_data=True) reads it.'


def csv(count: int = 5) -> str:
    days = pd.bdate_range("2021-01-04", periods=count)
    return pd.DataFrame(
        {"time": days, "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 1.0}
    ).to_csv(index=False)


class Terminal:
    """Flat bars at the price of their source; `status` or `empty` make LSE fail or send none."""

    def __init__(self, status: int = 200, empty: bool = False, first: int = MONDAY) -> None:
        self.status, self.empty, self.first = status, empty, first
        self.asked: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/economic-calendar":
            row = {"event": "Fed Interest Rate Decision", "region": "US"}
            return httpx.Response(200, json=[row | {"datetime": "2021-01-06T19:00:00Z"}])
        self.asked.append(params["provider"])
        if params["provider"] == "lse" and self.status != 200:
            return httpx.Response(self.status, json={"detail": "no such market"})
        price = BARS[params["provider"]]
        days = [] if self.empty else [self.first + i * DAY for i in range(5)]
        candles = [[ts, price, price + 1, price - 1, price, 1.0] for ts in days]
        return httpx.Response(200, json={"candles": candles})

    @property
    def api(self) -> TerminalApi:
        transport = httpx.MockTransport(self)
        return TerminalApi(client=httpx.Client(transport=transport, base_url="http://127.0.0.1"))


@pytest.mark.parametrize(("symbol", "options"), [("RIVER", {"my_data": True}), ("RIVER_LONG", {})])
def test_a_file_in_my_data_gives_its_bars_and_says_so(symbol: str, options: dict) -> None:
    userdata.import_csv(symbol, csv())
    terminal = Terminal()
    bars = load_bars(symbol, api=terminal.api, now=NOW, **options)
    assert terminal.asked == ["userdata"]
    assert bars["close"].tolist() == [50.0] * 5
    assert bars.attrs["note"].startswith(FROM_FILE.format(symbol))


@pytest.mark.parametrize("symbol", ["SPY", "OTHER_LONG"])
def test_every_other_name_still_goes_to_lse(symbol: str) -> None:
    userdata.import_csv("SPY", csv())
    terminal = Terminal()
    bars = load_bars(symbol, api=terminal.api, now=NOW)
    assert terminal.asked == ["lse"]
    assert bars["close"].tolist() == [100.0] * 5
    assert "My Data" not in bars.attrs["note"]


@pytest.mark.parametrize(
    ("terminal", "error"),
    [(Terminal(status=404), TerminalApiError), (Terminal(empty=True), SetupLabError)],
)
def test_when_lse_has_nothing_the_error_names_the_call(
    terminal: Terminal, error: type[Exception]
) -> None:
    with pytest.raises(error) as without:
        load_bars("RIVER", api=terminal.api, now=NOW)
    assert "My Data" not in str(without.value)
    userdata.import_csv("RIVER", csv())
    with pytest.raises(error) as found:
        load_bars("RIVER", api=terminal.api, now=NOW)
    assert str(found.value) == f"{str(without.value).rstrip('.')}. {HINT}"
    assert getattr(found.value, "status", None) == getattr(without.value, "status", None)
    with pytest.raises(error) as asked:
        event_days("RIVER", "fed", api=terminal.api, now=NOW)
    assert str(asked.value).endswith(EVENT_HINT)
    assert "load_bars" not in str(asked.value)


def test_a_file_that_holds_no_prices_is_not_offered() -> None:
    userdata.import_csv("RIVER", "time,rainfall\n2021-01-04,1.5\n2021-01-05,2.5\n", kind="series")
    with pytest.raises(TerminalApiError) as found:
        load_bars("RIVER", api=Terminal(status=404).api, now=NOW)
    assert "My Data" not in str(found.value)


def test_event_days_reads_the_file_too() -> None:
    userdata.import_csv("RIVER", csv())
    terminal = Terminal()
    result = event_days("RIVER", "fed", my_data=True, api=terminal.api, now=NOW)
    assert terminal.asked == ["userdata"]
    assert FROM_FILE.format("RIVER") in result.text


def test_a_file_without_a_usable_bar_is_named_and_lse_is_not() -> None:
    terminal = Terminal(first=MONDAY + 3600)
    with pytest.raises(SetupLabError) as found:
        load_bars("RIVER", my_data=True, api=terminal.api, now=NOW)
    assert "My Data file 'RIVER' gives no completed daily bar" in str(found.value)
    assert "Stamp each daily bar at 00:00 UTC" in str(found.value)
    assert "LSE" not in str(found.value)


def test_nothing_is_said_of_the_dividends_of_an_unknown_file() -> None:
    options = {"horizons": 1, "commission_pct": 0}
    for symbol, said in (("RIVER", False), ("RIVER_LONG", True)):
        bars = load_bars(symbol, my_data=True, api=Terminal().api, now=NOW)
        text = setup_lab(bars, lambda df: df.index == 1, symbol=symbol, **options).text
        assert (DIVIDENDS_OUT in text) == said


def test_the_built_app_gives_a_long_file_whole() -> None:
    # More than the 5,000 rows that one request for LSE's bars can give.
    userdata.import_csv("RIVER_LONG", csv(6000))
    api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    now = datetime(2050, 1, 1, tzinfo=UTC)
    bars = load_bars("RIVER_LONG", api=api, now=now)
    assert len(bars) == 6000
    assert bars["ts"].iloc[0] == MONDAY
    assert bars["ts"].dtype == np.int64
