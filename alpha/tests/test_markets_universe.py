"""The list of markets Home reads, tested through `build_universe(api)` and its small helpers.

The fake terminal answers only `/api/workspace/shell` and `/api/instruments`: those are the two
routes the list is built from, and each case needs to set their answers.
"""

from __future__ import annotations

import json

import httpx
import pandas as pd
import pytest
from alpha_terminal.home.board import build_board
from alpha_terminal.markets.universe import (
    CLASS_WORDS,
    MAX_MARKETS,
    Market,
    build_universe,
    default_markets,
    universe_table,
)
from alpha_terminal.terminal_api import TerminalApi


def terminal(shell_value: object, categories: dict[str, str] | None = None) -> TerminalApi:
    """A fake terminal: the shell section holds `shell_value`; a symbol has its category row."""
    categories = categories or {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/workspace/shell":
            return httpx.Response(200, json={"section": "shell", "value": shell_value})
        assert request.url.path == "/api/instruments"
        assert request.url.params["provider"] == "lse"
        assert request.url.params["limit"] == "5000"
        query = request.url.params["query"]
        rows = [
            {"symbol": s, "name": s, "category": c, "live": True}
            for s, c in categories.items()
            if s.startswith(query)
        ]
        return httpx.Response(200, json=rows)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    return TerminalApi(client=client)


def watchlist(*symbols: object) -> dict:
    return {"watchlists": {"lse": list(symbols), "broker:x": ["EUR_USD"]}}


def test_the_shipped_list_has_forty_markets() -> None:
    markets = default_markets()
    symbols = [m.symbol for m in markets]
    assert len(markets) == 40
    assert len(set(symbols)) == 40
    classes = [m.asset_class for m in markets]
    assert (classes.count("etf"), classes.count("stock"), classes.count("crypto")) == (18, 16, 6)
    assert (symbols[0], symbols[-1]) == ("SPY", "LTC/USD")


def test_the_watchlist_comes_first_and_a_symbol_is_read_once() -> None:
    api = terminal(watchlist("NVDA", "PLTR", 7, "PLTR"), {"PLTR": "Stocks", "NVDA": "Stocks"})
    universe = build_universe(api)
    assert universe.markets[:3] == (
        Market("NVDA", "stock"),
        Market("PLTR", "stock"),
        Market("SPY", "etf"),
    )
    assert len(universe.markets) == 41
    assert [m.symbol for m in universe.markets].count("NVDA") == 1
    assert universe.skipped == ()


@pytest.mark.parametrize("value", [None, {}, {"watchlists": None}, {"watchlists": {"lse": "x"}}])
def test_no_usable_watchlist_leaves_the_shipped_list(value: object) -> None:
    universe = build_universe(terminal(value))
    assert universe.markets == tuple(default_markets())
    assert universe.skipped == ()


def test_a_symbol_the_catalogue_does_not_hold_is_left_out_and_said() -> None:
    universe = build_universe(terminal(watchlist("ZZZZ")))
    assert "ZZZZ" not in [m.symbol for m in universe.markets]
    assert universe.skipped == ("ZZZZ: not found in LSE's catalogue; left out.",)


def test_a_symbol_is_found_by_its_own_row_not_by_a_longer_one() -> None:
    api = terminal(watchlist("V"), {"VOO": "ETFs", "V": "Stocks", "VT": "ETFs"})
    assert build_universe(api).markets[0] == Market("V", "stock")


def test_a_category_that_home_does_not_read_is_left_out_and_said() -> None:
    universe = build_universe(terminal(watchlist("US10Y"), {"US10Y": "Bonds"}))
    assert "US10Y" not in [m.symbol for m in universe.markets]
    assert universe.skipped == ("US10Y: its class is not read on Home; left out.",)


def test_a_list_past_the_most_is_cut_and_the_cut_is_said() -> None:
    names = {f"S{i:03d}": "Stocks" for i in range(100)}
    universe = build_universe(terminal(watchlist(*names), names))
    assert len(universe.markets) == MAX_MARKETS == 120
    assert [m.symbol for m in universe.markets[:100]] == list(names)
    (sentence,) = universe.skipped
    assert sentence.startswith("Your list has more than 120 markets; 20 were left out:")
    assert sentence.endswith(".")


def test_the_table_has_one_row_and_a_class_code_per_market() -> None:
    table = universe_table(
        [Market("AAPL", "stock"), Market("BTC/USD", "crypto")], pd.Timestamp("2026-12-07")
    )
    assert list(table.index) == [pd.Timestamp("2026-12-07")]
    assert table.loc[pd.Timestamp("2026-12-07"), "AAPL"] == 1.0
    assert table.loc[pd.Timestamp("2026-12-07"), "BTC/USD"] == 3.0


def test_the_board_carries_the_class_words_for_its_widgets() -> None:
    board = build_board()
    status = next(w for w in board["widgets"] if w["id"] == "alpha-home-status")["code"]
    assert '{"1": "Stock"' in status
    assert "__ALPHA_" not in status
    assert json.loads(json.dumps(CLASS_WORDS))["3"] == "Crypto"
