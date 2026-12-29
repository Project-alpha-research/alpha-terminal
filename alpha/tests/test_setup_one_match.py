"""One match gives no range: every draw from it is the same, which would look like certainty.

From 2 to 9 matches there is none either, because it would be much too narrow.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.reports.setup_page import setup_document
from alpha_terminal.setup_lab import compare_setup, event_days, setup_lab, trade_setup
from alpha_terminal.setup_lab.compare import BETTER_THAN_ANY_DATE
from alpha_terminal.terminal_api import TerminalApi

DAY = 86400
START = 1577836800  # 2020-01-01
NO_RANGE = "(no range: one match)"
FACT = "one match says nothing about random dates"

pytestmark = pytest.mark.usefixtures("state")


def market(gains: dict[int, float], count: int = 2000) -> pd.DataFrame:
    """Flat bars at 100; a bar in `gains` closes that much above its open."""
    close = np.full(count, 100.0)
    for bar, gain in gains.items():
        close[bar] = 100.0 * (1 + gain)
    return pd.DataFrame(
        {
            "ts": START + np.arange(count) * DAY,
            "open": 100.0,
            "high": np.maximum(close, 101.0),
            "low": 99.0,
            "close": close,
            "volume": 1000.0,
        }
    )


def at(*bars: int):
    return lambda df: pd.Series(df.index.isin(bars))


def test_setup_lab_and_its_saved_page() -> None:
    result = setup_lab(market({301: 0.01}), at(300), symbol="SPY", horizons=1, commission_pct=0)
    row = result.data["horizons"][1]
    assert (row["n"], row["range"]) == (1, None)
    assert row["diff"] == pytest.approx(0.01, abs=1e-4)
    assert f"diff +1.00% {NO_RANGE} gains 100%" in result.text
    assert f"h=1: {FACT}" in result.text
    assert "cannot be told apart" not in result.text
    page = json.dumps(setup_document("One", read_rows()[0], "def rule(df): ...", [], []))
    assert f"After 1 bar: {FACT}" in page
    assert "h=1" not in page
    assert "(1 match)" in page
    assert "+1.00% to" not in page


TEN = range(300, 900, 60)


def test_ten_matches_have_a_range() -> None:
    df = market({bar + 1: 0.01 + 0.02 * (i % 2) for i, bar in enumerate(TEN)})
    result = setup_lab(df, at(*TEN), symbol="SPY", horizons=1, commission_pct=0)
    # Ten draws from five of +1% and five of +3%: the number of +3% has 2 and 8 as its 2.5% and
    # 97.5% points, so the mean goes from 1.4% to 2.6%.
    assert result.data["horizons"][1]["range"] == pytest.approx((0.014, 0.026), abs=2e-4)
    assert "no range" not in result.text
    assert FACT not in result.text


def test_no_match_says_nothing_of_one_match() -> None:
    text = setup_lab(market({}), at(), symbol="SPY", horizons=1).text
    assert FACT not in text
    assert "no range" not in text


def test_event_days_with_one_release() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[{"symbol": "SPY", "category": "Crypto"}])
        if request.url.path == "/api/economic-calendar":
            row = {"event": "Fed Interest Rate Decision", "region": "US"}
            return httpx.Response(200, json=[row | {"datetime": "2020-04-10T18:00:00Z"}])
        candles = market({100: 0.01}, 300)[["ts", "open", "high", "low", "close", "volume"]]
        return httpx.Response(200, json={"candles": candles.to_numpy().tolist()})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    now = datetime(2026, 12, 7, 12, tzinfo=UTC)
    result = event_days("SPY", "fed", api=TerminalApi(client=client), now=now)
    assert [row["range"] for row in result.data["horizons"].values()] == [None] * 4
    assert result.text.count(NO_RANGE) == 4
    assert f"h=1: {FACT}" in result.text


def test_trade_setup() -> None:
    result = trade_setup(market({}), at(300), symbol="SPY")
    assert (result.data["trades"]["n"], result.data["trades"]["range"]) == (1, None)
    assert NO_RANGE in result.text
    assert FACT in result.text


def test_compare_setup() -> None:
    result = compare_setup(market({320: 0.01}), at(300), symbol="SPY", seconds=0)
    assert result.data["horizons"][20]["range"] is None
    lines = {text[:2]: text for text in result.text.splitlines()}
    for name, number in (("drift", "3."), ("mirror", "4.")):
        assert result.data["lines"][name]["range"] is None
        assert NO_RANGE in lines[number]
    assert f"h=20: {FACT}" in result.text


def test_one_match_among_varied_dates_of_the_same_kind_is_not_called_better() -> None:
    # Varied returns: the dates of the same kind differ here, and one match still has no range.
    closes = 100 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.01, 600))
    df = market({bar: close / 100 - 1 for bar, close in enumerate(closes)}, 600)
    df["open"] = df["close"].shift(fill_value=100.0)
    df["high"] = df[["open", "close"]].max(axis=1) * 1.005
    df["low"] = df[["open", "close"]].min(axis=1) * 0.995
    result = compare_setup(df, at(400), symbol="SPY", seconds=0)
    assert result.data["lines"]["same_kind"]["range"] is None
    assert result.data["horizons"][20]["range"] is None
    assert BETTER_THAN_ANY_DATE not in result.text


def test_ten_equal_matches_keep_their_range_in_compare_setup() -> None:
    df = market({bar + 20: 0.01 for bar in TEN})
    drift = compare_setup(df, at(*TEN), symbol="SPY", seconds=0).data["lines"]["drift"]
    assert drift["range"] == pytest.approx((drift["diff"], drift["diff"]))
