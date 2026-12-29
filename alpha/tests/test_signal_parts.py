"""The trend number of one market taken apart, asked through a fake terminal and read as printed."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.home.signal_parts import signal_parts
from alpha_terminal.home.trend import combined_forecast
from alpha_terminal.research.us_calendar import sessions
from alpha_terminal.setup_lab import load
from alpha_terminal.terminal_api import TerminalApi

SPEEDS = ["2/8", "4/16", "8/32", "16/64", "32/128", "64/256"]


def made_up(bars: int, seed: int = 3) -> pd.Series:
    moves = np.random.default_rng(seed).normal(0.0005, 0.01, bars)
    return pd.Series(
        100 * np.exp(np.cumsum(moves)), sessions("2020-01-01", "2026-06-30")[::-1][:bars][::-1]
    )


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch, state: Path):
    """Makes the terminal answer with these closes for SPY, and refuse every other market."""

    def start(closes: pd.Series) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/instruments":
                return httpx.Response(200, json=[{"symbol": "SPY", "category": "ETFs"}])
            if request.url.params["symbol"] != "SPY":
                return httpx.Response(404, json={"detail": "Unknown symbol."})
            rows = [[d.timestamp(), c, c, c, c, 1.0] for d, c in closes.items()]
            return httpx.Response(200, json={"candles": rows})

        client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1:1")
        monkeypatch.setattr(load, "TerminalApi", lambda: TerminalApi(client=client))

    return start


def speed_rows(text: str) -> list[list[str]]:
    return [line.split(" | ") for line in text.splitlines() if re.match(r"\d+/\d+ \| ", line)]


def test_the_printed_parts_add_up_to_the_number_on_home(serve) -> None:
    closes = made_up(400)
    serve(closes)
    answer = signal_parts("SPY")
    lines = str(answer).splitlines()
    home = combined_forecast(closes).iloc[-1]
    assert lines[0].startswith(f"SPY, 2026-06-30: trend forecast {home:+.2f}, on a scale from -20 ")
    rows = speed_rows(answer.text)
    assert [row[0] for row in rows] == SPEEDS
    assert {row[5] for row in rows} == {"1/6"}
    for _, gap, scale, forecast, cut_on, _, adds in rows:
        assert re.fullmatch(r"\d+% of days", cut_on)
        shown = np.clip(float(gap) * float(scale), -20, 20)
        assert float(forecast) == pytest.approx(shown, abs=0.005 * float(scale) + 0.051)
        assert float(adds) == pytest.approx(float(forecast) / 6, abs=0.05 / 6 + 0.0051)
    # Six shown figures and the shown sum, each at most half of 0.01 away.
    assert sum(float(row[6]) for row in rows) == pytest.approx(home, abs=0.031)
    assert lines[8] == f"Sum of the last column, the forecast: {home:+.2f}"  # after the speeds
    assert answer.data["forecast"] == home
    assert sum(speed["adds"] for speed in answer.data["speeds"]) == pytest.approx(home)


def test_it_says_how_many_signals_and_what_home_does_not_use(serve, state: Path) -> None:
    serve(made_up(400))
    answer = signal_parts("SPY")
    text, data = answer.text, answer.data
    assert f"These six speeds behave like about {data['separate']:.1f} separate signals" in text
    assert 1 < data["separate"] < 6
    assert (
        "Home multiplies the average by 1.0. The correlations up to this day would give "
        f"{data['estimated']:.2f}. Home does not use it."
    ) in text
    assert "This is a reading of one day, not a test. No cost is in it." in text
    assert "our version" in text.lower()
    assert text.count("UTC") == 1
    assert len(text) < 1500
    assert not ledger_path().exists()
    assert not state.exists()


def test_two_speeds_against_the_forecast_are_named(serve) -> None:
    closes = made_up(400)
    serve(closes)
    assert "Speeds " not in signal_parts("SPY").text
    # A long rise and a short fall, then the same upside down.
    steps = np.r_[np.full(392, 0.004), np.full(8, -0.004)]
    steps += np.random.default_rng(1).normal(0, 0.004, 400)
    for sign, way in ((1, "down"), (-1, "up")):
        serve(pd.Series(100 * np.exp(sign * np.cumsum(steps)), closes.index))
        answer = signal_parts("SPY")
        assert answer.data["forecast"] * sign > 0
        assert f"Speeds 2/8 and 4/16 point {way}." in answer.text


def test_too_few_days_for_a_correlation_give_no_count_of_signals(serve) -> None:
    serve(made_up(257))
    answer = signal_parts("SPY")
    assert len(speed_rows(answer.text)) == 6
    assert "behave like" not in answer.text
    assert "would give" not in answer.text
    assert answer.data["separate"] is None
    assert answer.data["estimated"] is None


def test_too_few_bars_are_one_sentence(serve) -> None:
    serve(made_up(255))
    assert str(signal_parts("SPY")) == "SPY has 255 daily bars; the slowest speed needs 256."


def test_an_unknown_market_is_one_sentence(serve) -> None:
    serve(made_up(400))
    said = str(signal_parts("NOPE"))
    assert "Unknown symbol" in said
    assert "\n" not in said


def test_a_market_without_bars_is_one_sentence(serve) -> None:
    serve(made_up(0))
    assert str(signal_parts("SPY")) == "LSE sent no daily bars for SPY."
