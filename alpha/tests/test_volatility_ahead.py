"""`volatility_ahead`: the answer about a made-up library, with the numbers of GARCH fixed.

The forecasts and their score have their own tests in `test_vol_ahead`; here is the text, the ledger
row and the line for a position.
"""

from __future__ import annotations

import math
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research import vol_ahead
from alpha_terminal.research import volatility_ahead as module
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.volatility_ahead import volatility_ahead
from alpha_terminal.sizing.position import position_size
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

BARS = 2501
DAYS = pd.bdate_range(end="2026-12-07", periods=BARS)
TRUE = vol_ahead.Garch(mean=0.0, base=0.02, shock=0.10, carry=0.88)


def closes(bars: int = BARS, start: float = 100.0) -> np.ndarray:
    """A market whose calm and wild days follow GARCH with the numbers of `TRUE`."""
    rng, spread, level = np.random.default_rng(3), 1.0, math.log(start)
    made = np.empty(bars)
    for i in range(bars):
        made[i] = level
        move = math.sqrt(spread) * rng.normal()
        spread = TRUE.base + TRUE.shock * move**2 + TRUE.carry * spread
        level += move / 100
    return np.exp(made)


def fill(**markets: np.ndarray) -> None:
    known = {}
    for name, close in markets.items():
        prices = {field: close for field in ("open", "high", "low", "close")}
        frame = pd.DataFrame(prices, index=DAYS[-len(close) :]).assign(volume=1000.0)
        known[Market(name, "stock")] = CleanBars(frame, 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)


@pytest.fixture
def fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    real = vol_ahead.garch_ahead
    monkeypatch.setattr(
        module, "garch_ahead", lambda moves, days: real(moves, days, lambda _: TRUE)
    )


@pytest.mark.usefixtures("fixed")
def test_four_ways_one_forecast_and_a_line_to_run() -> None:
    fill(SPY=closes())
    result = volatility_ahead("SPY", 10)
    text = str(result)
    for words in module.WORDS.values():
        assert sum(line.startswith(words) for line in text.splitlines()) == 1
    move = float(re.findall(r"The next 10 days: a usual move of ([\d.]+)% either way", text)[0])
    assert result.data["best"] == "garch" and "either way (GARCH)" in text
    now = result.data["now"]
    assert f"between {min(now.values()):.1f}% and {max(now.values()):.1f}%" in text
    entry, stop = map(float, re.findall(r"entry=([\d.]+), stop=([\d.]+), risk_pct=1", text)[0])
    assert entry == pytest.approx(closes()[-1], abs=0.005)
    assert stop == pytest.approx(entry * (1 - move / 100), abs=0.005)
    assert position_size(5000, entry=entry, stop=stop, risk_pct=1).data["shares"] > 0
    assert "Lower loss is nearer. A range that holds 0 cannot be told apart" in text
    assert "The lowest loss was picked after looking at four" in text
    assert "No direction is forecast." in text and "nan" not in text
    assert len(text) < 2500
    assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", text.lower()))


@pytest.mark.usefixtures("fixed")
def test_the_share_of_larger_moves_by_hand() -> None:
    close = closes()
    fill(SPY=close)
    result = volatility_ahead("SPY", 5)
    moves = np.diff(np.log(close))
    forecast = np.cumsum(moves**2) / np.arange(1, len(moves) + 1) * 5
    # The first forecast of all four is that of the first fit, and the others follow 5 days apart.
    rows = range(vol_ahead.FIRST_FIT, len(moves) - 5, 5)
    larger = [abs(math.log(close[i + 6] / close[i + 1])) > math.sqrt(forecast[i]) for i in rows]
    assert result.data["count"] == len(larger)
    assert result.data["larger"]["long"] == pytest.approx(np.mean(larger))
    assert f"{DAYS[vol_ahead.FIRST_FIT + 1]:%Y-%m-%d} to " in str(result)


@pytest.mark.usefixtures("fixed")
def test_later_closes_change_no_earlier_forecast() -> None:
    """The library that ends 300 days earlier says what the whole one said on that day."""
    close = closes()
    fill(WHOLE=close)
    fill(SHORT=close[:-300])
    known = volatility_ahead("SHORT", 10).data["now"]
    moves = np.diff(np.log(close))
    for way, make in {
        "long": vol_ahead.long_ahead,
        "month": vol_ahead.month_ahead,
        "weighted": vol_ahead.weighted_ahead,
    }.items():
        assert known[way] == pytest.approx(100 * math.sqrt(make(moves, 10)[-301]))
    garch = module.garch_ahead(moves, 10)[0][-301]
    assert known["garch"] == pytest.approx(100 * math.sqrt(garch))


@pytest.mark.usefixtures("fixed")
def test_one_row_and_the_same_answer_twice(without_repeat) -> None:
    fill(SPY=closes())
    first, second = str(volatility_ahead("SPY")), str(volatility_ahead("SPY"))
    rows = read_rows()
    assert [row["variants"] for row in rows] == [0, 0]
    assert rows[0]["kind"] == "market_study" and rows[0]["costs"]["from"] == "not used"
    assert rows[0]["options"]["horizon"] == 10
    assert first != second
    assert re.sub(r"run \w+", "", first) == re.sub(r"run \w+", "", without_repeat(second))


@pytest.mark.usefixtures("fixed")
def test_few_scored_days_have_no_range_and_small_prices_keep_their_digits() -> None:
    fill(SPY=closes(1100, start=0.01))
    text = str(volatility_ahead("SPY", 21))
    assert "Fewer than 30 scored forecasts: no range." in text
    entry, stop = re.findall(r"entry=([\d.]+), stop=([\d.]+)", text)[0]
    assert float(stop) < float(entry) and len(entry) > 5


def test_a_garch_that_never_settles_leaves_three_ways(monkeypatch: pytest.MonkeyPatch) -> None:
    real = vol_ahead.garch_ahead
    monkeypatch.setattr(
        module, "garch_ahead", lambda moves, days: real(moves, days, lambda _: None)
    )
    fill(SPY=closes())
    text = str(volatility_ahead("SPY"))
    assert "The 3 say between" in text and "8 yearly fits of GARCH did not settle" in text
    assert "No earlier day has all four forecasts" in text and "nan" not in text
    # Nothing was scored, so no way was picked and no numbers of an earlier year went on.
    assert "was picked" not in text and "so GARCH has no forecast." in text


@pytest.mark.usefixtures("fixed")
def test_one_day_is_one_trading_day_and_settled_fits_are_counted() -> None:
    fill(SPY=closes())
    text = str(volatility_ahead("SPY", 1))
    assert "forecasts, 1 trading day apart" in text and "A period is 1 trading day." in text
    assert "0 yearly fits of GARCH did not settle." in text


@pytest.mark.usefixtures("fixed")
def test_a_ledger_that_cannot_be_written_keeps_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_values: object) -> dict:
        raise LedgerError("the disk is full")

    monkeypatch.setattr("alpha_terminal.engine.looks.append_row", refuse)
    fill(SPY=closes())
    text = str(volatility_ahead("SPY"))
    assert "Not recorded; not in the try count." in text and "a usual move of" in text
    assert "Recorded as run" not in text


@pytest.mark.parametrize(
    ("symbol", "days", "said"),
    [
        ("SPY", 0, "Ask for 1 to 21 trading days ahead; 0 is not one of them."),
        ("SPY", 30, "Ask for 1 to 21 trading days ahead; 30 is not one of them."),
        ("YOUNG", 10, "YOUNG has 800 daily bars; this needs more than 1000"),
        ("NOWHERE", 10, "NOWHERE cannot be read: "),
    ],
)
def test_one_sentence_and_no_row(symbol: str, days: int, said: str) -> None:
    fill(SPY=closes(), YOUNG=closes(800))
    text = str(volatility_ahead(symbol, days))
    assert text.startswith(said) and "\n" not in text
    assert read_rows() == []
