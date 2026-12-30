"""`two_markets`: the ratio of two markets, whether its extremes came back, and whether one leads.

The library is written by its own `refresh`, with made-up bars. In the planted pair the second
market follows a part of the first one's move on the next day.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.two_markets import two_markets
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

BARS = 1500
END = "2026-12-07"
DAYS = pd.bdate_range(end=END, periods=BARS)
CHANCE = "This cannot be told apart from chance."
STOCK_FIRST = (
    "The coin trades to the end of the UTC day; the stock's last trade can come hours earlier."
)
OLD_STOCK_FIRST = "The stock's bar ends hours before the coin's."


def frame(moves: np.ndarray, days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    """Bars that open at the close before, from the log moves of each day."""
    close = 100 * np.exp(np.cumsum(moves))
    opened = np.r_[100, close[:-1]]
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    prices = {"open": opened, "high": high, "low": low, "close": close}
    return pd.DataFrame(prices, index=days).assign(volume=1000.0)


def noise(seed: int, size: int = BARS) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.01, size)


def fill(frames: Mapping[str, pd.DataFrame], coins: tuple[str, ...] = ()) -> None:
    known = {
        Market(name, "crypto" if name in coins else "stock"): CleanBars(bars, 0, {})
        for name, bars in frames.items()
    }
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)


def planted() -> dict[str, pd.DataFrame]:
    lead, follow = noise(1), noise(2)
    follow[1:] += 0.4 * lead[:-1]
    spy = noise(3) / 10
    spy[600], spy[800] = np.log(0.8), np.log(1.25)  # 20% down for 200 days
    return {"LEAD": frame(lead), "FOLLOW": frame(follow), "SPY": frame(spy)}


def pulled(seed: int) -> np.ndarray:
    """The moves of a level that loses half of its distance from 0 in 20 days."""
    keep, level = 0.5 ** (1 / 20), [0.0]
    for shock in noise(seed):
        level.append(keep * level[-1] + shock)
    return np.diff(level)


def test_the_planted_lead_is_named_whichever_market_stands_first() -> None:
    fill(planted())
    for asked in (("LEAD", "FOLLOW"), ("FOLLOW", "LEAD")):
        result = two_markets(*asked)
        text = str(result)
        assert "The strongest of these 8 links is LEAD before FOLLOW by 1 day (0." in text
        # 0.4 of the leader's move beside as much noise of its own: 0.4 / sqrt(1.16)
        assert result.data["leads"]["link"] == pytest.approx(0.37, abs=0.06)
        assert "Fewer than 1 in 100 random shifts in time show one at least as strong." in text
        assert "Only moves that began after the first close was known are counted." in text
        assert f"{asked[0]} / {asked[1]} stands at" in text


def test_the_text_says_what_was_read_and_that_it_is_no_trade() -> None:
    fill(planted())
    text = str(two_markets("LEAD", "FOLLOW"))
    assert f"1,500 common days, {DAYS[0]:%Y-%m-%d} to {END}" in text
    assert "Correlation over all common days: " in text
    assert "on 200 falling days" in text
    assert "A falling day is one on which SPY stood 10% or more under its high" in text
    assert "This describes the past. It is not a trade; no cost is in it." in text
    assert "UTC" in text and "ividends" in text and "survivors only" in text
    assert STOCK_FIRST not in text and OLD_STOCK_FIRST not in text
    assert len(text) < 2500
    assert not set(FORBIDDEN_WORDS) & set(text.lower().replace(".", " ").split())


def test_the_place_of_the_ratio_is_among_its_last_252_days() -> None:
    rising = np.full(BARS, 0.001)
    fill({"UP": frame(rising), "FLAT": frame(np.zeros(BARS))})
    text = str(two_markets("UP", "FLAT"))
    assert "where 100 is the highest of the last 252 days, UP / FLAT stands at 100." in text
    # e to the power of 1.5, on a price of 100 beside 100
    assert "UP / FLAT is now 4.48." in text
    # The price of one market never moved, so no link can be worked out.
    assert "not defined" in text
    assert "strongest" not in text and "nan" not in text


def test_a_ratio_with_a_pull_comes_back_more_often_than_its_copies() -> None:
    shared = noise(4)
    fill({"A": frame(shared + pulled(5)), "B": frame(shared), "C": frame(noise(6))})
    result = two_markets("A", "B")
    found, chance = result.data["came_back"], result.data["by_chance"]
    assert found["back"] > chance["high"]
    text = str(result)
    assert f"5% of its last 252 days {found['extremes']} times" in text
    assert f"In {found['back']:.0%} it was back at its middle value within 60 days." in text
    assert f"95% of them between {chance['low']:.0%} and {chance['high']:.0%}." in text
    assert CHANCE not in text
    assert CHANCE in str(two_markets("B", "C"))


def test_an_extreme_that_is_too_new_is_counted_apart() -> None:
    moves = np.zeros(BARS)
    moves[-10] = 0.1
    fill({"A": frame(moves), "B": frame(np.zeros(BARS))})
    text = str(two_markets("A", "B"))
    assert "1 extreme is too new: it does not have 60 days after it yet." in text
    assert "In " not in text


def test_a_ratio_that_never_moves_has_no_extreme() -> None:
    bars = frame(noise(1))
    fill(
        {"A": bars, "B": bars.assign(**{n: bars[n] * 3 for n in ("open", "high", "low", "close")})}
    )
    result = two_markets("A", "B")
    assert result.data["came_back"]["extremes"] == 0
    assert "no extreme" in str(result)
    assert "stands at 50." in str(result)


def test_a_coin_beside_a_stock_has_the_days_of_the_stock() -> None:
    every_day = pd.date_range(DAYS[0], END)
    coin = frame(noise(7, len(every_day)), every_day)
    fill({"COIN/USD": coin, "STOCK": frame(noise(8))}, coins=("COIN/USD",))
    for asked in (("COIN/USD", "STOCK"), ("STOCK", "COIN/USD")):
        result = two_markets(*asked)
        assert result.data["bar_count"] == BARS
        assert STOCK_FIRST in str(result) and OLD_STOCK_FIRST not in str(result)


def test_without_spy_the_calm_and_falling_days_are_left_out_by_name() -> None:
    fill({"A": frame(noise(1)), "B": frame(noise(2))})
    text = str(two_markets("A", "B"))
    assert "Correlation over all common days: " in text
    assert "SPY cannot be read, so calm and falling days cannot be told apart." in text


@pytest.mark.parametrize(
    ("asked", "said"),
    [
        (("LEAD", "LEAD"), "two different markets"),
        (("LEAD", "GONE"), "GONE"),
        (("LEAD", "YOUNG"), "200 days in common"),
    ],
)
def test_nothing_to_compare_is_one_sentence_and_no_row(asked: tuple[str, str], said: str) -> None:
    fill({**planted(), "YOUNG": frame(noise(9, 200), DAYS[-200:])})
    text = str(two_markets(*asked))
    assert said in text
    assert "\n" not in text and text.endswith(".")
    assert read_rows() == []


def test_one_ledger_row_that_is_no_try_and_the_same_text_again(without_repeat) -> None:
    fill(planted())
    first = str(two_markets("LEAD", "FOLLOW"))
    (row,) = read_rows()
    assert (row["kind"], row["variants"], row["symbol"]) == ("market_study", 0, "LEAD+FOLLOW")
    assert row["bar_count"] == BARS
    assert "Recorded as run 1;" in first
    again = str(two_markets("LEAD", "FOLLOW"))
    assert without_repeat(again) == first.replace("run 1;", "run 2;")
    two_markets("LEAD", "SPY")
    keys = [r["look_key"] for r in read_rows()]
    assert keys[0] == keys[1] != keys[2]


def test_a_ledger_that_cannot_be_written_still_gives_the_answer() -> None:
    fill(planted())
    ledger_path().parent.mkdir(parents=True, exist_ok=True)
    ledger_path().write_text("not json\n")
    text = str(two_markets("LEAD", "FOLLOW"))
    assert "Not recorded; not in the try count." in text
    assert "Recorded as run" not in text
    assert "LEAD before FOLLOW" in text
