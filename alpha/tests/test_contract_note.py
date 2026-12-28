"""A result on a future says once that the joining of its contracts is not known.

Seams: `clean.contract_note`, a backtest and the seven Setup Lab answers. One made-up market is read
under two names, `W05.F` and `W05`, so the name alone makes the difference.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.clean import contract_note
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import (
    candle_table,
    compare_setup,
    setup_lab,
    setup_many,
    take_apart,
    trade_setup,
    when_it_works,
)
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT

SAID = "How LSE joins one contract to the next is not known"
SENTENCE = f"{SAID}; a jump at a change of contract can be in these returns."
FILE = "My Data file 'W05.F', a local file and not LSE market data"
FIRST_DAY = "2025-01-01"


def market(count: int = 475) -> pd.DataFrame:
    """A random walk whose price is raised by 4% every 63 bars, as at a change of contract."""
    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(-0.001, 0.01, count)))
    opened = np.r_[100.0, close[:-1]]
    joined = 1.04 ** (np.arange(count) // 63)
    prices = {
        "open": opened * joined,
        "high": np.maximum(opened, close) * joined * 1.004,
        "low": np.minimum(opened, close) * joined * 0.996,
        "close": close * joined,
        "volume": 1000.0,
    }
    ts = pd.date_range(FIRST_DAY, periods=count).as_unit("s").asi8
    return pd.DataFrame({"ts": ts, **prices})


def rule(df: pd.DataFrame) -> pd.Series:
    return pd.Series(df.index % 21 == 20, index=df.index)


def fill(classes: Mapping[str, str], count: int = 475) -> None:
    """The bars library with the made-up market under each name, in the class given."""
    frame = market(count).drop(columns="ts")
    frame.index = pd.date_range(FIRST_DAY, periods=count)
    known = {Market(name, group): CleanBars(frame, 0, {}) for name, group in classes.items()}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2045, 1, 1), known=known)


def backtest(bars: pd.DataFrame, symbol: str, source: str = "") -> str:
    script = 'trades = [{"entry_i": 60, "exit_i": 70}]'
    options = {"alpha_data_source": source} if source else {}
    return AlphaEngine().run(script, bars, symbol, "1d", options).stats["alphaNotes"]


def apart(bars: pd.DataFrame, symbol: str) -> str:
    conditions = {"each month": rule, "up": lambda df: df.close > df.open}
    return take_apart(conditions, bars, symbol=symbol).text


ANSWERS: dict[str, Callable[[pd.DataFrame, str], str]] = {
    "backtest": backtest,
    "setup_lab": lambda bars, symbol: setup_lab(bars, rule, symbol=symbol).text,
    "trade_setup": lambda bars, symbol: trade_setup(bars, rule, symbol=symbol).text,
    "take_apart": apart,
    "candle_table": lambda bars, symbol: candle_table(bars, symbol=symbol).text,
    "when_it_works": lambda bars, symbol: when_it_works(bars, rule, symbol=symbol).text,
    "compare_setup": lambda bars, symbol: compare_setup(bars, rule, symbol=symbol).text,
}


@pytest.mark.parametrize("name", ANSWERS)
def test_an_answer_on_a_future_says_it_once(name: str) -> None:
    on_future, on_other = (ANSWERS[name](market(), symbol) for symbol in ("W05.F", "W05"))
    assert on_future.count(SAID) == on_future.count(SENTENCE) == 1
    assert SAID not in on_other
    assert len(on_future) < MAX_TEXT


@pytest.mark.parametrize("name", ANSWERS)
def test_a_file_of_the_owner_gets_no_sentence(name: str) -> None:
    bars = market()
    if name == "backtest":
        assert SAID not in backtest(bars, "W05.F", FILE)
        return
    bars.attrs["note"] = f"Data: {FILE}."  # as `load_bars` writes it
    text = ANSWERS[name](bars, "W05.F")
    assert FILE in text
    assert SAID not in text


@pytest.mark.parametrize(
    ("symbol", "source", "said"),
    [
        ("W05.F", "", True),
        ("w05.f", "", True),
        ("W05.F", "LSE market data (My Data has no dataset named 'W05.F')", True),
        ("W05.F", FILE, False),
        ("W05", "", False),
        ("BTC/USD", "", False),
        ("", "", False),
    ],
)
def test_which_names_get_the_sentence(symbol: str, source: str, said: bool) -> None:
    want = SENTENCE if said else ""
    assert contract_note(symbol, market(), source) == want
    assert contract_note(symbol, None, source) == want


@pytest.mark.parametrize(("group", "said"), [("futures", 1), ("all", 1), ("etf", 0), ("stocks", 0)])
def test_setup_many_says_it_once_when_it_read_a_future(group: str, said: int) -> None:
    fill({"W05.F": "futures", "FUND": "etf", "SHARE": "stock"})
    assert setup_many(rule, group).text.count(SAID) == said


def test_setup_many_says_nothing_of_contracts_without_a_future() -> None:
    fill({"W05": "etf", "SHARE": "stock"})
    assert SAID not in setup_many(rule).text


def test_all_six_classes_of_the_library_fit_in_one_answer() -> None:
    classes = ("stock", "etf", "crypto", "forex", "futures", "commodity")
    fill({f"{group}{n}": group for group in classes for n in range(2)}, 3700)
    result = setup_many(rule, name="n" * 60)
    text = result.text
    assert text.count(SENTENCE) == 1
    assert len(text) < MAX_TEXT
    # Every group and horizon keeps its row and its two parts; what is cut is said and is in .data.
    assert text.count("  diff earlier ") == 12
    assert "So are the random means (mean less diff) and the counts of weeks." in text
    row = result.data["groups"]["futures"]["horizons"][5]
    assert row["random_mean"] is not None
    assert row["weeks"] > 100


def test_no_figure_moves_with_the_sentence() -> None:
    bars, own = market(), market()
    own.attrs["note"] = f"Data: {FILE}."
    said, silent = (setup_lab(b, rule, symbol="W05.F").data for b in (bars, own))
    assert said["horizons"] == silent["horizons"]
    assert [note for note in said["notes"] if note != SENTENCE] == silent["notes"]
