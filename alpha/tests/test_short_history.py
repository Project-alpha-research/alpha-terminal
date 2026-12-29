"""A market with fewer bars than the warm-up: the answer says so, and nothing is tried or recorded.

The market is flat and made by hand. The rule is True on 19 of its 150 bars, so "0 bars met the
rule" would be false.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas import run as ideas_run
from alpha_terminal.ideas.run import run_idea
from alpha_terminal.setup_lab import setup_lab, show_setup, trade_setup

SHORT = "STONE has 150 bars, too few for a warmup of 200 and "


@pytest.fixture(autouse=True)
def own_state(state) -> None:
    """The run ledger of each test is its own."""


def market(count: int) -> pd.DataFrame:
    prices = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0}
    return pd.DataFrame({"ts": 1577836800 + np.arange(count) * 86400, **prices})


def nineteen(df: pd.DataFrame) -> pd.Series:
    return pd.Series((df.index % 8 == 0) & (df.index < 150))


@pytest.mark.parametrize(
    ("ask", "after"),
    [
        (lambda df: setup_lab(df, nineteen, symbol="STONE", warmup=200).text, "1 bar"),
        (lambda df: trade_setup(df, nineteen, symbol="STONE", warmup=200).text, "10 bars"),
        (lambda df: show_setup(df, nineteen, symbol="STONE", name="s", warmup=200), "1 bar"),
    ],
    ids=["setup_lab", "trade_setup", "show_setup"],
)
def test_too_few_bars_for_the_warmup_is_said_and_not_recorded(ask, after: str) -> None:
    assert nineteen(market(150)).sum() == 19
    assert ask(market(150)) == f"{SHORT}{after} after a match."
    assert ask(market(200)).startswith("STONE has 200 bars, too few")
    assert read_rows() == []


def test_one_bar_more_than_the_warmup_is_read_and_recorded() -> None:
    def last(df: pd.DataFrame) -> pd.Series:
        return pd.Series(df.index == 200)

    study = setup_lab(market(201), last, symbol="STONE", warmup=200)
    trades = trade_setup(market(201), last, symbol="STONE", warmup=200, stop_pct=2.0)
    for text in (study.text, trades.text):
        assert "Matches: 1 bars met the rule" in text
    assert len(read_rows()) == 2


def test_the_bars_of_the_average_true_range_are_a_warmup_too() -> None:
    text = trade_setup(market(14), nineteen, symbol="STONE").text
    assert text == "STONE has 14 bars, too few for a warmup of 14 and 10 bars after a match."
    assert read_rows() == []


@pytest.mark.parametrize("symbol", ["STONE", ["STONE"]], ids=["one", "table"])
def test_an_idea_on_a_short_market_gives_the_same_sentence(
    symbol, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ideas_run, "load_bars", lambda _symbol, **_: market(30))
    text = run_idea("high-volume-premium", symbol=symbol)
    assert "STONE has 30 bars, too few for a warmup of 50 and 20 bars after a match." in text
    assert "Not recorded" not in text
    assert read_rows() == []
