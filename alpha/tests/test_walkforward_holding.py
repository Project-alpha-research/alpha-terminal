"""Holding beside a walk-forward is measured like the chosen settings: one position, cut in folds.

The market is made up. It jumps over the night before each test part, because a position that is
bought anew at the first open of a fold misses that jump.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.runner import AlphaEngine

pytestmark = pytest.mark.usefixtures("state")

ALWAYS_LONG = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1, "exit": df.close.iloc[-1]}]'
FOLDS = 3
TEST_STARTS = (15, 20, 25)  # 30 bars, of which each fold tests 5


def market() -> pd.DataFrame:
    """30 daily bars: small moves by day, and 6% up over the night before each test part."""
    opens, closes, price = [], [], 100.0
    for bar in range(30):
        price *= 1.06 if bar in TEST_STARTS else 1.0
        opens.append(price)
        price *= 1.01 if bar % 3 else 0.985
        closes.append(price)
    return pd.DataFrame(
        {
            "ts": [1577836800 + bar * 86400 for bar in range(30)],
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": 1000.0,
        }
    )


def walk(df: pd.DataFrame, pct: float) -> dict:
    options = {"commission_pct": pct, "capital": 100_000}
    got = AlphaEngine().walkforward(
        ALWAYS_LONG, df, {"k": "1"}, folds=FOLDS, train=0.5, options=options
    )
    assert [fold["testStart"] for fold in got["folds"]] == list(TEST_STARTS)
    return got


def test_a_rule_that_is_always_long_makes_what_holding_makes() -> None:
    got = walk(market(), 0)
    for fold in got["folds"]:
        assert fold["oosNetProfit"] == pytest.approx(fold["alphaHoldNetProfit"], abs=1e-6)
    assert got["totalOosNetProfit"] == pytest.approx(got["alphaHoldOosNetProfit"], abs=1e-6)


def test_with_costs_the_two_differ_by_one_entry_at_most() -> None:
    got = walk(market(), 0.1)
    apart = [abs(fold["oosNetProfit"] - fold["alphaHoldNetProfit"]) for fold in got["folds"]]
    assert sum(apart) <= 100.0  # 0.1% of the capital
    assert abs(got["totalOosNetProfit"] - got["alphaHoldOosNetProfit"]) <= 100.0


def test_three_folds_of_five_bars_by_hand() -> None:
    df = market()
    # Closes before and at the end of each test part: 100 to 112, 112 to 84, and 84 to 105.
    for bar, price in ((14, 100.0), (19, 112.0), (24, 84.0), (29, 105.0)):
        df.loc[bar, "close"] = price
    df["high"], df["low"] = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    got = walk(df, 0)
    made = [fold["alphaHoldNetProfit"] for fold in got["folds"]]
    assert made == pytest.approx([12_000, -25_000, 25_000])
    assert got["alphaHoldOosNetProfit"] == pytest.approx(12_000)


def test_the_sentence_sends_the_owner_to_one_setting() -> None:
    said = walk(market(), 0)["alphaNotes"]
    assert (
        "Random dates are not worked out for a walk-forward; a backtest of one setting shows them."
    ) in said
    assert "with the chosen settings shows them" not in said
