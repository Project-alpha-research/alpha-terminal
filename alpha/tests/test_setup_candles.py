"""Candle names on bars drawn by hand: usual range 2, falling or rising into the pattern."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.setup_lab.candles import candles

Bar = tuple[float, float, float, float]


def bars(way: int, *last: Bar) -> pd.DataFrame:
    """30 bars that move 0.2 a day (down for -1, up for 1) with a range of 2, then `last`.

    The last of the 30 closes at 100.
    """
    closes = [100 + way * 0.2 * (k - 29) for k in range(30)]
    rows = [(c - way * 0.2, c + 1, c - 1, c) for c in closes]
    frame = pd.DataFrame([*rows, *last], columns=["open", "high", "low", "close"], dtype=float)
    days = pd.date_range("2020-01-01", periods=len(frame), freq="D")
    frame.insert(0, "ts", days.as_unit("s").asi8)
    return frame.assign(volume=1.0)


CASES: list[tuple[str, int, list[Bar]]] = [
    ("hammer", -1, [(100, 100.4, 98, 100.3)]),
    ("hanging man", 1, [(100, 100.4, 98, 100.3)]),
    ("shooting star", 1, [(100.3, 102.3, 99.9, 100)]),
    ("doji", 1, [(100, 101, 99, 100.05)]),
    ("long rising candle", -1, [(100, 104.1, 99.9, 104)]),
    ("long falling candle", 1, [(100, 100.1, 95.9, 96)]),
    ("bullish engulfing", -1, [(100, 100.5, 98.5, 99), (98.9, 101, 98.5, 100.5)]),
    ("bearish engulfing", 1, [(100, 101.5, 99.5, 101), (101.1, 101.5, 99, 99.5)]),
    ("bullish harami", -1, [(100, 100.2, 97.8, 98), (98.5, 99.5, 98.2, 99.2)]),
    ("bearish harami", 1, [(100, 102.2, 99.8, 102), (101.5, 101.8, 100.5, 100.8)]),
    ("piercing line", -1, [(100, 100.2, 97.8, 98), (97.5, 99.8, 97.3, 99.5)]),
    ("dark cloud", 1, [(100, 102.2, 99.8, 102), (102.5, 102.7, 100.2, 100.5)]),
    (
        "morning star",
        -1,
        [(100, 100.2, 97.8, 98), (97.8, 98.3, 97.3, 97.9), (98, 99.8, 97.9, 99.5)],
    ),
    (
        "evening star",
        1,
        [(100, 102.2, 99.8, 102), (102.2, 102.7, 101.7, 102.1), (102, 102.1, 100.2, 100.5)],
    ),
    (
        "three rising candles",
        -1,
        [(100, 101.2, 99.8, 101), (101, 102.2, 100.8, 102), (102, 103.2, 101.8, 103)],
    ),
    (
        "three falling candles",
        1,
        [(100, 100.2, 98.8, 99), (99, 99.2, 97.8, 98), (98, 98.2, 96.8, 97)],
    ),
    ("inside bar", 1, [(100, 100.9, 99.2, 100.5)]),
    ("outside bar", 1, [(100, 101.1, 98.9, 100.5)]),
]


@pytest.mark.parametrize(("name", "way", "last"), CASES, ids=[c[0] for c in CASES])
def test_each_name_marks_its_drawn_example(name: str, way: int, last: list[Bar]) -> None:
    assert bool(candles(bars(way, *last))[name].iloc[-1])


def test_every_name_has_an_example() -> None:
    assert [case[0] for case in CASES] == list(candles(bars(1)).columns)


def test_a_hammer_needs_a_fall_before_it() -> None:
    after_rise = candles(bars(1, (100, 100.4, 98, 100.3))).iloc[-1]
    assert not after_rise["hammer"] and after_rise["hanging man"]


def test_later_bars_change_no_earlier_answer() -> None:
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 900)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.004, 900))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, 900)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, 900)))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close})
    whole = candles(df)
    assert whole.any().sum() >= 16
    for cut in (40, 333, 600, 899):
        pd.testing.assert_frame_equal(candles(df.iloc[:cut]), whole.iloc[:cut])
