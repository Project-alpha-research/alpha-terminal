"""The chart setups of the idea library on bars drawn by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.ideas import shapes
from alpha_terminal.ideas.library import find_record


def bars(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    days = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    frame.insert(0, "ts", days.as_unit("s").asi8)
    return frame.assign(volume=1000.0)


FLAT = [(100, 101, 99, 100)] * 60


@pytest.mark.parametrize(
    ("bar", "side", "found"),
    [
        ((100, 101, 98, 100), "under", True),
        ((100, 101, 98, 98.5), "under", False),  # closed under the range
        ((100, 102, 99, 100), "over", True),
        ((100, 102, 99, 101.5), "over", False),
        ((100, 101, 99, 100), "under", False),  # touched the edge, did not go under it
    ],
)
def test_a_poke_out_of_a_flat_range(bar: tuple, side: str, found: bool) -> None:
    got = shapes.range_break(bars([*FLAT, bar]), side)
    assert bool(got.iloc[-1]) is found
    assert not got.iloc[:-1].any()


def test_a_wide_range_is_not_flat() -> None:
    # One old spike makes the range 20 high; 8 usual ranges are 16.
    assert not shapes.range_break(
        bars([*FLAT[:30], (100, 119, 99, 100), *FLAT[:29], (100, 101, 98, 100)]), "under"
    ).any()


def zigzag(lows: list[float]) -> pd.DataFrame:
    rows = []
    for low in lows:
        for step in (6, 4, 2, 0, 2, 4, 6, 8):
            price = low + step
            rows.append((price, price + 0.5, price, price + 0.2))
    return bars(rows)


def test_three_lower_lows_with_a_smaller_second_step() -> None:
    got = shapes.three_push_low(zigzag([90, 85, 83]))
    # Each low is the fourth bar of its eight: the third is bar 19, known 3 bars later.
    assert np.flatnonzero(got).tolist() == [22]
    assert not shapes.three_push_low(zigzag([90, 85, 78])).any()  # the second step is larger
    assert not shapes.three_push_low(zigzag([90, 85, 86])).any()  # the third low is higher


def test_the_first_return_into_an_order_block() -> None:
    falling = (100, 100.5, 98.5, 99)  # the block: its body is 99 to 100
    strong = (99, 106, 99, 105.5)  # a body of 6.5 against a usual range of about 2.4
    away = [(106, 107, 105, 106)] * 3
    back = (105, 105, 99.5, 101)
    df = bars([*FLAT, falling, strong, *away, back, back])
    assert np.flatnonzero(shapes.order_block_return(df)).tolist() == [65]
    through = (105, 105, 97, 98)
    assert not shapes.order_block_return(bars([*FLAT, falling, strong, *away, through])).any()


def test_a_second_strong_candle_does_not_open_the_same_block_again() -> None:
    falling, strong = (100, 100.5, 98.5, 99), (99, 106, 99, 105.5)
    back = (99.5, 105, 99.5, 101)
    again = (106, 121, 106, 120)  # over the old high, and still no other falling candle
    df = bars([*FLAT, falling, strong, (106, 107, 105, 106.5), back, again, back])
    assert np.flatnonzero(shapes.order_block_return(df)).tolist() == [63]


def test_the_average_starts_at_the_lowest_low() -> None:
    rows = [(10, 10, 10, 10), (9, 9, 9, 9), (6, 6, 6, 6), (9, 9, 9, 9), (12, 12, 12, 12)]
    df = bars(rows).assign(volume=[1.0, 1.0, 1.0, 1.0, 2.0])
    got = shapes.average_since_low(df, window=4)
    assert got["age"].tolist() == [-1, -1, -1, 1, 2]
    # Bar 3: (6 + 9) / 2. Bar 4: (6 + 9 + 2 x 12) / 4.
    assert got["average"].tolist()[3:] == pytest.approx([7.5, 9.75])
    empty = shapes.average_since_low(df.assign(volume=0.0), window=4)
    assert empty["average"].tolist()[3:] == pytest.approx([7.5, 9.0])


def test_a_mark_moves_with_each_step() -> None:
    # The usual range is 2 on flat bars, so a step is 4 and more.
    closes = [100.0] * 20 + [103.0, 106.0, 107.0, 95.0, 108.0]
    df = bars([(c, c + 1, c - 1, c) for c in closes])
    got = np.flatnonzero(shapes.steps_up(df)).tolist()
    usual = shapes.usual_range(df)
    assert got == [21, 24]
    assert 2 * usual[21] <= 6 and 2 * usual[20] > 3


def test_the_first_mark_is_the_close_of_the_15th_bar_as_the_rule_says() -> None:
    closes = [100.0 + 3 * k for k in range(14)] + [139.0] * 20
    df = bars([(c, c + 0.5, c - 0.5, c) for c in closes])
    usual = shapes.usual_range(df)
    assert np.flatnonzero(usual.notna())[0] == 14
    assert closes[14] - closes[0] > 2 * usual[14]  # a mark at the first close would give a match
    assert not shapes.steps_up(df).any()
    assert "15th bar" in find_record("step-up-by-usual-range").run.rule


def flag(rest: float) -> pd.DataFrame:
    pole = [100.0 + 5 * k for k in range(1, 21)]  # up to 200 in 20 bars
    closes = [100.0] * 50 + pole + [rest] * 12 + [205.0]
    return bars([(c, c, c, c) for c in closes])


def test_a_high_tight_flag() -> None:
    assert np.flatnonzero(shapes.high_tight_flag(flag(180.0))).tolist() == [82]
    assert not shapes.high_tight_flag(flag(140.0)).any()  # fell 30%
    assert not shapes.high_tight_flag(flag(180.0).iloc[:80]).any()


def test_later_bars_change_no_earlier_answer() -> None:
    moves = np.random.default_rng(4).normal(0.001, 0.02, 700)
    close = 100 * np.exp(np.cumsum(moves))
    open_ = np.r_[100.0, close[:-1]]
    top, bottom = np.maximum(open_, close) * 1.004, np.minimum(open_, close) * 0.996
    df = bars(list(zip(open_, top, bottom, close, strict=True)))
    rules = (
        lambda d: shapes.range_break(d, "under"),
        shapes.three_push_low,
        shapes.order_block_return,
        shapes.steps_up,
        shapes.high_tight_flag,
        shapes.trend_template,
        shapes.trend_strength,
        shapes.usual_range,
        lambda d: shapes.average_since_low(d)["average"],
    )
    for rule in rules:
        whole = rule(df)
        for cut in (260, 431, 600):
            pd.testing.assert_series_equal(rule(df.iloc[:cut]), whole.iloc[:cut])
