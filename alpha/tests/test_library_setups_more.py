"""The second part of the setup records, each on an example drawn by hand."""

from __future__ import annotations

import tomllib

import numpy as np
import pandas as pd
from alpha_terminal.ideas.library import PUBLISHED_DIR

Bar = tuple[float, float, float, float]
FLAT: list[Bar] = [(100, 101, 99, 100)] * 60


def _run(name: str) -> dict:
    record = tomllib.loads((PUBLISHED_DIR / f"{name}.toml").read_text(encoding="utf-8"))
    return record["run"]


def bars(rows: list[Bar], volume: list[float] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    days = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    frame.insert(0, "ts", days.as_unit("s").asi8)
    return frame.assign(volume=volume or [1000.0] * len(rows))


def flat_closes(closes: list[float]) -> pd.DataFrame:
    return bars([(c, c, c, c) for c in closes])


def marks(name: str, df: pd.DataFrame, *version: object) -> list[int]:
    space = {"pd": pd, "np": np}
    exec(compile(_run(name)["code"], name, "exec"), space)
    return np.flatnonzero(space["rule"](df, *version)).tolist()


def trades(name: str, df: pd.DataFrame) -> list[tuple[int, int]]:
    space = {"df": df.copy(), "params": {}}
    exec(compile(_run(name)["code"], name, "exec"), space)
    return [(t["entry_i"], t["exit_i"]) for t in space["trades"]]


def test_each_depth_of_a_fall() -> None:
    df = flat_closes([100.0] * 20 + [94.0, 89.0, 84.0, 79.0, 74.0])
    first = {v: marks("bounce-after-a-fall", df, v)[0] for v in (5, 10, 15, 20, 25)}
    assert first == {5: 20, 10: 21, 15: 22, 20: 23, 25: 24}


def test_the_trend_filter_splits_the_breakouts() -> None:
    rise = [100 + 0.5 * k for k in range(100)]
    quiet = [100 + (k % 2) for k in range(100)]
    df = bars([(c - 0.2, c + 0.5, c - 0.5, c) for c in [*quiet, *rise]])
    every = marks("breakout-with-trend-strength", df, "any")
    strong = marks("breakout-with-trend-strength", df, "above 25")
    weak = marks("breakout-with-trend-strength", df, "25 or less")
    assert sorted(strong + weak) == every
    assert weak and strong and max(weak) < min(strong)
    assert 199 in strong


def test_a_big_day_by_its_volume() -> None:
    # The usual range is 2, so a rise of 3 is big.
    rows = [*FLAT, (100, 104, 100, 103)]
    heavy = bars(rows, [1000.0] * 60 + [1500.0])
    usual = bars(rows, [1000.0] * 60 + [1400.0])
    assert [marks("big-move-by-volume", heavy, v) for v in ("heavy", "usual", "any")] == [
        [60],
        [],
        [60],
    ]
    assert [marks("big-move-by-volume", usual, v) for v in ("heavy", "usual", "any")] == [
        [],
        [60],
        [60],
    ]


def test_a_jump_that_started_after_the_market_closed() -> None:
    # The report came after hours, so 5% lies in the bar before and 4% in this one.
    rows = [*FLAT, (100, 106, 100, 105), (106, 110, 105, 109)]
    volume = [1000.0] * 60 + [1200.0, 3000.0]
    assert marks("jump-on-heavy-volume", bars(rows, volume)) == [61]
    assert marks("jump-on-heavy-volume", bars(rows, [1000.0] * 62)) == []


def test_three_lower_closes_above_the_long_average() -> None:
    rise = [100.0 + k for k in range(210)]  # 309 at bar 209, the average of 200 is about 200
    df = flat_closes([*rise, 308, 307, 306, 306, 310, 311, 312])
    # In after bar 212. The mean of the last five closes at bar 213 is 307.2, at bar 214 307.4.
    assert trades("three-down-closes", df) == [(213, 215)]


def test_a_low_close_and_a_high_close_in_the_bar() -> None:
    rows = [(100, 101, 99, 100), (100, 101, 99, 99.2), (99, 101, 99, 100), (100, 101, 99, 100.8)]
    assert trades("low-close-in-range", bars([*rows, *rows[:1] * 3])) == [(2, 4)]
