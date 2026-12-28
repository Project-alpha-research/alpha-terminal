"""The setup records whose rule stands in the record itself, each on an example drawn by hand.

The rules that live in `ideas.shapes` have their examples in test_ideas_shapes.py.
"""

from __future__ import annotations

import tomllib

import numpy as np
import pandas as pd
import pytest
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


def test_a_sweep_goes_under_the_low_and_closes_above_it() -> None:
    assert marks("sweep-of-low", bars([*FLAT, (100, 101, 98, 99.5)])) == [60]
    assert marks("sweep-of-low", bars([*FLAT, (100, 101, 98, 98.5)])) == []


@pytest.mark.parametrize(
    ("before", "after", "found"),
    [(98, 100, True), (100, 102, False), (149, 151, True), (9990, 10_010, True), (151, 149, False)],
)
def test_a_close_over_a_round_number(before: float, after: float, found: bool) -> None:
    # Steps of 50 from 100 to 1,000 and of 5,000 from 10,000 on.
    assert bool(marks("round-number-cross", flat_closes([before, after]))) is found
