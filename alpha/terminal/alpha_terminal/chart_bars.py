"""What the ALPHA chart indicators share: bars in, level lines out, and their plain errors.

It is apart from `chart_patterns` because that module imports `chart_patterns_more` to register it,
and both need these. `ohlcv` also serves `setup_lab.trade`.
"""

from __future__ import annotations

import operator

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_patterns import OHLCV


def unreadable(title: str, error: DataError) -> ValueError:
    """Their candles route turns a `ValueError` into a 400 that carries this sentence."""
    return ValueError(f"{title} cannot draw these bars: {error}. Fix that bar's prices first.")


def need_setting(
    title: str,
    name: str,
    value: float,
    *,
    least: float | None = None,
    above: float | None = None,
    most: float | None = None,
    below: float | None = None,
) -> None:
    """Refuse a setting that cannot be calculated with, by its name and in the unit the user typed.

    Each indicator asks before it calculates: the carried functions name their own arguments, in
    their own units, and their error reads as a fault in the prices. The menu's `min` and `max` are
    no limits here, because values outside them can work.
    """
    limits = (
        (least, "{} or more", operator.ge),
        (above, "above {}", operator.gt),
        (most, "{} or less", operator.le),
        (below, "below {}", operator.lt),
    )
    asked = [(limit, words, holds) for limit, words, holds in limits if limit is not None]
    if not all(holds(value, limit) for limit, _, holds in asked):
        wanted = " and ".join(words.format(limit) for limit, words, _ in asked)
        raise ValueError(f"{title}: {name} must be {wanted}, got {value}.")


def ohlcv(df: pd.DataFrame) -> OHLCV:
    """The carried container; it raises `DataError` on prices that do not fit together."""
    prices = {name: df[name].to_numpy(float) for name in ("open", "high", "low", "close")}
    # The container refuses a gap in volume, so a gap is zeroed. An indicator that reads
    # volume calls `need_volume` first.
    return OHLCV(
        ts=df["ts"].to_numpy(float) * 1000.0,
        volume=df["volume"].fillna(0.0).to_numpy(float),
        **prices,
    )


def read_bars(df: pd.DataFrame, title: str) -> OHLCV | None:
    """The carried container, or `None` when there are too few bars to draw anything."""
    if len(df) < 2:
        return None
    try:
        return ohlcv(df)
    except DataError as error:
        raise unreadable(title, error) from error


def empty(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=df.index, columns=list(columns), dtype="float64")


def draw_levels(
    df: pd.DataFrame,
    columns: tuple[str, ...],
    events: list[tuple[int, str, float]],
    hold: int | None = None,
) -> pd.DataFrame:
    """Each `(confirmed_index, column, price)` holds from its bar until a later one replaces it.

    With `hold`, it also ends after that many bars.
    """
    values = {column: np.full(len(df), np.nan) for column in columns}
    for confirmed, column, price in sorted(events, key=lambda event: event[0]):
        values[column][confirmed : None if hold is None else confirmed + hold] = price
    return pd.DataFrame(values, index=df.index)


def need_volume(df: pd.DataFrame, title: str) -> None:
    if len(df) and not df["volume"].fillna(0.0).any():
        raise ValueError(f"{title} needs volume, and this market has none.")
