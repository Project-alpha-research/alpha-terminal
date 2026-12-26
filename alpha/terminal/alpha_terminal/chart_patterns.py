"""Four indicators for the chart: thin glue over `alpha_patterns`.

ALPHA Swings, ALPHA Directional Change, ALPHA Trend Lines and ALPHA Fib Levels.

Each output is a level that starts at the bar where the thing was confirmed. A swing needs
`lookback` later bars, so it is drawn from its confirmation bar, never at its own bar: a mark at
its own bar would move when later bars arrive. Their indicator contract has no marker or shape, so
a column is one number per bar. The carried functions are called as they are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lse_terminal.contracts import indicator

from alpha_core import DataError
from alpha_patterns import (
    FIB_RATIOS,
    OHLCV,
    directional_change,
    fib_levels_at,
    find_swings,
    trendline_breakout,
)

_LOOKBACK = {"type": "int", "default": 5, "min": 1, "max": 50}


def _unreadable(title: str, error: DataError) -> ValueError:
    """Their candles route turns a `ValueError` into a 400 that carries this sentence."""
    return ValueError(f"{title} cannot draw these bars: {error}. Fix that bar's prices first.")


def _bars(df: pd.DataFrame, title: str) -> OHLCV | None:
    """The carried container, or `None` when there are too few bars to draw anything."""
    if len(df) < 2:
        return None
    prices = {name: df[name].to_numpy(float) for name in ("open", "high", "low", "close")}
    try:
        # No indicator here reads volume: a gap is zeroed only so the container accepts the bars.
        return OHLCV(
            ts=df["ts"].to_numpy(float) * 1000.0,
            volume=df["volume"].fillna(0.0).to_numpy(float),
            **prices,
        )
    except DataError as error:
        raise _unreadable(title, error) from error


def _empty(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=df.index, columns=list(columns), dtype="float64")


def _levels(
    df: pd.DataFrame, columns: tuple[str, ...], events: list[tuple[int, str, float]]
) -> pd.DataFrame:
    """Each `(confirmed_index, column, price)` holds from its bar until a later one replaces it."""
    values = {column: np.full(len(df), np.nan) for column in columns}
    for confirmed, column, price in sorted(events, key=lambda event: event[0]):
        values[column][confirmed:] = price
    return pd.DataFrame(values, index=df.index)


@indicator("alpha_swings", title="ALPHA Swings", params={"lookback": _LOOKBACK})
def alpha_swings(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """The last swing high and swing low confirmed by the close of each bar."""
    columns = ("swing_high", "swing_low")
    bars = _bars(df, "ALPHA Swings")
    if bars is None:
        return _empty(df, columns)
    events = [
        (swing.confirmed_index, f"swing_{kind}", swing.price)
        for kind in ("high", "low")
        for swing in find_swings(bars, lookback=lookback, kind=kind)
    ]
    return _levels(df, columns, events)


@indicator(
    "alpha_directional_change",
    title="ALPHA Directional Change",
    params={"sigma_pct": {"type": "float", "default": 5.0, "min": 0.1, "max": 50.0}},
)
def alpha_directional_change(df: pd.DataFrame, sigma_pct: float = 5.0) -> pd.DataFrame:
    """The last top and bottom that price had retraced `sigma_pct` percent from, by each close."""
    columns = ("dc_high", "dc_low")
    bars = _bars(df, "ALPHA Directional Change")
    if bars is None:
        return _empty(df, columns)
    events = [
        (turn.confirmed_index, f"dc_{turn.kind}", turn.price)
        for turn in directional_change(bars, sigma=sigma_pct / 100.0)
    ]
    return _levels(df, columns, events)


@indicator(
    "alpha_trendlines",
    title="ALPHA Trend Lines",
    params={"lookback": {"type": "int", "default": 30, "min": 5, "max": 300}},
)
def alpha_trendlines(df: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
    """Support and resistance fitted on the `lookback` bars before each bar, projected to it.

    The fit is in log price, as the carried breakout features do it.
    """
    title = "ALPHA Trend Lines"
    columns = ("support", "resistance")
    bars = _bars(df, title)
    if bars is None or len(df) <= lookback:
        return _empty(df, columns)
    try:
        out = trendline_breakout(np.log(bars.close), lookback=lookback)
    except DataError as error:
        raise _unreadable(title, error) from error
    return pd.DataFrame(
        {"support": np.exp(out.support), "resistance": np.exp(out.resistance)}, index=df.index
    )


@indicator("alpha_fib", title="ALPHA Fib Levels", params={"lookback": _LOOKBACK})
def alpha_fib(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Retracements of the leg between the last confirmed swing high and low, as of each bar."""
    columns = tuple(str(ratio) for ratio in FIB_RATIOS)
    bars = _bars(df, "ALPHA Fib Levels")
    if bars is None:
        return _empty(df, columns)
    swings = find_swings(bars, lookback=lookback, kind="high") + find_swings(
        bars, lookback=lookback, kind="low"
    )
    # The grid changes only where a swing is confirmed.
    changes = sorted({swing.confirmed_index for swing in swings})
    values = {column: np.full(len(df), np.nan) for column in columns}
    for start, stop in zip(changes, [*changes[1:], len(df)], strict=False):
        grid = fib_levels_at(swings, start)
        if grid is None:
            continue
        for ratio in FIB_RATIOS:
            values[str(ratio)][start:stop] = grid.levels[ratio]
    return pd.DataFrame(values, index=df.index)
