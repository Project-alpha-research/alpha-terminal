"""Four indicators for the chart: thin glue over `alpha_patterns`.

ALPHA Swings, ALPHA Directional Change, ALPHA Trend Lines and ALPHA Fib Levels. The entry point
names this module, so it also imports `chart_patterns_more`, which registers ten more.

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
    directional_change,
    fib_levels_at,
    find_swings,
    trendline_breakout,
)
from alpha_terminal import chart_patterns_more  # noqa: F401  (registers its indicators)
from alpha_terminal.chart_bars import draw_levels, empty, need_setting, read_bars, unreadable

_LOOKBACK = {"type": "int", "default": 5, "min": 1, "max": 50}


@indicator("alpha_swings", title="ALPHA Swings", params={"lookback": _LOOKBACK})
def alpha_swings(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """The last swing high and swing low confirmed by the close of each bar."""
    need_setting("ALPHA Swings", "lookback", lookback, least=1)
    columns = ("swing_high", "swing_low")
    bars = read_bars(df, "ALPHA Swings")
    if bars is None:
        return empty(df, columns)
    events = [
        (swing.confirmed_index, f"swing_{kind}", swing.price)
        for kind in ("high", "low")
        for swing in find_swings(bars, lookback=lookback, kind=kind)
    ]
    return draw_levels(df, columns, events)


@indicator(
    "alpha_directional_change",
    title="ALPHA Directional Change",
    params={"sigma_pct": {"type": "float", "default": 5.0, "min": 0.1, "max": 50.0}},
)
def alpha_directional_change(df: pd.DataFrame, sigma_pct: float = 5.0) -> pd.DataFrame:
    """The last top and bottom that price had retraced `sigma_pct` percent from, by each close."""
    need_setting("ALPHA Directional Change", "sigma_pct", sigma_pct, above=0, below=100)
    columns = ("dc_high", "dc_low")
    bars = read_bars(df, "ALPHA Directional Change")
    if bars is None:
        return empty(df, columns)
    events = [
        (turn.confirmed_index, f"dc_{turn.kind}", turn.price)
        for turn in directional_change(bars, sigma=sigma_pct / 100.0)
    ]
    return draw_levels(df, columns, events)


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
    need_setting(title, "lookback", lookback, least=3)
    columns = ("support", "resistance")
    bars = read_bars(df, title)
    if bars is None or len(df) <= lookback:
        return empty(df, columns)
    try:
        out = trendline_breakout(np.log(bars.close), lookback=lookback)
    except DataError as error:
        raise unreadable(title, error) from error
    return pd.DataFrame(
        {"support": np.exp(out.support), "resistance": np.exp(out.resistance)}, index=df.index
    )


@indicator("alpha_fib", title="ALPHA Fib Levels", params={"lookback": _LOOKBACK})
def alpha_fib(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Retracements of the leg between the last confirmed swing high and low, as of each bar."""
    need_setting("ALPHA Fib Levels", "lookback", lookback, least=1)
    columns = tuple(str(ratio) for ratio in FIB_RATIOS)
    bars = read_bars(df, "ALPHA Fib Levels")
    if bars is None:
        return empty(df, columns)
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
