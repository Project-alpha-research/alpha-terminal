"""Fifteen markets side by side: the change of each over the last 60 trading days, in percent.

Why it is built this way: the eye compares many small charts at once, but only when they share one
scale and one first day. So every market starts at 0 on the same day and the table holds percents;
the widget gives all charts the lowest and the highest value of the table. The markets are a fixed
list (`MARKETS`): picked by what they are, never by how they did, so a glance on two days looks at
the same things. The days are the bars of SPY, which leaves out a coin's weekend.

Each value uses the close of its own day and of the first day. Later bars move that first day and
nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from alpha_terminal.home.trend import HOLD_ROWS
from alpha_terminal.markets.bars import Panel

TABLE_NAME = "alpha_small_charts"
# The table name as the owner reads it in My Data.
TITLES = {TABLE_NAME: "Home: fifteen markets"}
DAYS_BACK = 60
MARKETS = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "TLT",
    "HYG",
    "GLD",
    "SLV",
    "USO",
    "XLE",
    "XLF",
    "XLK",
    "XLV",
    "BTC/USD",
)


def chosen_markets(there: Sequence[str]) -> list[str]:
    """`MARKETS` in order; one that is not `there` gives its place to the next market not listed."""
    others = iter([symbol for symbol in there if symbol not in MARKETS])
    places = [symbol if symbol in there else next(others, None) for symbol in MARKETS]
    return [symbol for symbol in places if symbol is not None]


def small_chart_tables(panel: Panel, done: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    rows = DAYS_BACK + 1
    own = {s: panel.series("close", s) for s in chosen_markets(list(panel.close.columns))}
    long_enough = [symbol for symbol, close in own.items() if len(close) >= rows]
    if not long_enough:
        return {}
    days = own["SPY" if "SPY" in long_enough else long_enough[0]].index[-rows:]
    close = panel.close[long_enough].ffill(limit=HOLD_ROWS).loc[days]
    return {TABLE_NAME: 100 * (close / close.iloc[0] - 1)}
