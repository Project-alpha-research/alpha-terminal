"""Market breadth: how many stocks of the bars library take part in a move, and how rare that is.

Why it is built this way: a rise of an index can rest on a few large names. These figures count
the stocks instead. Each stock is read on its own bars (as `Panel.series` does for Home), so a day
without a bar does not shorten its averages; its last state then stands for up to `HOLD_ROWS` rows,
the rule the trend breadth uses, so the share does not move because a bar is missing.

A share alone says little: 55 % above the average is much in one year and little in another. So
each figure also gets its place among up to `PLACE_WINDOW` earlier days. Only earlier days count,
and every average and extreme looks back from the bar, so a later bar never moves an earlier row.

The library holds the names of today. Stocks that fell out of the market are missing, which makes
old days look broader than they were (`LOSERS_LINE`); every page of these figures says so.
"""

from __future__ import annotations

import math

import pandas as pd

from alpha_terminal.home.trend import HOLD_ROWS
from alpha_terminal.markets.tables import TableError, write_table
from alpha_terminal.research.bars_store import BarsStoreError, load_panel, stored_bars
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, day

TABLE_NAME = "alpha_breadth"
SHORT_MEAN, LONG_MEAN = 50, 200
YEAR = 252
# A rolling mean carries small rounding errors of older closes, so a close equal to its average can
# stand a hair above it. Above means higher by more than this part of the average.
ROUNDING = 1e-9
SMALLEST_COUNT = 20
PLACE_NEEDS = 250
PLACE_WINDOW = 1000
PLACED = ("above_50", "above_200", "highs_less_lows")
LOSERS_LINE = (
    "Losers of the past are missing, so old days look broader than they were "
    "and today's place reads a little low."
)
_BACK = ((0, "today"), (5, "5 trading days ago"), (20, "20 trading days ago"))
_LABELS = {
    "above_50": "Above the 50-day average",
    "above_200": "Above the 200-day average",
    "highs_less_lows": "New 252-day highs less lows",
}
# The state of a stock on a bar that does not count: a code of its own, because an empty cell means
# "no bar" and is filled from the bar before.
_NOT_COUNTED = 9.0


def _above_mean(close: pd.Series, bars: int) -> pd.Series:
    mean = close.rolling(bars).mean()
    return (close > mean * (1 + ROUNDING)).astype(float).where(mean.notna(), _NOT_COUNTED)


def _at_extreme(close: pd.Series) -> pd.Series:
    """1 at the highest close of the year, -1 at the lowest, 0 between them."""
    window = close.rolling(YEAR)
    highest, lowest = window.max(), window.min()
    state = (close == highest).astype(float) - (close == lowest).astype(float)
    # Also false while the window is not full: both ends are then empty.
    return state.where(highest > lowest, _NOT_COUNTED)


def _held(states: dict[str, pd.Series], index: pd.Index) -> pd.DataFrame:
    """The state of each stock on every row; empty where the stock does not count."""
    wide = pd.DataFrame(states, index=index).ffill(limit=HOLD_ROWS)
    return wide.mask(wide == _NOT_COUNTED)


def breadth(close: pd.DataFrame, *, smallest: int = SMALLEST_COUNT) -> pd.DataFrame:
    """The figures of each day from closes with one row a day and one column a stock."""
    own = {stock: close[stock].dropna() for stock in close.columns}
    table = pd.DataFrame(index=close.index)
    counted = {}
    for bars in (SHORT_MEAN, LONG_MEAN):
        held = _held({s: _above_mean(c, bars) for s, c in own.items()}, close.index)
        counted[bars] = held.notna().sum(axis=1)
        share = 100 * (held == 1).sum(axis=1) / counted[bars]
        table[f"above_{bars}"] = share.where(counted[bars] >= smallest)
    held = _held({s: _at_extreme(c) for s, c in own.items()}, close.index)
    counted[YEAR] = held.notna().sum(axis=1)
    enough = counted[YEAR] >= smallest
    highs, lows = (held == 1).sum(axis=1), (held == -1).sum(axis=1)
    table["new_highs"] = highs.where(enough)
    table["new_lows"] = lows.where(enough)
    table["highs_less_lows"] = (100 * (highs - lows) / counted[YEAR]).where(enough)
    for bars, number in counted.items():
        table[f"counted_{bars}"] = number
    return table.astype(float)


def place(series: pd.Series, *, needed: int = PLACE_NEEDS) -> pd.Series:
    """For each day, the percent of the earlier days that lie below it, equal ones by half."""
    values = series.dropna()
    window = values.rolling(PLACE_WINDOW + 1, min_periods=needed + 1)
    # An average rank is 1 + the lower days + half of the equal ones, the day itself left out.
    earlier = window.count() - 1
    return (100 * (window.rank(method="average") - 1) / earlier).reindex(series.index)


def breadth_table(close: pd.DataFrame, *, smallest: int = SMALLEST_COUNT) -> pd.DataFrame:
    """The figures and the places of three of them, on the whole history."""
    table = breadth(close, smallest=smallest)
    for name in PLACED:
        table[f"{name}_place"] = place(table[name])
    return table


def write_breadth(api: TerminalApi, rows: int) -> list[str]:
    """Write the newest `rows` rows of the stocks in the library; a failure is one note."""
    try:
        table = breadth_table(load_panel("stock", min_days=1).close)
        write_table(api, TABLE_NAME, table.tail(rows), title="Market breadth")
    except (BarsStoreError, TableError, TerminalApiError) as error:
        return [f"Market breadth: table not written. {error}"]
    return []


def _figure(row: pd.Series, name: str) -> str:
    if math.isnan(row[name]):
        return f"no value: fewer than {SMALLEST_COUNT} stocks counted"
    if name == "highs_less_lows":
        figure = f"{row[name]:+z.0f}% ({row['new_highs']:.0f} highs, {row['new_lows']:.0f} lows)"
    else:
        figure = f"{row[name]:.0f}%"
    found = row[f"{name}_place"]
    if math.isnan(found):
        return f"{figure}, no place yet: it needs {PLACE_NEEDS} earlier days"
    return f"{figure}, place {found:.0f}"


def _index_change(first: pd.Timestamp, last: pd.Timestamp) -> str:
    try:
        bars = stored_bars("SPY")
    except BarsStoreError:
        return "SPY is not in the bars library."
    close = pd.Series(bars["close"].to_numpy(), index=pd.to_datetime(bars["ts"], unit="s"))
    missing = [day(at.timestamp()) for at in (first, last) if at not in close.index]
    if missing:  # an older bar in its place would be the change over other days
        return f"SPY has no bar of {missing[0]} in the bars library, so its change is not given."
    change = 100 * (close[last] / close[first] - 1)
    return f"SPY over the same 20 trading days: {change:+.1f}%."


def is_it_broad() -> Reading:
    """The three figures today, 5 and 20 trading days ago, each with its place in its past."""
    try:
        close = load_panel("stock", min_days=1).close
    except BarsStoreError as error:
        return Reading(str(error), {})
    if close.empty:
        return Reading(
            "The bars library holds no stocks yet. Run alpha-terminal scan to fill it.", {}
        )
    table = breadth_table(close)
    back = [(rows, words) for rows, words in _BACK if rows < len(table)]
    last = table.index[-1]
    last_day = day(last.timestamp())
    now = table.iloc[-1]
    lines = [
        f"Breadth of the {now['counted_50']:.0f} stocks of the bars library, survivors only. "
        f"Last day {last_day}, a UTC day."
    ]
    for name, label in _LABELS.items():
        lines.append(f"{label}:")
        lines += [f"- {words}: {_figure(table.iloc[-1 - rows], name)}" for rows, words in back]
    lines += [
        "Place: the percent of up to 1,000 earlier days that were lower, equal days by half.",
        f"Counted: {now['counted_50']:.0f} with 50 bars, {now['counted_200']:.0f} with 200, "
        f"{now['counted_252']:.0f} with 252.",
        _index_change(table.index[-1 - back[-1][0]], last) if len(back) == len(_BACK) else "",
        LOSERS_LINE,
        "These are counts. They do not say what comes next.",
    ]
    data = {"last_day": last_day, "days": {w: table.iloc[-1 - rows].to_dict() for rows, w in back}}
    return Reading("\n".join(line for line in lines if line), data)
