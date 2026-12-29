"""What a note must know about its market: the class, the newest completed bar, the days that count.

The class comes from the bars library first, because it is on this computer and answers at once. The
days are read off a calendar, not off bars, because the bars of a new note do not exist yet.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from alpha_terminal.engine import clean
from alpha_terminal.home.bars import Pacer, bars_per_year, clean_daily_bars, fetch_daily_bars
from alpha_terminal.home.universe import classify
from alpha_terminal.research.bars_store import rows_or_copy
from alpha_terminal.research.market_lists import in_group
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

# The days that have a bar, Monday first, by the number of bars in a week.
WEEKMASKS = {5: "1111100", 6: "1111101", 7: "1111111"}
NEWEST_BARS = 10
KINDS = {
    "stock": "a stock",
    "etf": "an ETF",
    "crypto": "a crypto market",
    "forex": "a currency pair",
    "index": "an index",
    "futures": "a future",
    "commodity": "a commodity",
    "volatility": "a volatility index",
}


def class_of(symbol: str, api: TerminalApi) -> tuple[str, str]:
    """The class from the bars library, else from the terminal; empty when neither knows it.

    The second text is why the terminal gave no answer; empty when it answered or was not asked.
    """
    held = next((row for row in rows_or_copy()[0] if row["symbol"] == symbol), {})
    if found := held.get("asset_class"):
        return found, ""
    try:
        return classify(api, symbol) or "", ""
    except TerminalApiError as error:
        return "", str(error)


def last_bar(symbol: str, asset_class: str, api: TerminalApi) -> tuple[str, str]:
    """The day of the newest completed bar, from the terminal, else from the bars library.

    When neither has one the day is empty, and the second text is why the terminal gave no answer.
    """
    reason = ""
    try:
        raw = fetch_daily_bars(api, symbol, Pacer(), limit=NEWEST_BARS)
        days = clean_daily_bars(raw, asset_class, clean.clock()).frame.index
        if len(days):
            return f"{days[-1]:%Y-%m-%d}", ""
    except TerminalApiError as error:
        reason = str(error)  # the library's own last day is the next best answer
    # A small stock's file can be a week old, so its last day is not the newest completed bar.
    held = in_group(rows_or_copy()[0])
    last = next((row.get("last", "") for row in held if row["symbol"] == symbol), "")
    return last, "" if last else reason


def bars_a_week(asset_class: str) -> int:
    return round(bars_per_year(asset_class) / 52)


def first_and_last(at: str, asset_class: str, bars: int) -> tuple[str, str]:
    """The days of the first and of the last bar that count for a note written at `at`."""
    mask = WEEKMASKS[bars_a_week(asset_class)]
    after = datetime.fromisoformat(at).date() + timedelta(days=1)
    first = np.busday_offset(after, 0, roll="forward", weekmask=mask)
    return str(first), str(np.busday_offset(first, bars - 1, weekmask=mask))
