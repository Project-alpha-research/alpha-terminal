"""Which outside data there is, and the newest value of each.

Why it is built this way: the files end on a fixed day, so on today's bar every value is too old and
therefore empty. The newest value is read from the series itself and shown with the day it speaks
of. The answer is text, because the assistant prints it.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from alpha_terminal.context.sources import (
    BY_SYMBOL,
    CHANGES,
    COT,
    FOLDER,
    FRED,
    Series,
    read_series,
)
from alpha_terminal.local_data import LocalDataError, data_dir

BY_SYMBOL_WORDS = {
    "funding": "Bybit funding over the last 24 hours, %, 2022 to September 2026",
    "funding_binance": "Binance funding over the last 24 hours, %, 2020 to 2023",
    "open_interest": "open futures on Bybit, in coins",
    "short_volume": "short sales, % of the volume reported to FINRA, 16 names",
}


def _list() -> str:
    lines = ["FRED, each number from the day it was known:"]
    lines += [f"{name}: {words}" for name, (words, _) in FRED.items()]
    lines.append("Changes, from the numbers as they stood that day:")
    lines += [f"{name}: {words}" for name, (*_, words) in CHANGES.items()]
    lines.append("Recessions, from the day of the announcement:")
    lines.append("recession: 1 when a US recession had been announced and its end had not")
    lines.append('With symbol="BTC/USD", and symbol="SPY" for short_volume:')
    lines += [f"{name}: {BY_SYMBOL_WORDS[name]}" for name in BY_SYMBOL]
    lines.append("Large speculators in US futures, weekly, 2016 to November 2026:")
    for market in COT:
        lines.append(f"{market}_speculators: net position, % of open contracts")
        lines.append(f"{market}_crowding: its place in the last 3 years, 0 to 100")
    return "\n".join(lines)


def _newest(name: str, series: Series) -> str:
    if series.rows.empty:
        return f"{name}: {series.words}; the file holds no value."
    last = series.rows.iloc[-1]
    value = "no value" if pd.isna(last["value"]) else f"{last['value']:,.6g}"
    return f"{name}: {series.words}; {value} for {last['period']:%Y-%m-%d}."


def outside(names: Sequence[str] | None = None, symbol: str | None = None) -> str:
    """Without names, every series in one line each; with names, the newest value of each.

    One name can be plain text.
    """
    folder = data_dir() / FOLDER
    missing = f"This computer has no outside data: there is no folder {folder}."
    if not names:
        return _list() if folder.is_dir() else f"{_list()}\n{missing}"
    if not folder.is_dir():
        return missing
    lines, ends = [], set()
    for name in dict.fromkeys([names] if isinstance(names, str) else names):
        try:
            series = read_series(name, symbol)
        except LocalDataError as error:
            lines.append(f"{name}: {error}")
            continue
        lines.append(_newest(name, series))
        # The recession dates are in the program and stay true until the next announcement.
        if series.stale_days is not None and len(series.rows):
            ends.add(f"{series.rows['period'].iloc[-1]:%Y-%m-%d}")
    if ends:
        at_most = " at the latest" if len(ends) > 1 else ""
        lines.append(f"These files end on {max(ends)}{at_most}; nothing updates them yet.")
    return "\n".join(lines)
