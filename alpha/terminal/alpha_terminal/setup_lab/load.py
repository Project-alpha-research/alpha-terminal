"""The daily bars of one market, cleaned as Home cleans them, in the shape a rule reads.

The columns and the fresh RangeIndex are those of the engine's `df`, so one rule works in a
backtest and here.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
from lse_terminal.providers import userdata

from alpha_terminal.engine.clean import STAMP_AT_MIDNIGHT, UNKNOWN_CLASS, drop_sentence
from alpha_terminal.home.bars import CleanBars, Pacer, clean_daily_bars, fetch_daily_bars
from alpha_terminal.home.universe import classify
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError


class SetupLabError(ValueError):
    """Setup Lab cannot answer; the message is a plain sentence that says what to change."""


def _in_my_data(symbol: str) -> bool:
    """My Data holds a file of prices with this name; a file of other figures gives no bars."""
    entry = userdata.load_manifest().get(symbol)
    return entry is not None and entry.get("kind", "ohlcv") == "ohlcv"


def _file_class(api: TerminalApi, symbol: str) -> str | None:
    """The class LSE gives this name; a file on this computer is read also when LSE is silent."""
    try:
        return classify(api, symbol)
    except TerminalApiError:
        return None


def _shaped(raw: pd.DataFrame, cleaned: CleanBars, unknown: bool, source: str = "") -> pd.DataFrame:
    bars = cleaned.frame.reset_index(drop=True)
    bars.insert(0, "ts", cleaned.frame.index.as_unit("s").asi8)
    note = [source, drop_sentence(cleaned.dropped)]
    if unknown and bool((raw.index.day_of_week >= 5).any()):
        note.append(UNKNOWN_CLASS)
    bars.attrs["note"] = " ".join(s for s in note if s)
    return bars


def _file_bars(api: TerminalApi, symbol: str, now: datetime) -> pd.DataFrame:
    # A long history has more rows than one request for LSE's bars gives; 0 asks for all of them.
    raw = fetch_daily_bars(api, symbol, Pacer(), limit=0, provider="userdata")
    found = _file_class(api, symbol)
    cleaned = clean_daily_bars(raw, found or "", now)
    if cleaned.frame.empty:
        todo = STAMP_AT_MIDNIGHT if cleaned.dropped["misplaced"] else ""
        said = [f"My Data file '{symbol}' gives no completed daily bar.", todo]
        raise SetupLabError(" ".join(s for s in said if s))
    source = f"Data: My Data file '{symbol}', a local file and not LSE market data."
    return _shaped(raw, cleaned, found is None, source)


def _lse_bars(api: TerminalApi, symbol: str, now: datetime) -> pd.DataFrame:
    raw = fetch_daily_bars(api, symbol, Pacer())
    found = classify(api, symbol)
    cleaned = clean_daily_bars(raw, found or "", now)
    if cleaned.frame.empty:
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")
    return _shaped(raw, cleaned, found is None)


def read_bars(
    symbol: str, *, my_data: bool, api: TerminalApi | None, now: datetime | None, call: str
) -> pd.DataFrame:
    """The bars of `load_bars`. `call` is what the user writes to read the file in My Data instead.

    The source is never switched by itself: the sample files in My Data carry real market names and
    end months ago. Only `import_long` makes names that end in `_LONG`, so those are read there.
    """
    api, now = api or TerminalApi(), now or datetime.now(UTC)
    if my_data or (symbol.endswith("_LONG") and _in_my_data(symbol)):
        return _file_bars(api, symbol, now)
    try:
        return _lse_bars(api, symbol, now)
    except (SetupLabError, TerminalApiError) as error:
        # A terminal that does not answer (no status) cannot read the file either.
        silent = isinstance(error, TerminalApiError) and error.status is None
        if silent or not _in_my_data(symbol):
            raise
        said = f"{str(error).rstrip('.')}. My Data has a file named {symbol}: {call} reads it."
        if isinstance(error, TerminalApiError):
            raise TerminalApiError(said, error.status) from error
        raise SetupLabError(said) from error


def load_bars(
    symbol: str,
    *,
    my_data: bool = False,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Completed daily bars of `symbol` from LSE; `attrs["note"]` says which bars were dropped.

    With `my_data` they come from the file of that name in My Data, and the note says so.
    """
    call = f'load_bars("{symbol}", my_data=True)'
    return read_bars(symbol, my_data=my_data, api=api, now=now, call=call)
