"""Intraday bars of one market, read in pages through the terminal and kept on disk.

Why it is built this way: the terminal gives at most 5,000 bars a call, and ten years of half
hours are about 80,000. So the pages go forward from the start, inside the same rate budget as the
daily scan, and the answer is kept: the next question reads the newest bars only. When the newest
bars do not agree with the kept ones, a split moved the old prices, and all of it is read again.
The bar that is still forming is left out.

A file in My Data is read whole with one request, which its own route allows. It is not kept: the
names in the folder are those of LSE's markets, and one of them can be the name of a file.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

import numpy as np
import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.paths import state_dir
from alpha_terminal.setup_lab.load import (
    MyData,
    file_line,
    from_file,
    in_my_data,
    no_file,
    silent,
)
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import day

FOLDER = "intraday"
PAGE = 5000
MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}
# How far back a first read goes. Five-minute bars of ten years would take 100 calls.
YEARS = {"5m": 2, "15m": 5, "30m": 10, "1h": 10}
COLUMNS = ["ts", "open", "high", "low", "close", "volume"]
_AGAIN = 5 * 86_400  # the days read twice, to see a split
_LATE = 10 * 86_400


class IntradayError(ValueError):
    """The bars cannot be read; the message is one plain sentence."""


def _path(symbol: str, timeframe: str):
    return state_dir() / FOLDER / f"{quote(symbol, safe='')}-{timeframe}.parquet"


def _held(symbol: str, timeframe: str) -> pd.DataFrame | None:
    try:
        table = pd.read_parquet(_path(symbol, timeframe))
    except (OSError, ValueError):
        return None
    return table if list(table.columns) == COLUMNS and len(table) else None


def _pages(
    api: TerminalApi, symbol: str, timeframe: str, start: int, pacer: Pacer, until: int
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    while start < until:
        pacer.wait()
        asked = {"provider": "lse", "symbol": symbol, "timeframe": timeframe, "limit": PAGE}
        rows = api.get("/api/candles", {**asked, "start": start}).get("candles") or []
        page = _table(rows)
        page = page[page["ts"] >= start]
        parts.append(page)
        if len(rows) < PAGE or page.empty:
            break
        start = int(page["ts"].max()) + 1
    return _tidy(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS))


def _table(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS).astype({"ts": "int64"})


def _tidy(table: pd.DataFrame) -> pd.DataFrame:
    table = table.drop_duplicates("ts", keep="last").sort_values("ts", ignore_index=True)
    return table[table["close"] > 0].reset_index(drop=True)


def _completed(table: pd.DataFrame, timeframe: str, until: int) -> pd.DataFrame:
    return table[table["ts"] + MINUTES[timeframe] * 60 <= until].reset_index(drop=True)


def _file_bars(api: TerminalApi, symbol: str, timeframe: str, until: int) -> pd.DataFrame:
    asked = {"provider": "userdata", "symbol": symbol, "timeframe": timeframe, "limit": 0}
    try:
        rows = api.get("/api/candles", asked).get("candles") or []
    except TerminalApiError as error:
        if silent(error) or in_my_data(symbol):
            raise
        raise IntradayError(no_file(symbol)) from error
    table = _completed(_tidy(_table(rows)), timeframe, until)
    if table.empty:
        raise IntradayError(f"My Data file '{symbol}' gives no completed {timeframe} bar.")
    table.attrs["note"] = f"{_span(table, timeframe)} {file_line([symbol])}"
    return table


def _agrees(held: pd.DataFrame, newest: pd.DataFrame) -> bool:
    both = held.merge(newest, on="ts", suffixes=("", "_new"))
    return len(both) > 0 and np.allclose(both["close"], both["close_new"], rtol=1e-6, atol=0)


def load_intraday(
    symbol: str,
    timeframe: str = "30m",
    *,
    my_data: MyData = False,
    api: TerminalApi | None = None,
    pacer: Pacer | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Completed bars, `ts` the UTC second each began at; `attrs["note"]` says the span.

    With `my_data` they come from the file of that name in My Data, and the note says so.
    """
    if timeframe not in MINUTES:
        raise IntradayError(f"Bars can be {', '.join(MINUTES)} long, not {timeframe}.")
    api, pacer, now = api or TerminalApi(), pacer or Pacer(), now or datetime.now(UTC)
    until = int(now.timestamp())
    if from_file(symbol, my_data):
        return _file_bars(api, symbol, timeframe, until)
    first = int((now - timedelta(days=365.25 * YEARS[timeframe])).timestamp())
    held = _held(symbol, timeframe)
    table = None
    if held is not None:
        newest = _pages(api, symbol, timeframe, int(held["ts"].iloc[-1]) - _AGAIN, pacer, until)
        if _agrees(held, newest):
            old = held[~held["ts"].isin(newest["ts"])]
            table = pd.concat([old, newest], ignore_index=True)
            table = table.sort_values("ts", ignore_index=True)
    if table is None:
        table = _pages(api, symbol, timeframe, first, pacer, until)
    table = _completed(table, timeframe, until)
    if table.empty:
        raise IntradayError(f"LSE sent no {timeframe} bars for {symbol}.")
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    write_whole(_path(symbol, timeframe), buffer.getvalue())
    table.attrs["note"] = _note(table, timeframe, first)
    return table


def _span(table: pd.DataFrame, timeframe: str) -> str:
    begun, ended = (day(int(table["ts"].iloc[i])) for i in (0, -1))
    return f"{timeframe} bars from {begun} to {ended} ({len(table):,} bars)."


def _note(table: pd.DataFrame, timeframe: str, asked: int) -> str:
    first = int(table["ts"].iloc[0])
    none_before = f" LSE has none before {day(first)}." if first - asked > _LATE else ""
    return _span(table, timeframe) + none_before
