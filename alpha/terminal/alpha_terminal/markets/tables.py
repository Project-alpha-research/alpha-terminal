"""Write a numeric table into the terminal's data library, then prove it arrived whole.

Why it is built this way: their import route keeps a wide numeric table and silently drops any
other shape (rows past 5000, text columns, empty columns, clashing names). So we check the shape
before we send, and read the table back after we send, and fail loudly on any difference. A Home
widget then never draws a table that lost data on the way.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass

import pandas as pd

from alpha_terminal.terminal_api import TerminalApi

TABLE_FOLDER = "ALPHA Home"
# Their rows route cuts a longer table (`_VIZ_MAX_ROWS` in server.py).
MAX_ROWS = 5000
# Their rows route reads a whole file only under 4 MiB (`userdata.PREVIEW_BYTES`).
MAX_CSV_BYTES = 3_500_000
# Their time-column names (`userdata._TIME_NAMES`): a data column may not take one.
TIME_NAMES = frozenset({"ts", "time", "timestamp", "date", "datetime"})
NAME_PATTERN = re.compile(r"^alpha_[a-z0-9_]{1,40}$")
_REL_TOL = 1e-9
# The last part of a stored name that makes it a pair; `alphaMarket` in _common.js gets this list.
CURRENCIES = (
    "usd", "eur", "gbp", "jpy", "chf", "aud", "cad", "nzd", "sek", "nok", "dkk", "pln",
    "czk", "huf", "try", "zar", "mxn", "brl", "cny", "cnh", "hkd", "sgd", "krw", "inr",
    "thb", "ils", "usdt",
)  # fmt: skip


class TableError(RuntimeError):
    """The table cannot be stored whole, or the terminal did not keep it whole."""


@dataclass(frozen=True)
class TableReceipt:
    name: str
    rows: int
    columns: tuple[str, ...]
    first: dt.date
    last: dt.date
    empty_columns: tuple[str, ...]


def column_name(label: object) -> str:
    """The name their importer stores for a column label (`userdata.series_frame`)."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(label)).strip("_").lower() or "value"


def market_name(label: object) -> str:
    """A market as the owner knows it (BTC/USD, BRK.B), from its raw symbol or its stored name.

    The rule of `alphaMarket` in _common.js, without the names of groups (`panel_`), which stand
    only in the table of the research runs.
    """
    name = column_name(label)
    first, _, last = name.rpartition("_")
    if first and last in CURRENCIES:
        name = f"{first}/{last}"
    elif first and re.fullmatch("[a-z]", last):
        name = f"{first}.{last}"
    return name.upper()


def write_table(
    api: TerminalApi, name: str, frame: pd.DataFrame, *, title: str = ""
) -> TableReceipt:
    if not NAME_PATTERN.match(name):
        raise TableError(
            f"Table name {name!r} is not allowed: use alpha_ then 1 to 40 of a-z, 0-9 or _."
        )
    table, empty = _checked(name, frame)
    csv_text = _csv(name, table)
    entry = api.post(
        "/api/data/import",
        {
            "symbol": name,
            "name": title or name,
            "csv_text": csv_text,
            "folder": TABLE_FOLDER,
            "kind": "series",
        },
    )
    stored = list(table.columns)
    if entry.get("rows") != len(table) or list(entry.get("columns", ())) != stored:
        raise _lost(name, table, entry.get("rows"), len(entry.get("columns", ())))
    _verify(name, table, api.get(f"/api/data/{name}/rows"))
    return TableReceipt(
        name=name,
        rows=len(table),
        columns=tuple(stored),
        first=table.index[0].date(),
        last=table.index[-1].date(),
        empty_columns=tuple(empty),
    )


def _checked(name: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The table as it will be stored, and the stored names of the columns left out."""
    index = _day_index(name, frame.index)
    kept: list[tuple[object, pd.Series]] = []
    empty: list[object] = []
    for position, label in enumerate(frame.columns):
        try:
            values = pd.to_numeric(frame.iloc[:, position], errors="raise").astype(float)
        except (ValueError, TypeError) as error:
            raise TableError(
                f"Table {name} column {label!r} holds a value that is not a number: {error}"
            ) from error
        (kept if values.notna().any() else empty).append((label, values))
    table = pd.DataFrame({i: values.to_numpy() for i, (_, values) in enumerate(kept)}, index=index)
    table.columns = _stored_names(name, [label for label, _ in kept])
    table = table.sort_index()
    if len(table) == 0:
        raise TableError(f"Table {name} has no rows.")
    if len(table) > MAX_ROWS:
        raise TableError(
            f"Table {name} has {len(table)} rows; the terminal keeps at most {MAX_ROWS}."
        )
    if table.shape[1] == 0:
        raise TableError(f"Table {name} has no column that holds a number.")
    return table, [column_name(label) for label, _ in empty]


def _day_index(name: str, index: pd.Index) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex):
        raise TableError(f"Table {name} needs a date index; it has {type(index).__name__}.")
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    if (index != index.normalize()).any():
        raise TableError(f"Table {name} has a time of day; every time must be 00:00 (a UTC day).")
    if index.has_duplicates:
        repeated = index[index.duplicated()][0].date()
        raise TableError(f"Table {name} has the date {repeated} more than once.")
    return index


def _stored_names(name: str, labels: list[object]) -> list[str]:
    stored: dict[str, object] = {}
    for label in labels:
        key = column_name(label)
        if key in stored:
            raise TableError(
                f"Table {name} columns {stored[key]!r} and {label!r} both become {key!r}."
            )
        if key in TIME_NAMES:
            raise TableError(
                f"Table {name} column {label!r} would be stored as {key!r}, "
                "which the terminal reads as the time column."
            )
        stored[key] = label
    return list(stored)


def _csv(name: str, table: pd.DataFrame) -> str:
    text = table.to_csv(index_label="date", date_format="%Y-%m-%d", na_rep="")
    if len(text.encode()) > MAX_CSV_BYTES:
        raise TableError(
            f"Table {name} is {len(text.encode())} bytes as CSV; the terminal reads at most "
            f"{MAX_CSV_BYTES} bytes whole."
        )
    return text


def _lost(name: str, table: pd.DataFrame, rows: object, columns: int) -> TableError:
    return TableError(
        f"Table {name} lost data in the terminal: sent {len(table)} rows and "
        f"{table.shape[1]} columns, it kept {rows} rows and {columns} columns."
    )


def _verify(name: str, table: pd.DataFrame, answer: dict) -> None:
    stored = list(table.columns)
    rows = answer.get("rows", [])
    fields = [f.get("name") for f in answer.get("fields", [])]
    kept = answer.get("nrows") if len(rows) == len(table) else len(rows)
    if (
        answer.get("nrows") != len(table)
        or answer.get("truncated")
        or len(rows) != len(table)
        or fields != ["time", *stored]
    ):
        raise _lost(name, table, kept, max(len(fields) - 1, 0))
    # Whole rows at once: reading the table one cell at a time took most of the time of a write.
    for date, row, sent in zip(table.index, rows, table.to_numpy().tolist(), strict=True):
        day = f"{date:%Y-%m-%d}"
        if not str(row.get("time", "")).startswith(day):
            raise TableError(
                f"Table {name} lost data in the terminal: the row for {day} came back as "
                f"{row.get('time')!r}."
            )
        for column, value in zip(stored, sent, strict=True):
            _same(name, column, day, value, row.get(column))


def _same(name: str, column: str, day: str, sent: float, got: object) -> None:
    if math.isnan(sent):
        ok = got is None
    else:
        ok = isinstance(got, int | float) and math.isclose(sent, got, rel_tol=_REL_TOL)
    if not ok:
        raise TableError(
            f"Table {name} lost data in the terminal: column {column} on {day} "
            f"was sent as {sent!r} and came back as {got!r}."
        )
