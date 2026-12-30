"""Keep today's screener rows: one parquet file per UTC day, under `kept/screener`.

Why it is built this way: the values cannot be had again, so the first copy of a day is never
written over, and a column this module does not know is kept too. Only the research list, without
its small stocks, and the names with options are kept, and long texts are cut, so a day stays below
about 1 MB.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.markets.universe import SMALL, Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.universe import _number

COLUMNS_NAME = "columns.json"
TEXT_CHARS = 80
LARGE_DAY_BYTES = 1_000_000
_LEFT_OUT = "latest_headline"


def screener_folder() -> Path:
    return state_dir() / "kept" / "screener"


def keep_rows(answer: dict, markets: Sequence[Market], now: datetime) -> list[str]:
    """Store the day's rows, and return what the owner must know. `now` is when the answer came."""
    received = now.astimezone(UTC)
    day = f"{received:%Y-%m-%d}"
    rows = rows_to_keep(answer, markets)
    if not rows:
        return ["The screener sent no row to keep, so nothing was kept from it in this scan."]
    folder = screener_folder()
    target = folder / f"{day}.parquet"
    try:
        if target.exists():
            return []
        payload = _frame(rows, answer.get("as_of"), received).to_parquet(
            index=False, compression="zstd"
        )
        write_whole(target, payload)
        _write_columns(folder / COLUMNS_NAME, answer.get("columns"))
    # ValueError: a text that parquet cannot hold.
    except (OSError, ValueError) as error:
        return [
            f"The screener copy of {day} could not be written in full ({error}). "
            "Check the disk, then run alpha-terminal scan again today: LSE gives these values "
            "for today only."
        ]
    if len(payload) > LARGE_DAY_BYTES:
        return [
            f"The screener copy of {day} is stored and takes {len(payload) / 1e6:.1f} MB; "
            "a usual day takes about 0.6 MB."
        ]
    return []


def rows_to_keep(answer: dict, markets: Sequence[Market]) -> list[dict]:
    """The screener rows of the daily research list and of the names with options."""
    # The small stocks are left out so that a day keeps its size.
    research = {market.symbol for market in markets if market.group != SMALL}
    chosen: dict[str, dict] = {}
    for row in answer.get("data") or []:
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or not symbol:
            continue
        if symbol in research or _number(row.get("opt_atm_iv")) or _number(row.get("opt_volume")):
            chosen.setdefault(symbol, row)
    return list(chosen.values())


def read_lines(path: Path, text_field: str) -> tuple[list[dict], bool]:
    """The rows of a kept file of JSON lines that hold `text_field`, and whether all could be read.

    A file that is not there is whole and empty; a damaged line does not lose the others.
    """
    rows: list[dict] = []
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return [], True
    except OSError:
        return [], False
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get(text_field), str):
            rows.append(row)
    return rows, len(rows) == len(lines)


def _frame(rows: list[dict], as_of: object, received: datetime) -> pd.DataFrame:
    names = [name for name in dict.fromkeys(n for row in rows for n in row) if name != _LEFT_OUT]
    frame = pd.DataFrame({name: _column([row.get(name) for row in rows]) for name in names})
    frame["received_at"] = pd.Timestamp(received)
    frame["as_of"] = _column([as_of] * len(rows))
    return frame


def _column(values: list) -> pd.Series:
    """One type per column, which parquet needs. Whole numbers are floats, so days agree."""
    values = [None if value != value else value for value in values]  # NaN is a missing value
    present = [value for value in values if value is not None]
    if all(_number(value) for value in present):
        return pd.Series(values, dtype="float64")
    if all(isinstance(value, bool) for value in present):
        return pd.Series(values, dtype="boolean")
    return pd.Series([None if v is None else str(v)[:TEXT_CHARS] for v in values], dtype="str")


def _write_columns(target: Path, columns: object) -> None:
    if not isinstance(columns, list):
        return
    payload = json.dumps(columns, indent=1).encode()
    if not target.exists() or target.read_bytes() != payload:
        write_whole(target, payload)
