"""The run ledger: one JSON line for every outside call of the engine.

It is an append-only file read whole under a lock, because a count of tries is only worth having if
every try is in it exactly once and in order. Each line carries its own number, so a line cut short,
unreadable, from another schema, or out of order, or a line removed from the middle, shows as damage
at the next write and no later run is numbered on top of it. The check does not see a changed value
inside a well-formed line, or rows removed from the end: the file is a record, not a seal. A
damaged or locked ledger never withholds a result: the caller (the runner) returns the result with
a loud note and no number, and the ledger itself only raises `LedgerError` with a sentence the user
can act on.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alpha_terminal.files import locked
from alpha_terminal.paths import state_dir

SCHEMA = "AlphaRunV1"


class LedgerError(RuntimeError):
    """The ledger cannot be read or written; the message says what to do."""


def ledger_path() -> Path:
    return state_dir() / "ledger" / "runs.jsonl"


def market_key(symbol: str, timeframe: str) -> str:
    """The key the tries are counted by.

    SPY_LONG is SPY with older bars, so a look at either is a look at one market.
    """
    return f"{symbol.upper().removesuffix('_LONG')}|{timeframe}"


def _unusable(path: Path, error: OSError) -> LedgerError:
    return LedgerError(
        f"The run ledger {path} cannot be used: {error}. No run is recorded until it can."
    )


def _damaged(path: Path, line: int, reason: str) -> LedgerError:
    return LedgerError(
        f"The run ledger {path} is damaged at line {line}: {reason}. "
        "No run is recorded until it is repaired. Keep this file: a new one would number runs "
        "from 1 again. The daily backups hold older copies."
    )


def _history(path: Path) -> list[dict]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    rows = []
    for number, line in enumerate(raw.splitlines(keepends=True), start=1):
        if not line.endswith(b"\n"):
            raise _damaged(path, number, "the line does not end with a newline")
        try:
            row = json.loads(line)
        except ValueError:
            raise _damaged(path, number, "the line is not JSON") from None
        if not isinstance(row, dict):
            raise _damaged(path, number, "the line is not a JSON object")
        if row.get("schema") != SCHEMA:
            raise _damaged(path, number, f"the schema is not {SCHEMA}")
        if row.get("run_index") != number:
            raise _damaged(path, number, f"run_index is not {number}")
        rows.append(row)
    return rows


def _plain(value: Any) -> Any:
    """JSON-safe copy: numpy numbers become Python numbers, a non-finite float becomes null, any
    other kind of value becomes its text."""
    if hasattr(value, "item") and not isinstance(value, (list, tuple, dict)):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, str | int):
        return value
    # An option their engine accepts but JSON cannot hold (a date, a Timestamp): its text, so the
    # row is written and the result is not lost.
    return str(value)


def _append(path: Path, line: bytes) -> None:
    """Add the line whole or not at all: a part of a line would stop every later record."""
    size = path.stat().st_size if path.exists() else 0
    try:
        with path.open("ab") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        # After the close, because the close tries once more to write the rest of the line.
        with contextlib.suppress(OSError):  # the first error is the one to tell
            os.truncate(path, size)
        raise


def append_row(values: Mapping[str, Any]) -> dict:
    path = ledger_path()
    try:
        with locked(path, LedgerError):
            index = len(_history(path)) + 1
            row = {
                **_plain(values),
                "schema": SCHEMA,
                "run_index": index,
                "recorded_at": datetime.now(UTC).isoformat(),
            }
            line = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            _append(path, line.encode())
            return row
    except OSError as error:
        raise _unusable(path, error) from None


def read_rows() -> list[dict]:
    path = ledger_path()
    try:
        if not path.parent.exists():
            return []
        with locked(path, LedgerError):
            return _history(path)
    except OSError as error:
        raise _unusable(path, error) from None
