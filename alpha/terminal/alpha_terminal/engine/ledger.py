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

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alpha_terminal.files import append_whole, locked
from alpha_terminal.paths import state_dir

SCHEMA = "AlphaRunV1"
LESS_ALL_MARKETS = "Sharpe less all markets"


class LedgerError(RuntimeError):
    """The ledger cannot be read or written; the message says what to do."""


def ledger_path() -> Path:
    return state_dir() / "ledger" / "runs.jsonl"


def market_key(symbol: str, timeframe: str) -> str:
    """The key the tries are counted by.

    SPY_LONG is SPY with older bars, so a look at either is a look at one market.
    """
    return f"{symbol.upper().removesuffix('_LONG')}|{timeframe}"


def tested_on(row: Mapping) -> tuple[str, str]:
    """The symbol and the timeframe of the bars a run was tested on, as the call gave them.

    `row` is a ledger row, or a call with the same three keys. The name in the call is always the
    name of the bars, so the script's `# run:` line (`pin`) speaks only where the call gave none.
    """
    pin = row.get("pin") or {}
    return (
        row.get("symbol") or pin.get("symbol") or "",
        row.get("timeframe") or pin.get("timeframe") or "",
    )


def main_sharpe(row: Mapping) -> tuple[float | None, str]:
    """The one Sharpe that speaks for a row, and its name; None when the row has none.

    A ranking is read less all markets, also when that is not known: the top third's own Sharpe,
    which its row keeps as `sharpeRatio`, is high in any rising market.
    """
    readings = row.get("readings") or {}
    if "alphaPanelSpreadSharpe" in readings:
        return readings["alphaPanelSpreadSharpe"], LESS_ALL_MARKETS
    if readings.get("sharpeRatio") is None and readings.get("alphaOosSharpe") is not None:
        return readings["alphaOosSharpe"], "Out-of-sample Sharpe"
    return readings.get("sharpeRatio"), "Sharpe"


def _with_true_market(row: dict) -> dict:
    """The row with the market of its call: older rows can hold that of the script's line.

    A stored symbol that differs in capitals alone stays: a published series keeps its spelling. The
    timeframe is always that of the call, because the tries are counted by the exact key.
    """
    if not (row.get("symbol") and row.get("timeframe")):
        return row
    market = market_key(row["symbol"], row["timeframe"])
    stored = str(row.get("market")).partition("|")[0]
    if f"{stored.upper()}|{row['timeframe']}" == market:
        market = f"{stored}|{row['timeframe']}"
    return {**row, "market": market}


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
            append_whole(path, line.encode())
            return row
    except OSError as error:
        raise _unusable(path, error) from None


def read_rows() -> list[dict]:
    """Every row, with its true market; the file itself is never rewritten."""
    path = ledger_path()
    try:
        if not path.parent.exists():
            return []
        with locked(path, LedgerError):
            return [_with_true_market(row) for row in _history(path)]
    except OSError as error:
        raise _unusable(path, error) from None
