"""The ledger rows of the calls that rank a panel: read, shaped and written in one place.

Why it is built this way: a panel test, a rank account and the question what a new ranking adds
each write a row of their own kind, but the fields must be the same, or the tries on one group of
markets could not be counted together. A ledger that cannot be used never withholds a result.
"""

from __future__ import annotations

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.looks import write_look
from alpha_terminal.engine.repeats import Repeat


def ledger_rows() -> list[dict]:
    try:
        return read_rows()
    except LedgerError:
        # The write that follows fails the same way and says so.
        return []


def error_row(kind: str, call: dict, options: dict, paid: dict) -> dict:
    """The row of a call that ended with an error; a result row replaces what it found.

    `call` holds the hashes, the market and the `panel_facts`; `paid` is the row's `costs`. Once a
    ranking has run, `call` also holds its `answers`, for the marks of the row.
    """
    return {
        "source": "panel",
        "kind": kind,
        "script_hash": call["script_hash"],
        "look_key": call["look_key"],
        "pin": None,
        "symbol": "",
        "timeframe": "1d",
        "market": call["market"],
        "bars_from": call["bars_from"],
        "bars_to": call["bars_to"],
        "bar_count": call["days"],
        "bars_per_year": call["bars_per_year"],
        "data": [],
        "options": options,
        "costs": paid,
        "family": None,
        "variants": 0,
        "variant_sharpes": [],
        "readings": {},
        "labels": ["error"],
        "error": None,
        "answers": call.get("answers"),
    }


def record_result(row: dict, notes: list[str]) -> tuple[int, Repeat]:
    """Write the row; its number and the earlier run of the same test.

    The number is 0, with a loud first note, when the row cannot be written.
    """
    run_id, problem, repeat = write_look(row)
    if problem:
        notes.insert(0, problem)
    return run_id, repeat
