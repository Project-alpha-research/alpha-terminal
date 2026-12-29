"""The one step that records a look: its ledger row, the table on Home, the words when it fails.

Why it is built this way: a call that wrote its row by itself could forget the table on Home, and
three did. Each kind of look still builds its own row, because each has its own fields; only what
is the same for all of them is here. A ledger that cannot be written never withholds a result, so
the answer is a sentence to show and not an error.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION
from alpha_terminal.engine.clean import file_source
from alpha_terminal.engine.ledger import LedgerError, append_row, read_rows
from alpha_terminal.engine.runs_table import refresh_in_background
from alpha_terminal.engine.trials import is_repeat


def not_recorded(problem: LedgerError) -> str:
    """The one sentence of a look the ledger could not take."""
    return f"Not recorded; not in the try count. The run ledger could not be written: {problem}"


def made_before(market: str, look_key: str | None) -> bool:
    """Whether the same look is recorded already; ask before its own row is written.

    A ledger that cannot be read is answered with no: the write that follows says what is wrong.
    """
    try:
        return is_repeat(read_rows(), market, look_key)
    except LedgerError:
        return False


def write_look(values: Mapping[str, Any]) -> tuple[int, str]:
    """Write the row; its run number and an empty text, or 0 and the sentence to show.

    `bars_note` in the values is what the text says of the bars. The row does not hold it, but on a
    My Data file it names that file as `data_source`: the row's market alone would read as LSE's.
    """
    row = {"engine": ENGINE_NAME, "engine_version": ENGINE_VERSION, **values}
    if source := file_source(row.pop("bars_note", "")):
        row["data_source"] = source
    try:
        index = append_row(row)["run_index"]
    except LedgerError as error:
        return 0, not_recorded(error)
    refresh_in_background()
    return index, ""
