"""The one step that records a look: its ledger row, the table on Home, the words when it fails,
and the earlier run of the same test.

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
from alpha_terminal.engine.repeats import Repeat, find_repeat
from alpha_terminal.engine.runs_table import refresh_in_background


def not_recorded(problem: LedgerError) -> str:
    """The one sentence of a look the ledger could not take."""
    return f"Not recorded; not in the try count. The run ledger could not be written: {problem}"


def write_look(values: Mapping[str, Any]) -> tuple[int, str, Repeat]:
    """Write the row; its run number and an empty text, or 0 and the sentence to show.

    The third is the earlier run of the same test, read before the row is written. A caller prints
    it with the run number (`Repeat.counted`, or `Repeat.before` when the look is no try).

    `bars_note` in the values is what the text says of the bars. The row does not hold it, but on a
    My Data file it names that file as `data_source`: the row's market alone would read as LSE's.
    Two more only help to know a repeat: `answers` (`marks.Answers`) is what a rule or a ranking
    said, of which the row holds the marks, and `trades` are those of the stored result.
    """
    row = {"engine": ENGINE_NAME, "engine_version": ENGINE_VERSION, **values}
    if source := file_source(row.pop("bars_note", "")):
        row["data_source"] = source
    answers, trades = row.pop("answers", None), row.pop("trades", ())
    if answers is not None:
        row["marks"] = answers.marks(row["bars_to"])
    try:
        repeat = find_repeat(read_rows(), row, answers, trades)
    except LedgerError:
        repeat = Repeat()  # the write that follows fails the same way and says what is wrong
    try:
        index = append_row(row)["run_index"]
    except LedgerError as error:
        return 0, not_recorded(error), repeat
    refresh_in_background()
    return index, "", repeat
