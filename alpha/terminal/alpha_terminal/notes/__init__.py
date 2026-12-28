"""Dated notes that cannot be edited: calls, signals taken or skipped, and expected events.

A view that is written down after the fact is worth nothing, so each note is one line of an
append-only journal (`alpha_terminal/journal.py`) in `notes/journal.jsonl`, with the time taken from
the clock. No function edits or deletes a line: a second note on the same thing is a new line, and
what happened later is a line of its own.

A call counts from the open of the first daily bar whose UTC day begins after the note, because the
owner has already seen the last price. It ends at the close of its last bar, the first one included,
as Setup Lab counts its horizons. The days are read off a calendar of weekdays; the bars settle a
holiday later.

A note is a note: nothing is tested, so no ledger row is written, and nothing here imports code
that could send an order. The notes are private: the journal stays in the state folder, and the
daily brief copies open news, calls that end and news whose day has come into the owner's own
Notebook page.

The daily scan keeps the releases it shows in the same file, as lines of the type `release`, so that
the consensus people had stays; `notes()` counts them and does not list them.

A plan for a trade (`own_trades/plan.py`) is a line of the type `plan` in the same file; `notes()`
lists it as one short line.

`market.py` knows a market's class and its days, `write.py` adds a line, `show.py` prints them, and
`score.py` lets the daily scan end the calls and signals and says how good the calls were.

Example prompt: "Log my call: gold up in a month, 65%."

    from alpha_terminal.notes import my_call
    print(my_call("GLD higher in a month", chance=65))
"""

from __future__ import annotations

from alpha_terminal.notes.score import my_score
from alpha_terminal.notes.show import notes
from alpha_terminal.notes.write import catalyst, my_call, skip, took, what_happened

__all__ = ["catalyst", "my_call", "my_score", "notes", "skip", "took", "what_happened"]
