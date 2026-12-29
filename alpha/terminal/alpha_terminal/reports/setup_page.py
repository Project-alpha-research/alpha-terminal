"""The page of a saved Setup Lab idea, built from its ledger row.

Why it is built this way: a Setup Lab run is no strategy with trades, so it has no equity line and
none of the engine's readings; its page shows what the run printed, as tables and in plain words.
Its figures are drawn from the row alone, so it needs no rerun and cannot differ from the recorded
look.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.page import idea_lines
from alpha_terminal.reports.words import SAVED_RUN, error_line, run_line
from alpha_terminal.setup_lab.controls import EVENTS
from alpha_terminal.setup_lab.page_lines import plain_note, setup_tables
from alpha_terminal.setup_lab.report import (
    costs_line,
    market_line,
    matches_line,
    random_dates_line,
)

RULE_HEAD = "Rule"  # the lines under it are the owner's own code
NO_TABLE = "This run was recorded without its table and its notes. Run it again to see its table."


def results_lines(row: Mapping) -> list[Line]:
    """What a Setup Lab run printed: its notes, its matches and its tables."""
    readings = row.get("readings") or {}
    if "horizons" not in readings:
        return [Line(NO_TABLE)]
    # A run from before the second way to count joined its matches.
    way, runs = readings.get("counted", EVENTS), readings.get("match_runs", 0)
    # A sorted list keeps the printed order inside each half.
    notes = sorted(readings["notes"], key=lambda note: not note.startswith("Look-ahead"))
    return [
        *(Line(plain_note(note)) for note in notes),
        Line(matches_line(readings["match_days"], readings["matches"], way, runs)),
        *setup_tables(readings["horizons"]),
        Line(random_dates_line(row["options"]["seed"], way=way)),
    ]


def figure_lines(row: Mapping) -> list[Line]:
    """All that the page takes from the row: the market, the costs and the results."""
    costs, failure = row["costs"], error_line(row)
    return [
        Line(market_line(row)),
        Line(costs_line(costs["pct"], costs["from"])),
        *(results_lines(row) if failure is None else [Line(failure)]),
    ]


def setup_document(
    name: str, row: Mapping, code: str, remarks: Sequence[str], stated: Sequence[str]
) -> list[dict]:
    """`code` is the rule text the owner's idea was saved with; `remarks` are about the saving, and
    `stated` are the lines of the idea's card."""
    lines = [
        Line(name, 28, bold=True),
        *idea_lines(stated),
        Line(run_line(row, SAVED_RUN)),
        *figure_lines(row),
        *(Line(text) for text in remarks),
        Line(RULE_HEAD, 18, bold=True),
        Line(code.strip("\n"), mono=True),
    ]
    return layout(lines)[0]
