"""The page of a saved Setup Lab idea, built from its ledger row.

Why it is built this way: a Setup Lab run is no strategy with trades, so it has no equity line and
none of the engine's readings; its page shows what the run printed, as tables. Its figures are drawn
from the row alone, so it needs no rerun and cannot differ from the recorded look.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.page import idea_lines
from alpha_terminal.reports.words import SAVED_RUN, SPLIT_NOTE, error_line, run_line, text_table
from alpha_terminal.setup_lab.report import (
    costs_line,
    market_line,
    matches_line,
    percent,
    random_dates_line,
)

NO_TABLE = "This run was recorded without its table and its notes. Run it again to see its table."


def _range(row: Mapping) -> str:
    return "none" if row["range"] is None else " to ".join(percent(end) for end in row["range"])


def _gains(row: Mapping) -> str:
    return "none" if row["share_gain"] is None else f"{row['share_gain']:.0%}"


def _part(part: Mapping) -> str:
    return f"{percent(part['mean'])} (n={part['n']})"


def _tables(horizons: Mapping[str, Mapping]) -> list[Line]:
    # The ledger sorts its keys as text (1, 10, 20, 3, 5).
    rows = sorted(horizons.items(), key=lambda item: int(item[0]))
    returns = [
        ["Bars held", "Matches", "Mean", "Median", "Random dates", "Difference", "95% range"]
        + ["Gains"],
        *(
            [h, str(r["n"]), percent(r["mean"]), percent(r["median"]), percent(r["random_mean"])]
            + [percent(r["diff"]), _range(r), _gains(r)]
            for h, r in rows
        ),
    ]
    split = [
        ["Split reading", "Earlier part", "Recent part"],
        *([f"{h} bars", _part(r["earlier"]), _part(r["recent"])] for h, r in rows),
    ]
    return [
        Line(text_table(returns), mono=True),
        Line(SPLIT_NOTE),
        Line(text_table(split), mono=True),
    ]


def results_lines(row: Mapping) -> list[Line]:
    """What a Setup Lab run printed: its notes, its matches and its tables."""
    readings = row.get("readings") or {}
    if "horizons" not in readings:
        return [Line(NO_TABLE)]
    # A sorted list keeps the printed order inside each half.
    notes = sorted(readings["notes"], key=lambda note: not note.startswith("Look-ahead"))
    return [
        *(Line(note) for note in notes),
        Line(matches_line(readings["match_days"], readings["matches"])),
        *_tables(readings["horizons"]),
        Line(random_dates_line(row["options"]["seed"])),
    ]


def setup_document(
    name: str, row: Mapping, code: str, remarks: Sequence[str], stated: Sequence[str]
) -> list[dict]:
    """`code` is the rule text the owner's idea was saved with; `remarks` are about the saving, and
    `stated` are the lines of the idea's card."""
    costs, failure = row["costs"], error_line(row)
    lines = [
        Line(name, 28, bold=True),
        *idea_lines(stated),
        Line(run_line(row, SAVED_RUN)),
        Line(market_line(row)),
        Line(costs_line(costs["pct"], costs["from"])),
        *(results_lines(row) if failure is None else [Line(failure)]),
        *(Line(text) for text in remarks),
        Line("Rule", 18, bold=True),
        Line(code.strip("\n"), mono=True),
    ]
    return layout(lines)[0]
