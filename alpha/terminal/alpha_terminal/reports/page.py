"""The page of one idea: a compact view first, then a deep view with every run.

Why it is built this way: the owner reads the project through the screen, so the top of the page
answers "what was tested and what did the engine measure" in a few sentences, and the rest holds
every number for the owner who wants to look closer. The page is a reading and states no verdict.
It is built whole from the ledger on each write, so the same rows always give the same blocks;
that is what lets the writer skip a page whose content would not change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.notebook import Line, ink_line, layout
from alpha_terminal.reports.ideas import ACTIVE, STATUS_WORDS
from alpha_terminal.reports.words import (
    CONFIRMATION_LINE,
    KIND_WORDS,
    SPLIT_NOTE,
    day,
    footer_line,
    format_value,
    headline_lines,
    market_parts,
    plain_reading,
    reading_lines,
    split_table,
    text_table,
)

MAX_TABLE_RUNS = 50
NO_FINISHED_RUN = "No run of this idea finished without an error."
NO_EQUITY_LINE = (
    "No equity line: this run was recorded before results were stored, or its stored result is "
    "damaged."
)
LINE_HEIGHT = 120
RUN_HEADER = [
    "Run",
    "Kind",
    "Market",
    "Bars",
    "Sharpe",
    "Deflated",
    "Trials",
    "Costs",
    "Look-ahead",
]


def _finished(row: Mapping) -> bool:
    return "error" not in (row.get("labels") or [])


def _market(row: Mapping) -> str:
    return " ".join(part for part in market_parts(row) if part)


def _cell(readings: Mapping, key: str) -> str:
    value = readings.get(key)
    return "" if value is None else format_value(key, value)


def _run_cells(row: Mapping) -> list[str]:
    readings, costs = row.get("readings") or {}, row.get("costs") or {}
    failed = not _finished(row)
    sharpe = readings.get("sharpeRatio", readings.get("alphaOosSharpe"))
    if costs.get("on") is None:
        paid = ""
    else:
        paid = f"{costs['pct']:.2f}%" if costs["on"] and costs.get("pct") is not None else "off"
    bars = f"{day(row.get('bars_from'))}..{day(row.get('bars_to'))}" if row.get("bars_to") else ""
    return [
        str(row.get("run_index", "")),
        KIND_WORDS.get(row.get("kind"), str(row.get("kind"))),
        _market(row),
        bars,
        "error" if failed else ("" if sharpe is None else f"{sharpe:.2f}"),
        _cell(readings, "alphaDeflatedSharpe"),
        _cell(readings, "alphaTrialCount"),
        paid,
        _cell(readings, "alphaLookaheadFlags"),
    ]


def _notes(readings: Mapping) -> str:
    notes = readings.get("alphaNotes")
    return "; ".join(str(n) for n in notes) if isinstance(notes, list) else str(notes or "")


def _compact(
    idea: str, rows: Sequence[Mapping], newest: Mapping | None
) -> tuple[list[Line], list[Line]]:
    """The lines up to the confirmation line, and the lines after it."""
    lines = [Line(idea, 28, bold=True), Line(f"Status: {STATUS_WORDS[ACTIVE]}.")]
    if newest is None:
        lines.append(Line(NO_FINISHED_RUN))
    else:
        lines += [Line(text) for text in headline_lines(newest)]
        table = split_table(newest)
        if table is not None:
            lines += [Line(SPLIT_NOTE), Line(table, mono=True)]
    lines.append(Line(CONFIRMATION_LINE))
    head, lines = lines, []
    if newest is not None:
        lines += [Line(text) for text in plain_reading(newest)]
    errors = sum(not _finished(row) for row in rows)
    markets = ", ".join(dict.fromkeys(_market(row) for row in rows))
    lines.append(
        Line(f"Runs of this idea: {len(rows)} ({errors} with an error). Markets: {markets}.")
    )
    return head, lines


def _equity(newest: Mapping, first_id: int, y: int) -> tuple[list[dict], int, int]:
    """The equity line of the newest run, drawn from its stored result; blocks, next y, next id."""
    drawn: list[float] | None = None
    if newest.get("result_sha256"):
        try:
            result = load_result(newest["result_sha256"])
            capital = float(result["capital"])
            drawn = [capital, *(capital * np.cumprod(1.0 + np.array(result["returns"]))).tolist()]
        except (RunStoreError, KeyError, TypeError, ValueError):
            drawn = None
    line = None if drawn is None else ink_line("e1", drawn, x=40, y=y, w=720, h=LINE_HEIGHT)
    if line is None:
        blocks, y = layout([Line(NO_EQUITY_LINE)], y=y, first_id=first_id)
        return blocks, y, first_id + 1
    costs = (newest.get("costs") or {}).get("on")
    after = "Equity line after costs" if costs is not False else "Equity line, not after costs"
    blocks, y = layout(
        [Line(f"{after}, from {drawn[0]:,.0f} at the start:")], y=y, first_id=first_id
    )
    line["y"] = y
    return [*blocks, line], y + LINE_HEIGHT + 16, first_id + 1


def _deep(rows: Sequence[Mapping], newest: Mapping | None) -> list[Line]:
    shown = list(reversed(rows))[:MAX_TABLE_RUNS]
    table = text_table([RUN_HEADER, *(_run_cells(row) for row in shown)])
    lines = [
        Line("Deep view", 22, bold=True),
        Line("Every run", 18, bold=True),
        Line(table, mono=True),
    ]
    if newest is not None:
        lines.append(Line(f"All readings of run {newest.get('run_index')}", 18, bold=True))
        lines += [Line(text) for text in reading_lines(newest.get("readings") or {})]
        notes = _notes(newest.get("readings") or {})
        if notes:
            lines.append(Line(f"Notes: {notes}"))
    return lines


def idea_document(idea: str, rows: Sequence[Mapping]) -> list[dict]:
    finished = [row for row in rows if _finished(row)]
    newest = finished[-1] if finished else None
    head, after = _compact(idea, rows, newest)
    blocks, y = layout(head)
    if newest is not None:
        drawn, y, _ = _equity(newest, len(blocks) + 1, y)
        blocks += drawn
    lines = [*after, *_deep(rows, newest)]
    lines.append(Line(footer_line(newest if newest is not None else rows[-1])))
    blocks += layout(lines, y=y, first_id=len(blocks) + 1)[0]
    return blocks
