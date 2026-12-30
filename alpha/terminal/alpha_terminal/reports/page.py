"""The page of one idea: a compact view first, then a deep view with every run.

Why it is built this way: the owner reads the project through the screen, so the top of the page
answers "what was tested and what did the engine measure" in a few sentences, and the rest holds
every number for the owner who wants to look closer. The page is a reading and states no verdict.
It is built whole from the ledger on each write, so the same rows always give the same blocks;
that is what lets the writer skip a page whose content would not change. The deep view and the
readings stand in columns of their own, because the wheel zooms in a Notebook and does not scroll:
a long page cannot be read there. The page of an idea the owner saved has the same parts, but it
holds the figures of the saved run, not of the newest one, and what the owner wrote on the idea's
card.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import groupby

import numpy as np

from alpha_core import DataError
from alpha_terminal.engine.checks import (
    break_even_cost,
    concentration,
    sharpe_kit,
    trade_streaks,
)
from alpha_terminal.engine.clean import figures_contracts
from alpha_terminal.engine.held import held_trades
from alpha_terminal.engine.kinds import kind_words, market_parts
from alpha_terminal.engine.ledger import main_sharpe
from alpha_terminal.engine.lookahead import UNCHECKED, suspected_cuts
from alpha_terminal.engine.recorded import RERUN_KINDS
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.notebook import Line, ink_line, layout
from alpha_terminal.reports.beside import comparison_table, random_line
from alpha_terminal.reports.ideas import ACTIVE, STATUS_WORDS
from alpha_terminal.reports.more_numbers import table_of
from alpha_terminal.reports.words import (
    CHECKS_MISSING,
    CONFIRMATION_LINE,
    SAVED_RUN,
    SPLIT_NOTE,
    break_even_line,
    concentration_line,
    day,
    error_line,
    footer_line,
    format_value,
    headline_lines,
    kit_lines,
    left_out_line,
    plain_reading,
    reading_rows,
    run_line,
    split_notes,
    split_table,
    streaks_line,
    text_table,
)
from alpha_terminal.return_source import page_parts

MAX_TABLE_RUNS = 50
NO_FINISHED_RUN = "No run of this idea finished without an error."
NO_EQUITY_LINE = (
    "No equity line: this run was recorded before results were stored, or its stored result is "
    "damaged."
)
# A walk-forward's stored result is one variant's, not its out-of-sample series.
HINDSIGHT = " (best variant over all bars, chosen with hindsight)"
LINE_HEIGHT = 120
COLUMN_GAP = 60
ASK_LINE = "Ask the assistant: explain <any line of this page>."
IDEA_HEAD = "The idea"  # the lines under it are the owner's own words
RUN_HEADER = [
    "Run",
    "Kind",
    "Market",
    "Bars",
    "Sharpe",
    "Deflated",
    "Trials",
    "Costs",
    "Bad data",
    "Look-ahead",
]


def _finished(row: Mapping) -> bool:
    return error_line(row) is None


def _market(row: Mapping) -> str:
    return " ".join(part for part in market_parts(row) if part)


def _cell(readings: Mapping, key: str) -> str:
    value = readings.get(key)
    return "" if value is None else format_value(key, value)


def _lookahead_cell(readings: Mapping) -> str:
    # Only the engine's own kinds of run have a page, and they always count their checks.
    cuts = suspected_cuts(readings, without_count=UNCHECKED)
    if cuts is None:
        return ""
    if cuts < 1 and readings.get("alphaBestPriceFlag"):
        return "suspected"
    return "not checked" if cuts == UNCHECKED else format_value("alphaLookaheadFlags", cuts)


def _bad_data_cell(readings: Mapping) -> str:
    counts = {"jump": readings.get("alphaDataJumps"), "gap": readings.get("alphaDataGaps")}
    if None in counts.values():
        return "not checked"
    return ", ".join(f"{n} {word}{'' if n == 1 else 's'}" for word, n in counts.items() if n)


def _run_cells(row: Mapping) -> list[str]:
    readings, costs = row.get("readings") or {}, row.get("costs") or {}
    failed = not _finished(row)
    sharpe = main_sharpe(row)[0]
    if costs.get("on") is None:
        paid = ""
    else:
        paid = f"{costs['pct']:.2f}%" if costs["on"] and costs.get("pct") is not None else "off"
    bars = f"{day(row.get('bars_from'))}..{day(row.get('bars_to'))}" if row.get("bars_to") else ""
    return [
        str(row.get("run_index", "")),
        kind_words(row.get("kind")),
        _market(row),
        bars,
        "error" if failed else ("" if sharpe is None else f"{sharpe:.2f}"),
        _cell(readings, "alphaDeflatedSharpe"),
        _cell(readings, "alphaTrialCount"),
        paid,
        _bad_data_cell(readings),
        "" if failed else _lookahead_cell(readings),
    ]


def _whose(row: Mapping) -> str:
    """Which series the stored result of a row holds, when it is not the row's own Sharpe's."""
    return HINDSIGHT if row.get("kind") == "walkforward" else ""


def _measured(row: Mapping, lead: str = "Last run") -> list[Line]:
    """The sentences and the small tables of the one run the page is about."""
    lines = [Line(text) for text in headline_lines(row, lead)]
    table = split_table(row)
    if table is not None:
        lines += [Line(SPLIT_NOTE), Line(table, mono=True)]
    beside, spread = comparison_table(row), random_line(row)
    if beside is not None:
        lines.append(Line(beside, mono=True))
    if spread is not None:
        lines.append(Line(spread))
    return lines


def _equity(newest: Mapping, first_id: int, y: int) -> tuple[list[dict], int, int]:
    """The equity line of the shown run, drawn from its stored result; blocks, next y, next id."""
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
        [Line(f"{after}{_whose(newest)}, from {drawn[0]:,.0f} at the start:")],
        y=y,
        first_id=first_id,
    )
    line["y"] = y
    return [*blocks, line], y + LINE_HEIGHT + 16, first_id + 1


def _break_even(newest: Mapping) -> float | None:
    """From the row's net profit and its costs; a row that lacks one of the three has none."""
    costs = newest.get("costs") or {}
    net = (newest.get("readings") or {}).get("netProfit")
    total, pct = costs.get("total"), costs.get("pct")
    if net is None or total is None or pct is None:
        return None
    return break_even_cost(net, total, pct)


def _together(sentences: Iterable[str]) -> list[Line]:
    """The sentences as one block, one a line: a block for each makes the page too long to read."""
    text = "\n".join(sentences)
    return [Line(text)] if text else []


def _checks(newest: Mapping) -> list[Line]:
    """The deep view's checks, computed from the stored result of the shown run."""
    lines = [Line(f"Checks{_whose(newest)}", 18, bold=True)]
    try:
        result = load_result(newest.get("result_sha256") or "")
    except RunStoreError:
        return [*lines, Line(CHECKS_MISSING)]
    returns = np.asarray(result.get("returns") or [], dtype=float)
    closed = [t for t in result.get("trades") or [] if t.get("pnl") is not None]
    side_rate = ((newest.get("costs") or {}).get("pct") or 0.0) / 100
    # A result can hold returns alone, without trades and a capital.
    held, empty = held_trades({**result, "trades": closed}, side_rate) if closed else ([], 0)
    pnls = [trade["pnl"] for trade in held]
    per_year = result.get("bars_per_year") or newest.get("bars_per_year") or 0.0
    try:
        kit = sharpe_kit(returns, per_year)
    except DataError:
        kit = None
    try:
        streaks = trade_streaks(pnls)
    except DataError:
        streaks = None
    sentences = [
        *kit_lines(kit, newest.get("bar_count") or len(returns) + 1),
        streaks_line(streaks),
        concentration_line(concentration(pnls), newest.get("readings") or {}),
        *([left_out_line(empty)] if empty else []),
        break_even_line(_break_even(newest)),
    ]
    return lines + _together(sentences)


def _more(newest: Mapping) -> list[Line]:
    """The extra numbers of the shown run, as `more_numbers` prints them."""
    found = table_of(newest)
    table = [Line(found.table, mono=True)] if found.table else []
    head = Line("More numbers", 18, bold=True)
    return [head, *table, *_together(found.remarks)]


def _source(newest: Mapping) -> list[Line]:
    """Where the return of the shown run comes from, from its stored result and bars alone."""
    lines = [Line(f"Where the return comes from{_whose(newest)}", 18, bold=True)]
    for title, said in page_parts(newest):
        lines += [Line(title, bold=True)] if title else []
        # Only a table has line breaks of its own.
        for is_table, group in groupby(said, key=lambda text: "\n" in text):
            texts = list(group)
            lines += [Line(text, mono=True) for text in texts] if is_table else _together(texts)
    return lines


def idea_lines(stated: Sequence[str]) -> list[Line]:
    """The block "The idea" with the lines of the idea's card; nothing without a card."""
    if not stated:
        return []
    return [Line(IDEA_HEAD, 18, bold=True), Line("\n".join(stated))]


def _runs_table(shown: Sequence[Mapping], reasons: Mapping[int, str]) -> str:
    """One line a run; the owner's reason stands beside it when a shown run has one."""
    table = [RUN_HEADER, *(_run_cells(row) for row in shown)]
    if any(row.get("run_index") in reasons for row in shown):
        beside = ["Reason", *(reasons.get(row.get("run_index"), "") for row in shown)]
        table = [[*cells, reason] for cells, reason in zip(table, beside, strict=True)]
    return text_table(table)


def _contracts(shown: Sequence[Mapping], newest: Mapping | None) -> list[Line]:
    """The sentence for a run on a future, unless the notes of the newest run have it already."""
    said = figures_contracts([*shown, *([] if newest is None else [newest])])
    notes = ((newest or {}).get("readings") or {}).get("alphaNotes")
    return [Line(said)] if said and said not in split_notes(notes) else []


def _deep(
    rows: Sequence[Mapping], newest: Mapping | None, reasons: Mapping[int, str]
) -> list[Line]:
    shown = list(reversed(rows))[:MAX_TABLE_RUNS]
    lines = [
        Line("Deep view", 22, bold=True),
        Line("Every run", 18, bold=True),
        Line(_runs_table(shown, reasons), mono=True),
        *_contracts(shown, newest),
    ]
    if newest is not None:
        lines += _checks(newest)
        lines += _more(newest)
        lines += _source(newest)
    return lines


def _all_readings(newest: Mapping) -> list[Line]:
    readings = newest.get("readings") or {}
    lines = [Line(f"All readings of run {newest.get('run_index')}", 18, bold=True)]
    if rows := reading_rows(readings):
        # A size smaller than the page: it is the longest block, and a long page cannot be read.
        lines.append(Line(text_table(rows), 15, mono=True))
    if notes := "\n".join(split_notes(readings.get("alphaNotes"))):
        lines.append(Line(f"Notes: {notes}"))
    return lines


def _beside(blocks: list[dict], lines: Sequence[Line]) -> list[dict]:
    """The lines as a new column, to the right of every block so far."""
    x = max(block["x"] + block["w"] for block in blocks) + COLUMN_GAP
    return layout(lines, x=x, first_id=len(blocks) + 1)[0]


def _document(
    head: list[Line],
    after: list[Line],
    rows: Sequence[Mapping],
    shown: Mapping | None,
    last: str,
    reasons: Mapping[int, str],
) -> list[dict]:
    """The whole page. `shown` is the run whose figures it holds, or None when there are none."""
    blocks, y = layout([*head, Line(CONFIRMATION_LINE)])
    if shown is not None:
        drawn, y, _ = _equity(shown, len(blocks) + 1, y)
        blocks += drawn
        if shown.get("kind") in RERUN_KINDS and shown.get("result_sha256"):
            ask = f'For pictures, ask: "Show me when run {shown["run_index"]} made its money."'
            after = [Line(ask), *after]
        after = [*(Line(text) for text in plain_reading(shown)), *after]
    said, y = layout(after, y=y, first_id=len(blocks) + 1)
    blocks += said
    blocks += _beside(blocks, _deep(rows, shown, reasons))
    if shown is not None:
        blocks += _beside(blocks, _all_readings(shown))
    # They end the first column, and stay the last blocks of the page.
    return blocks + layout([Line(ASK_LINE), Line(last)], y=y, first_id=len(blocks) + 1)[0]


def _errors(rows: Sequence[Mapping]) -> str:
    return f"{len(rows)} ({sum(not _finished(row) for row in rows)} with an error)"


def idea_document(idea: str, rows: Sequence[Mapping]) -> list[dict]:
    finished = [row for row in rows if _finished(row)]
    newest = finished[-1] if finished else None
    head = [Line(idea, 28, bold=True), Line(f"Status: {STATUS_WORDS[ACTIVE]}.")]
    head += [Line(NO_FINISHED_RUN)] if newest is None else _measured(newest)
    markets = ", ".join(dict.fromkeys(_market(row) for row in rows))
    after = [Line(f"Runs of this idea: {_errors(rows)}. Markets: {markets}.")]
    return _document(head, after, rows, newest, footer_line(newest or rows[-1]), {})


def saved_document(
    name: str,
    saved: Mapping,
    rows: Sequence[Mapping],
    remarks: Sequence[str],
    stated: Sequence[str],
    reasons: Mapping[int, str],
) -> list[dict]:
    """The page of an idea the owner saved: the figures of the `saved` run, whatever ran later.

    `rows` are the runs of its script on its market; `remarks` are sentences about the saving.
    `stated` are the lines of the idea's card, and `reasons` say why a run was made.
    """
    failure = error_line(saved)
    head = [Line(name, 28, bold=True), *idea_lines(stated)]
    if failure is None:
        head += _measured(saved, SAVED_RUN)
    else:
        head += [Line(run_line(saved, SAVED_RUN)), Line(failure)]
    after = [Line(text) for text in remarks]
    after.append(Line(f"Runs of this script on this market: {_errors(rows)}."))
    shown = None if failure else saved
    return _document(head, after, rows, shown, footer_line(saved), reasons)
