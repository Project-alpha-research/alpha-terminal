"""One Notebook page for each market with research: "Research: GLD" in the folder "ALPHA research".

Why it is built this way: what a new chat is told about a market (`ideas/know.py`) must also stand
on the screen, and the two must not differ, so the page is drawn from the same parts, with nothing
left out, and with every run below them. The daily scan writes the pages from what is on disk. The
text holds no clock time and no count that grows by itself, so the same records give the same page
and nothing is sent. A page the owner changed is kept and a new one is made (`reports/write.py`).
Whatever goes wrong here is one note of the scan: the pages are a view, and the records stay.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import httpx

from alpha_terminal.engine.clean import figures_contracts
from alpha_terminal.engine.ledger import main_sharpe
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.ideas.know_parts import (
    Part,
    Research,
    failed,
    market_parts_of,
    read_research,
    symbol_of,
)
from alpha_terminal.ideas.memory_records import is_market
from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.words import kind_words
from alpha_terminal.reports.write import ReportError, write_changed_page
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import table

RESEARCH_FOLDER = "ALPHA research"
MAX_RUNS = 100
WRAP = 90  # characters; the height of a block follows its line breaks
HEADER = ["Run", "Day", "Kind", "Sharpe", "Commission", "Tries"]
# The last four are what a record of an unusual shape raises: no page is worth the scan.
PAGE_ERRORS = (
    ReportError,
    TerminalApiError,
    httpx.HTTPError,
    OSError,
    AttributeError,
    KeyError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True)
class MarketPages:
    """What was done: the pages that stand in the Notebook, and a sentence for each problem."""

    names: tuple[str, ...]
    notes: tuple[str, ...]

    def __str__(self) -> str:
        where = f"Open Workspace, Notebook, {', '.join(self.names)}."
        none = "" if self.notes else "No market has a run yet, so there is no research page."
        return "\n".join(line for line in (where if self.names else none, *self.notes) if line)


def _run_cells(row: Mapping) -> list[str]:
    sharpe, pct = main_sharpe(row)[0], (row.get("costs") or {}).get("pct")
    paid = "not on record" if pct is None else f"{pct:.2f}%" if pct > 0 else "none"
    return [
        str(row["run_index"]),
        str(row.get("recorded_at"))[:10],
        kind_words(row.get("kind")),
        "error" if failed(row) else "" if sharpe is None else f"{sharpe:.2f}",
        paid,
        str(row.get("variants") or 0),
    ]


def _part_lines(part: Part) -> list[Line]:
    items = [textwrap.fill(" ".join(item), WRAP, subsequent_indent="  ") for item in part.items]
    text = "\n".join([*items, *part.remarks]) or "None on record."
    return [Line(part.heading, 18, bold=True), Line(text)]


def market_document(symbol: str, parts: Sequence[Part], rows: Sequence[Mapping]) -> list[dict]:
    """The blocks of one page. `rows` are the ledger rows of the market, oldest first."""
    shown = list(reversed(rows))[:MAX_RUNS]
    left = len(rows) - len(shown)
    lines = [
        Line(f"Research: {symbol}", 28, bold=True),
        *(line for part in parts for line in _part_lines(part)),
        Line("Every run", 18, bold=True),
        Line(table([HEADER, *(_run_cells(row) for row in shown)]), mono=True),
    ]
    if left:
        lines.append(Line(f"{left} older run{' is' if left == 1 else 's are'} not shown."))
    lines += [
        Line(
            "Tries are those of each run. "
            "The same test made again is no new try in the count above."
        ),
        Line("Sharpe is a year's, after the commission a side in the next column."),
        Line(SURVIVORS),
    ]
    # The parts can show a run that is too old for the table.
    told = [figures_contracts(shown), *(said for part in parts for said in part.contracts)]
    if contracts := next(filter(None, told), ""):
        lines.append(Line(contracts))
    return layout(lines)[0]


def _by_market(research: Research) -> dict[str, list[dict]]:
    """The ledger rows of each market, the market of the newest run first."""
    found: dict[str, list[dict]] = {}
    for row in research.rows:
        found.setdefault(symbol_of(row), []).append(row)
    newest_first = sorted(found.items(), key=lambda pair: -pair[1][-1]["run_index"])
    return {symbol: rows for symbol, rows in newest_first if is_market(symbol)}


def _write(api: TerminalApi, symbol: str, rows: list[dict], research: Research) -> str:
    blocks = market_document(symbol, market_parts_of([symbol], research=research), rows)
    key, name = f"market-{symbol}", f"Research: {symbol}"
    return str(write_changed_page(api, key, name, blocks, RESEARCH_FOLDER).name)


def write_market_pages(api: TerminalApi) -> MarketPages:
    """Write the page of each market with a ledger row; what fails is a note and never an error."""
    try:
        research = read_research(count_new_bars=False)
        markets = _by_market(research)
    except PAGE_ERRORS as error:
        return MarketPages((), (f"Research pages: not written. {error or type(error).__name__}",))
    names: list[str] = []
    first = ""
    for symbol, rows in markets.items():
        try:
            names.append(_write(api, symbol, rows, research))
        except PAGE_ERRORS as error:
            first = first or f"{symbol}: {error or type(error).__name__}"
            if isinstance(error, TerminalApiError) and error.status is None:
                break  # the terminal is gone; the next page would fail the same way
    notes = [f"Research pages: {problem}" for problem in research.problems]
    if first:
        notes.append(f"Research pages: {len(names)} of {len(markets)} written. {first}")
    return MarketPages(tuple(names), tuple(notes))
