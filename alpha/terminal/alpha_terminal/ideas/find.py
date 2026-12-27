"""Find an idea of the library or of the owner's shelf that fits, and run one by its name.

Why it is built this way: a record with a `[run]` table holds code for a tool that already exists
(Setup Lab, the panel reading or the sweep), so this module only hands the code over and returns the
tool's own text. The tool writes the ledger row; here we note which run belongs to which idea
(`tried.py`), because the ledger does not know the library. The filter is plain word matching, so
the same question always gives the same list. A past study of the owner on the same topic is said
first and refuses nothing. Both calls return text, because the assistant
prints it from `run_python`.
"""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.ideas.library import (
    DATA_NOTE,
    LibraryError,
    Record,
    Run,
    find_record,
    load_records,
)
from alpha_terminal.ideas.shelf import (
    EMPTY,
    Shelf,
    load_shelf,
    named,
    studied_lines,
    study_line,
    whole_words,
)
from alpha_terminal.ideas.tried import IdeaNotesError, Notes, last_try, note_runs, read_tried
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.research.panel_test import PanelTestError, panel_test
from alpha_terminal.setup_lab import SetupLabError, load_bars, setup_lab
from alpha_terminal.sweep import sweep
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import fit

MAX_CHARS = 2900  # the assistant reads up to 3,000 characters of a printed answer
DEFAULT_HORIZON = 5
# A record whose data list holds one of these words needs more than prices.
_NOT_PRICE = (
    "volume",
    "liquidity",
    "account",
    "forecast",
    "option",
    "holding",
    "event",
    "filing",
    "funding",
    "book",
    "yield",
    "short interest",
    "ownership",
    "shares",
    "market value",
    "industry",
    "earnings",
    "surprise",
    "other data",
)
_CLOCKS = {"holds days": "day", "holds weeks": "week", "holds months": "month"}
_MARKETS = {"crypto": ("crypto", "multi"), "stocks": ("us-equities", "multi")}
_LAST_LINE = "'Not tested' means not run with run_idea. A test written by hand is not seen here."

# --- run one ---------------------------------------------------------------------------------


def _function(run: Run, name: str):
    space: dict = {"pd": pd, "np": np}
    exec(run.code, space)
    return space[name]


def _run_setup(run: Run, symbol: str) -> tuple[str, list[int]]:
    rule = _function(run, "rule")
    horizons = {} if run.horizon is None else {"horizons": [run.horizon]}
    result = setup_lab(load_bars(symbol), rule, symbol=symbol, warmup=run.warmup, **horizons)
    return result.text, [result.data["run_id"]]


def _run_panel(record_id: str, run: Run, symbol: str | None) -> tuple[str, list[int]]:
    result = panel_test(
        _function(run, "factor"),
        name=record_id,
        horizon=run.horizon or DEFAULT_HORIZON,
        source=run.code,
    )
    unused = f"This idea ranks many markets, so {symbol} was not used.\n" if symbol else ""
    return unused + result["text"], [result["runId"]]


def _run_sweep(run: Run, symbol: str | None, seconds: float) -> tuple[str, list[int]]:
    symbols = [symbol] if symbol else (run.markets or None)
    with contextlib.redirect_stdout(io.StringIO()):  # it prints the text it also returns
        result = sweep(run.code, symbols=symbols, seconds=seconds)
    return result["text"], [row["runId"] for row in result["rows"] if row["ok"]]


def _head(record: Record, run: Run) -> str:
    source = record.source
    year = source.year if source.year is not None else "year not stated"
    return (
        f"{record.name}\nRule: {run.rule}\nWhat differs from the source: {run.differs}\n"
        f"Source: {source.authors} ({year}), {source.title}, {source.venue}, {source.url}\n\n"
    )


def run_idea(id: str, *, symbol: str | None = None, seconds: float = 540) -> str:
    """Run one idea by its id and return the tool's own text under the idea's rule and source.

    `seconds` limits a sweep, the only way to run that asks the terminal for many markets.
    """
    before = ""
    try:
        record = find_record(id)
    except LibraryError as error:
        pages = load_shelf()
        found = next((r for r in pages.ideas if r.id == id), None)
        if found is None:
            return "\n".join([str(error), *pages.trouble()])
        record = found
        before = "".join(study_line(s) + "\n" for s in pages.studies if s.id == record.study)
    return before + _run_record(record, symbol, seconds)


def _run_record(record: Record, symbol: str | None, seconds: float) -> str:
    run = record.run
    if run is None:
        return (
            "This idea has no code yet. Its page says what to build. "
            f"{DATA_NOTE} {record.can_test_today}"
        )
    symbol = symbol or None
    try:
        if run.run_with == "sweep":
            text, run_ids = _run_sweep(run, symbol, seconds)
        elif run.run_with == "panel_test":
            text, run_ids = _run_panel(record.id, run, symbol)
        elif symbol or run.markets:
            text, run_ids = _run_setup(run, symbol or run.markets[0])
        else:
            return f'This idea names no market. Name one: run_idea("{record.id}", symbol="SPY").'
    except (SetupLabError, PanelTestError, BarsStoreError, TerminalApiError) as error:
        return str(error)
    answer = _head(record, run) + text
    recorded = [n for n in run_ids if n]  # 0 is a run the ledger could not record
    if recorded:
        try:
            note_runs(record.id, recorded)
        except IdeaNotesError as error:
            answer += f"\nThis run was not noted as tried. {error}"
    return answer


# --- find some -------------------------------------------------------------------------------


def _other_data(record: Record) -> list[str]:
    """The entries of the record's data list that need more than prices."""
    return [need for need in record.data_needed if any(w in need.lower() for w in _NOT_PRICE)]


def _take(phrase: str, text: str) -> tuple[bool, str]:
    left, count = re.subn(rf"\b{phrase}\b", " ", text)
    return count > 0, left


def _matching(records: list[Record], text: str, teachers: dict[str, str]) -> list[Record]:
    left = text.lower()
    in_text = {i for i, name in teachers.items() if whole_words(name).search(left)}
    of_names = [word for i in in_text for word in _words(teachers[i].lower())]
    for i in in_text:
        left = whole_words(teachers[i]).sub(" ", left)
    price_only, left = _take("price only", left)
    if price_only:
        records = [r for r in records if not _other_data(r)]
    for phrase, clock in _CLOCKS.items():
        asked, left = _take(phrase, left)
        if asked:
            records = [r for r in records if clock in r.holding_clock.lower()]
    for phrase, markets in _MARKETS.items():
        asked, left = _take(phrase, left)
        if asked:
            records = [r for r in records if r.market in markets]
    words = _words(left)

    def fits(record: Record) -> bool:
        said = _said(record)
        if record.creator in in_text:
            return all(word in said for word in words)
        if in_text:
            # A teacher's name may also be a plain word, so an idea that says it itself stays; the
            # name of another teacher does not count ("Teacher B" is no answer to "teacher a").
            return bool(of_names) and all(word in said for word in words + of_names)
        said += "\n" + teachers.get(record.creator or "", "").lower()
        return all(word in said for word in words)

    return [r for r in records if fits(r)]


def _words(text: str) -> list[str]:
    return [word for word in re.findall(r"\w+", text) if len(word) >= 3]


def _said(record: Record) -> str:
    rule = record.run.rule if record.run else ""
    parts = (record.id, record.name, record.idea, record.mechanism_claimed, rule)
    return "\n".join(parts).lower()


def _line(record: Record, notes: Notes | None) -> str:
    needs = _other_data(record)
    cells = (
        record.id,
        record.name,
        f"holds {record.holding_clock}",
        "needs " + "; ".join(needs) if needs else "price only",
        f"code: {'yes' if record.run else 'no'}",
        last_try(notes, record.id),
    )
    return " | ".join(cells)


def _of_teacher(pages: Shelf, creator: str) -> list[Record]:
    if pages.empty:
        raise LookupError(EMPTY)
    ids = {c.id for c in named(pages.creators, creator)}
    if not ids:
        raise LookupError(
            f'No teacher on the shelf has "{creator}" in the name. '
            "Print shelf() from alpha_terminal.ideas.shelf to see every page."
        )
    return [r for r in pages.ideas if r.creator in ids]


def find_ideas(
    text: str = "",
    *,
    creator: str | None = None,
    tested: bool | None = None,
    with_code: bool | None = None,
    limit: int = 10,
    imported: bool = False,
) -> str:
    """The ideas that fit `text`, one line each: those with code first, then those not tested.

    `text` may hold "price only", "holds days", "holds weeks", "holds months", "crypto" and
    "stocks"; every other word must stand in the idea's own text or in its teacher's name. `creator`
    is the id or the name of a teacher of the shelf, or a part of either.
    """
    pages = load_shelf()
    try:
        private = _of_teacher(pages, creator) if creator else pages.ideas
    except LookupError as error:
        return "\n".join([str(error), *pages.trouble()])
    warning = ""
    notes: Notes | None
    try:
        notes = read_tried()
    except IdeaNotesError as error:
        notes = None
        warning = f"What was tested is not known, so no idea is left out for it. {error}"
    public = [] if creator else load_records("all" if imported else "checked")
    records = _matching(public + private, text, {c.id: c.name for c in pages.creators})
    if with_code is not None:
        records = [r for r in records if (r.run is not None) == with_code]
    if tested is not None and notes is not None:
        records = [r for r in records if bool(notes.get(r.id)) == tested]
    records.sort(key=lambda r: (r.run is None, bool((notes or {}).get(r.id)), r.id))

    top = [*([warning] if warning else []), *pages.trouble()]
    shown = records[: max(limit, 0)]

    def left_out(count: int) -> str:
        hidden = count + len(records) - len(shown)
        return f"Ideas that matched and are not shown: {hidden}."

    def draw(fitting: Sequence[Record]) -> list[str]:
        # The studies come first and depend on the rules of the ideas that are shown.
        studied = studied_lines(pages.studies, text, [r.run.rule for r in fitting if r.run])
        return [*studied, *top, *(_line(r, notes) for r in fitting)]

    # A text of exactly `MAX_CHARS` still fits here.
    return fit([], shown, [_LAST_LINE], left_out=left_out, limit=MAX_CHARS + 1, draw=draw)
