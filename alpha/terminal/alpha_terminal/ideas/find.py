"""Find an idea of the library that fits, and run one by its name.

Why it is built this way: a record with a `[run]` table holds code for a tool that already exists
(Setup Lab, the panel reading or the sweep), so this module only hands the code over and returns the
tool's own text. The tool writes the ledger row; here we note which run belongs to which idea,
because the ledger does not know the library. The filter is plain word matching, so the same
question always gives the same list. Both calls return text, because the assistant prints it from
`run_python`.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import filelock
import numpy as np
import pandas as pd

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.ideas.library import LibraryError, Record, Run, find_record, load_records
from alpha_terminal.paths import state_dir
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.research.panel_test import PanelTestError, panel_test
from alpha_terminal.setup_lab import SetupLabError, load_bars, setup_lab
from alpha_terminal.sweep import sweep
from alpha_terminal.terminal_api import TerminalApiError

NOTES_FILE = "idea-runs.json"
LOCK_TIMEOUT = 30  # seconds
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

Notes = dict[str, list[dict]]


class IdeaNotesError(RuntimeError):
    """The file of tried ideas cannot be read or written; the message says what to do."""


# --- what was tried --------------------------------------------------------------------------


def _unusable(path: Path, error: object) -> IdeaNotesError:
    return IdeaNotesError(
        f"The file of tried ideas {path} cannot be used: {error}. "
        "Move the file aside to start a new one; the run ledger keeps every run."
    )


def _read_notes() -> Notes:
    path = state_dir() / NOTES_FILE
    try:
        notes = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise _unusable(path, error) from None
    if not isinstance(notes, dict):
        raise _unusable(path, "it does not hold a list of runs per idea")
    return notes


def _note_runs(record_id: str, run_ids: list[int]) -> None:
    path = state_dir() / NOTES_FILE
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(str(path) + ".lock", timeout=LOCK_TIMEOUT):
            notes = _read_notes()
            notes.setdefault(record_id, []).extend({"run": n, "day": day} for n in run_ids)
            payload = json.dumps(notes, indent=2, sort_keys=True).encode()
            _write_atomically(path.parent, path, payload)
    except filelock.Timeout:
        raise IdeaNotesError(
            f"The file of tried ideas {path} is held by another program for more than "
            f"{LOCK_TIMEOUT} seconds. Close it, then run again."
        ) from None
    except OSError as error:
        raise _unusable(path, error) from None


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
    try:
        record = find_record(id)
    except LibraryError as error:
        return str(error)
    run = record.run
    if run is None:
        return "This idea has no code yet. Its page says what to build. " + record.can_test_today
    symbol = symbol or None
    try:
        if run.run_with == "sweep":
            text, run_ids = _run_sweep(run, symbol, seconds)
        elif run.run_with == "panel_test":
            text, run_ids = _run_panel(record.id, run, symbol)
        elif symbol or run.markets:
            text, run_ids = _run_setup(run, symbol or run.markets[0])
        else:
            return f'This idea names no market. Name one: run_idea("{id}", symbol="SPY").'
    except (SetupLabError, PanelTestError, BarsStoreError, TerminalApiError) as error:
        return str(error)
    answer = _head(record, run) + text
    recorded = [n for n in run_ids if n]  # 0 is a run the ledger could not record
    if recorded:
        try:
            _note_runs(record.id, recorded)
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


def _matching(records: list[Record], text: str) -> list[Record]:
    left = text.lower()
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
    words = [word for word in re.findall(r"\w+", left) if len(word) >= 3]
    return [r for r in records if all(word in _said(r) for word in words)]


def _said(record: Record) -> str:
    rule = record.run.rule if record.run else ""
    parts = (record.id, record.name, record.idea, record.mechanism_claimed, rule)
    return "\n".join(parts).lower()


def _line(record: Record, notes: Notes | None) -> str:
    runs = (notes or {}).get(record.id)
    if notes is None:
        tried = "tested: not known"
    elif runs:
        tried = f"tested: run {runs[-1]['run']} on {runs[-1]['day']}"
    else:
        tried = "not tested"
    needs = _other_data(record)
    cells = (
        record.id,
        record.name,
        f"holds {record.holding_clock}",
        "needs " + "; ".join(needs) if needs else "price only",
        f"code: {'yes' if record.run else 'no'}",
        tried,
    )
    return " | ".join(cells)


def find_ideas(
    text: str = "",
    *,
    tested: bool | None = None,
    with_code: bool | None = None,
    limit: int = 10,
    imported: bool = False,
) -> str:
    """The ideas that fit `text`, one line each: those with code first, then those not tested.

    `text` may hold "price only", "holds days", "holds weeks", "holds months", "crypto" and
    "stocks"; every other word must stand in the idea's own text.
    """
    warning = ""
    notes: Notes | None
    try:
        notes = _read_notes()
    except IdeaNotesError as error:
        notes = None
        warning = f"What was tested is not known, so no idea is left out for it. {error}"
    records = _matching(load_records("all" if imported else "checked"), text)
    if with_code is not None:
        records = [r for r in records if (r.run is not None) == with_code]
    if tested is not None and notes is not None:
        records = [r for r in records if bool(notes.get(r.id)) == tested]
    records.sort(key=lambda r: (r.run is None, bool((notes or {}).get(r.id)), r.id))

    lines = [_line(r, notes) for r in records[: max(limit, 0)]]
    while True:
        hidden = len(records) - len(lines)
        end = [f"Ideas that matched and are not shown: {hidden}.", _LAST_LINE]
        answer = "\n".join([*([warning] if warning else []), *lines, *end])
        if len(answer) <= MAX_CHARS or not lines:
            return answer
        lines.pop()
