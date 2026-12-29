"""The ideas the owner saved, each under the owner's own name with its own Notebook page.

Why it is built this way: the ledger holds runs and never changes, so a name for one of them lives
in a small file beside it. The call is one line for the assistant's `run_python`, and it answers in
one sentence for the owner, also when nothing could be saved. The idea is stored before its page is
written: a terminal that does not answer must not lose the name. The page is keyed by the id of the
saved idea, so a second save of the name finds the same page and two ideas never share one. The page
also shows the idea's card (`ideas/card.py`), which asks for the page again when the card changes.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.recorded import RecordedError, run_number
from alpha_terminal.engine.run_store import RunStoreError, load_script
from alpha_terminal.files import locked, write_whole
from alpha_terminal.ideas.card import LIST_NAME, page_card, reason_lines
from alpha_terminal.ideas.records import RecordsError, key_of
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.ideas import KINDS, idea_of
from alpha_terminal.reports.page import MAX_TABLE_RUNS, saved_document
from alpha_terminal.reports.setup_page import setup_document
from alpha_terminal.reports.words import error_line, kind_words, market_parts
from alpha_terminal.reports.write import ReportError, write_named_page
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import cut, fit, table

SETUP_LAB = "setup_lab"
WHY = "Why: "  # the owner's reason for saving stands after it on the page
# What a reader of the file may count on; a file without them is damaged.
FIELDS = ("id", "name", "why", "run", "kind", "symbol", "timeframe", "saved_at")
# What can keep a page from being written after its idea or its card is stored.
PAGE_ERRORS = (ReportError, TerminalApiError, RecordsError, OSError)


class SavedIdeaError(RuntimeError):
    """Nothing was saved; the message is a plain sentence that says what to do."""


def _path() -> Path:
    return state_dir() / "saved-ideas.json"


def _unusable(error: object) -> SavedIdeaError:
    return SavedIdeaError(
        f"The file of saved ideas {_path()} cannot be used: {error}. "
        "Move the file aside to start a new one; no idea is saved until then."
    )


def load_ideas() -> list[dict]:
    """Every saved idea, oldest first; raises `SavedIdeaError` when the file cannot be used."""
    try:
        ideas = json.loads(_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as error:
        raise _unusable(error) from None
    if not isinstance(ideas, list) or not all(
        isinstance(idea, dict) and all(key in idea for key in FIELDS) for idea in ideas
    ):
        raise _unusable("it does not hold a list of ideas")
    return ideas


def with_name[Named: Mapping](held: Iterable[Named], name: str) -> Named | None:
    """The one of exactly this name, else the newest whose name differs only in capitals."""
    wanted, key = " ".join(str(name).split()), key_of(name)
    same = [one for one in held if key_of(one["name"]) == key]
    return next((one for one in same if one["name"] == wanted), same[-1] if same else None)


def _store(facts: Mapping) -> tuple[dict, bool]:
    """Add the idea, or update the one of that name; the stored idea, and whether it was there."""
    path = _path()
    try:
        with locked(path, lambda held: SavedIdeaError(f"Nothing is saved. {held}")):
            ideas = load_ideas()
            old = with_name(ideas, facts["name"])
            new = {"id": f"saved-{uuid.uuid4().hex[:8]}", "name": facts["name"]}
            idea = new if old is None else old
            # A second save keeps the first spelling of the name, which its page and its follow
            # have, and without a reason it keeps the reason given before.
            idea.update(facts, name=idea["name"], why=facts["why"] or idea.get("why", ""))
            if old is None:
                ideas.append(idea)
            write_whole(path, json.dumps(ideas, indent=2, ensure_ascii=False).encode())
    except OSError as error:
        raise _unusable(error) from None
    return idea, old is not None


def saved_idea(name: str) -> dict | None:
    """The saved idea of that name; raises `SavedIdeaError` when the file cannot be used."""
    return with_name(load_ideas(), name)


def _find(rows: Sequence[Mapping], run: int | str) -> Mapping:
    """The run to save; a kind that cannot be saved is named."""
    if not rows:
        raise SavedIdeaError("Nothing is saved. There are no runs yet. Test the idea first.")
    try:
        run = run_number(run)
    except RecordedError as error:
        raise SavedIdeaError(f"Nothing is saved. {error}") from None
    row = next((row for row in rows if row["run_index"] == run), None)
    if row is None:
        newest = rows[-1]["run_index"]
        raise SavedIdeaError(
            f"Nothing is saved. There is no run {run}. The newest run is {newest}."
        )
    if row.get("kind") not in (*KINDS, SETUP_LAB):
        raise SavedIdeaError(
            f"Nothing is saved. Run {run} is of the kind {row.get('kind')}. The runs that can be "
            "saved are backtests, Monte Carlo runs, walk-forward runs and Setup Lab runs."
        )
    return row


def _script(row: Mapping) -> str | None:
    """The script the run store holds for the run; None when it holds none."""
    try:
        return load_script(row.get("script_sha256") or "")
    except RunStoreError:
        return None


def _code(row: Mapping, sent: str | None) -> tuple[str, list[str]]:
    """The text that runs the idea again, and the sentence to say about where it came from."""
    run, setup = row["run_index"], row["kind"] == SETUP_LAB
    kept = None if setup else _script(row)
    sent = sent if sent and sent.strip() else None
    if kept is not None:
        if sent is None or sent == kept:
            return kept, []
        return kept, [f"The code you sent was not used: run {run} keeps its own script."]
    if sent is None:
        raise SavedIdeaError(
            "This run came from Setup Lab. Send code= with the text of the rule, "
            "so that the idea can be run again."
            if setup
            else f"The script of run {run} is not in the run store. Send code= with the text of "
            "the script, so that the idea can be run again."
        )
    return sent, [
        "The rule text was sent when the idea was saved. "
        f"It was not compared with the rule that run {run} tested."
    ]


def _same_script(row: Mapping, rows: Sequence[Mapping]) -> list[Mapping]:
    """The runs of the script of `row` on its market: those the page of a saved idea lists."""
    return [
        other
        for other in rows
        if other.get("kind") in KINDS
        and all(other.get(key) == row.get(key) for key in ("script_hash", "market"))
    ]


def _page(idea: Mapping, row: Mapping, rows: Sequence[Mapping], about: list[str]) -> list[dict]:
    remarks = [f"{WHY}{idea['why']}"] if idea["why"] else []
    remarks += about
    stated, reasons = page_card(idea["name"])
    if row["kind"] == SETUP_LAB:
        stated += reason_lines(reasons)
        return setup_document(idea["name"], row, idea["code"], remarks, stated)
    same = _same_script(row, rows)
    # A run of another script is not in the page's table, so its reason stands with the card.
    in_table = {other["run_index"] for other in same[-MAX_TABLE_RUNS:]}
    stated += reason_lines({run: why for run, why in reasons.items() if run not in in_table})
    return saved_document(idea["name"], row, same, remarks, stated, reasons)


def _write(
    idea: Mapping, row: Mapping, rows: Sequence[Mapping], about: list[str], api: TerminalApi | None
) -> str:
    """Write the page and say where it is; raises one of `PAGE_ERRORS`."""
    blocks = _page(idea, row, rows, about)
    # The key is the idea's own id, so no two saved ideas share a page.
    receipt = write_named_page(idea["id"], idea["name"], blocks, api)
    return f"Open Workspace, Notebook, {receipt.name}."


def _about(idea: Mapping, row: Mapping) -> list[str]:
    # An idea saved before these sentences were stored: they follow from its code.
    return idea["about"] if "about" in idea else _code(row, idea["code"])[1]


def report_pages(run: int) -> list[list[dict]]:
    """The page of each saved backtest that lists `run` or gives a reason for it, as written now.

    A Setup Lab page is left out: it holds no report of a backtest.
    """
    rows, pages = read_rows(), []
    for idea in load_ideas():
        row = next((row for row in rows if row["run_index"] == idea["run"]), None)
        if row is None or row["kind"] == SETUP_LAB:
            continue
        listed = {other["run_index"] for other in _same_script(row, rows)}
        if run in listed or run in page_card(idea["name"])[1]:
            pages.append(_page(idea, row, rows, _about(idea, row)))
    return pages


def _page_again(idea: Mapping, rows: Sequence[Mapping], api: TerminalApi | None) -> str:
    row = next((row for row in rows if row["run_index"] == idea["run"]), None)
    if row is None:
        return f"The page was not updated. Run {idea['run']} is not in the run ledger."
    about = _about(idea, row)
    try:
        return _write(idea, row, rows, about, api)
    except PAGE_ERRORS as error:
        silent = isinstance(error, TerminalApiError) and error.status is None and not error.slow
        # Its own sentence says to run the command again, and the same card again writes nothing.
        reason = "ALPHA Terminal does not answer." if silent else str(error)
        return (
            f"The page was not updated. {reason} "
            "The next change of the card, or a new save of the idea, writes it."
        )


def write_page_again(key: str, api: TerminalApi | None = None) -> list[str]:
    """Write the page of each saved idea whose name has this key; one sentence for each page."""
    try:
        ideas = [idea for idea in load_ideas() if key_of(idea["name"]) == key]
        rows = read_rows() if ideas else []
        return [_page_again(idea, rows, api) for idea in ideas]
    except (SavedIdeaError, LedgerError) as error:
        return [f"The page was not updated. {error}"]


def _save(
    name: str, sent_run: int | str, why: str, sent: str | None, api: TerminalApi | None
) -> str:
    if not name:
        raise SavedIdeaError("Nothing is saved. Give the idea a name.")
    rows = read_rows()
    row = _find(rows, sent_run)
    run = row["run_index"]
    code, about = _code(row, sent)
    symbol, frame = market_parts(row)
    setup = row["kind"] == SETUP_LAB
    idea, was_there = _store(
        {
            "name": name,
            "why": why.strip(),
            # A Setup Lab row keeps no script hash, so its rule text names the idea.
            "idea": "setup-" + sha256(code.encode()).hexdigest()[:8] if setup else idea_of(row),
            "run": run,
            "kind": row["kind"],
            "symbol": symbol,
            "timeframe": frame,
            "code": code,
            "about": about,
            "saved_at": datetime.now(UTC).isoformat(),
        }
    )
    try:
        page = _write(idea, row, rows, about, api)
    except PAGE_ERRORS as error:
        page = f"The idea is saved, but its Notebook page could not be written: {error}"
    failure = error_line(row)
    said = [
        f'"{idea["name"]}" was saved before; it now holds run {run}.'
        if was_there
        else f'Saved "{name}" from run {run}.',
        *([failure] if failure else []),
        *about,
        page,
    ]
    return " ".join(said)


def save_idea(
    name: str,
    *,
    run: int | str,
    why: str = "",
    code: str | None = None,
    api: TerminalApi | None = None,
) -> str:
    """Save ledger run `run` as the idea `name`, write its Notebook page, and say so in words.

    `code` is needed when the run keeps no rule of its own (a Setup Lab run). The same name again,
    also in other capitals, updates the saved idea.
    """
    try:
        return _save(" ".join(name.split()), run, why, code, api)
    except SavedIdeaError as error:
        return str(error)
    except LedgerError as error:
        return f"Nothing is saved. {error}"


def saved_ideas() -> str:
    """The saved ideas as a table to print; the newest stay when not all of them fit."""
    try:
        ideas = load_ideas()
    except SavedIdeaError as error:
        return str(error)
    if not ideas:
        return "No saved ideas yet."
    rows = [
        [
            cut(idea["name"], LIST_NAME),
            f"{idea['symbol']} {idea['timeframe']}".strip(),
            kind_words(idea["kind"]),
            str(idea["run"]),
            idea["saved_at"][:10],
        ]
        for idea in ideas
    ]
    newest_first = sorted(
        range(len(ideas)), key=lambda place: (ideas[place]["saved_at"], place), reverse=True
    )

    def left_out(older: int) -> str:
        words = "idea is" if older == 1 else "ideas are"
        return f"{older} older saved {words} not shown." if older else ""

    def draw(places: Sequence[int]) -> list[str]:
        shown = [rows[place] for place in sorted(places)]
        return [table([["Name", "Market", "Kind", "Run", "Saved"], *shown])]

    return fit([], newest_first, [], left_out=left_out, draw=draw)
