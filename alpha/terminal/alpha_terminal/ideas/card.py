"""The idea card: what an idea claims and what would show it wrong, written down before the test.

Why it is built this way: after a test nobody remembers the first wording, so each change is a new
line in the append-only notes (`ideas/records.py`) and the card is put together from all of them:
the newest value of each field, beside the first wording of the four that make up the claim. A card
is always optional. Nothing that runs a test imports this module, and no result depends on it. The
calls answer in words, also when nothing could be written, and store the card before the page of
the saved idea is written: a terminal that does not answer must not lose the text. Where the idea
came from is shown in short; `ideas/origin.py` writes it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.recorded import RecordedError, run_number
from alpha_terminal.ideas.records import (
    NO_NAME,
    RecordsError,
    append_note,
    clean,
    damage_lines,
    key_of,
    read_notes,
)
from alpha_terminal.ideas.source import NO_SOURCE, Source, is_source_note, source_of
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT, fit, table

NOTES = "cards"
# In the order the card shows them.
LABELS = {
    "claim": "Claim",
    "why": "Why it should work",
    "wrong_if": "Wrong if",
    "hold": "How long to hold",
    "rivals": "What else could cause it",
    "baseline": "Simplest rule it must beat",
    "lookback": "How far back it looks",
    "decision": "When it decides",
    "delay": "Until the order fills",
    "adapted": "Copy or adaptation",
    "checks_a_week": "Checks a week",
}
# The fields whose first wording stays on the card, as the subject of a sentence.
FIRST_STAYS = {
    "claim": "The claim",
    "why": "The reason why it should work",
    "wrong_if": "What would show it wrong",
    "hold": "The time to hold",
}
# In the order of need.
QUESTIONS = {
    "wrong_if": "What would show it wrong?",
    "hold": "How long is it held?",
    "why": "Why should it work?",
    "rivals": "What else could cause the same result?",
}
MAX_QUESTIONS = 2
OPTIONAL = "The card is optional. Any test runs without it."
NO_PAGE = "This card has no page yet. To make one, save the idea under this name."
FIELD_LIMITS = (2000, 300, 80)  # each text is cut to the first of these that makes the card fit
WITH_SOURCE = (*FIELD_LIMITS, 30)  # the lines about the source need room of their own
SHOWN_RUNS = 5
LIST_NAME, LIST_CLAIM = 40, 60


@dataclass
class _Card:
    name: str = ""  # empty while only runs are written down
    last_day: str = ""
    fields: dict[str, str] = field(default_factory=dict)
    first: dict[str, tuple[str, str]] = field(default_factory=dict)  # the text and its day
    changed_after: dict[str, int] = field(default_factory=dict)  # field: the run before its change
    runs: dict[int, str] = field(default_factory=dict)  # in the order they were added


def _usable(row: dict) -> bool:
    if not (isinstance(row.get("key"), str) and isinstance(row.get("at"), str)):
        return False
    if row.get("type") == "run":
        return isinstance(row.get("run"), int)
    return row.get("type") == "card" and isinstance(row.get("name"), str)


def read_cards() -> tuple[dict[str, _Card], int]:
    """Every card by its key, the last changed at the end, and how many lines could not be used."""
    rows, damaged = read_notes(NOTES)
    found: dict[str, _Card] = {}
    for row in rows:
        if is_source_note(row):
            continue
        if not _usable(row):
            damaged += 1
            continue
        card = found[row["key"]] = found.pop(row["key"], _Card())
        card.last_day = row["at"][:10]
        if row["type"] == "run":
            card.runs[row["run"]] = clean(row.get("reason"))
            continue
        card.name = card.name or row["name"]
        for key in LABELS:
            text = clean(row.get(key))
            if not text:
                continue
            old = card.fields.get(key)
            if old is None:
                card.first[key] = (text, card.last_day)
            elif old != text and card.runs:
                card.changed_after[key] = list(card.runs)[-1]
            card.fields[key] = text
    return found, damaged


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _stated(card: _Card, limit: int) -> list[str]:
    """The fields that were given, the first wording of a changed one, and when it was changed."""
    lines = []
    for key, label in LABELS.items():
        if key not in card.fields:
            continue
        line = f"{label}: {_cut(card.fields[key], limit)}"
        first, day = card.first[key]
        if key in FIRST_STAYS and first != card.fields[key]:
            line += f" (first wording, {day}: {_cut(first, limit)})"
        lines.append(line)
    return lines + [
        f"{subject} was changed after run {card.changed_after[key]}."
        for key, subject in FIRST_STAYS.items()
        if key in card.changed_after
    ]


def _source_lines(card: _Card, source: Source | None, limit: int) -> list[str]:
    """Where the idea comes from; a card that calls it a copy of nothing named says so."""
    if source:
        return source.short_lines(limit)
    return [NO_SOURCE] if "adapted" in card.fields else []


def reason_lines(runs: dict[int, str]) -> list[str]:
    return [f"Run {run}: {reason or 'no reason given'}" for run, reason in runs.items()]


def _text(
    card: _Card,
    source: Source | None,
    damaged: int,
    said: list[str],
    limit: int,
    last: Sequence[str],
) -> str:
    runs = {run: _cut(card.runs[run], limit) for run in list(card.runs)[-SHOWN_RUNS:]}
    older = len(card.runs) - len(runs)
    open_ones = [text for key, text in QUESTIONS.items() if key not in card.fields]
    return "\n".join(
        [
            *(source.withdrawn_lines(limit) if source else []),
            _cut(card.name, limit),
            *_stated(card, limit),
            *_source_lines(card, source, limit),
            *reason_lines(runs),
            *([f"Runs added earlier and not shown here: {older}."] if older else []),
            *damage_lines(damaged),
            *said,
            *open_ones[:MAX_QUESTIONS],
            OPTIONAL,
            *last,
        ]
    )


def _show(key: str, said: list[str], last: Sequence[str] = ()) -> str:
    found, damaged = read_cards()
    source = source_of(key)
    limits = WITH_SOURCE if source else FIELD_LIMITS
    texts = [_text(found[key], source, damaged, said, limit, last) for limit in limits]
    return next((text for text in texts if len(text) < MAX_TEXT), texts[-1])


def _write_page(key: str, api: TerminalApi | None) -> list[str]:
    """Write the page of the saved idea of this name again; what to say about it."""
    # Imported here because the page of a saved idea shows the card, so that module needs this one.
    from alpha_terminal.ideas.saved import write_page_again

    return [_cut(said, 300) for said in write_page_again(key, api)]


def _no_page(name: str) -> list[str]:
    """How to get a page, when no idea of this name is saved."""
    from alpha_terminal.ideas.saved import SavedIdeaError, saved_idea  # as in `_write_page`

    try:
        return [] if saved_idea(name) else [NO_PAGE]
    except SavedIdeaError:  # nobody knows whether it is saved
        return []


def idea_card(
    name: str,
    claim: str | None = None,
    why: str | None = None,
    wrong_if: str | None = None,
    hold: str | None = None,
    *,
    rivals: str | None = None,
    baseline: str | None = None,
    lookback: str | None = None,
    decision: str | None = None,
    delay: str | None = None,
    adapted: str | None = None,
    checks_a_week: str | None = None,
    api: TerminalApi | None = None,
) -> str:
    """Write the given fields on the card `name` and return the card as text to print.

    Every field may be left out, and an empty text counts as left out; "unknown" is an answer. A
    call that changes nothing writes nothing. The page of a saved idea of that name is updated.
    """
    sent = {
        "claim": claim,
        "why": why,
        "wrong_if": wrong_if,
        "hold": hold,
        "rivals": rivals,
        "baseline": baseline,
        "lookback": lookback,
        "decision": decision,
        "delay": delay,
        "adapted": adapted,
        "checks_a_week": checks_a_week,
    }
    given = {
        label: text for label, value in sent.items() if value is not None and (text := clean(value))
    }
    title, key = clean(name), key_of(name)
    if not title:
        return NO_NAME
    try:
        card = read_cards()[0].get(key, _Card())
        said: list[str] = []
        if not card.name or any(card.fields.get(label) != text for label, text in given.items()):
            append_note(NOTES, {"type": "card", "name": title, "key": key, **given})
            said = _write_page(key, api)
        return _show(key, said, _no_page(title))
    except RecordsError as error:
        return str(error)


def add_run(name: str, run: int | str, reason: str = "", *, api: TerminalApi | None = None) -> str:
    """Write down that ledger run `run` belongs to the idea, and why it was made.

    The same run again replaces its reason. An idea without a card keeps the line for later.
    """
    title, key, reason = clean(name), key_of(name), clean(reason)
    if not title:
        return NO_NAME
    try:
        numbers = [row["run_index"] for row in read_rows()]
        if not numbers:
            return "Nothing is written: there are no runs yet."
        run = run_number(run)
        if run not in numbers:
            return (
                f"Nothing is written: there is no run {run}, and the newest run is {numbers[-1]}."
            )
        card = read_cards()[0].get(key, _Card())
        changed = card.runs.get(run) != reason
        if changed:
            append_note(NOTES, {"type": "run", "key": key, "run": run, "reason": reason})
        if not card.name:
            return (
                f'Run {run} is written down for "{_cut(title, 300)}". That idea has no card yet.\n'
                f"{OPTIONAL}"
            )
        return _show(key, _write_page(key, api) if changed else [])
    except (LedgerError, RecordedError) as error:
        return f"Nothing is written. {error}"
    except RecordsError as error:
        return str(error)


def runs_of(name: str) -> list[tuple[int, str]]:
    """The runs of the idea with their reasons, in the order they were added."""
    return list(read_cards()[0].get(key_of(name), _Card()).runs.items())


def page_card(name: str) -> tuple[list[str], dict[int, str]]:
    """What the page of the saved idea `name` shows: the stated lines, and the reason of each run.

    The lines about the source are those of the card, and they stand there without a card too. An
    idea with neither has no lines, so that its page stays as it was.
    """
    card, source = read_cards()[0].get(key_of(name), _Card()), source_of(name)
    limit = FIELD_LIMITS[0]
    lines = [
        *(source.withdrawn_lines(limit) if source else []),
        *_stated(card, limit),
        *_source_lines(card, source, limit),
    ]
    return lines, card.runs if card.name else {}


def card_names() -> list[str]:
    """The name of each idea that has a card, the last changed at the end."""
    return [card.name for card in read_cards()[0].values() if card.name]


def cards() -> str:
    """One line for each card, the last changed first, as text to print."""
    try:
        found, damaged = read_cards()
    except RecordsError as error:
        return str(error)
    named = [card for card in reversed(found.values()) if card.name]
    if not named:
        return "\n".join(["No idea cards yet.", *damage_lines(damaged)])
    rows = [
        [
            _cut(card.name, LIST_NAME),
            _cut(card.fields.get("claim", ""), LIST_CLAIM),
            str(len(card.runs)),
            card.last_day,
        ]
        for card in named
    ]
    return fit(
        [],
        rows,
        damage_lines(damaged),
        left_out=lambda older: f"{older} older cards are not shown." if older else "",
        draw=lambda shown: [table([["Name", "Claim", "Runs", "Last change"], *shown])],
    )
