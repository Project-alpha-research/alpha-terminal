"""What `notes()` prints: whether the chain is whole, then the newest notes with their state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC

from alpha_terminal.engine import clean
from alpha_terminal.journal import JournalError, Line
from alpha_terminal.notes.market import first_and_last
from alpha_terminal.notes.write import PLAN, RELEASE, days_in, journal, one_line

SHOWN = 25
NAMED = 20  # damaged notes that are named by number
# These two keep the printed text below 3,000 characters; a few notes are shown at more length.
LIST_CHARS = 2800  # the first line, the notes and the sentence on joined contracts
ROW_CHARS = 35  # what a note's line holds beside its text
STATE_CHARS = 8  # the state inside those; a longer one takes its room from the text
HOLIDAYS = "The end of a call or a signal is counted without holidays; each one moves it a day on."


def _cut(text: str, size: int) -> str:
    return text if len(text) <= size else text[: size - 3] + "..."


def leaving(row: Mapping) -> str:
    """How a plan says the trade is left: the owner's words, then the parts a program can check."""
    days = days_in(row["exit"])
    said = (
        one_line(row["exit"]) if days is None else f"after {days} {'day' if days == 1 else 'days'}"
    )
    if row["target"] is not None:
        said += f", target {row['target']:.10g}"
    if row["days"] not in (None, days):
        said += f", at most {row['days']} days"
    return said


def _words(row: Mapping) -> str:
    kind = row["type"]
    if kind == PLAN:
        return (
            f"{row['symbol']} {row['direction']} plan at {row['entry']:.10g}: stop "
            f"{row['stop']:.10g}, out {leaving(row)}, wrong if {row['wrong_if']}"
        )
    if kind == "outcome":
        return f"{row['symbol']}, what happened to note {row['note']}: {row['text']}"
    if kind == "catalyst":
        more = [
            f"expected {row['expected']}" if row["expected"] else "",
            f"until {row['until']}" if row["until"] else "",
            f"wrong if {row['wrong_if']}" if row["wrong_if"] else "",
        ]
        return ", ".join([f"{row['symbol']} {row['kind']}: {row['text']}", *filter(None, more)])
    if kind == "call":
        said = f"{row['text']}, {row['chance']:g}%"
    else:
        word = "skipped" if kind == "skip" else "taken"
        said = f"{row['symbol']} {row['direction']} {word}, {row['hold']} bars"
    return f"{said}: {row['why']}" if row["why"] else said


def _result(score: Mapping) -> str:
    right = {None: "", True: ", right", False: ", not right"}[score.get("right")]
    return f"scored: moved {score['move']:+.2f}%{right}"


def _state(row: Mapping, answered: set[int], scores: Mapping[int, Mapping], today: str) -> str:
    """Open, ended, answered or scored; empty for a line that is itself an answer."""
    if row["type"] == "outcome":
        return ""
    if row["n"] in scores:
        return _result(scores[row["n"]])
    if row["n"] in answered:
        return "answered"
    if row["type"] in ("catalyst", PLAN):
        last = row.get("until", "")  # a plan has no last day: only its trade ends it
    else:
        bars = row["bars"] if row["type"] == "call" else row["hold"]
        _, last = first_and_last(row["at"], row["asset_class"], bars)
    return "ended" if last and today > last else "open"


def _named(numbers: Sequence[int], one: str, many: str) -> list[str]:
    if not numbers:
        return []
    if len(numbers) == 1:
        return [f"Note {numbers[0]} {one}"]
    more = f" and {len(numbers) - NAMED} more" if len(numbers) > NAMED else ""
    return [f"Notes {', '.join(map(str, numbers[:NAMED]))}{more} {many}"]


def chain_state(lines: Sequence[Line], cuts: Sequence[str]) -> str:
    """Whether the chain is whole, or the number of each line that is changed or missing.

    `cuts` are the sentences on the end of the file, as `Journal.lines` gives them."""
    kinds = [line.row["type"] for line in lines if line.row is not None]
    scored, releases = kinds.count("score"), kinds.count(RELEASE)
    written = len(kinds) - scored - releases
    counts = [f"{written} {'note' if written == 1 else 'notes'}"]
    if scored:
        counts.append(f"{scored} {'score' if scored == 1 else 'scores'}")
    if releases:
        counts.append(f"{releases} {'release' if releases == 1 else 'releases'}")
    *most, last = counts
    count = f"{', '.join(most)} and {last}" if most else last
    changed = [line.number for line in lines if line.row is None]
    missing: list[int] = []
    moved: list[int] = []
    before = 0
    for line in lines:
        gap = range(before + 1, line.number)
        missing += gap
        if not line.follows and not gap:
            moved.append(line.number)
        before = line.number
    problems = [
        *_named(
            changed, "was changed after it was written.", "were changed after they were written."
        ),
        *_named(missing, "is missing.", "are missing."),
        *_named(
            moved,
            f"does not follow note {moved[0] - 1 if moved else 0}: one of the two was written "
            "again or moved.",
            "do not follow the note before them: notes were written again or moved.",
        ),
        *cuts,
    ]
    if not problems:
        return f"The chain is whole: {count}."
    return " ".join([*problems, f"{count} can be used."])


def notes(symbol: str = "", open_only: bool = False) -> str:
    """The newest notes with their state, after a line that says whether the chain is whole."""
    try:
        lines, cuts = journal().lines()
    except JournalError as error:
        return str(error)
    if not lines:
        return " ".join([*cuts, "There are no notes yet."])
    rows = [r for line in lines if (r := line.row) is not None and r["type"] != RELEASE]
    answered = {row["note"] for row in rows if row["type"] == "outcome"}
    scores = {row["note"]: row for row in rows if row["type"] == "score"}
    today = clean.clock().astimezone(UTC).date().isoformat()
    wanted = one_line(symbol).upper()
    found = [
        (row, state)
        for row in reversed(rows)
        if row["type"] != "score"  # it stands behind its note, as the state
        and wanted in ("", row["symbol"])
        and ((state := _state(row, answered, scores, today)) == "open" or not open_only)
    ]
    if not found:
        return f"{chain_state(lines, cuts)}\nNo note fits what you asked for."
    shown = found[:SHOWN]
    said = [chain_state(lines, cuts)]
    contracts = clean.contracts_note(row["symbol"] for row, _ in shown if row["n"] in scores)
    width = (LIST_CHARS - len(said[0]) - len(contracts)) // len(shown) - ROW_CHARS
    for row, state in shown:
        room = width - max(0, len(state) - STATE_CHARS)
        parts = [str(row["n"]), row["at"][:10], _cut(one_line(_words(row)), room), state]
        said.append(" | ".join(filter(None, parts)))
    if len(found) > SHOWN:
        said.append(f"{len(found) - SHOWN} more notes are not shown.")
    counted = {row["n"] for row, _ in shown if row["type"] in ("call", "skip", "took")}
    if counted - scores.keys():
        said.append(HOLIDAYS)
    if contracts:
        said.append(contracts)
    return "\n".join(said)
