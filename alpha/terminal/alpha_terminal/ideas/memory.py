"""What was learned from the tests, and the ideas to come back to: two lists that outlive a chat.

Why it is built this way: a lesson is only as good as what it rests on, so it is stored with its
runs and never with a state. Each reading looks again whether the engine or the earlier prices have
changed since those runs, and says "old" with the reason; the lesson itself stays word for word.
Both lists are append-only (`ideas/records.py`): a replaced lesson and an earlier state of an idea
stay in the file. Setting an idea aside is a note: nothing that runs a test reads this module. These
calls measure nothing, so they write no ledger row and count no try. The notes are the owner's and
stay in the state folder, unless he says yes to `agent.start(theme, lessons=True)`. LSE's own
`remember` holds facts about the owner and is not used here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from functools import partial

from alpha_terminal.engine.ledger import LESS_ALL_MARKETS, LedgerError, main_sharpe, read_rows
from alpha_terminal.ideas.memory_records import (
    LESSONS,
    OWN_VIEW,
    QUEUE,
    SET_ASIDE,
    STATES,
    UNDATED,
    Entry,
    Lesson,
    LessonStates,
    is_market,
    read_lessons,
    read_queue,
)
from alpha_terminal.ideas.records import RecordsError, append_note, clean, damage_lines, key_of
from alpha_terminal.reports.words import market_parts
from alpha_terminal.text import MAX_TEXT, cut, fit

SHOWN_LESSONS, SHOWN_ENTRIES = 15, 25
TEXT_LIMITS = (600, 200, 80)  # each text is cut to the first of these that makes the list fit
NO_LEDGER = (
    "The run ledger cannot be read, so known problems of the runs are not shown; "
    "what_do_we_know() says what is wrong with it."
)

# The seam of time: a test sets it, a caller never does.
clock: Callable[[], datetime] = partial(datetime.now, UTC)


def today() -> str:
    return clock().astimezone(UTC).date().isoformat()


def _fitted[Item](
    items: Sequence[Item],
    draw: Callable[[int, Sequence[Item]], list[str]],
    left_out: Callable[[int], str],
    damage: Sequence[str],
) -> str:
    """The text with shorter sentences, and then with fewer items, until it is short enough."""
    for size in TEXT_LIMITS:
        text = "\n".join([*draw(size, items), *filter(None, [left_out(0)]), *damage])
        if len(text) < MAX_TEXT:
            return text
    return fit([], items, damage, left_out=left_out, draw=partial(draw, TEXT_LIMITS[-1]))


def _not_shown(what: str, older: int) -> Callable[[int], str]:
    """The sentence about the `older` ones and the n more that were taken away to make it fit."""

    def said(taken: int) -> str:
        count = older + taken
        return f"{count} older {what}{'' if count == 1 else 's'} not shown." if count else ""

    return said


# --- lessons -------------------------------------------------------------------------------------


def _run_note(row: Mapping) -> dict:
    """What is kept of a run, so that a later reading can tell whether its ground has moved."""
    readings, costs = row.get("readings") or {}, row.get("costs") or {}
    sharpe, name = main_sharpe(row)
    kept = {
        "run": int(row["run_index"]),
        "market": market_parts(row)[0].upper(),
        "engine_version": row.get("engine_version"),
        "candles": next(
            (d.get("sha256") for d in row.get("data") or [] if d.get("name") == "candles"), None
        ),
        "sharpe": sharpe,
        "sharpe_name": name if name == LESS_ALL_MARKETS and sharpe is not None else None,
        "net_profit": readings.get("netProfit"),
        "commission_pct": costs.get("pct"),
    }
    return {key: value for key, value in kept.items() if value is not None}


class NoteError(ValueError):
    """Nothing was stored; the message is a plain sentence that says why."""


def _noted_runs(runs: Iterable[int] | int) -> list[dict]:
    asked = list(dict.fromkeys([runs] if isinstance(runs, int) else runs))
    if not asked:
        return []
    rows = {row["run_index"]: row for row in read_rows()}
    if not rows:
        raise NoteError("Nothing is stored: there are no runs yet.")
    unknown = next((run for run in asked if run not in rows), None)
    if unknown is not None:
        raise NoteError(
            f"Nothing is stored: there is no run {unknown}, and the newest run is {max(rows)}."
        )
    return [_run_note(rows[run]) for run in asked]


def _symbol(market: str) -> str:
    return clean(market).upper().partition("|")[0]


def _note_lesson(
    text: str, runs: Iterable[int] | int, market: str, scope: str, replaces: int | None
) -> str:
    said = clean(text)
    if not said:
        raise NoteError("Nothing is stored. Write the lesson in one sentence.")
    noted = _noted_runs(runs)
    if replaces is not None:
        numbers = [lesson.number for lesson in read_lessons()[0]]
        if replaces not in numbers:
            raise NoteError(f"Nothing is stored: there is no lesson {replaces} to replace.")
    own = {str(run["market"]) for run in noted}
    shared = own.pop() if len(own) == 1 else ""
    symbol = _symbol(market) or (shared if is_market(shared) else "")
    values = {"text": said, "market": symbol, "scope": clean(scope), "runs": noted}
    if replaces is not None:
        values["replaces"] = int(replaces)
    row = append_note(LESSONS, values, now=clock())
    lesson = Lesson(row["n"], row["at"][:10], said, symbol, values["scope"], tuple(noted))
    return " ".join(
        [
            f'Stored as lesson {lesson.number}: "{cut(said, 300)}"',
            f"It is {OWN_VIEW}." if not noted else f"It rests on {lesson.rests_on()}.",
            *([f"It replaces lesson {replaces}, which is kept."] if replaces is not None else []),
        ]
    )


def note_lesson(
    text: str,
    runs: Iterable[int] | int = (),
    market: str = "",
    scope: str = "",
    *,
    replaces: int | None = None,
) -> str:
    """Store what was learned, with the runs it rests on; the answer is a sentence to print.

    The market is taken from the runs when they share one. `scope` says where the lesson applies.
    `replaces` is the number of an earlier lesson, which is kept and marked.
    """
    try:
        return _note_lesson(text, runs, market, scope, replaces)
    except (NoteError, RecordsError) as error:
        return str(error)
    except LedgerError as error:
        return f"Nothing is stored. {error}"


def lesson_line(lesson: Lesson, state: str, limit: int) -> str:
    """One lesson as a line: number, day, sentence, what it rests on, its state today."""
    about = ", ".join(part for part in (lesson.market, cut(lesson.scope, limit)) if part)
    return (
        f"Lesson {lesson.number}, {lesson.day}{f' ({about})' if about else ''}: "
        f"{cut(lesson.text, limit)} [{lesson.rests_on()}] State: {state.rstrip('.')}."
    )


def lessons(market: str = "", text: str = "") -> str:
    """The lessons, newest first, each with what it rests on and whether that still stands.

    A known problem of a run stands below the lesson; it is read from the ledger of today.
    """
    try:
        symbol = _symbol(market)
        found, damaged = read_lessons(symbol)
    except RecordsError as error:
        return str(error)
    words = key_of(text)
    found = [one for one in found if words in f"{one.text} {one.scope}".casefold()]
    damage = damage_lines(damaged, "lessons")
    if not found:
        about = " and ".join(
            [*([symbol] if symbol else []), *([f'"{clean(text)}"'] if words else [])]
        )
        return " ".join([f"No lesson is noted{f' for {about}' if about else ''} yet.", *damage])
    # Here and not at the top: that module takes the day from this one.
    from alpha_terminal.ideas.know_parts import lesson_doubts

    try:
        rows = read_rows()
    except LedgerError:
        rows = []
        damage = [*damage, NO_LEDGER]
    states = LessonStates()
    shown = [(one, states.of(one), lesson_doubts(one, rows)) for one in found[:SHOWN_LESSONS]]

    def draw(size: int, some: Sequence[tuple[Lesson, str, Sequence[str]]]) -> list[str]:
        lines: list[str] = []
        for one, state, doubts in some:
            lines.append(lesson_line(one, state, size))
            if doubts:
                lines.append(" ".join(cut(piece, size) for piece in doubts))
        return lines

    return _fitted(
        shown,
        draw,
        _not_shown("lesson", len(found) - len(shown)),
        damage,
    )


# --- the queue -----------------------------------------------------------------------------------


def _checked_day(until: str) -> str:
    text = clean(until)
    try:
        same = not text or date.fromisoformat(text).isoformat() == text
    except ValueError:
        same = False
    if not same:
        raise NoteError(
            f'Nothing is stored. "{cut(text, 40)}" is not a day. Write it as YYYY-MM-DD.'
        )
    return text


def _set_state(name: str, state: str, why: str, market: str, until: str) -> str:
    title, key, wanted = clean(name), key_of(name), key_of(state)
    if wanted not in STATES:
        said = f'"{cut(clean(state), 40)}" is not a state' if wanted else "Give the idea a state"
        raise NoteError(f"Nothing is stored. {said}. The five states: {', '.join(STATES)}.")
    old = next((entry for entry in read_queue()[0] if entry.key == key), None)
    same = old is not None and old.state == wanted
    reason = clean(why) or (old.why if same else "")
    if not reason:
        raise NoteError(f'Nothing is stored. Why is "{cut(title, 80)}" now in the state {wanted}?')
    last = _checked_day(until) or (old.until if same else "")
    dropped = wanted == UNDATED and last
    values = {
        "name": old.name if old else title,
        "key": key,
        "state": wanted,
        "why": reason,
        "market": _symbol(market) or (old.market if old else ""),
        "until": "" if dropped else last,
    }
    append_note(QUEUE, values, now=clock())
    said = [f'"{values["name"]}" is now in the state {wanted}: {cut(reason, 300)}']
    said[0] += "" if said[0].endswith((".", "!", "?")) else "."
    if values["until"]:
        said.append(f"It stands under Due now after {values['until']}.")
    if dropped:
        said.append("An idea to investigate waits for no day, so the day is not kept.")
    if wanted == SET_ASIDE:
        said.append("This is a note. A test of it runs as always.")
    return " ".join(said)


def entry_line(entry: Entry, limit: int, *, state: bool = False) -> str:
    """One idea of the queue as a line: name, market, reason, day."""
    parts = [
        cut(entry.name, limit),
        entry.state if state else "",
        entry.market,
        cut(entry.why, limit),
        entry.day,
        f"until {entry.until}" if entry.until else "",
    ]
    return " | ".join(part for part in parts if part)


def _groups(entries: Sequence[Entry], now: str, limit: int) -> list[str]:
    """The lines under their headings: what is due, then each state in its order."""
    due = [entry for entry in entries if entry.due(now)]
    lines = ["Due now:", *(f"- {entry_line(e, limit, state=True)}" for e in due)] if due else []
    for state in STATES:
        here = [entry for entry in entries if entry.state == state and entry not in due]
        if here:
            heading = f"{state[0].upper()}{state[1:]}:"
            lines += [heading, *(f"- {entry_line(entry, limit)}" for entry in here)]
    return lines


def _printed_queue() -> str:
    entries, damaged = read_queue()
    damage = damage_lines(damaged, "queue")
    if not entries:
        return " ".join(["No idea waits in the queue.", *damage])
    now = today()
    # What is due comes first, so that a long list never hides it.
    entries.sort(key=lambda entry: not entry.due(now))

    def draw(size: int, some: Sequence[Entry]) -> list[str]:
        times = [f"{cut(e.name, size)} {e.set_aside} times" for e in some if e.set_aside > 1]
        more = [f"Set aside more than once: {'; '.join(times)}."] if times else []
        return [*_groups(some, now, size), *more]

    shown = entries[:SHOWN_ENTRIES]
    return _fitted(shown, draw, _not_shown("idea", len(entries) - len(shown)), damage)


def queue(name: str = "", state: str = "", why: str = "", market: str = "", until: str = "") -> str:
    """Set the state of the idea `name`, or print the whole queue when no name is given.

    The states are watch, investigate, waiting for data, set aside and revisit. `until` is a day
    (YYYY-MM-DD) after which the idea stands under "Due now". Nothing here stops a test.
    """
    try:
        return _set_state(name, state, why, market, until) if clean(name) else _printed_queue()
    except (NoteError, RecordsError) as error:
        return str(error)
