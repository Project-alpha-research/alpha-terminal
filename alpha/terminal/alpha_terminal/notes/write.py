"""Add one note: each call reads what the owner gave, stores one line, and answers in words.

What cannot be read is refused in one sentence and nothing is stored, because a stored line can
never be put right. What is only not known (the class of a market, its last bar) is stored and said.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date
from numbers import Real

from alpha_terminal.engine import clean
from alpha_terminal.journal import Journal, JournalError
from alpha_terminal.markets.bars import bars_per_month
from alpha_terminal.markets.universe import KINDS as MARKET_KINDS
from alpha_terminal.notes.market import bars_a_week, class_of, first_and_last, last_bar
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi

EXAMPLE = 'my_call("SPY higher in 20 days", chance=60)'
CALL = re.compile(
    r"(\S{1,20}) (higher|lower|up|down) in (\d{1,4}|an?|one) (day|week|month)s?\.?", re.IGNORECASE
)
DAYS = re.compile(r"(?:after )?(\d{1,4}) (?:day|bar)s?\.?", re.IGNORECASE)
DIRECTIONS = {"higher": "higher", "up": "higher", "lower": "lower", "down": "lower"}
KINDS = ("rumour", "fact", "view")
PLAN = "plan"  # a line of `own_trades/plan.py`
RELEASE = "release"  # a line the daily scan writes (`home/tomorrow.py`); it is no note of the owner
MAX_HOLD = 9999  # bars; no call, signal or plan is longer
TIMEOUT = 10.0  # seconds; a note must not wait long for a terminal that is busy


class NoteError(ValueError):
    """Nothing can be stored; the message is the rest of a sentence that says why."""


def journal() -> Journal:
    return Journal(state_dir() / "notes" / "journal.jsonl", "note journal", numbered=True)


# --- reading what the owner gave ------------------------------------------------------------------


def one_line(value: object) -> str:
    return " ".join(str(value).split())


def days_in(text: object) -> int | None:
    """The bars in "after 10 days" or "10 days"; None for any longer text, which may mean more."""
    found = DAYS.fullmatch(one_line(text))
    return int(found[1]) if found else None


def damaged(problems: Sequence[str]) -> str:
    """One sentence on the lines of the journal that are not as written; empty when all are."""
    if not problems:
        return ""
    one = len(problems) == 1
    return (
        f"{len(problems)} {'line' if one else 'lines'} of the journal "
        f"{'is not as it was' if one else 'are not as they were'} written; notes() says which."
    )


def market_name(value: object) -> str:
    symbol = one_line(value).upper()
    if not re.fullmatch(r"\S{1,20}", symbol):
        raise NoteError('the symbol is one word of at most 20 characters, such as "NVDA".')
    return symbol


def _filled(value: object, example: str) -> str:
    if not (text := one_line(value)):
        raise NoteError(f'the text is empty; write what it is about, such as "{example}".')
    return text


def one_of(value: object, words: Sequence[str], refusal: str) -> str:
    word = one_line(value).lower()
    if word not in words:
        raise NoteError(refusal)
    return word


def _chance(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < 100:
        raise NoteError(
            f"the chance is a number above 0 and below 100, in percent, as in {EXAMPLE}."
        )
    return float(value)


def _day(value: object) -> str:
    text = one_line(value)
    if not text:
        return ""
    try:
        last = date.fromisoformat(text)
    except ValueError:
        raise NoteError('until is a day such as "2027-01-20", or empty.') from None
    today = clean.clock().astimezone(UTC).date()
    if last < today:
        raise NoteError(f"the last day {last} is before today, which is {today} (UTC).")
    return last.isoformat()


def _not_known(symbol: str, asset_class: str, reason: str) -> str:
    """What to say when the market could not be looked up, or when its kind is not known."""
    said = ""
    if reason:
        # The reason may end with "run this command again", and a second note would count twice.
        said = (
            f" The market could not be looked up: {one_line(reason).rstrip('.')}. "
            "The note is stored, so do not write it again."
        )
    if not asset_class:
        said += (
            f" The kind of market of {symbol} is not known, so a week is counted as 5 bars and a "
            f"month as 21.{'' if reason else ' Check the symbol.'}"
        )
    return said


# --- writing --------------------------------------------------------------------------------------


def store(values: Mapping) -> dict:
    """The line as written. The time is read under the lock, so the notes stand in its order."""

    def line(_rows: list[dict]) -> list[dict]:
        now = clean.clock().astimezone(UTC)
        return [{**values, "at": now.isoformat(timespec="seconds")}]

    return journal().add(line)[0]


def answer(write: Callable[[], str]) -> str:
    """What `write` says, or one sentence on why nothing is stored."""
    try:
        return write()
    except (NoteError, JournalError) as error:
        return f"Nothing is stored: {error}"


def _ordinal(number: int) -> str:
    teen = 10 <= number % 100 <= 20
    return f"{number}{'th' if teen else {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th')}"


def my_call(text: str, chance: float, why: str = "") -> str:
    """Store a call such as "SPY higher in 20 days" with its chance in percent, and say so."""

    def write() -> str:
        found = CALL.fullmatch(one_line(text))
        if found is None or found[3].isdigit() and int(found[3]) == 0:
            raise NoteError(
                "a call names a symbol, higher or lower, and a number of days, weeks or months, "
                f"as in {EXAMPLE}."
            )
        percent = _chance(chance)
        symbol, count = found[1].upper(), int(found[3]) if found[3].isdigit() else 1
        api = TerminalApi(timeout=TIMEOUT)
        try:
            asset_class, reason = class_of(symbol, api)
            newest, no_bars = last_bar(symbol, asset_class, api)
        finally:
            api.close()
        unit = {
            "day": 1,
            "week": bars_a_week(asset_class),
            "month": bars_per_month(asset_class),
        }[found[4].lower()]
        if count * unit > MAX_HOLD:
            raise NoteError(
                f"a call lasts at most {MAX_HOLD} daily bars, and this one has {count * unit}."
            )
        call = {
            "type": "call",
            "symbol": symbol,
            "asset_class": asset_class,
            "direction": DIRECTIONS[found[2].lower()],
            "bars": count * unit,
            "chance": percent,
            "why": str(why),
            "text": str(text),
            "last_bar": newest,
        }
        row = store(call)
        first, _ = first_and_last(row["at"], asset_class, row["bars"])
        end = "that bar" if row["bars"] == 1 else f"the {_ordinal(row['bars'])} daily bar"
        kind = f" ({MARKET_KINDS.get(asset_class, asset_class)})" if asset_class else ""
        said = (
            f"Note {row['n']} is stored: {symbol}{kind} {row['direction']}, {percent:g}% chance. "
            f"It counts from the open of the first daily bar after now ({first}, when the market "
            f"is open that day) to the close of {end}."
        )
        # A symbol nobody knows has no bars, so a refusal of them says nothing about the terminal.
        said += _not_known(symbol, asset_class, reason or (no_bars if asset_class else ""))
        if not newest:
            said += f" No completed daily bar of {symbol} was found."
        return said

    return answer(write)


def _signal(kind: str, symbol: str, why: str, hold: int, direction: str) -> str:
    def write() -> str:
        name = market_name(symbol)
        if isinstance(hold, bool) or not isinstance(hold, int) or not 1 <= hold <= MAX_HOLD:
            raise NoteError(f"hold is a whole number of bars from 1 to {MAX_HOLD}, such as 10.")
        side = one_of(direction, ("long", "short"), "the direction is long or short.")
        api = TerminalApi(timeout=TIMEOUT)
        try:
            asset_class, reason = class_of(name, api)
        finally:
            api.close()
        signal = {"type": kind, "symbol": name, "asset_class": asset_class, "direction": side}
        row = store({**signal, "hold": hold, "why": str(why)})
        word = "skipped" if kind == "skip" else "taken"
        said = (
            f"Note {row['n']} is stored: {name} {side} {word}, to look at again after {hold} "
            f"{'bar' if hold == 1 else 'bars'}. It is a note; no order is sent."
        )
        return said + _not_known(name, asset_class, reason)

    return answer(write)


def skip(symbol: str, why: str = "", hold: int = 10, direction: str = "long") -> str:
    """Store a signal the owner saw and did not take; `hold` is the bars to look ahead later."""
    return _signal("skip", symbol, why, hold, direction)


def took(symbol: str, why: str = "", hold: int = 10, direction: str = "long") -> str:
    """Store a signal the owner took. It is a note and not an order."""
    return _signal("took", symbol, why, hold, direction)


def catalyst(
    symbol: str, text: str, kind: str, expected: str = "", until: str = "", wrong_if: str = ""
) -> str:
    """Store an event the owner expects: a rumour, a fact or a view, until a day."""

    def write() -> str:
        event = {
            "type": "catalyst",
            "symbol": market_name(symbol),
            "text": _filled(text, "new chip shown"),
            "kind": one_of(kind, KINDS, "the kind is rumour, fact or view."),
            "expected": one_of(expected, ("up", "down", ""), "expected is up, down or empty."),
            "until": _day(until),
            "wrong_if": str(wrong_if),
        }
        row = store(event)
        open_until = f"It is open until {row['until']}" if row["until"] else "It has no last day"
        return (
            f"Note {row['n']} is stored: a {row['kind']} on {row['symbol']}. {open_until}. "
            f"Add what happened with what_happened({row['n']}, text)."
        )

    return answer(write)


def what_happened(n: int | str, text: str) -> str:
    """Add what happened to note `n` as a line of its own; the note stays as it is."""

    def write() -> str:
        said = _filled(text, "it rose 4%")
        number = int(n) if isinstance(n, str) and n.isdecimal() else n
        note = next((row for row in journal().read()[0] if row["n"] == number), None)
        if note is None:
            raise NoteError(f"there is no note {str(n)[:20]} that can be used; see notes().")
        if note["type"] == RELEASE:
            raise NoteError(f"note {n} is a release the scan kept; the daily brief says what came.")
        if note["type"] in ("outcome", "score"):
            raise NoteError(f"note {n} says what happened to note {note['note']}; name that one.")
        row = store({"type": "outcome", "note": note["n"], "symbol": note["symbol"], "text": said})
        return f"Note {row['n']} is stored: what happened to note {n}, which stays as it was."

    return answer(write)
