"""The owner's yes and no to the pictures of `confirm_setup`, kept as examples of what they mean.

A rule is changed again and again, and nobody remembers which bars the owner had already judged. So
each answer is stored with the `ts` of its bar, never with its position or its number on the page:
later bars and a new page change those. `confirm_setup` then reads its new conditions on the bars
already answered. Nothing after a marked bar is read, so nothing here is a test and the run ledger
gets no row. No advice is given and no rule is changed: what an answer means is for the owner.

Example prompt: "1, 2 and 5 are right, 3 is not what I mean."
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, TypeAdapter, ValidationError

from alpha_terminal.files import locked, write_whole
from alpha_terminal.paths import state_dir
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.pictures import one_line
from alpha_terminal.text import cut, day

PAGES_FILE = "setup-pages.json"
ANSWERS_FILE = "setup-answers.json"
MATCH, NEAR_MISS, ORDINARY_DATE = "match", "near miss", "ordinary date"  # the groups, as kept
DIFFERENCES = 5  # printed at most
NAME_CHARS, LIST_CHARS, LINE_CHARS = 60, 200, 170  # in the printed text
HOW = 'write for example "1 2 3 yes, 4 no"'


class _Bar(BaseModel):
    ts: int
    group: str
    missed: str | None


class _Mark(_Bar):
    number: int


class _Answer(_Bar):
    yes: bool


class _Page(BaseModel):
    conditions: list[str]
    marks: list[_Mark]


class _Answered(BaseModel):
    conditions: list[str]  # of the page that was answered last
    time: str
    answers: list[_Answer]


# Both files: by symbol, then by the name of the setup.
_PAGES = TypeAdapter(dict[str, dict[str, _Page]])
_ANSWERS = TypeAdapter(dict[str, dict[str, _Answered]])


def _read[T](path: Path, kind: TypeAdapter[T]) -> T:
    try:
        return kind.validate_json(path.read_bytes() if path.exists() else b"{}")
    except ValidationError:
        raise SetupLabError(
            f"{path} is damaged, so it was left as it is: move the file aside, then try again."
        ) from None
    except OSError as error:
        raise SetupLabError(f"{path} cannot be read: {error}.") from None


def _said(text: str) -> dict[int, bool]:
    """Each number with its answer: a yes or no is for the numbers before it, or all come after."""
    words = [w for w in re.split(r"[\s,;:]+", text.lower().rstrip(" .")) if w and w != "and"]
    if not words:
        raise SetupLabError(f"There is no answer in the text: {HOW}.")
    if words[0] in ("yes", "no"):
        words.reverse()  # "yes 1 2, no 3" reads as "3 no, 2 1 yes"
    answers: dict[int, set[bool]] = {}
    waiting: list[int] = []
    for word in words:
        if re.fullmatch(r"[0-9]{1,9}", word):
            waiting.append(int(word))
        elif word not in ("yes", "no"):
            raise SetupLabError(f'"{cut(word, 30)}" is not a number, yes or no: {HOW}.')
        elif not waiting:
            raise SetupLabError(f'A "{word}" has no number: {HOW}.')
        else:
            for number in waiting:
                answers.setdefault(number, set()).add(word == "yes")
            waiting = []
    if waiting:
        raise SetupLabError(f"No yes or no for {_listed(waiting)}: {HOW}.")
    if both := [number for number, given in answers.items() if len(given) > 1]:
        raise SetupLabError(f"Both yes and no for {_listed(both)}, so nothing was stored.")
    return {number: True in given for number, given in answers.items()}


def _listed(items: list) -> str:
    return cut(", ".join(map(str, items)), LIST_CHARS)


def _no_page(pages: dict[str, dict[str, _Page]], symbol: str, name: str) -> str:
    kept = [f'"{cut(n, NAME_CHARS)}" on {s}' for s, named in pages.items() for n in named]
    return " ".join(
        [
            f'No page of the setup "{cut(name, NAME_CHARS)}" on {cut(symbol, NAME_CHARS)} is kept.',
            *([f"The kept pages are: {_listed(kept).rstrip('.')}."] if kept else []),
            "Ask to see the setup first.",
        ]
    )


def _store(symbol: str, name: str, text: str) -> tuple[_Page, list[str], dict[int, bool]]:
    """The page, the numbers whose earlier answer was replaced, and every kept answer by `ts`."""
    pages = _read(state_dir() / PAGES_FILE, _PAGES)
    page = pages.get(symbol, {}).get(name)
    if page is None:
        raise SetupLabError(_no_page(pages, symbol, name))
    said = _said(text)
    marks = {mark.number: mark for mark in page.marks}
    if unknown := [number for number in said if number not in marks]:
        raise SetupLabError(f"Not on the page: {_listed(unknown)}, so nothing was stored.")
    path = state_dir() / ANSWERS_FILE
    with locked(path, SetupLabError):
        book = _read(path, _ANSWERS)
        earlier = book.get(symbol, {}).get(name)
        answers = {answer.ts: answer for answer in earlier.answers} if earlier else {}
        replaced = []
        for number, yes in sorted(said.items()):
            mark = marks[number]
            if old := answers.get(mark.ts):
                replaced.append(f"{number} (was {'yes' if old.yes else 'no'})")
            answers[mark.ts] = _Answer(ts=mark.ts, group=mark.group, missed=mark.missed, yes=yes)
        book.setdefault(symbol, {})[name] = _Answered(
            conditions=page.conditions,
            time=datetime.now(UTC).isoformat(timespec="seconds"),
            answers=[answers[ts] for ts in sorted(answers)],
        )
        write_whole(path, _ANSWERS.dump_json(book, indent=2))
    return page, replaced, {ts: answer.yes for ts, answer in answers.items()}


def _wanted_misses(marks: list[_Mark]) -> list[str]:
    missed = [mark.missed or "" for mark in marks]
    lines = []
    for name in dict.fromkeys(missed):
        count = missed.count(name)
        misses = "near miss" if count == 1 else "near misses"
        lines.append(f"{count} {misses} you want missed only '{cut(name, NAME_CHARS)}'.")
    return lines


def _summary(page: _Page, answers: dict[int, bool]) -> list[str]:
    """What the owner said about the charts of this page, also in an earlier call."""
    lines = []
    for group, title in (
        (MATCH, "Matches"),
        (NEAR_MISS, "Near misses"),
        (ORDINARY_DATE, "Ordinary dates"),
    ):
        answered = [m for m in page.marks if m.group == group and m.ts in answers]
        wanted = [m for m in answered if answers[m.ts]]
        lines.append(f"{title} with a yes: {len(wanted)} of {len(answered)} answered.")
        if group == NEAR_MISS:
            lines += _wanted_misses(wanted)
    silent = [mark.number for mark in page.marks if mark.ts not in answers]
    lines.append(
        f"Without an answer: {_listed(silent)}." if silent else "Every chart has an answer."
    )
    return lines


def answer_setup(name: str, text: str, *, symbol: str) -> str:
    """Keep the owner's yes or no to the numbered charts of `confirm_setup`, and count them.

    `text` is like "1 2 3 yes, 4 no". When the owner says "1, 2 and 5 are right, 3 is not what I
    mean.", pass "1 2 5 yes, 3 no". A mistake in the text is named, and then nothing is stored.
    """
    name, symbol = one_line(name), one_line(symbol)
    try:
        page, replaced, answers = _store(symbol, name, text)
    except SetupLabError as error:
        return str(error)
    except OSError as error:
        return f"The answers were not stored in {state_dir() / ANSWERS_FILE}: {error}."
    return "\n".join(
        [
            f"Answers kept for {cut(name, NAME_CHARS)} on {cut(symbol, NAME_CHARS)}.",
            *([f"Replaced the earlier answer to {', '.join(replaced)}."] if replaced else []),
            *_summary(page, answers),
            "Now ask for the numbers with setup_lab.",
        ]
    )


def agreement(table: pd.DataFrame, ts: pd.Series, *, symbol: str, name: str) -> list[str]:
    """How the conditions in `table`, one row per bar of `ts`, agree with the earlier answers."""
    try:
        entry = _read(state_dir() / ANSWERS_FILE, _ANSWERS).get(symbol, {}).get(name)
    except SetupLabError as error:
        return [f"The rule was not checked against your earlier answers. {error}"]
    if entry is None:
        return []
    row_of = {int(stamp): row for row, stamp in enumerate(ts)}
    here = [answer for answer in reversed(entry.answers) if answer.ts in row_of]
    differ = []
    for answer in here:
        met = table.iloc[row_of[answer.ts]]
        if bool(met.all()) != answer.yes:
            failed = ", ".join(f"'{cut(each, NAME_CHARS)}'" for each in met.index[~met])
            said = (
                f"you said yes; False there: {failed}."
                if answer.yes
                else "you said no; the rule still marks this day."
            )
            differ.append(cut(f"{day(answer.ts)}: {said}", LINE_CHARS))
    total, gone = len(entry.answers), len(entry.answers) - len(here)
    lines = [
        f"The new rule agrees with {len(here) - len(differ)} of your {total} earlier "
        f"{'answer' if total == 1 else 'answers'}."
    ]
    if gone:
        bars = "1 answered bar is" if gone == 1 else f"{gone} answered bars are"
        lines.append(f"{bars} no longer in the data.")
    if len(differ) > DIFFERENCES:
        lines.append(f"{len(differ)} answers differ; the newest {DIFFERENCES}:")
    return lines + differ[:DIFFERENCES]
