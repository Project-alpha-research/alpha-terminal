"""Whose figure a number is: the run, the side or the part of a run that its sentence names.

Why it is built this way: a right number beside the wrong run is as wrong as an invented one, so the
checker asks here who owns a place in the text. In a table the names stand in the row and in the
head of the column (`tables`). In a sentence the nearest name counts, and two runs that are named
before their numbers own them in turn. A run that ended with an error owns no number, and the
answer may say so itself.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from alpha_terminal.answers.facts import sides_named
from alpha_terminal.answers.tables import cell_at
from alpha_terminal.reports.words import market_parts

# "runs 12, 15 and 18" is a list; after "run 12," the next number is a figure. In "it runs
# 42 trades" the number is a figure too.
RUNS = r"\bruns\s+(?:\d+(?:,\s*\d+)*,?\s+and\s+)?\d+\b(?!\s+(?:trades?|bars|tries)\b)|\brun\s+\d+"
RUN = re.compile(RUNS, re.IGNORECASE)
NUMBER = re.compile(r"(?<![\w.,])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w%]|\.\d)")
# "0.52 in run 18": the run that follows a figure owns it.
_RUN_AFTER = re.compile(
    r"\s*(?:a year|trades?|tries|bars)?\s*(?:\(|(?:in|of|for)\s+)(run\s+\d+)", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n")
# Where the words that belong to a number end: "2.4% in the earlier part and -0.6% in the recent".
# Another number does not end them: "-0.6% a year over 2 trades in the recent part". Nor does the
# "and" of "buying and holding".
OWN_END = re.compile(
    r"[;:]|,(?!\d)|(?<!\bbuy[\s-])(?<!\bbuying[\s-])\band\b|\b(?:but|while|against|beside|versus|vs)\b",
    re.IGNORECASE,
)
_FAILED = re.compile(
    r"(?<!\bno )(?<!\bwithout )(?<!\bwithout an )(?<!\bwithout any )\berrors?\b"
    r"|\bfailed\b|\bstopped\b(?! out)|\bcrashed\b|\bbroke\b(?! even)|\bno results?\b",
    re.IGNORECASE,
)


def sentence_before(text: str, at: int) -> str:
    return _SENTENCE_END.split(text[:at])[-1]


def sentence_after(text: str, at: int) -> str:
    return _SENTENCE_END.split(text[at:], maxsplit=1)[0]


def sides_around(text: str, start: int, end: int) -> set[str]:
    """The sides named in the sentence of a number, or in its row and the head of its column."""
    cell = cell_at(text, start)
    if cell:
        row = text[:start].rpartition("\n")[2]
        return sides_named(f"{row} {cell.column_head}", text[end:].partition("\n")[0])
    after = sentence_after(text, end)
    own_words = OWN_END.split(after, maxsplit=1)[0]
    return sides_named(sentence_before(text, start), after, own_words)


def _numbers(said: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", said)}


def _in_turn(visible: str, scanned: str, start: int) -> set[int]:
    """The run whose turn it is, as in "Run 2 did worse than run 1: -3.3% against 1.5%": of the runs
    named with no number between them, the first owns the first number after them, the second the
    second. Empty for one run, and for a number beyond the last of them."""
    first = start - len(sentence_before(visible, start))
    group: list[int] = []
    end = first
    for found in RUN.finditer(visible, first, start):
        if NUMBER.search(scanned[end : found.start()]):
            group = []
        group += [int(n) for n in re.findall(r"\d+", found.group())]
        end = found.end()
    turn = len(NUMBER.findall(scanned[end:start]))
    return {group[turn]} if len(group) > 1 and turn < len(group) else set()


def runs_named(visible: str, scanned: str, start: int, end: int) -> set[int]:
    """The runs a number may belong to: the one right after it, else the one in the head of its
    column or in the first cell of its row, else the last one before it in its sentence or the one
    whose turn it is. Empty when none is named, or when the number is the old one of "up from".
    `scanned` is the same text with blanks for what is not a figure."""
    after = _RUN_AFTER.match(visible, end)
    if after:
        return _numbers(after.group(1))
    before = sentence_before(visible, start)
    if re.search(r"\b(?:up|down) from\s*$", before, re.IGNORECASE):
        return set()
    cell = cell_at(visible, start)
    for head in (cell.column_head, cell.row_head) if cell else ():
        runs = _numbers(" ".join(RUN.findall(head)))
        if len(runs) == 1:
            return runs
    named = RUN.findall(before)
    return _numbers(named[-1]) | _in_turn(visible, scanned, start) if named else set()


def failed_owner(
    visible: str, start: int, end: int, named: set[int], failed: set[int]
) -> int | None:
    """The failed run a number stands under, when its sentence or its cell names no other run."""
    if not cell_at(visible, start):
        named = _numbers(
            " ".join(RUN.findall(sentence_before(visible, start) + visible[start:end]))
        ) | _numbers(" ".join(RUN.findall(sentence_after(visible, end))))
    return min(named) if named and named <= failed else None


def names_market(text: str, market: str) -> bool:
    return bool(re.search(rf"(?<![\w/]){re.escape(market)}(?![\w/])", text))


def says_it_failed(text: str, run: int, row: Mapping) -> bool:
    """The answer says itself that this run failed: in a sentence that names the run or its market,
    or in any sentence when none names either."""
    sentences: Sequence[str] = _SENTENCE_END.split(text)
    market = market_parts(row)[0]
    own = [
        said
        for said in sentences
        if run in _numbers(" ".join(RUN.findall(said))) or names_market(said, market)
    ]
    return any(_FAILED.search(said) for said in own or sentences)
