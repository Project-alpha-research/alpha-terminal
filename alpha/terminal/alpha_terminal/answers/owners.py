"""Whose figure a number is: the run, the side or the part of a run that its sentence names.

Why it is built this way: a right number beside the wrong run is as wrong as an invented one, so the
checker asks here who owns a place in the text. In a table the names stand in the row and in the
head of the column (`tables`). In a sentence the nearest name counts, and two runs that are named
before their numbers own them in turn, pair by pair. A run that ended with an error owns no number
(`failures` reads whether the answer says so itself).
"""

from __future__ import annotations

import re

from alpha_terminal.answers.facts import sides_named
from alpha_terminal.answers.tables import cell_at

# "runs 12, 15 and 18" is a list; after "run 12," the next number is a figure. In "it runs
# 42 trades" the number is a figure too.
RUNS = r"\bruns\s+(?:\d+(?:,\s*\d+)*,?\s+and\s+)?\d+\b(?!\s+(?:trades?|bars|tries)\b)|\brun\s+\d+"
RUN = re.compile(RUNS, re.IGNORECASE)
NUMBER = re.compile(r"(?<![\w.,])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w%]|\.\d)")
# "0.52 in run 18": the run that follows a figure owns it.
_RUN_AFTER = re.compile(
    r"\s*(?:a year|trades?|tries|bars)?\s*(?:\(|(?:in|of|for)\s+)(run\s+\d+)", re.IGNORECASE
)
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n")
# Where the words that belong to a number end: "2.4% in the earlier part and -0.6% in the recent".
# Another number does not end them: "-0.6% a year over 2 trades in the recent part". Nor does the
# "and" of "buying and holding".
OWN_END = re.compile(
    r"[;:]|,(?!\d)|(?<!\bbuy[\s-])(?<!\bbuying[\s-])\band\b|\b(?:but|while|against|beside|versus|vs)\b",
    re.IGNORECASE,
)
# What may stand between the two figures of a pair, and the name of what each one counts.
_UNIT = r"(?:a\s+year|(?:(?:winning|losing)\s+)?trades?|tries|trials|bars|points?|wins|losses)"
_PAIRED = re.compile(
    rf"\s*(?P<unit>{_UNIT})?\s*(?P<word>against|versus|vs\.?|and)"
    r"\s+(?:(?:only|just|about|a|an)\s+)?",
    re.IGNORECASE,
)
_UNIT_AFTER = re.compile(rf"\s*({_UNIT})\b", re.IGNORECASE)
# These words after a pair say that its figures are of two sides, not of two runs.
_TWO_SIDES = re.compile(
    r"\b(?:hold|holding|held|random|earlier\b.*\brecent|recent\b.*\bearlier)\b", re.IGNORECASE
)
# "Compared with run 1, run 2 had ...": the figures begin with run 2.
_TURNED = re.compile(r"\b(?:compared\s+(?:with|to)|against|beside|unlike)\s+$", re.IGNORECASE)
# "..., and run 2 had 41 trades against 57": run 2 begins a clause of its own.
_NEW_CLAUSE = re.compile(r"(?:\b(?:and|but|while|whereas)|[,;])\s+$", re.IGNORECASE)


def sentence_before(text: str, at: int) -> str:
    return SENTENCE_END.split(text[:at])[-1]


def sentence_after(text: str, at: int) -> str:
    return SENTENCE_END.split(text[at:], maxsplit=1)[0]


def sides_around(text: str, start: int, end: int) -> set[str]:
    """The sides named in the sentence of a number, or in its row and the head of its column."""
    cell = cell_at(text, start)
    if cell:
        row = text[:start].rpartition("\n")[2]
        return sides_named(f"{row} {cell.column_head}", text[end:].partition("\n")[0])
    after = sentence_after(text, end)
    own_words = OWN_END.split(after, maxsplit=1)[0]
    return sides_named(sentence_before(text, start), after, own_words)


def numbers_of_runs(said: str) -> set[int]:
    """The runs that these words name."""
    return _numbers(" ".join(RUN.findall(said)))


def _numbers(said: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", said)}


def _is_pair(scanned: str, first: re.Match[str], second: re.Match[str]) -> bool:
    """Two figures of one kind that are set side by side: "A against B" or "A and B"."""
    between = _PAIRED.fullmatch(scanned, first.end(), second.start())
    one, two = first.group(), second.group()
    if not between or one.endswith("%") != two.endswith("%"):
        return False
    if between["word"].lower() == "and" and ("." in one) != ("." in two):
        return False  # "57 trades and 1.24": a count and a ratio
    after = _UNIT_AFTER.match(scanned, second.end())
    if between["unit"] and after and between["unit"].lower() != after.group(1).lower():
        return False
    rest = NUMBER.split(sentence_after(scanned, second.end()), maxsplit=1)[0]
    return not _TWO_SIDES.search(rest)


def _place_in_pair(scanned: str, begin: int, start: int) -> int | None:
    """0 or 1 for the first or the second figure of a pair, None for a figure in no pair. Figures
    are read from `begin` on, the end of the names of the two runs."""
    end = start + len(sentence_after(scanned, start))
    figures = list(NUMBER.finditer(scanned, begin, end))
    at = 0
    while at < len(figures):
        pair = at + 1 < len(figures) and _is_pair(scanned, figures[at], figures[at + 1])
        if at and scanned[figures[at - 1].end() : figures[at].start()].strip() == ",":
            pair = False  # the end of a longer list
        for place, one in enumerate(figures[at : at + 1 + pair]):
            if one.start() == start:
                return place if pair else None
        at += 1 + pair
    return None


def _in_own_pair(scanned: str, last: re.Match[str], start: int, place: int) -> bool:
    """The pair of this figure is the first thing that the run named last tells of itself, as in
    "Run 1 made 4.6% a year, and run 2 had 41 trades against 57"."""
    between = scanned[last.end() : start]
    starts_it = len(NUMBER.findall(between)) == place and not re.search(r"[,;:]", between)
    return starts_it and bool(_NEW_CLAUSE.search(scanned[: last.start()]))


def _in_turn(visible: str, scanned: str, start: int) -> set[int]:
    """The runs whose turn it is, as in "Run 2 did worse than run 1: -3.3% against 1.5%". With two
    runs each pair of figures starts the turn again, also after figures between the two names: its
    second figure belongs to the second run, its first may belong to both. A figure in no pair
    belongs to the runs named with no number between them. With more runs the first owns the first
    number after them, and so on; empty beyond the last."""
    first = start - len(sentence_before(visible, start))
    names = list(RUN.finditer(visible, first, start))
    group: list[int] = []
    order: list[int] = []  # every run of the sentence so far
    end = first
    for found in names:
        if NUMBER.search(scanned[end : found.start()]):
            group = []
        numbers = [int(n) for n in re.findall(r"\d+", found.group())]
        group += numbers
        order += [n for n in numbers if n not in order]
        end = found.end()
    named = _numbers(names[-1].group())
    if len(order) == 2:
        place = _place_in_pair(scanned, end, start)
        if place is None:
            return set(group)
        if len(group) == 1 and _in_own_pair(scanned, names[-1], start, place):
            compared = place == 1 and not re.search(r"\band\b[^\d]*$", scanned[:start])
            return set(order) - named if compared else named
        if _TURNED.search(visible[first : names[0].start()]):
            order.reverse()
        # The first figure of a swapped pair is not named beside the second: one note says it.
        return {order[1]} if place == 1 else set(order)
    turn = len(NUMBER.findall(scanned[end:start]))
    return named | ({group[turn]} if len(group) > 1 and turn < len(group) else set())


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
    return _in_turn(visible, scanned, start) if RUN.search(before) else set()


def failed_owner(
    visible: str, start: int, end: int, named: set[int], failed: set[int]
) -> int | None:
    """The failed run a number stands under, when its sentence or its cell names no other run."""
    if not cell_at(visible, start):
        named = numbers_of_runs(sentence_before(visible, start) + visible[start:end])
        named |= numbers_of_runs(sentence_after(visible, end))
    return min(named) if named and named <= failed else None
