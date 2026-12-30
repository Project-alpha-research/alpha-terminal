"""How many tries an answer gives, in the ways people write it.

Why it is built this way: the count of tries says how much luck a result may hold, so an answer must
give it, and "the third rule I tried" gives it as well as "3 tries". A later test on the same market
makes the count higher without making the answer wrong, so each number fits that lies between the
count of the run and the highest count that the ledger has for its market since. A lower number
never fits.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from alpha_terminal.answers.markets import markets_in
from alpha_terminal.answers.names import NUMBER_WORD, counts_tries
from alpha_terminal.answers.owners import runs_named, sentence_after, sentence_before
from alpha_terminal.answers.tables import cell_at
from alpha_terminal.engine.trials import is_at_market, own_rows
from alpha_terminal.reports.words import market_parts

_TRIES = r"\b(?:tries|trials|try count)\b"
_UNITS = (
    *("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
    *("eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen"),
    *("eighteen", "nineteen"),
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_WORDS = {word: value for value, word in enumerate(_UNITS, 1)}
_WORDS |= {word: value for value, word in zip(range(20, 100, 10), _TENS, strict=True)}
_LARGE = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_ORDINALS = (
    *("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"),
    *("tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth"),
    *("seventeenth", "eighteenth", "nineteenth", "twentieth"),
)
_IN_WORDS = rf"{NUMBER_WORD}(?:[\s-]+(?:and[\s-]+)?{NUMBER_WORD})*"
_COUNT = rf"(?<![\w.,-])(?P<n>\d+(?:,\d{{3}})*|{_IN_WORDS})"
_EARLIER = r"(?:earlier|previous|prior)"
_ADJECTIVE = r"(?:(?:different|separate|such|other)\s+)?"
_NOUN = r"(?:try|trial|test|attempt|rule|idea|version)"
_FORMS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        rf"{_COUNT}(?=\s+{_ADJECTIVE}(?:tries|trials|tests|attempts|versions)\b)",
        # Any words may stand between a number in digits and its "tries": "14 of my own tries".
        rf"(?<![\d.,])(?P<n>\d+)(?![\d.,]*\d)(?=[^\d\n]{{0,20}}{_TRIES})",
        rf"{_TRIES}[^\d\n]{{0,10}}(?P<n>\d+)(?![\d.,]*\d)",
        # "The third try" and "the 3rd rule I tried", but not "every third test".
        rf"(?<!\bevery )(?<!\beach )\b(?P<n>\d+(?=(?:st|nd|rd|th)\b)|{'|'.join(_ORDINALS)})"
        rf"(?:st|nd|rd|th)?\s+(?:and\s+last\s+)?{_ADJECTIVE}{_NOUN}\b",
        # "Try 3", but not "I would try 3 other markets".
        rf"(?<!\bto )(?<!\bwould )(?<!\bwill )\b{_NOUN}\s+(?:(?:number|no\.?)\s+|\#\s*)?"
        rf"(?P<n>\d+|{_IN_WORDS})"
        r"(?=\s*(?:$|[.,;:!?)|](?!\d)|\n|\b(?:on|of|for|in|with|is|was|and)\b))",
    )
)
_BEFORE_IT = re.compile(rf"{_COUNT}(?=\s+{_EARLIER}\s+(?P<noun>{_NOUN}s?|tries)\b)", re.IGNORECASE)
_TESTED = re.compile(
    rf"{_COUNT}(?=\s+{_ADJECTIVE}(?:rules|ideas|times"
    r"(?!\s+(?:the|as|more|less|higher|lower|an?|per|each|every|its|in\s+a\s+row)\b))\b)",
    re.IGNORECASE,
)
_TESTED_WORD = re.compile(r"\b(?:tested|tried)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Said:
    """One number of tries in the answer."""

    values: frozenset[int]  # "2 earlier tries" may leave the last one out, so it is 2 or 3
    start: int
    markets: frozenset[str]  # that its sentence, or its row and column, names
    runs: frozenset[int]  # whose cell it stands in; empty in a sentence


def _value(written: str) -> int:
    written = written.lower().replace(",", "")
    if written.isdigit():
        return int(written)
    if written in _ORDINALS:
        return _ORDINALS.index(written) + 1
    total = 0
    for word in re.findall(r"[a-z]+", written):
        total = max(total, 1) * _LARGE[word] if word in _LARGE else total + _WORDS.get(word, 0)
    return total


def _found(scanned: str) -> Iterator[tuple[re.Match[str], int]]:
    """Each number of tries, and how many more it may mean."""
    for form in _FORMS:
        for found in form.finditer(scanned):
            yield found, 0
    for found in _BEFORE_IT.finditer(scanned):
        rule_or_idea = found["noun"].lower().startswith(("rule", "idea"))
        if not rule_or_idea or _says_tested(scanned, found):
            yield found, 1
    for found in _TESTED.finditer(scanned):
        if _says_tested(scanned, found):
            yield found, 0
    for found in re.finditer(r"(?<![\d.,])(?P<n>\d+)(?![\d.,]*\d)", scanned):
        cell = cell_at(scanned, found.start())
        heads = f"{cell.row_head}\n{cell.column_head}" if cell else ""
        if counts_tries(scanned, *found.span()) or re.search(_TRIES, heads, re.IGNORECASE):
            yield found, 0


def _says_tested(text: str, found: re.Match[str]) -> bool:
    sentence = f"{sentence_before(text, found.start())} {sentence_after(text, found.end())}"
    return bool(_TESTED_WORD.search(sentence))


def said_tries(visible: str, scanned: str, rows: Sequence[Mapping]) -> list[Said]:
    """Every number of tries in the answer. `scanned` is the text with blanks for run numbers."""
    markets = {market_parts(row)[0] for row in rows}
    said = []
    for found, more in _found(scanned):
        start, end = found.span("n")
        value, cell = _value(found["n"]), cell_at(visible, start)
        around = sentence_before(visible, start) + sentence_after(visible, start)
        around += f"\n{cell.column_head}" if cell else ""
        said.append(
            Said(
                frozenset({value, value + more}),
                start,
                frozenset(markets_in(around, markets)),
                frozenset(runs_named(visible, scanned, start, end) if cell else ()),
            )
        )
    return said


def _tries_of(row: Mapping) -> int | None:
    return (row.get("readings") or {}).get("alphaTrialCount")


def _highest(row: Mapping, rows: Sequence[Mapping]) -> int:
    """The highest count that a run on the same market has, from this one on."""
    market = str(row.get("market") or "")
    later = own_rows([one for one in rows if one["run_index"] > row["run_index"]])
    at_it = [row, *(one for one in later if is_at_market(one, market))]
    return max(_tries_of(one) or 0 for one in at_it)


def tries_for(said: Sequence[Said], row: Mapping, rows: Sequence[Mapping]) -> set[int]:
    """The places in the answer that give the number of tries of this run."""
    lowest = _tries_of(row)
    if lowest is None or not said:
        return set()
    highest, market = _highest(row, rows), market_parts(row)[0]
    return {
        one.start
        for one in said
        if (not one.markets or market in one.markets)
        and (not one.runs or row["run_index"] in one.runs)
        and any(lowest <= value <= highest for value in one.values)
    }
