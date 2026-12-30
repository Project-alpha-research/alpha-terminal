"""Which party the own clause of a number names: the run, holding, random dates or one part.

Why it is built this way: "holding made 9.6% and run 1 made 1.5%" names both in one sentence, so the
sentence cannot say that the two figures were swapped. The clause can. An opening phrase such as "In
the recent part," belongs to the clause after it, and in a table the head of the column and the
first cell of the row are the clause. A clause that names nobody, or the run and holding both, is
not judged here: there the sentence decides. The same holds for a topic of which the run keeps no
figure of that party, because then nothing on record says that the label is wrong.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from alpha_terminal.answers.direction import COMPARED
from alpha_terminal.answers.facts import Fact
from alpha_terminal.answers.names import NUMBER_WORD
from alpha_terminal.answers.owners import NUMBER, OWN_END, RUNS, sentence_after, sentence_before
from alpha_terminal.answers.tables import cell_at

_JUDGED = ("return", "sharpe", "fall", "trades")
_THE_RUN = rf"(?:{RUNS}|\bthe\s+(?:rule|strategy)\b)"
# "Holding for 8 days" and "in the market" tell what the rule did, so they name nobody.
_HOLDING = (
    r"(?:\bbuy(?:ing)?[\s-]+and[\s-]+hold(?:ing)?\b"
    rf"|\bholding\b(?![\s-]+(?:for\b|period|time\b|\d|{NUMBER_WORD}\b))"
    r"|\bthe\s+market\b(?=\s+(?:made|lost|rose|fell|had|itself)\b)"
    r"|(?<!\bout )\bof\s+the\s+market\b)"
)
# An earlier run, "a day earlier" and "earlier than" are not the earlier part.
_PART = (
    r"(?<!\bmost )(?<!\bmore )(?<!\bday )(?<!\bdays )(?<!\bbar )(?<!\bbars )\b{}\b"
    r"(?!\s+(?:than|runs?|tests?|tries|trials|looks?|versions?|rules?|ideas?|answers?)\b)"
)
_NAMES = {
    "run": _THE_RUN,
    "holding": _HOLDING,
    "random": r"\brandom[\s-]+dates?\b",
    "earlier": _PART.format("earlier"),
    "recent": _PART.format("recent"),
}
_HEADS = {
    **_NAMES,
    "run": rf"{RUNS}|\b(?:rule|strategy)\b",
    "holding": rf"{_HOLDING}|^\W*(?:the\s+)?(?:market|hold)\b|\bbuy\s*&\s*hold\b",
}
_OWNERS = {
    "holding": "holding's",
    "random": "the random dates'",
    "earlier": "the earlier part's",
    "recent": "the recent part's",
}
_WHOLE = re.compile(r"\b(?:whole|overall|all\s+(?:the\s+)?years)\b", re.IGNORECASE)
# "2 of the 7 trades were in the recent part": the 7 are all of them.
_OF_ALL = re.compile(r"\bof\s+(?:the|its|all|all\s+the)\s*$", re.IGNORECASE)
_OPENING = re.compile(r"\s*(?:in|on|over|during|for|across|at|with|within)\b", re.IGNORECASE)
# "Run 1 and holding made 1.5% and 9.6%" is one clause with two names.
_ONE_SUBJECT = re.compile(
    rf"((?:^\W*|[,;:]\s*|\b(?:of|for|both|but|and)\s+)(?:{_THE_RUN}|{_HOLDING})\s+)and"
    rf"(?=\s+(?:{_THE_RUN}|{_HOLDING}))",
    re.IGNORECASE,
)
# After these words stands what the number is compared with, or an aside with its own figures.
_NOT_ITS_OWN = re.compile(
    rf"{COMPARED}|\bthan\b|\bcompared\s+(?:with|to)\b|\bwhereas\b|\bwith(?=\s+\S*\d)"
    r"|\((?=[^)]*(?:\d|$))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Party:
    """Whom a number is written under, and which sides its figure cannot come from."""

    owner: str  # "holding's", or "" for the run itself and for a clause that is not judged
    asked: frozenset[str]
    strangers: frozenset[str]
    known: Sequence[Fact]

    def takes(self, fact: Fact) -> bool:
        if fact.pair or fact.topic not in _JUDGED or fact.side not in self.strangers:
            return True
        return not any(
            (own.run, own.topic) == (fact.run, fact.topic) and own.side in self.asked
            for own in self.known
        )


def _named(words: str, names: dict[str, str]) -> set[str]:
    return {party for party, name in names.items() if re.search(name, words, re.IGNORECASE)}


def _before(visible: str, scanned: str, start: int) -> str:
    """The words of the clause before the number, with the opening phrase that belongs to it."""
    before = _ONE_SUBJECT.sub(r"\1 & ", sentence_before(visible, start))
    ends = list(OWN_END.finditer(before))
    if not ends:
        return before
    last = ends[-1]
    if last.group() == ",":
        opens = ends[-2].end() if len(ends) > 1 else 0
        first = start - len(before)
        phrase = scanned[first + opens : first + last.start()]
        if _OPENING.match(phrase) and not NUMBER.search(phrase):
            return before[opens:]
    return before[last.end() :]


def clause_at(visible: str, scanned: str, start: int, end: int) -> tuple[set[str], str]:
    """The parties that the clause of a number names, and its words."""
    cell = cell_at(visible, start)
    if cell:
        own = visible[:start].rpartition("|")[2], re.split(r"[|\n]", visible[end:], maxsplit=1)[0]
        heads = (cell.column_head, cell.row_head)
        named = _named(" ".join(own), _NAMES).union(*(_named(head, _HEADS) for head in heads))
        return named, " ".join((*heads, *own))
    before = _before(visible, scanned, start)
    after = OWN_END.split(sentence_after(visible, end), maxsplit=1)[0]
    named = _named(f"{before} # {after}", _NAMES)
    if not {"run", "holding"} <= named:
        named = _named(f"{before} # {_NOT_ITS_OWN.split(after, maxsplit=1)[0]}", _NAMES)
    return named, f"{before} # {after}"


def party_at(visible: str, scanned: str, start: int, end: int, known: Sequence[Fact]) -> Party:
    """Whom the clause of this number names. `scanned` is the same text with blanks for what is
    not a figure, `known` the figures of the runs."""
    named, words = clause_at(visible, scanned, start, end)
    if not named or {"run", "holding"} <= named:
        return Party("", frozenset(), frozenset(), known)
    others = named - {"run"}
    strangers = {"", "holding", "random"} - others
    whole = _WHOLE.search(words) or _OF_ALL.search(visible[:start])
    if not others or whole and "holding" not in others:
        strangers.discard("")
    owner = next((words for side, words in _OWNERS.items() if side in others), "")
    if {"earlier", "recent"} <= others:  # which of the two is for the sentence to say
        owner = ""
    return Party(owner, frozenset(others or {""}), frozenset(strangers), known)
