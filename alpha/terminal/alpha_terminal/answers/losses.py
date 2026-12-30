"""Whether an answer calls a number a loss, and the note when the stored figure was a gain.

Why it is built this way: a loss is stored below zero and told without a sign, so the sign of a
stored figure is dropped after a word of loss. That alone lets a gain pass as a loss. Only a word
that stands right before the number, or heads its row or column, says that the number itself is a
loss: "the market fell and run 1 made 1.5%" does not. A sentence that denies the loss is not judged.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from alpha_terminal.answers.facts import Fact
from alpha_terminal.answers.owners import sentence_before
from alpha_terminal.answers.tables import cell_at

_ANYWHERE = re.compile(r"\b(?:fall|fell|lost|loses|loss|drawdown|down|dropped)\b", re.IGNORECASE)
_HEAD = re.compile(r"loss(?:es)?\b", re.IGNORECASE)
# "Lost to", "down from" and "dropped below" name a level, and a stop loss is a setting.
_GOVERNS = re.compile(
    r"\b(?:lost|loses|down|fell|dropped"
    r"|(?<!stop[ -])loss\s+(?:was|of(?:\s+(?:the\s+)?(?:rule|strategy|market|holding))?))"
    r"(?:\s+(?:about|around|roughly|nearly|only|almost|some|over|an?|is|was|money))*\s*$",
    re.IGNORECASE,
)
_AFTER = re.compile(r"\s*was\s+(?:lost|the\s+(?:whole\s+|total\s+)?loss)\b", re.IGNORECASE)
_DENIED = re.compile(r"\b(?:(?:can)?not|never|no|without|would|if)\b|n['’]t\b", re.IGNORECASE)


def _under_loss(text: str, start: int) -> bool:
    cell = cell_at(text, start)
    return bool(cell and (_HEAD.match(cell.row_head) or _HEAD.match(cell.column_head)))


def may_be_loss(text: str, start: int, end: int) -> bool:
    """A word of loss stands before the number, or "was lost" right after it, so a stored loss may
    be written without its sign."""
    said = _ANYWHERE.search(sentence_before(text, start)) or _AFTER.match(text, end)
    return bool(said) or _under_loss(text, start)


def _is_loss(text: str, start: int) -> bool:
    before = sentence_before(text, start)
    word = _GOVERNS.search(before)
    if word:
        return not _DENIED.search(before[: word.start()])
    return _under_loss(text, start)


def _is_gain(fact: Fact) -> bool:
    # The account at the start and at the end is an amount, not a gain.
    made = fact.topic == "return" or fact.topic == "profit" and fact.key not in ("start", "end")
    return made and fact.value > 0


def gain_told_as_loss(
    written: str, text: str, start: int, fits: Sequence[Fact], sides: set[str]
) -> str | None:
    """The note on a stored gain that is called a loss. `fits` are the facts of this value in the
    runs that are named; None when one of them is no gain, because the words may mean that one."""
    if not fits or not all(_is_gain(fact) for fact in fits) or not _is_loss(text, start):
        return None
    fact = next((f for f in fits if not f.side or f.side in sides), fits[0])
    return f"{written} is the right size, but it was a gain: {fact.label}."
