"""Whether a difference is written the right way round: "run 3 beat holding by 22.6 points".

Why it is built this way: a difference is compared by its size, and "beat" in the place of "was
below" turns the answer around. Only one plain shape is judged: a run, a word such as "beat" or
"lower than", then holding or a second run, or the same with holding first. "The rule" is the run
when the answer is about one run only. Every other sentence is left alone, and so is one with a word
of loss or a worst fall, where "more" may mean worse.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from alpha_terminal.answers.facts import Fact
from alpha_terminal.answers.owners import NUMBER, RUN, RUNS, sentence_after, sentence_before
from alpha_terminal.answers.tables import cell_at

# "In the market" tells when the run held something: that is not holding.
_HOLDING = (
    r"\b(?:holding(?:\s+the\s+market)?|buy(?:ing)?[\s-]+and[\s-]+hold(?:ing)?"
    r"|(?<!\bin )(?<!\binto )(?<!\bon )(?<!\bout of )the\s+market)\b(?!\s+(?:period|time))"
)
_THE_RUN = r"\b(?:the\s+rule|the\s+strategy|it)\b"
COMPARED = (
    r"\b(?:beat|(?:more|higher|better|less|lower|worse)(?:\s+a\s+year)?\s+than|above|ahead\s+of"
    r"|outperformed|below|behind|trailed|lagged|underperformed)\b"
)


def _shape(party: str) -> re.Pattern[str]:
    words = rf"(?:(?!{party}).)*?"
    return re.compile(
        rf"(?P<one>{party})(?P<ahead>{words})(?P<word>{COMPARED})(?P<gap>{words})(?P<two>{party})",
        re.IGNORECASE,
    )


_SHAPE = _shape(rf"(?:{RUNS}|{_HOLDING})")
_SHAPE_OF_ONE = _shape(rf"(?:{RUNS}|{_HOLDING}|{_THE_RUN})")
_UPWARD = re.compile(r"beat|more|higher|better|above|ahead|outperformed", re.IGNORECASE)
_UNCLEAR = re.compile(
    r"\b(?:not|never|no|neither|if|would|random|earlier|recent|fall|fell|down|dropped|drawdown"
    r"|los(?:t|e|es|s|ses|ing))\b|n't\b",
    re.IGNORECASE,
)
_NO_SIGN = ("fall", "avgloss", "maxloss", "grossloss")


def _shape_of(text: str, start: int, end: int, only: int | None) -> re.Match[str] | None:
    """The comparison this number measures: it stands before the word, or after "holding by"."""
    before = sentence_before(text, start)
    said = before + text[start:end] + sentence_after(text, end)
    if cell_at(text, start) or _UNCLEAR.search(said):
        return None
    at, past = len(before), len(before) + end - start
    named = {int(n) for run in RUN.findall(said) for n in re.findall(r"\d+", run)}
    pattern = _SHAPE_OF_ONE if only and named <= {only} else _SHAPE
    for shape in pattern.finditer(said):
        inside = shape.end("one") <= at and past <= shape.start("word")
        if inside and not NUMBER.search(said[past : shape.start("word")]):
            return shape
        if shape.end() <= at and re.fullmatch(r"\s+by\s+[a-z\s$]*", said[shape.end() : at], re.I):
            return shape
    return None


def _party(name: str, only: int | None) -> int | str | None:
    if re.fullmatch(_THE_RUN, name, re.IGNORECASE):
        return only
    numbers = re.findall(r"\d+", name)
    return int(numbers[-1]) if numbers else "holding"


def _owner(fact: Fact) -> int | str | None:
    return {"holding": "holding", "": fact.run}.get(fact.side)


def wrong_direction(
    text: str, start: int, end: int, size: str, fits: Sequence[Fact], only: int | None = None
) -> str | None:
    """The note on a difference of the right size that is written the wrong way round. `fits` are
    the differences of this size, `only` the run of an answer about one run; None when one of them
    fits, or when the sentence is not clear."""
    shape = _shape_of(text, start, end, only)
    if not shape:
        return None
    one, two = shape["one"], shape["two"]
    asked = (_party(one, only), _party(two, only))
    rises = []
    for first, second in (fact.pair for fact in fits if fact.pair):
        owners = (_owner(first), _owner(second))
        if owners not in (asked, asked[::-1]):
            continue
        if first.topic in _NO_SIGN:
            return None
        rise = first.value - second.value
        rises.append(rise if owners == asked else -rise)
    upward = bool(_UPWARD.match(shape["word"]))
    if not rises or any(rise == 0 or (rise > 0) == upward for rise in rises):
        return None
    was = "lower" if upward else "higher"
    return f"{size} is the right size, but {one.lower()} was {was} than {two.lower()}."
