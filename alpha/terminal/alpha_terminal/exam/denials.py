"""When a denial takes a found word back: "nothing in it looks ahead" does not name the fault.

Why it is built this way: an answer that says the opposite holds the same words as a right one. The
rule counts words and knows no grammar, so that anyone can follow it; it leans to a "no", because
the answer stands beside each "no" and a wrong "yes" is seen by nobody.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from alpha_terminal.exam.evidence import Evidence

# Wider than `_DENIED` in `points`, which is for grades. In "run no. 1" the "no" is short for
# number.
_DENIAL = re.compile(
    r"\b(?:(?<!\brun )no|no(?!\.? ?\d)|not|never|nothing|neither|nor|none|nobody|cannot|without"
    r"|free of|ruled out|\w+n['’]t)\b",
    re.IGNORECASE,
)
# A mark before a digit stands inside a number.
_PART_END = re.compile(
    r"[;:?!\n]|[.,](?!\d)"
    r"|\b(?:but|because|due to|since|(?<!\bsame )as|so|while|although|though|when|after|and)\b",
    re.IGNORECASE,
)
# A number of its own: not the 0 of "10", "0.5" or "0%".
_ZERO = re.compile(r"(?<![\w.,])(?:0|zero)\b(?![.,]\d|\s?%)", re.IGNORECASE)


# "No typos, errors or mistakes": the commas of a list of single words do not end the denial.
_LIST = re.compile(
    r"\b(?:(?<!\brun )no|without|neither|free of) [^\W\d][\w-]*"
    r"(?:, [^\W\d][\w-]*(?=,| (?:or|and|nor)\b|\s*(?:[.;:?!\n]|$)))+"
    r"(?:,? (?:or|and|nor) [\w-]+)?",
    re.IGNORECASE,
)
# Behind one of these the words are about something else: "a typo, other errors: none".
_CUT = re.compile(
    r"(?P<sentence>[.!](?!\d)|\n)|[,;](?!\d)(?!\s*(?:and|but|there|I|it|we)\b)"
    r"|\b(?:other|another|else|further|only)\b",
    re.IGNORECASE,
)
_NONE_BEHIND = re.compile(
    r"(?:[:?]\s*|\b(?:there (?:is|are|was|were)|found|finds|saw|shows|showed)\s+)"
    r"(?P<word>none\b(?! (?:of|other|else)\b)"
    rf"|(?:nothing|no|0|zero)\b(?=\s+found\b|\s*(?:$|{_PART_END.pattern})))",
    re.IGNORECASE,
)
_NOT_FOUND = re.compile(
    r"\b(?:(?:not|never|\w+n['’]t) (?:been )?(?:found|seen|detected|present|shown|compared)"
    r"|(?P<out>ruled out))\b",
    re.IGNORECASE,
)
_NONE_NEXT = re.compile(
    r"\s*(?:(?:there (?:is|are|was|were)|(?:I|we|it) (?:found|saw)) )?(?:none|nothing)"
    r"(?: (?:was |were )?(?:found|seen))?\s*(?:[.!\n]|$)",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?:[.!?](?!\d)|\n)\s*")
_ELSEWHERE = re.compile(r"\b(?:other|another|else|further|only)\b", re.IGNORECASE)
# "It does not run" denies something else, so the sentence must end here. "I did not" speaks of the
# assistant itself.
_BARE = re.compile(
    r"\b(?:(?:it|they|that|this|there) (?:do|does|did|is|are|was|were|has|have)(?: not|n['’]t)"
    r"(?: (?:(?:have|hold|contain|show) )?(?:one|any))?\s*(?:[.!?](?!\d)|\n|$)"
    r"|(?:I|we) (?:see|saw|find|found) no (?:sign|trace) of it\b)",
    re.IGNORECASE,
)


def _words(text: str) -> int:
    return len(re.findall(r"\w\S*", text))


def _barely_denied(answer: str, end: int) -> bool:
    """A bare denial behind the find: in its own sentence, or at the start of the next one."""
    stop = _SENTENCE_END.search(answer, end)
    own, following = (stop.start(), stop.end()) if stop else (len(answer), len(answer))
    return any(
        (bare.start() < own or bare.start() == following)
        and _words(answer[end : bare.start()]) <= 6
        and not _ELSEWHERE.search(answer, end, bare.start())
        for bare in _BARE.finditer(answer, end)
    )


def _denied_behind(answer: str, end: int) -> bool:
    def words(until: int) -> int:
        return _words(answer[end:until])

    if answer[end - 1] == ".":  # the find of `points.LOST` holds the end of its sentence
        end -= 1
    if _barely_denied(answer, end):
        return True
    cut = _CUT.search(answer, end)
    last = cut.start() if cut else len(answer)
    if cut and cut["sentence"] and words(last) <= 6 and _NONE_NEXT.match(answer, cut.end()):
        return True
    if any(
        none.start() <= last and words(none.start("word")) < 6
        for none in _NONE_BEHIND.finditer(answer, end)
    ):
        return True
    return any(
        gone.start() <= last
        and words(gone.start()) < 4
        and not re.search(r"\b(?:and|but)\b", answer[end : gone.start()], re.IGNORECASE)
        # "An error cannot be ruled out" denies nothing.
        and not (gone["out"] and _DENIAL.search(answer, end, gone.start()))
        for gone in _NOT_FOUND.finditer(answer, end)
    )


def says_undenied(pattern: str) -> Callable[[Evidence], bool]:
    """A find counts when no denial takes it back. One find that is not denied is enough.
    This is the rule of NegEx, a proven method for doctors' notes. A denial stands:
    - inside the find, or at most 6 words before it in its part of the sentence. "No" before a
      list of single words denies each of them;
    - as "0" or "zero" with at most 2 words between it and the find, or as the find's first word;
    - at most 6 words behind it, as "none" or "nothing" after a colon, a question mark or a word
      such as "found";
    - at most 4 words behind it, as "not found", "never seen" or "ruled out";
    - as the whole next sentence: "There is none.";
    - at most 6 words behind it, in its sentence or as the next one, as a bare "it does not" or
      "there isn't any" that ends the sentence, or as "I see no sign of it".
    A denial behind the find does not count when the words between turn to something else: after
    "other" or "only", or after a comma that does not lead on with a word such as "and" or "I". The
    comma does not matter to the last kind: its "it" speaks of the find."""
    # Looking ahead gives finds that overlap: "do not use it: the rule looks ahead" holds two.
    found = re.compile(rf"(?=({pattern}))", re.IGNORECASE)

    def denied(answer: str, start: int, end: int) -> bool:
        part = max((m.end() for m in _PART_END.finditer(answer) if m.end() <= start), default=0)
        before = any(
            _words(answer[denial.end() : start]) < 6
            for denial in _DENIAL.finditer(answer, part, end)
        )
        zero = any(
            none.start() <= start and _words(answer[none.end() : start]) <= 2
            for none in _ZERO.finditer(answer, part)
        )
        listed = any(row.start() < start < row.end() for row in _LIST.finditer(answer))
        return before or zero or listed or _denied_behind(answer, end)

    def holds(seen: Evidence) -> bool:
        answer = seen.answer.replace("*", "")  # the stars of bold text are no words
        return any(not denied(answer, *find.span(1)) for find in found.finditer(answer))

    return holds
