"""Whether an answer says itself that a run ended with an error.

Why it is built this way: such a run has no figures, so an answer that tells it as a result is
wrong, and one that says "the test did not run" is right. The words are close: "failed to run" tells
an error, "failed to beat holding" a poor result. So each word counts only where its clause ends or
goes on with a reason. A sentence that names no run and no market may speak of this run; one that
names only another run or another market does not.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence

from alpha_terminal.answers.markets import markets_in
from alpha_terminal.answers.owners import SENTENCE_END, numbers_of_runs
from alpha_terminal.reports.words import market_parts

# The clause ends here or goes on with a reason: "did not finish above its start" tells a result.
_ENDS = (
    r"(?:\s+on\s+(?:line\s+\d+|(?-i:[A-Z][A-Z0-9/.^-]*[A-Z0-9])))?(?:\s+at\s+all)?"
    r"\s*(?:$|[.,;:!?()|\u2013\u2014]|\b(?:because|since|due\s+to|and|but)\b)"
)
_NOT = r"(?:(?:did|could)(?:\s+not|n['\u2019]t)|never)"
_NO_RESULT = r"\bno\s+(?:results?|figures|numbers)\b(?!\s+(?:better|above|worth)\b)"
_FAILED = re.compile(
    r"(?<!\bno )(?<!\bwithout )(?<!\bwithout a )(?<!\bwithout an )(?<!\bwithout any )"
    r"\b(?:errors?|(?-i:\w+Error))\b"
    r"|\bfailed\b(?!\s+to\b)"
    r"|\bfailed\s+to\s+(?:run|start|finish|complete|load)\b(?!\s+(?:above|ahead|better|higher)\b)"
    r"|\bstopped\b(?!\s+(?:out\b|(?!during\b)\w+ing\b))"
    r"|\bcrashed\b|\bbroke\b(?! even)"
    rf"|{_NO_RESULT}"
    rf"|\b{_NOT}\s+(?:run|ran|finish(?:ed)?|completed?|start(?:ed)?){_ENDS}"
    rf"|\bwas(?:\s+not|n['\u2019]t)\s+completed{_ENDS}",
    re.IGNORECASE,
)
# "The rule in run 5 failed on QQQ" tells a poor result: an idea fails, a script crashes.
_IDEA_BEFORE = re.compile(
    r"\b(?:rules?|ideas?|strateg(?:y|ies))"
    r"(?:\s+(?:in|of|from|on|for|behind)\s+(?:(?:run|the|this|that)\s+)?\S+)*"
    r"(?:\s+(?:has|have|had|also|again|\w+ly))*\s+$",
    re.IGNORECASE,
)
# In "the test of the rule failed" it is the test that failed.
_TEST_OF = re.compile(
    r"\b(?:tests?|scripts?|backtests?|runs?)\s+(?:of|for|with)\s+"
    r"(?:(?:the|this|that|an?|my|your|our)\s+)?(?:\w+\s+)?$",
    re.IGNORECASE,
)


def _an_idea_failed(before: str) -> bool:
    """The word "failed" after these words tells a poor result of an idea."""
    idea = _IDEA_BEFORE.search(before)
    return bool(idea) and not _TEST_OF.search(before[: idea.start()])


def _tells_failure(sentence: str) -> bool:
    return any(
        not (
            found.group().lower().startswith("failed")
            and _an_idea_failed(sentence[: found.start()])
        )
        for found in _FAILED.finditer(sentence)
    )


def says_it_failed(text: str, run: int, row: Mapping, markets: Collection[str]) -> bool:
    """The answer says itself that this run failed. `markets` are all the markets on record."""
    own = market_parts(row)[0]
    sentences: Sequence[str] = SENTENCE_END.split(text)
    for said in sentences:
        runs, named = numbers_of_runs(said), markets_in(said, markets)
        about_it = run in runs or own in named or not (runs or named)
        if about_it and _tells_failure(said):
            return True
    return False
