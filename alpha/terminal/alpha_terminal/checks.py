"""The table of worries and the call that looks into each one, and a search in it by plain words.

Why it is built this way: the product has many checks and the owner has one worry. The table is a
text file, so an order adds a line and no code. A call that does not exist is never offered, so the
table may run ahead of the build. The search is word matching, ported from Project-ALPHA's
toolbox: no model, no network, the same answer every time.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

START_SCORE, WORD_SCORE = 3, 1
COST_RANK = {"instant": 0, "seconds": 1, "minutes": 2}
SHOWN = 3
# Words that say nothing about the worry.
_SAY_NOTHING = (
    "a an and any are be can could did do does for get how i if in is it its just me my of on one "
    "only or result results rule run strategy test tell the think this to was what when which with "
    "work works would you"
)
STOP = frozenset(_SAY_NOTHING.split())


@dataclass(frozen=True)
class Check:
    id: str
    words: str
    cause: str
    module: str
    function: str
    call: str
    reason: str
    cost: str
    fits: str
    starts: tuple[str, ...]

    def code(self, run: int) -> str:
        """The line to run, with its import."""
        said = self.call.replace("{run}", str(run))
        return f"from {self.module} import {self.function}; print({said})"


@cache
def table() -> tuple[Check, ...]:
    raw = tomllib.loads(Path(__file__).with_name("checks.toml").read_text(encoding="utf-8"))
    return tuple(Check(**{**row, "starts": tuple(row["starts"])}) for row in raw["check"])


def exists(check: Check) -> bool:
    """Whether the call is built. A module that cannot be imported is one that is not there."""
    try:
        if importlib.util.find_spec(check.module) is None:
            return False
        return callable(getattr(importlib.import_module(check.module), check.function, None))
    except ImportError:
        return False


def shown(checks: Sequence[Check] | None = None) -> list[Check]:
    return [check for check in (table() if checks is None else checks) if exists(check)]


def _stem(word: str) -> str:
    for ending in ("ing", "ed", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in STOP]


def search(text: str, checks: Sequence[Check]) -> list[Check]:
    """The checks that fit the words best, the cheaper one first when two fit equally."""
    said = _words(text)
    stems = {_stem(w) for w in said}

    def score(check: Check) -> int:
        points = sum(any(word.startswith(start) for start in check.starts) for word in said)
        own = {_stem(w) for w in _words(f"{check.words} {check.cause}")}
        return START_SCORE * points + WORD_SCORE * len(stems & own)

    scored = [(score(check), check) for check in checks]
    # `sorted` is stable, so the order of the table settles what is left.
    ranked = sorted(scored, key=lambda item: (-item[0], COST_RANK[item[1].cost]))
    return [check for points, check in ranked if points > 0][:SHOWN]
