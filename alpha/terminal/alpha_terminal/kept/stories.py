"""Which headlines are one story, and what a headline says once its company is hidden.

Why it is built this way: many sites carry one story under nearly one title, so titles are compared
as sets of words, and the numbers have to agree, because "25 points" and "50 points" are different
news. Each title is compared with the first title of a story only; otherwise a chain of small
changes would join two different stories. A company is replaced inside the text and not cut out, so
the sentence still reads as one.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

HIDDEN = "the company"
SITE_WORDS = 4
MIN_WORDS = 5
SAME_SHARE = 0.8
# A shorter name is too often a plain word.
MIN_NAME_LETTERS = 4
_LAST_PART = re.compile(r"(.*) [-|] (.*)", re.DOTALL)
_LEGAL_FORM = re.compile(
    r"[\s,]+(?:Inc|Corp|Corporation|Company|Co|Ltd|PLC|Class A)[.,]*$", re.IGNORECASE
)


@dataclass(frozen=True)
class Title:
    """A headline in the form in which two of them are compared."""

    text: str
    words: frozenset[str]
    long: bool
    numbers: frozenset[str]

    @classmethod
    def of(cls, headline: str) -> Title:
        parts = _LAST_PART.fullmatch(headline.strip())
        if parts and len(parts[2].split()) <= SITE_WORDS:
            headline = parts[1]
        kept = "".join(c for c in headline.lower() if c.isalnum() or c.isspace())
        words = kept.split()
        text = " ".join(words)
        return cls(
            text, frozenset(words), len(words) >= MIN_WORDS, frozenset(re.findall(r"\d+", text))
        )

    def same_story(self, other: Title) -> bool:
        if self.text == other.text:
            return True
        if not (self.long and other.long) or self.numbers != other.numbers:
            return False
        return len(self.words & other.words) / len(self.words | other.words) >= SAME_SHARE


class Companies:
    """The companies ALPHA knows, and how to hide them in a headline."""

    def __init__(self, rows: Iterable[Mapping]) -> None:
        self._names: dict[str, set[str]] = {}
        for row in rows:
            symbol, name = row.get("symbol"), row.get("name")
            if isinstance(symbol, str) and symbol:
                self._names[symbol] = _names(name) if isinstance(name, str) else set()
        # Share classes have one name, so a name can lead to more than one symbol.
        self._owners: dict[str, list[str]] = {}
        for symbol, names in self._names.items():
            for name in names:
                if sum(c.isalpha() for c in name) >= MIN_NAME_LETTERS:
                    self._owners.setdefault(name, []).append(symbol)
        self._known = _pattern(self._names, self._owners)

    def hide(self, headline: str, symbols: Sequence[str]) -> tuple[str, int, list[str]]:
        """The headline without its company, the number of replacements, and the symbols.

        With `symbols` (a post names them) they and their names are replaced in any case. Without,
        a known name is replaced in exactly its case, and a symbol only as `(NVDA)` or `$NVDA`,
        because many names and symbols are also plain words.
        """
        if symbols:
            names = {name for symbol in symbols for name in self._names.get(symbol, ())}
            pattern = _pattern(symbols, names | set(symbols), re.IGNORECASE)
            return *pattern.subn(HIDDEN, headline), list(symbols)
        found: dict[str, None] = {}

        def replace(match: re.Match) -> str:
            name = match["name"]
            owners = [match[0].removeprefix("$")] if name is None else self._owners[name]
            found.update(dict.fromkeys(owners))
            return HIDDEN

        return *self._known.subn(replace, headline), list(found)


def _names(full: str) -> set[str]:
    """The full name, and the short one: without its legal form at the end."""
    full = full.strip()
    short, before = full.rstrip(" .,"), ""
    names = {full, short}
    while short != before:
        before, short = short, _LEGAL_FORM.sub("", short).rstrip(" .,")
    return {name for name in (*names, short) if name}


def _pattern(symbols: Collection[str], names: Collection[str], flags: int = 0) -> re.Pattern:
    symbol, name = _any_of(symbols), _any_of(names)
    return re.compile(
        # The brackets of "(NVDA)" stay, the dollar sign of "$NVDA" goes.
        rf"(?<=\()(?:{symbol})(?=\))|\$(?:{symbol})(?!\w)|(?<!\w)(?P<name>{name})(?!\w)",
        flags,
    )


def _any_of(texts: Collection[str]) -> str:
    # The longest first, so a full name is not left with its legal form. `(?!)` matches nothing.
    return "|".join(map(re.escape, sorted(texts, key=lambda t: (-len(t), t)))) or "(?!)"
