"""Which markets the owner means by a word, and which notes speak of a market.

Why it is built this way: the owner says "gold" and the records say GLD, so a short list turns the
plain words into symbols, and the same words are looked for in the notes. Only whole words count. A
symbol that is also an English word (ALL, NOW) counts in capitals only, and one of one or two
letters is never looked for, because it would match nearly every note.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from alpha_terminal.ideas.shelf import whole_words

# What a word of the owner means. Each name is also looked for in the notes.
WORDS = {
    "Gold": ("GLD", "XAU/USD", "GOLD"),
    "Silver": ("SLV", "XAG/USD"),
    "Oil": ("USO", "WTI", "BRENT"),
    "Bitcoin": ("BTC/USD",),
    "Ether": ("ETH/USD",),
    "Bonds": ("TLT", "IEF"),
    "Nasdaq": ("QQQ",),
    "S&P": ("SPY",),
    "Small companies": ("IWM",),
}
_NAMED = {symbol for symbols in WORDS.values() for symbol in symbols}


@dataclass(frozen=True)
class Topic:
    """The markets asked for, and the words that name them in a note."""

    symbols: tuple[str, ...]
    words: tuple[str, ...]

    def says(self, *texts: str) -> bool:
        return any(pattern.search(text) for pattern in self._patterns() for text in texts)

    def _patterns(self) -> list[re.Pattern[str]]:
        # ALL and NOW are symbols too: outside the short list a symbol counts in capitals only.
        known = {name.casefold() for name in WORDS} | {s.casefold() for s in _NAMED}
        known |= {s.partition("/")[0].casefold() for s in _NAMED}
        return [
            whole_words(word)
            if word.casefold() in known or word != word.upper()
            else re.compile(whole_words(word).pattern)
            for word in self.words
        ]


def topic_of(symbols: Iterable[str], words: Iterable[str] = ()) -> Topic:
    """The markets with every word that names them. A symbol of one or two letters is no word."""
    asked = tuple(dict.fromkeys(symbol.upper() for symbol in symbols))
    names = [name for name, own in WORDS.items() if set(own) & set(asked)]
    short = [part for symbol in asked for part in (symbol, symbol.partition("/")[0])]
    found = [*words, *names, *(part for part in short if len(part) > 2)]
    return Topic(asked, tuple({word.casefold(): word for word in reversed(found)}.values())[::-1])
