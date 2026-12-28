"""The sector word of each symbol, from the screener copies that the daily scan keeps.

Why it is built this way: LSE gives the sector of today only, and the scan keeps one file a day
(`kept.store`). A company can be missing from one day's file, so each symbol gets the word of the
newest file that has one for it. The words are those of now and not of each past day: whoever uses
them says so, with the day this module gives back.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from alpha_terminal.kept.store import screener_folder

NO_WORDS = "No sector words are kept yet. The next daily scan keeps them."


def sectors(symbols: Iterable[str]) -> tuple[dict[str, str], str]:
    """The word of each symbol that has one, and the day of the newest file with sector words.

    Both are empty when no file holds a sector column; `NO_WORDS` says that in words.
    """
    wanted, found, newest = set(symbols), {}, ""
    for path in sorted(screener_folder().glob("*.parquet"), reverse=True):
        try:
            table = pd.read_parquet(path, columns=["symbol", "sector"])
        # A damaged day, or one without the column: an older day may still have the words.
        except (OSError, ValueError):
            continue
        newest = newest or path.stem
        for symbol, word in zip(table["symbol"], table["sector"], strict=True):
            if symbol in wanted and isinstance(word, str) and word.strip():
                found[symbol] = word.strip()
        wanted -= found.keys()
        if not wanted:
            break
    return found, newest
