"""What one refresh of the bars library did, and the lines the daily scan says about it.

Why it is built this way: the refresh counts and this module words the counts, so the store itself
(`research/bars_store.py`) holds no text for the owner but its errors.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

NOTE_LIMIT = 10


@dataclass(frozen=True)
class RefreshSummary:
    written: tuple[str, ...]
    skipped: tuple[str, ...]
    failed: Mapping[str, str]
    extended: tuple[str, ...] = ()  # the written markets that needed their newest bars only
    index_damaged: bool = False
    small: tuple[int, int] = (0, 0)  # small stocks held, and on the list

    def reads(self) -> str:
        whole = len(self.written) - len(self.extended)
        return f"Bars library: {whole} markets read whole, {len(self.extended)} extended."

    def notes(self) -> list[str]:
        lines = [
            f"Bars library: wrote {len(self.written)} markets, "
            f"{len(self.skipped)} already current, {len(self.failed)} failed."
        ]
        if self.index_damaged:
            lines.append("The bars index was damaged and was written again.")
        named = list(self.failed.items())[:NOTE_LIMIT]
        lines += [f"{symbol}: not stored ({reason})." for symbol, reason in named]
        if len(self.failed) > NOTE_LIMIT:
            lines.append(f"{len(self.failed) - NOTE_LIMIT} more markets failed.")
        held, on_list = self.small
        if on_list:
            lines.append(
                f"Small stocks: {held} of the {on_list} on the list are held; "
                "each is read once a week."
            )
        return lines
