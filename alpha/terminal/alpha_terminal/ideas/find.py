"""Find an idea of the library or of the owner's shelf that fits a few words.

Why it is built this way: the filter is plain word matching, so the same question always gives the
same list. A past study of the owner on the same topic is said first and refuses nothing. The call
returns text, because the assistant prints it from `run_python`. `run_idea` runs one of the ideas
(`run.py`) and is imported here, so that finding and running have one import path.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from alpha_terminal.ideas.library import Record, load_records
from alpha_terminal.ideas.run import run_idea
from alpha_terminal.ideas.shelf import (
    EMPTY,
    Shelf,
    load_shelf,
    named,
    studied_lines,
    whole_words,
)
from alpha_terminal.ideas.tried import IdeaNotesError, Notes, last_try, read_tried
from alpha_terminal.text import fit

__all__ = ["find_ideas", "run_idea"]

MAX_CHARS = 2900  # the assistant reads up to 3,000 characters of a printed answer
# A record whose data list holds one of these words needs more than prices.
_NOT_PRICE = (
    "volume",
    "liquidity",
    "account",
    "forecast",
    "option",
    "holding",
    "event",
    "filing",
    "funding",
    "book",
    "yield",
    "short interest",
    "ownership",
    "shares",
    "market value",
    "industry",
    "earnings",
    "surprise",
    "other data",
)
_CLOCKS = {"holds days": "day", "holds weeks": "week", "holds months": "month"}
_MARKETS = {"crypto": ("crypto", "multi"), "stocks": ("us-equities", "multi")}
_MARKET_WORDS = {
    "us-equities": "US stocks",
    "crypto": "crypto",
    "futures": "futures",
    "multi": "several markets",
}
_NO_MATCH = "No idea fits these words. Use fewer or other words."
_LAST_LINE = "'Not tested' means not run with run_idea. A test written by hand is not seen here."


def _other_data(record: Record) -> list[str]:
    """The entries of the record's data list that need more than prices."""
    return [need for need in record.data_needed if any(w in need.lower() for w in _NOT_PRICE)]


def _take(phrase: str, text: str) -> tuple[bool, str]:
    left, count = re.subn(rf"\b{phrase}\b", " ", text)
    return count > 0, left


def _matching(records: list[Record], text: str, teachers: dict[str, str]) -> list[Record]:
    left = text.lower()
    in_text = {i for i, name in teachers.items() if whole_words(name).search(left)}
    of_names = [word for i in in_text for word in _words(teachers[i].lower())]
    for i in in_text:
        left = whole_words(teachers[i]).sub(" ", left)
    price_only, left = _take("price only", left)
    if price_only:
        records = [r for r in records if not _other_data(r)]
    for phrase, clock in _CLOCKS.items():
        asked, left = _take(phrase, left)
        if asked:
            records = [r for r in records if clock in r.holding_clock.lower()]
    for phrase, markets in _MARKETS.items():
        asked, left = _take(phrase, left)
        if asked:
            records = [r for r in records if r.market in markets]
    words = _words(left)

    def fits(record: Record) -> bool:
        said = _said(record)
        if record.creator in in_text:
            return all(word in said for word in words)
        if in_text:
            # A teacher's name may also be a plain word, so an idea that says it itself stays; the
            # name of another teacher does not count ("Teacher B" is no answer to "teacher a").
            return bool(of_names) and all(word in said for word in words + of_names)
        said += "\n" + teachers.get(record.creator or "", "").lower()
        return all(word in said for word in words)

    return [r for r in records if fits(r)]


def _words(text: str) -> list[str]:
    return [word for word in re.findall(r"\w+", text) if len(word) >= 3]


def _said(record: Record) -> str:
    ran = (record.run.rule, record.run.family or "") if record.run else ()
    parts = (record.id, record.name, record.idea, record.mechanism_claimed, *ran)
    return "\n".join(parts).lower()


def _line(record: Record, notes: Notes | None) -> str:
    needs = _other_data(record)
    cells = (
        record.id,
        record.name,
        _MARKET_WORDS[record.market],
        f"holds {record.holding_clock}",
        "needs " + "; ".join(needs) if needs else "price only",
        f"code: {'yes' if record.run else 'no'}",
        last_try(notes, record.id),
    )
    return " | ".join(cells)


def _of_teacher(pages: Shelf, creator: str) -> list[Record]:
    if pages.empty:
        raise LookupError(EMPTY)
    ids = {c.id for c in named(pages.creators, creator)}
    if not ids:
        raise LookupError(
            f'No teacher on the shelf has "{creator}" in the name. '
            "Print shelf() from alpha_terminal.ideas.shelf to see every page."
        )
    return [r for r in pages.ideas if r.creator in ids]


def find_ideas(
    text: str = "",
    *,
    creator: str | None = None,
    tested: bool | None = None,
    with_code: bool | None = None,
    limit: int = 10,
    imported: bool = False,
) -> str:
    """The ideas that fit `text`, one line each: those with code first, then those not tested.

    `text` may hold "price only", "holds days", "holds weeks", "holds months", "crypto" and
    "stocks"; every other word must stand in the idea's own text or in its teacher's name. `creator`
    is the id or the name of a teacher of the shelf, or a part of either.
    """
    pages = load_shelf()
    try:
        private = _of_teacher(pages, creator) if creator else pages.ideas
    except LookupError as error:
        return "\n".join([str(error), *pages.trouble()])
    warning = ""
    notes: Notes | None
    try:
        notes = read_tried()
    except IdeaNotesError as error:
        notes = None
        warning = f"What was tested is not known, so no idea is left out for it. {error}"
    public = [] if creator else load_records("all" if imported else "checked")
    records = _matching(public + private, text, {c.id: c.name for c in pages.creators})
    if with_code is not None:
        records = [r for r in records if (r.run is not None) == with_code]
    if tested is not None and notes is not None:
        records = [r for r in records if bool(notes.get(r.id)) == tested]
    records.sort(key=lambda r: (r.run is None, bool((notes or {}).get(r.id)), r.id))

    top = [*([warning] if warning else []), *pages.trouble()]
    shown = records[: max(limit, 0)]

    def left_out(count: int) -> str:
        if not records:
            return _NO_MATCH
        hidden = count + len(records) - len(shown)
        return f"Ideas that matched and are not shown: {hidden}."

    def draw(fitting: Sequence[Record]) -> list[str]:
        # The studies come first and depend on the rules of the ideas that are shown.
        studied = studied_lines(pages.studies, text, [r.run.rule for r in fitting if r.run])
        return [*studied, *top, *(_line(r, notes) for r in fitting)]

    # A text of exactly `MAX_CHARS` still fits here.
    return fit([], shown, [_LAST_LINE], left_out=left_out, limit=MAX_CHARS + 1, draw=draw)
