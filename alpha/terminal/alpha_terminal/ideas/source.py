"""The source of an idea as it stands in the notes, and what follows from its four rows.

Why it is built this way: the idea card shows a source and `ideas/origin.py` changes one, so what
both need is here: a source put together from its lines, the newest value of each field. Only the
four rows decide whether a version is a copy; nothing is guessed about what a text means.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from urllib.parse import parse_qsl, urlencode, urlsplit

from alpha_terminal.ideas.records import clean, key_of, read_notes
from alpha_terminal.text import cut

NOTES = "cards"  # the same file as the cards, so one idea is one history
ROWS = ("market", "dates", "signal", "costs")
PLURAL = {"dates", "costs"}
NOT_STATED = "not stated"
UNKNOWN, REPORTED, REPEATED, CHANGED = "unknown", "reported", "repeated here", "changed"
# The whole text of a row that gives no answer. "none" is not here: costs can be none.
NO_ANSWER = {NOT_STATED, UNKNOWN, "not known", "not given", "none stated", "none given", "not said"}
NO_ANSWER |= {"not mentioned", "unclear", "unsure", "n/a", "na", "tbd"}
NO_ANSWER |= {"not specified", "not reported", "not disclosed", "not clear", "not available"}
NO_ANSWER |= {"unspecified", "undisclosed", "no information", "no idea", "missing", "see paper"}
# What says so of a passage or a link only.
NO_TEXT = {"none", "no", "no passage", "no passage is kept", "no quote", "no text", "no link"}
RESULTS = (REPORTED, REPEATED, CHANGED, UNKNOWN)
NEEDS_RUN = (REPEATED, CHANGED)
TEXTS = ("name", "source", "link", "passage", "asked", "result", "reason", "facts")
# What a link carries to follow a visitor; it names no page.
TRACKERS = {"fbclid", "gclid", "mc_cid", "mc_eid"}
# On each new `withdrawn` line: its origin holds the ? part of the link. Older lines lack it.
WHOLE_LINK = {"whole_link": True}
NO_PASSAGE = "No passage is kept, so this rests on memory and not on the text."


@dataclass(frozen=True)
class Source:
    """The source of one idea, put together from its lines in the notes."""

    name: str = ""  # of the idea
    source: str = ""
    link: str = ""
    passage: str = ""
    original: dict[str, str] = field(default_factory=dict)
    ours: dict[str, str] = field(default_factory=dict)
    asked: str = UNKNOWN  # the word that was sent; `result` is what it could be stored as
    result: str = UNKNOWN
    run: int | None = None
    reason: str = ""
    facts: str = ""  # what the ledger said of the run when the note was written
    adapted: str = ""  # the card's own field
    withdrawal: tuple[str, str] | None = None  # the day and why

    @property
    def origin(self) -> str:
        """What two cards on the same paper have in common."""
        return self._known_by(bare_link(self.link))

    @property
    def first_origin(self) -> str:
        """The origin as older `withdrawn` lines hold it: the link was cut at its ? part."""
        page = re.split(r"[?#]", self.link.casefold(), maxsplit=1)[0]
        return self._known_by(re.sub(r"^([a-z][a-z0-9+.-]*://)?(www\.)?", "", page).rstrip("/"))

    def _known_by(self, link: str) -> str:
        return f"link {link}" if link else f"name {key_of(self.source)}"

    def differing(self) -> list[str]:
        return [
            row
            for row in ROWS
            if row not in self.missing()
            and self.original[row].casefold() != self.ours[row].casefold()
        ]

    def missing(self) -> list[str]:
        sides = (self.original, self.ours)
        return [row for row in ROWS if not all(is_stated(side, row) for side in sides)]

    def withdrawn_lines(self, limit: int) -> list[str]:
        if self.withdrawal is None:
            return []
        day, why = self.withdrawal
        return [f"The source was withdrawn on {day}: {cut(why, limit)}."]

    def short_lines(self, limit: int) -> list[str]:
        """What the idea card shows of its source."""
        passage = "A passage is kept." if self.passage else NO_PASSAGE
        return [f"Source: {cut(self.source, limit)}", *self.verdict(), self.outcome(), passage]

    def verdict(self) -> list[str]:
        """Copy or adaptation, by the four rows alone, also when the card says something else."""
        differing, missing = self.differing(), self.missing()
        unstated = f"{listed(missing)} {_verb(missing, 'is', 'are')} not stated."
        if differing:
            said = f"This is an adaptation: {listed(differing)} "
            said += _verb(differing, "differs.", "differ.")
            said += f" {unstated.capitalize()}" if missing else ""
        elif missing:
            said = f"This cannot be called a copy: {unstated}"
        else:
            said = "this is a copy."
            if not self.passage:
                said = "this would be a copy, but no passage is kept to check it."
            return [f"By the four rows as they were written, {said} ALPHA did not read the source."]
        if self.adapted.casefold().rstrip(".") != "copy":
            return [said]
        why = "differ" if differing else "are not all stated"
        return [said, f'The card says "copy", but the rows {why}, so the rows count.']

    def outcome(self) -> str:
        """What became of the result, in one line."""
        said = {
            REPORTED: "The source says it, and we did not test it. Their figure, not ours.",
            REPEATED: f"You say that run {self.run} repeats it.",
            CHANGED: f"Run {self.run} tested it here{self._in_our_version()}, with another result.",
        }.get(self.result, "")
        if self.facts and self.result in NEEDS_RUN:
            said += (
                f" Run {self.run} was: {self.facts}. Check these against your four rows; "
                "ALPHA does not compare them."
            )
        return " ".join(filter(None, [f"Result: {self.result}.", said, self.reason]))

    def _in_our_version(self) -> str:
        differing = self.differing()
        return f" in our version, which differs in {listed(differing)}" if differing else ""

    def resolved(self, no_such_run: str) -> Source:
        """With the result word that the run and the four rows allow, and the reason if not."""
        run, result, reason = self.run, self.asked, ""
        if self.asked not in NEEDS_RUN:
            if self.asked == UNKNOWN and run is not None:
                reason = f'Say what run {run} showed: "{REPEATED}" or "{CHANGED}".'
        elif run is None:
            result = UNKNOWN
            reason = no_such_run or "No run is given: add run= with its number in the ledger."
            if self.asked == REPEATED and (self.differing() or self.missing()):
                reason += " The four rows are not all stated and the same either."
        elif self.asked == REPEATED and self.differing():
            result, reason = UNKNOWN, f"Run {run} shows it{self._in_our_version()}."
        elif self.asked == REPEATED and (missing := self.missing()):
            verb = _verb(missing, "is", "are")
            result = UNKNOWN
            reason = f"Run {run} cannot repeat it: {listed(missing)} {verb} not stated."
        return replace(self, result=result, reason=reason or no_such_run)


def bare_link(link: str) -> str:
    """The link without what does not change the page: scheme, "www.", capitals, end slash, # part.

    The ? part stays, because on many sites it names the paper. What tracks a visitor is taken out
    of it, and the rest is sorted.
    """
    # The start goes first: without it, urlsplit reads a text that is no address too.
    text = re.sub(r"^(([a-z][a-z0-9+.-]*:)?//+)?(www\.)?", "", link.casefold())
    try:
        parts = urlsplit(text)
    except ValueError:  # no address, and one such note must not stop the reading of the others
        return text
    page = parts._replace(query="", fragment="").geturl().rstrip("/")
    named = sorted(
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if not name.startswith("utm_") and name not in TRACKERS
    )
    return f"{page}?{urlencode(named)}" if named else page


def is_stated(side: Mapping[str, str], row: str) -> bool:
    # "unknown" on both sides would otherwise read as the same text, and so as a copy.
    return is_answer(row, side.get(row, ""))


def is_answer(part: str, text: str) -> bool:
    """Whether the whole text of a row, a passage or a link says something."""
    text = key_of(text).rstrip(".")
    no_answer = NO_ANSWER | NO_TEXT if part in ("passage", "link") else NO_ANSWER
    return any(sign.isalnum() for sign in text) and text not in no_answer


def listed(rows: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(rows[:-1]), *rows[-1:]]))


def _verb(rows: list[str], one: str, more: str) -> str:
    return more if len(rows) > 1 or rows[0:1] and rows[0] in PLURAL else one


def is_source_note(row: Mapping) -> bool:
    """Whether a line of the notes is one of this module, whole enough to use."""
    if not isinstance(row.get("at"), str):
        return False
    if row.get("type") == "withdrawn":
        texts = (row.get("origin"), row.get("why"), row.get("day", ""))
        return all(isinstance(text, str) for text in texts)
    return (
        row.get("type") == "source"
        and isinstance(row.get("key"), str)
        and all(isinstance(row.get(part, ""), str) for part in TEXTS)
        and all(isinstance(row.get(side, {}), dict) for side in ("original", "ours"))
    )


def with_line(old: Source, row: Mapping) -> Source:
    """The source after one more line: the newest value of each field.

    A passage or a link that gives no answer is left out, so the one before it stays.
    """
    sides = {
        side: {**getattr(old, side), **{part: clean(text) for part, text in row[side].items()}}
        for side in ("original", "ours")
        if side in row
    }
    fields = {
        part: row[part]
        for part in (*TEXTS, "run")
        if part in row and (part not in ("passage", "link") or is_answer(part, row[part]))
    }
    return replace(old, **fields, **sides)


def read_sources() -> tuple[dict[str, Source], int]:
    """The source of each idea by its key, the last changed at the end, and the damaged lines."""
    rows, damaged = read_notes(NOTES)
    found: dict[str, Source] = {}
    adapted: dict[str, str] = {}
    withdrawals: dict[str, tuple[str, str]] = {}
    for row in rows:
        if not is_source_note(row):
            if row.get("type") == "card" and isinstance(row.get("key"), str):
                adapted[row["key"]] = clean(row.get("adapted")) or adapted.get(row["key"], "")
            damaged += row.get("type") in ("source", "withdrawn")
        elif row["type"] == "withdrawn":
            # A mark carried to a new link has the day of the withdrawal, not of the carrying.
            mark = (row.get("day", row["at"])[:10], row["why"])
            if row.get("whole_link"):
                withdrawals[row["origin"]] = mark
            else:
                # An older line does not say which paper of the page it meant, so it marks those
                # that had a card by then, as it did when it was written.
                withdrawals |= {
                    one.origin: mark for one in found.values() if one.first_origin == row["origin"]
                }
        else:
            found[row["key"]] = with_line(found.pop(row["key"], Source()), row)
    return (
        {
            key: replace(one, adapted=adapted.get(key, ""), withdrawal=withdrawals.get(one.origin))
            for key, one in found.items()
            if one.source  # a lost first line leaves none, and then there is no origin to name
        },
        damaged,
    )


def source_of(name: str) -> Source | None:
    """The source of the idea `name`, or None when none was given."""
    return read_sources()[0].get(key_of(name))
