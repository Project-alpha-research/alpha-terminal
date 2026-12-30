"""The source of an idea as it stands in the notes, and what follows from its four rows.

Why it is built this way: the idea card shows a source and `ideas/origin.py` changes one, so what
both need is here: a source put together from its lines, the newest value of each field. The
passage, the rows of the original and the result belong to the paper they were given with, so they
start empty when a line names another one. It states facts and never judges whether an idea is a
copy or whether a text is a true passage: a stop, a delay or a time to hold has no row, and each
list of words that was to tell it called new wordings a copy. So the card's own words and the
passage are quoted beside what the rows say.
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
NO_TEXT = {"none", "no", "no passage is kept", "nothing", "null", "offline", "paywalled"}
NO_TEXT |= {"link only"}
# Each source is worded in its own way, so the usual shapes of such a text count beside the lists.
NO_ANSWER_SHAPE = re.compile(
    r"(not|none)( was| were)? (stated|given|provided|known|found|available|reported|disclosed"
    r"|specified|mentioned|quoted|kept|clear|said|supplied|included|copied|pasted)"
    r"( (in|by|on|at|here)( .+)?)?"
    r"|see (the|their) (paper|post|article|source|link|video)"
)
NO_TEXT_SHAPE = re.compile(
    r"(i have )?no (original )?(passage|quote|text|link|excerpt)s?"
    r"(( was| were)? (available|given|kept|found|stated|provided|supplied|included|copied|pasted))?"
    r"|(passage|quote|text|link)( was| were)? (missing|unavailable)"
    r"|behind a paywall"
)
SHAPE_WORDS = 8  # a longer text says something besides
# Quotation marks, brackets and dots: "n.a." and "(none)" say no more than "na" and "none".
AROUND = re.compile(r"""["'`\u2018-\u201f\u00ab\u00bb()\[\]{}<>.\u2026]""")
# "1M" is a month and "1m" a minute; all other capitals make no difference.
MONTH = re.compile(r"(\d[ -]?)M\b")
QUOTED_CHARS = 80  # enough to see what the text is
RESULTS = (REPORTED, REPEATED, CHANGED, UNKNOWN)
NEEDS_RUN = (REPEATED, CHANGED)
TEXTS = ("name", "source", "link", "passage", "asked", "result", "reason", "facts")
RESULT_PARTS = ("asked", "result", "run", "reason", "facts")
# On each new line: its result was given for its own source. Older calls copied the result of the
# source before into the line that named another one.
OWN_RESULT = {"own_result": True}
# What a link carries to follow a visitor; it names no page.
TRACKERS = {"fbclid", "gclid", "mc_cid", "mc_eid"}
# The # parts that name a post or a page of their own; any other is a place on the same page.
OWN_PAGE = re.compile(r"[0-9]+|[/!].*|(post|comment|reply|answer|msg)[-_]?[0-9]+", re.IGNORECASE)
# On each new `withdrawn` line, to tell how its origin was written: with the ? part of the link,
# and with its capitals and the # part of a post. Older lines lack the second mark or both.
LINK_FORM = {"whole_link": True, "exact_link": True}
NO_PASSAGE = "No passage is kept, so this rests on memory and not on the text."
SAME_ROWS = (
    "The four rows are the same as they were written. A stop, a delay or a time to hold has no row "
    "of its own. ALPHA did not read the source, so it does not say whether this version copies it."
)
NO_SOURCE = "No source and no passage are kept, so nobody can check this."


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
    # The `asked`, `run` and `facts` of the paper before this one, to know a copy of them by.
    left: tuple[str, int | None, str] | None = None

    @property
    def origin(self) -> str:
        """What two cards on the same paper have in common."""
        return self._known_by(bare_link(self.link))

    @property
    def first_origin(self) -> str:
        """The origin as older `withdrawn` lines hold it: the link was cut at its ? part."""
        page = re.split(r"[?#]", self.link.casefold(), maxsplit=1)[0]
        return self._known_by(re.sub(r"^([a-z][a-z0-9+.-]*://)?(www\.)?", "", page).rstrip("/"))

    @property
    def second_origin(self) -> str:
        """The origin as later `withdrawn` lines hold it: in lower case and without a # part."""
        return self._known_by(bare_link(self.link.casefold().split("#", 1)[0]))

    def _known_by(self, link: str) -> str:
        return f"link {link}" if link else f"name {key_of(self.source)}"

    def differing(self) -> list[str]:
        return [
            row
            for row in ROWS
            if row not in self.missing() and _folded(self.original[row]) != _folded(self.ours[row])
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
        passage = self.passage_line(min(limit, QUOTED_CHARS))
        return [f"Source: {cut(self.source, limit)}", *self.verdict(), self.outcome(), passage]

    def passage_line(self, limit: int) -> str:
        return f'Kept as the passage: "{cut(self.passage, limit)}"' if self.passage else NO_PASSAGE

    def verdict(self) -> list[str]:
        """What the four rows say, and beside it the card's own words, which decide nothing."""
        differing, missing = self.differing(), self.missing()
        unstated = f"{listed(missing)} {_verb(missing, 'is', 'are')} not stated."
        if differing:
            said = f"This is an adaptation: {listed(differing)} "
            said += _verb(differing, "differs.", "differ.")
            said += f" {unstated.capitalize()}" if missing else ""
        elif missing:
            said = f"This cannot be called a copy: {unstated}"
        else:
            said = SAME_ROWS
        quoted = f'The card says: "{cut(self.adapted, QUOTED_CHARS)}".'
        return [said, quoted] if self.adapted else [said]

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
    """The link without what does not change the page: scheme, "www.", end slash, most # parts.

    The ? part stays, because on many sites it names the paper. What tracks a visitor is taken out
    of it, and the rest is sorted. Capitals count after the name of the site: they tell two videos
    apart.
    """
    # The start goes first: without it, urlsplit reads a text that is no address too.
    text = re.sub(r"(?i)^(([a-z][a-z0-9+.-]*:)?//+)?(www\.)?", "", link)
    text = re.sub(r"^[^/?#]+", lambda site: site[0].casefold(), text)
    try:
        parts = urlsplit(text)
    except ValueError:  # no address, and one such note must not stop the reading of the others
        return text
    page = parts._replace(query="", fragment="").geturl().rstrip("/")
    named = sorted(
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if not name.casefold().startswith("utm_") and name.casefold() not in TRACKERS
    )
    page += f"?{urlencode(named)}" if named else ""
    return f"{page}#{parts.fragment}" if OWN_PAGE.fullmatch(parts.fragment) else page


def is_stated(side: Mapping[str, str], row: str) -> bool:
    # "unknown" on both sides would otherwise read as the same text.
    return is_answer(row, side.get(row, ""))


def _folded(text: str) -> str:
    return MONTH.sub(r"\1<month>", text).casefold()


def plain_text(text: str) -> str:
    """The text in lower case, without the quotation marks, brackets and dots around its words."""
    return key_of(AROUND.sub("", text))


def is_answer(part: str, text: str) -> bool:
    """Whether the whole text of a row, a passage or a link says something."""
    text = plain_text(text)
    listed_ones, shapes = NO_ANSWER, [NO_ANSWER_SHAPE]
    if part in ("passage", "link"):
        listed_ones, shapes = NO_ANSWER | NO_TEXT, [*shapes, NO_TEXT_SHAPE]
    if text in listed_ones or not any(sign.isalnum() for sign in text):
        return False
    short = len(text.split()) <= SHAPE_WORDS
    return not (short and any(shape.fullmatch(text) for shape in shapes))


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


def is_another(old: Source, new: Source) -> bool:
    """Whether `new` is another paper. A first link beside the same name is still the same one."""
    first_link = not bare_link(old.link) and key_of(new.source) == key_of(old.source)
    return new.origin != old.origin and not first_link


def _emptied(old: Source) -> Source:
    """The idea and the owner's own rows, without what belonged to the paper before."""
    has_result = old.asked != UNKNOWN or old.run is not None
    return Source(
        name=old.name,
        source=old.source,
        link=old.link,
        ours=old.ours,
        adapted=old.adapted,
        withdrawal=old.withdrawal,
        left=(old.asked, old.run, old.facts) if has_result else old.left,
    )


def _is_copied(result_of: Source, row: Mapping) -> bool:
    """Whether an older line only repeats the result of the paper before."""
    if result_of.left is None or row.get("own_result"):
        return False
    parts = zip(("asked", "run", "facts"), result_of.left, strict=True)
    return all(row.get(part, before) == before for part, before in parts)


def with_line(old: Source, row: Mapping) -> Source:
    """The source after one more line: the newest value of each field.

    A passage or a link that gives no answer is left out, so the one before it stays. When the line
    names another paper, only what this line gives counts for it.
    """
    named = {
        part: row[part]
        for part in ("source", "link")
        if part in row and (part != "link" or is_answer(part, row[part]))
    }
    if is_another(old, replace(old, **named)):
        old = _emptied(old)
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
    if _is_copied(old, row):
        fields = {part: value for part, value in fields.items() if part not in RESULT_PARTS}
    new = replace(old, **fields, **sides)
    if new.left and new.result == REPEATED and (new.differing() or new.missing()):
        # An older line judged its result by the rows of the paper before.
        return new.resolved("")
    return new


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
            if row.get("exact_link"):
                withdrawals[row["origin"]] = mark
            else:
                # An older line does not say which paper of the page it meant, so it marks those
                # that had a card by then, as it did when it was written.
                form = "second_origin" if row.get("whole_link") else "first_origin"
                withdrawals |= {
                    one.origin: mark
                    for one in found.values()
                    if getattr(one, form) == row["origin"]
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
