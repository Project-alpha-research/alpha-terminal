"""Where an idea came from: the paper or the post beside the owner's own version of it.

Why it is built this way: what gets tested is often another market, other years or other costs than
the source had, so both versions stand side by side and each difference is a sentence. Several cards
may rest on one paper, so an origin is known by its link, or by its name when there is no link, and
counts once. Each change is a new line in the notes of the cards (`ideas/source.py` reads them).
Nothing is tested here, so there is no ledger row. The passage is another person's text and stays in
the state folder; the card, the page of a saved idea and its story show only its beginning.

For the assistant: read the source with `fetch_url`. Fill `original` from its text only and write
"not stated" for what it does not say. Ask the owner at most two questions. A missing field blocks
nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from alpha_terminal.compare_runs import rate_words
from alpha_terminal.engine.costs import row_pct
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.ideas.records import (
    NO_NAME,
    RecordsError,
    append_note,
    clean,
    damage_lines,
    key_of,
)
from alpha_terminal.ideas.saved import write_page_again
from alpha_terminal.ideas.source import (
    LINK_FORM,
    NEEDS_RUN,
    NOT_STATED,
    NOTES,
    OWN_RESULT,
    RESULT_PARTS,
    RESULTS,
    ROWS,
    Source,
    is_another,
    is_answer,
    is_stated,
    listed,
    read_sources,
    with_line,
)
from alpha_terminal.reports.words import market_parts
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import MAX_TEXT, cut, day, fit, table

KEPT_PASSAGE, SHOWN_PASSAGE = 1000, 300
LIMITS = (200, 100, 50)  # each text is cut to the first of these that makes the whole fit
CELL = 60
LINK_STAYS = (
    "The link, the passage and the rows of the source before stay. "
    "If this is another paper, give its link too."
)


def _write_page(key: str, api: TerminalApi | None) -> list[str]:
    return [cut(said, 300) for said in write_page_again(key, api)]


def _text(one: Source, tail: list[str], limit: int) -> str:
    def shown(side: Mapping[str, str], row: str, size: int) -> str:
        return cut(side[row], size) if is_stated(side, row) else NOT_STATED

    side_by_side = [
        [row, shown(one.original, row, CELL), shown(one.ours, row, CELL)] for row in ROWS
    ]
    return "\n".join(
        [
            *one.withdrawn_lines(limit),
            cut(one.name, limit),
            f"Source: {cut(one.source, limit)}",
            *([f"Link: {cut(one.link, limit)}"] if one.link else []),
            one.passage_line(SHOWN_PASSAGE),
            table([["", "original", "ours"], *side_by_side]),
            *(
                f"Different {row}: {shown(one.original, row, limit)} there, "
                f"{shown(one.ours, row, limit)} here."
                for row in one.differing()
            ),
            *one.verdict(),
            one.outcome(),
            *tail,
        ]
    )


def _show(key: str, said: list[str]) -> str:
    found, damaged = read_sources()
    tail = [*damage_lines(damaged), *said]
    texts = [_text(found[key], tail, limit) for limit in LIMITS]
    return next((text for text in texts if len(text) < MAX_TEXT), texts[-1])


def _side(name: str, given: Mapping[str, object] | None) -> dict[str, dict[str, str]]:
    """The rows that were given for one side; raises ValueError with the sentence to say."""
    rows = f"The rows are {listed(list(ROWS))}."
    if given is None:
        return {}
    if not isinstance(given, Mapping):
        raise ValueError(f"Nothing is written: {name} must be a dictionary. {rows}")
    wrong = next((row for row in given if row not in ROWS), None)
    if wrong is not None:
        raise ValueError(f'Nothing is written: "{cut(wrong, 80)}" is not a row of {name}. {rows}')
    # str() first: costs of 0 are stated.
    texts = {row: clean(str(text)) for row, text in given.items() if text is not None}
    texts = {row: text for row, text in texts.items() if text}
    return {name: texts} if texts else {}


def _facts(row: Mapping) -> str:
    """What the ledger holds of a run that the owner can lay beside the four rows."""
    ends, pct = (row.get("bars_from"), row.get("bars_to")), row_pct(row)
    days = "days not on record" if None in ends else f"{day(ends[0])} to {day(ends[1])}"
    cost = "commission not on record" if pct is None else f"commission {rate_words(pct)}"
    return f"{cut(market_parts(row)[0], CELL)}, {days}, {cost}"


def _result(old: Source, given: dict, word: str | None, run: int | None) -> tuple[dict, list[str]]:
    """The fields of the result after this call, and what to say that is not kept.

    It starts from the result before, or from none when the call names another source. Raises
    ValueError with the sentence to say.
    """
    base = with_line(old, given)
    asked = base.asked if word is None else key_of(word)
    if asked not in RESULTS:
        words = f"{', '.join(RESULTS[:-1])} or {RESULTS[-1]}"
        raise ValueError(f"Nothing is written: the result is one of {words}.")
    kept, facts, no_such_run = base.run, base.facts, ""
    said: list[str] = []
    if run is not None:
        row = next((row for row in read_rows() if row["run_index"] == run), None)
        if row is not None:
            # A number from a table may be of a type that JSON cannot hold.
            kept, facts = int(run), _facts(row)
        elif kept is None:
            # A run that is not there is not kept: a later test would get its number.
            no_such_run = f"There is no run {cut(run, 20)} in the ledger."
        else:
            # The word was about the run that is not there, so it is not kept either.
            asked = base.asked
            said = [f"There is no run {cut(run, 20)} in the ledger, so run {kept} stays."]
    elif word is not None and asked not in NEEDS_RUN:
        kept, facts = None, ""
    new = replace(base, asked=asked, run=kept, facts=facts).resolved(no_such_run)
    return {part: getattr(new, part) for part in RESULT_PARTS}, said


def idea_source(
    name: str,
    source: str | None = None,
    link: str | None = None,
    passage: str | None = None,
    *,
    original: Mapping[str, object] | None = None,
    ours: Mapping[str, object] | None = None,
    result: str | None = None,
    run: int | None = None,
    api: TerminalApi | None = None,
) -> str:
    """Write down where the idea `name` came from; both versions side by side as text to print.

    `source` is needed once: author and title, or who posted it and when. `original` and `ours` take
    the rows market, dates, signal and costs; read them from the source's own text and write "not
    stated" for what it does not say. `result` is reported, repeated here, changed or unknown. What
    is left out keeps its last value, and a call that changes nothing writes nothing. When the call
    names another source, the passage, the rows of `original` and the result start empty. A `link`
    or a `passage` that gives no answer ("not stated", "none") counts as left out. The page of a
    saved idea of that name is updated.
    """
    title, key = clean(name), key_of(name)
    if not title:
        return NO_NAME
    given: dict = OWN_RESULT | ({"source": clean(source)} if clean(source) else {})
    texts = {"link": clean(link), "passage": clean(passage)}
    given |= {part: text for part, text in texts.items() if is_answer(part, text)}
    if "passage" in given:
        given["passage"] = given["passage"][:KEPT_PASSAGE]
    try:
        given |= _side("original", original) | _side("ours", ours)
        old = read_sources()[0].get(key, Source())
        if not (old.source or "source" in given):
            return (
                "Nothing is written. Name the source: author and title, or who posted it and when."
            )
        said: list[str] = []
        if result is not None or run is not None or with_line(old, given) != old:
            fields, said = _result(old, given, result, run)
            given |= fields
        if with_line(old, given) != old:
            append_note(NOTES, {"type": "source", "key": key, "name": old.name or title, **given})
            _carry_withdrawal(key, old)
            renamed = old.source and key_of(given.get("source", old.source)) != key_of(old.source)
            if renamed and old.link and "link" not in given:
                said.append(LINK_STAYS)
            said += _write_page(key, api)
        return _show(key, said)
    except LedgerError as error:
        return f"Nothing is written. {error}"
    except (RecordsError, ValueError) as error:
        return str(error)


def _carry_withdrawal(key: str, old: Source) -> None:
    """Keep the mark when only a link was added."""
    new = read_sources()[0][key]
    if old.withdrawal and not is_another(old, new) and new.withdrawal is None:
        day, why = old.withdrawal
        mark = {"type": "withdrawn", "origin": new.origin, "day": day, "why": why}
        append_note(NOTES, mark | LINK_FORM)


def withdraw_source(link_or_name: str, why: str, *, api: TerminalApi | None = None) -> str:
    """Mark an origin as retracted, deleted or corrected by its author, on every card it has.

    The cards and the runs stay. The page of each saved idea among them is written again.
    """
    wanted, why = (
        Source(source=clean(link_or_name), link=clean(link_or_name)),
        clean(why).rstrip("."),
    )
    if not why:
        return "Nothing is written. Say why the source is withdrawn."
    try:
        found = read_sources()[0]
        origins = {one.origin for one in found.values()}
        by_name = {
            one.origin for one in found.values() if key_of(one.source) == key_of(wanted.source)
        }
        # A card without a link has only its name to be marked by, so its exact name always works.
        exact = {wanted.origin, replace(wanted, link="").origin} & origins
        matching = exact or by_name
        if not exact and len(matching) > 1:
            return (
                f"Nothing is written: {len(matching)} origins have this name. "
                "Give the link of the one you mean; sources() lists them."
            )
        if not matching:
            return "Nothing is written. No card rests on this source; sources() lists them."
        marked = {key: one for key, one in found.items() if one.origin in matching}
        changed = {
            one.origin
            for one in marked.values()
            if one.withdrawal is None or one.withdrawal[1] != why
        }
        for origin in sorted(changed):
            append_note(NOTES, {"type": "withdrawn", "origin": origin, "why": why} | LINK_FORM)
        said = [
            line
            for key, card in marked.items()
            if card.origin in changed
            for line in _write_page(key, api)
        ]
        others = ", ".join(
            cut(card.name, CELL)
            for card in found.values()
            if card.origin in by_name - matching and card.withdrawal is None
        )
        by_link = (
            f"Not marked: {cut(others, 500)}. The source has the same name there, and a link: "
            "withdraw it by that link too."
        )
        one = read_sources()[0][next(iter(marked))]
        names = ", ".join(cut(card.name, CELL) for card in marked.values())
        return fit(
            [
                *one.withdrawn_lines(LIMITS[0]),
                f"Marked: {cut(names, 1000)}.",
                *([by_link] if others else []),
            ],
            said,
            [],
            left_out=lambda more: f"{more} more lines about pages are not shown." if more else "",
        )
    except RecordsError as error:
        return str(error)


def _withdrawn_words(one: Source) -> str:
    if one.withdrawal is None:
        return ""
    day, why = one.withdrawal
    return f"withdrawn {day}: {cut(why, CELL)}"


def _support(many: int, places: int, withdrawn: int) -> str:
    """How many ideas rest on how many origins, and the support that these still give."""
    said = (
        f"{many} idea{' rests' if many == 1 else 's rest'} on "
        f"{places} origin{'' if places == 1 else 's'}"
    )
    if not withdrawn:
        pieces = "one piece" if places == 1 else f"{places} pieces"
        return f"{said}, so {'it is' if many == 1 else 'they are'} {pieces} of support."
    left = places - withdrawn
    pieces = {0: "no support is", 1: "1 piece of support is"}.get(
        left, f"{left} pieces of support are"
    )
    return f"{said}; {withdrawn} {'is' if withdrawn == 1 else 'are'} withdrawn, so {pieces} left."


def sources() -> str:
    """One line for each origin, the last changed first, and how many ideas rest on them."""
    try:
        found, damaged = read_sources()
    except RecordsError as error:
        return str(error)
    if not found:
        return "\n".join(["No sources yet.", *damage_lines(damaged)])
    origins: dict[str, list[Source]] = {}
    for one in reversed(found.values()):
        origins.setdefault(one.origin, []).append(one)
    rows = [
        [
            cut(cards[0].source, CELL),
            cut(cards[0].link, CELL),
            cut(", ".join(cut(one.name, CELL) for one in reversed(cards)), 2 * CELL),
            # Two ideas on one paper may have ended differently, so each word is shown once.
            _withdrawn_words(cards[0])
            or ", ".join(dict.fromkeys(one.result for one in reversed(cards))),
        ]
        for cards in origins.values()
    ]
    # A withdrawal belongs to the origin, so each of its ideas has it.
    count = _support(len(found), len(origins), sum(bool(o[0].withdrawal) for o in origins.values()))
    return fit(
        [],
        rows,
        [*damage_lines(damaged), count],
        left_out=lambda older: f"{older} older origins are not shown." if older else "",
        draw=lambda shown: [table([["Name", "Link", "Ideas", "Result"], *shown])],
    )
