"""`explain`: what a line of a report means, shown on the owner's own last run.

Prompt that leads here: "Teach me what the deflated Sharpe means on my last run."

Why it is built this way: a definition alone stays empty, so the card is followed by the figures of
a recorded run, in the labels and formats of its report page, and by one call that looks further.
The figures are read from the ledger or from the page itself, so they cannot differ from the page.
A text that stands on a page of the run (its report or the page of its shapes, that of a saved idea
with the run, a story that names it, or its pictures) never goes to the word search, because a wrong
card is worse than none.
Explaining tests nothing: no ledger row and no try.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

from alpha_terminal.checks import Check, shown
from alpha_terminal.engine.kinds import kind_words, market_parts
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.recorded import RERUN_KINDS, RecordedError, find_row, said_of
from alpha_terminal.ideas.records import RecordsError
from alpha_terminal.ideas.saved import SavedIdeaError
from alpha_terminal.learn.cards import SHAPE_CARDS, Card, card_for, cards, flat, named
from alpha_terminal.learn.page_lines import (
    SHAPE_KEYS,
    PageLine,
    look_up,
    newest_setup,
    newest_shape,
    newest_with_parts,
    page_lines,
    picture_lines,
    saved_lines,
    story_lines,
    why_missing,
)
from alpha_terminal.reports.more_numbers import BEST_SETTINGS, table_of
from alpha_terminal.reports.words import (
    NOT_DEFINED,
    READING_LABELS,
    error_line,
    format_value,
    wider_note,
)
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import Reading, cut, fit

SETUP_CARDS = ("setup-matches", "setup-returns")  # their lines stand on the pages of a setup only
# The notes of a run have no length limit, and a text over 2,000 characters is not read.
LONGEST_VALUE = 240
NO_PAGE = (
    "The page of run {} cannot be read, so its lines are not shown here. Start ALPHA Terminal and "
    "ask again; if the page is gone, make the search again with as_page=True."
)
BASICS = (
    "A test replays a written rule on old bars and shows what it would have made.",
    "Costs are taken off because every trade pays them, also a trade that loses.",
    "Tries are counted because the best of many empty rules looks good by luck alone.",
    "Random dates are drawn to see if the days of the rule did better than any other days.",
    "A test cannot say what comes next, and it does not see stocks that have left the list.",
)


def explain(text: str = "", run: int | None = None, *, api: TerminalApi | None = None) -> Reading:
    """What `text` means, with the figures of run `run`, or of the newest run that has one."""
    if not str(text).strip():
        return Reading("\n".join(BASICS), {})
    card = _meant(text, run, api)
    if card is None:
        titles = [f"- {card.title}" for card in cards()]
        return Reading("\n".join(["No card fits these words. There is one for:", *titles]), {})
    lines = [
        card.title,
        f"Asks: {card.asks}",
        f"Read it: {card.read}",
        f"What can fool it: {card.fools}",
    ]
    try:
        row = _newest(card, api) if run is None else find_row(run)
    except (LedgerError, RecordedError) as problem:
        return Reading("\n".join([*lines, "", str(problem)]), {"card": card.id})
    if row is None:
        return Reading("\n".join(lines), {"card": card.id})
    data = {"card": card.id, "run": row["run_index"]}
    figures = _figures(card, row, api)
    if not figures:
        return Reading("\n".join([*lines, "", _nothing(card, row)]), data)
    tail = [*_best_of_many(card, row), *_next(card, row)]
    return Reading(_short([*lines, "", *_own(row)], figures, tail, text), data)


def _short(head: Sequence[str], figures: Sequence[str], tail: Sequence[str], asked: str) -> str:
    """The text; when it is too long the last figures go, but never the line that was asked for."""
    said = flat(asked)
    places = sorted(range(len(figures)), key=lambda at: flat(figures[at]) not in said)
    return fit(
        head,
        places,
        tail,
        left_out=_left_out,
        draw=lambda kept: [figures[at] for at in sorted(kept)],
    )


def _left_out(count: int) -> str:
    if not count:
        return ""
    lines = "line of this part stands" if count == 1 else "lines of this part stand"
    return f"{count} more {lines} on the page."


def _meant(text: str, run: int | None, api: TerminalApi | None) -> Card | None:
    """The card of a name, else that of the line on the page of the run, else of the words."""
    if (card := named(text)) is not None:
        return card
    try:
        row = newest_with_parts() if run is None else find_row(run)
        on_page, card = look_up(text, page_lines(row, api) if row else [])
        for lines in _other_pages(row, api) if row and not on_page else []:
            on_page, card = look_up(text, lines)
            if on_page:
                break
    except (LedgerError, RecordedError):  # `explain` says it under the card
        on_page = False
    except (SavedIdeaError, RecordsError):  # without the owner's files there is no saved page
        on_page = False
    return card if on_page else card_for(text)


def _other_pages(row: dict, api: TerminalApi | None) -> Iterator[list[PageLine]]:
    """The pages of the run beside its own one; the pictures last, since they are drawn for it."""
    yield from saved_lines(row)
    yield from story_lines(row["run_index"], api)
    yield picture_lines(row)


def _nothing(card: Card, row: dict) -> str:
    said = error_line(row)
    if row.get("kind") in SHAPE_KEYS and SHAPE_CARDS.get(card.id) == row["kind"]:
        return said or NO_PAGE.format(row["run_index"])
    if said is None and not card.readings:
        said = why_missing(page_lines(row))
    return said or f"Run {row['run_index']} has no figure for this."


def _newest(card: Card, api: TerminalApi | None) -> dict | None:
    """The newest run with a figure for this card; None when no run has one."""
    if card.id in SHAPE_CARDS:
        return newest_shape(SHAPE_CARDS[card.id], api)
    if card.id in SETUP_CARDS:
        return newest_setup()
    if not card.readings:
        return newest_with_parts()
    return next((row for row in reversed(read_rows()) if _has_one(card, row)), None)


def _has_one(card: Card, row: Mapping) -> bool:
    if error_line(row):
        return False
    readings = row.get("readings") or {}
    if any(readings.get(name) is not None for name in card.readings):
        return True
    if not _in_table(card, row):
        return False
    whole = table_of(row).figures.get("Whole run", {})
    return any(whole.get(name) is not None for name in card.readings)


def _in_table(card: Card, row: Mapping) -> bool:
    """Whether the card is on lines of the table "More numbers", which needs a stored result."""
    named = all(name in READING_LABELS for name in card.readings)
    return not named and bool(row.get("result_sha256"))


def _table_lines(card: Card, row: Mapping) -> list[str]:
    """The card's lines of the table "More numbers", under the table's head; empty without one."""
    if not _in_table(card, row):
        return []
    head, *lines = table_of(row).table.split("\n")
    kept = [line for line in lines if line.startswith(card.readings)]
    return [head, *kept] if kept else []


def _page_figures(card: Card, row: dict, api: TerminalApi | None) -> list[str]:
    """The lines of the page under a card that has no reading in the row."""
    lines = [line.text for line in page_lines(row, api) if line.card == card and not line.heading]
    # The page says so in its heading, which is not shown here.
    return [*lines, BEST_SETTINGS] if lines and row.get("kind") == "walkforward" else lines


def _figures(card: Card, row: dict, api: TerminalApi | None) -> list[str]:
    """The card's readings of this run, each with its name and value as on its report page."""
    if error_line(row):
        return []
    if not card.readings:
        return _page_figures(card, row, api)
    readings = row.get("readings") or {}
    found = [
        f"{READING_LABELS[name]}: {_value(name, readings[name])}"
        for name in card.readings
        if name in READING_LABELS and name in readings
    ]
    return found or _table_lines(card, row)


def _value(name: str, value: object) -> str:
    if value is None:
        return NOT_DEFINED
    said = "; ".join(map(str, value)) if isinstance(value, list) else format_value(name, value)
    return cut(said, LONGEST_VALUE)


def _own(row: Mapping) -> list[str]:
    """What the figures below it are of, and what is wrong with that run."""
    market = " ".join(part for part in market_parts(row) if part)
    kind = kind_words(row.get("kind"))
    pct = (row.get("costs") or {}).get("pct")
    cost = f"commission {pct:.2f}% a side" if pct else "not after costs"
    if pct is None:
        cost = "its commission was not recorded"
    made = str(row.get("recorded_at") or "")[:10]
    head = f"Your own numbers, run {row['run_index']}: {kind}, {market}, made on {made}, {cost}."
    return [head, *said_of(row)]


def _best_of_many(card: Card, row: Mapping) -> list[str]:
    """What the count of tries means in figures; nothing with one try or without the figure."""
    readings = row.get("readings") or {}
    tries, best = readings.get("alphaTrialCount"), readings.get("alphaExpectedMaxSharpe")
    if card.id != "deflated-sharpe" or best is None or not tries or tries < 2:
        return []
    which = "that differ as much as yours" if wider_note(readings) else "without any skill"
    return [
        f"On this market {tries} tries are on record. The best of {tries} tries {which} "
        f"would show a Sharpe of about {best:.2g} a bar."
    ]


def _next(card: Card, row: Mapping) -> list[str]:
    """The first worry of the card whose call is built, as code for this run."""
    built = {check.id: check for check in shown()}
    check = next((built[name] for name in card.next if name in built), None)
    if check is None:
        return []
    lines = ["", "Next:", check.code(row["run_index"]), f"It tells {check.reason}."]
    if _has_example(check):
        lines.append("The settings in this code are examples: put in your own.")
    if row.get("kind") not in RERUN_KINDS and check.fits != "setup":
        lines.append(
            "This call needs a plain backtest. Run one with the settings you want, and use its "
            "number."
        )
    return lines


def _has_example(check: Check) -> bool:
    return check.call != f"{check.function}({{run}})"
