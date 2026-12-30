"""What is already known about a market, for a chat that starts anew.

Why it is built this way: a new chat remembers nothing, and the owner says only "carry on with the
gold research". So one call turns the words into markets, says how it read them, and prints what the
records hold: the last run, the ideas tried, the owner's own earlier studies, the lessons, what was
set aside, and the next step. The answer is short, because the assistant quotes it whole; each part
that was cut says how much is not shown, and the oldest goes first. It reads and measures nothing.

Prompt: "Carry on with the gold research."
"""

from __future__ import annotations

from collections.abc import Sequence

from alpha_terminal.ideas.know_parts import (
    WAITING,
    Item,
    Part,
    Research,
    entry_item,
    market_parts_of,
    next_step,
    read_research,
    symbol_of,
    tried_markets,
    tries_words,
)
from alpha_terminal.ideas.memory_records import is_market
from alpha_terminal.ideas.records import clean
from alpha_terminal.ideas.shelf import whole_words
from alpha_terminal.ideas.story_records import failed
from alpha_terminal.ideas.topics import WORDS, topic_of
from alpha_terminal.text import MAX_TEXT, cut, fit

__all__ = ["market_parts_of", "what_do_we_know"]

NOTHING = "No research is on record yet. Test an idea first."
SHOWN = {"ideas": 6, "studies": 4, "lessons": 5, "notes": 5}
ONE_OR_MANY = {
    "ideas": ("older idea is", "older ideas are"),
    "studies": ("more study is", "more studies are"),
    "lessons": ("older lesson is", "older lessons are"),
    "notes": ("older note is", "older notes are"),
}
PIECE_LIMITS = (220, 120, 70)  # each piece of a line is cut to the first of these that fits
SHOWN_PROBLEMS = 2
SHOWN_REMARKS = 6
SHOWN_NAMES = 12  # markets named in the first line
SHOWN_MARKETS = 40


# --- from words to markets -----------------------------------------------------------------------


def _symbols(research: Research) -> list[str]:
    """Every market the records, ALPHA's own searches or the short list name."""
    saved = [idea["symbol"] for idea in research.ideas if is_market(idea["symbol"])]
    listed = [symbol for symbols in WORDS.values() for symbol in symbols]
    return list(dict.fromkeys([*research.markets(), *saved, *research.hunted(), *listed]))


def _plain_words(text: str) -> list[str]:
    return [name for name in WORDS if whole_words(name).search(text)]


def _named_markets(text: str, research: Research) -> list[str]:
    """The markets the text names: the whole text, a plain word, then a symbol in capitals in it."""
    asked = text.upper().removesuffix("_LONG")  # SPY with older bars
    known = _symbols(research)
    whole = [s for s in known if asked in (s, s.partition("/")[0])]
    names = _plain_words(text)
    if whole and not any(set(whole) & set(WORDS[name]) for name in names):
        return whole
    if names:
        return [symbol for name in names for symbol in WORDS[name]]
    return _symbols_in(text, known, 2)


def _symbols_in(text: str, known: Sequence[str], shortest: int) -> list[str]:
    tokens = {token.strip(".,;:!?\"'()") for token in text.split()}
    return [s for s in known if len(s) >= shortest and {s, s.partition("/")[0]} & tokens]


def _noted_markets(text: str, research: Research) -> list[str]:
    """The markets of the notes that hold the text."""
    says = whole_words(text).search
    cards = [one for one in research.cards if says(one.name) or says(one.fields.get("claim", ""))]
    runs = {run for one in cards for run in one.runs}
    # An idea without a test, and a ranking of a whole class, are on no one market.
    ideas = [idea for idea in research.ideas if is_market(idea["symbol"])]
    found = [idea["symbol"] for idea in ideas if says(idea["name"])]
    found += [symbol_of(row) for row in research.tests if row["run_index"] in runs]
    found += [m for one in research.lessons if says(f"{one.text} {one.scope}") for m in one.markets]
    found += [
        entry.market
        for entry in research.queue
        if entry.market and says(f"{entry.name} {entry.why}")
    ]
    return list(dict.fromkeys(found))


def _reading(symbols: Sequence[str]) -> str:
    """How the words were read; the same for every way to name the same markets."""
    topic, listed = topic_of(symbols), ", ".join(symbols)
    says = [word if word.isupper() else word.lower() for word in topic.words]
    groups = [name for name, own in WORDS.items() if set(own) <= set(symbols)]
    if {s for name in groups for s in WORDS[name]} == set(symbols):
        named = " or ".join(name if name.isupper() else name.lower() for name in groups)
        return f"{' and '.join(groups)}: {listed} and every note that says {named}."
    every = f", and every note that says {' or '.join(says)}" if says else ""
    return f"{listed}: every run on {'it' if len(symbols) == 1 else 'them'}{every}."


# --- the text ------------------------------------------------------------------------------------


def _line(item: Item, limit: int) -> str:
    return " ".join(cut(piece, limit) for piece in item)


def _remark_lines(part: Part) -> list[str]:
    """The sentences on a part. Only the tries have more than one: a sentence for each market."""
    left = len(part.remarks) - SHOWN_REMARKS
    pairs = "pair of market and bar size is" if left == 1 else "pairs of market and bar size are"
    more = [f"Tries on {left} more {pairs} not shown."] if left > 0 else []
    return [*part.remarks[:SHOWN_REMARKS], *more]


def _part_lines(part: Part, count: int, limit: int) -> list[str]:
    if not part.items:
        return [f"{part.heading}: none on record.", *_remark_lines(part)]
    if part.what not in SHOWN:
        return [f"{part.heading}: {_line(part.items[0], limit)}"]
    left = len(part.items) - count
    one, many = ONE_OR_MANY[part.what]
    return [
        f"{part.heading}:",
        *(f"- {_line(item, limit)}" for item in part.items[:count]),
        *([f"{left} {one if left == 1 else many} not shown."] if left else []),
        *_remark_lines(part),
    ]


def _problem_lines(problems: Sequence[str]) -> list[str]:
    more = len(problems) - SHOWN_PROBLEMS
    rest = [f"{more} more problem{'' if more == 1 else 's'} with the records."] if more > 0 else []
    return [*(cut(problem, 250) for problem in problems[:SHOWN_PROBLEMS]), *rest]


def _text(first: str, parts: Sequence[Part], problems: Sequence[str]) -> str:
    """The answer in fewer than `MAX_TEXT` characters; the next step is always the last line."""
    counts = [min(len(part.items), SHOWN.get(part.what, 1)) for part in parts]

    def render(limit: int) -> str:
        told = zip(parts, counts, strict=True)
        contracts = next((s for part, n in told for s in part.contracts[:n] if s), "")
        shown = [_part_lines(p, n, limit) for p, n in zip(parts, counts, strict=True)]
        lines = [line for lines in shown[:-1] for line in lines]
        fixed = [*_problem_lines(problems), *([contracts] if contracts else [])]
        return "\n".join([first, *lines, *fixed, *shown[-1]])

    for limit in PIECE_LIMITS:
        text = render(limit)
        if len(text) < MAX_TEXT:
            return text
    while len(text) >= MAX_TEXT and max(counts) > 1:
        counts[counts.index(max(counts))] -= 1
        text = render(PIECE_LIMITS[-1])
    return text


def _market_line(symbol: str, research: Research) -> str:
    rows = [row for row in research.tests if symbol_of(row) == symbol]
    markets = tried_markets([symbol], rows, research.rows)
    tries = f"tries: {tries_words(research.rows, markets)}"
    if not rows:
        return f"- {symbol}: no run, notes only{f', {tries}' if markets else ''}"
    wrong = sum(failed(row) for row in rows)
    count = f"{len(rows)} run{'' if len(rows) == 1 else 's'}"
    count += f" ({wrong} with an error)" if wrong else ""
    newest = rows[-1]
    return (
        f"- {symbol}: {count}, the newest is run {newest['run_index']} on "
        f"{str(newest.get('recorded_at'))[:10]}, {tries}"
    )


def _many_line(research: Research) -> list[str]:
    """One line on the tests that belong to no single market, so that they are not hidden."""
    rows = research.many
    if not rows:
        return []
    day = str(rows[-1].get("recorded_at"))[:10]
    return [
        f"Tests of many markets at once: {len(rows)}, the newest is run "
        f"{rows[-1]['run_index']} on {day}."
    ]


def _no_market(research: Research) -> str:
    """The sentence when no market has a run or a note: what else is on record, if anything."""
    held = (
        ("saved idea", research.ideas),
        ("card", research.cards),
        ("study", research.studies),
        ("lesson", research.lessons),
        ("note", research.queue),
    )
    many = {"study": "studies"}
    counts = [
        f"{len(found)} {name if len(found) == 1 else many.get(name, f'{name}s')}"
        for name, found in held
        if found
    ]
    if not counts:
        return "" if research.many else NOTHING
    return (
        f"No market has a run of its own yet. On record: {', '.join(counts)}. "
        "Ask with a word from its text."
    )


def _waiting_lines(research: Research) -> list[str]:
    """What waits, whatever its market, and the next step: an idea without a market is on no other
    line of this answer."""
    waiting = [entry_item(entry) for entry in research.queue if entry.state in WAITING]
    left = len(waiting) - SHOWN["notes"]
    # Two spaces and no dash: in this answer a line with a dash is a market.
    listed = [f"  {_line(item, PIECE_LIMITS[1])}" for item in waiting[: SHOWN["notes"]]]
    more = [f"{left} more {'is' if left == 1 else 'are'} not shown."] if left > 0 else []
    # Without a market or a word only an entry of the queue can be the step.
    step = next_step(research, topic_of([]), research.queue, []).items
    return [
        *(["Set aside or waiting for data:", *listed, *more] if waiting else []),
        f"Next step: {_line(step[0], PIECE_LIMITS[1]) if step else 'none is noted.'}",
        "Print queue() from alpha_terminal.ideas.memory for the whole list.",
    ]


def _all_markets(research: Research) -> str:
    markets, damage = research.markets(), _problem_lines(research.problems)
    many = _many_line(research)
    if not markets:
        waiting = _waiting_lines(research) if research.queue else []
        return "\n".join(line for line in (*many, _no_market(research), *waiting, *damage) if line)
    lines = [_market_line(symbol, research) for symbol in markets[:SHOWN_MARKETS]]
    beyond = len(markets) - len(lines)

    def left_out(cut_off: int) -> str:
        left = beyond + cut_off
        return f"{left} more market{' is' if left == 1 else 's are'} not shown." if left else ""

    return fit(
        ["Markets with research, the newest run first:"],
        lines,
        [
            *many,
            *_waiting_lines(research),
            *damage,
            f'For one market, ask what_do_we_know("{markets[0]}").',
        ],
        left_out=left_out,
    )


def _nothing_on(text: str, research: Research) -> str:
    markets = sorted(research.markets())
    named = ", ".join(markets[:SHOWN_MARKETS])
    more = len(markets) - SHOWN_MARKETS
    named += f" and {more} more" if more > 0 else ""
    says = f'Nothing on record is about "{cut(text, 80)}".'
    if markets:
        return f"{says} Markets with research: {named}."
    held = _no_market(research)
    if held == NOTHING:
        return held
    return "\n".join([*_many_line(research), f"{says} {held}".strip()])


def _on_markets(symbols: Sequence[str], research: Research) -> tuple[str, list[Part]]:
    return _reading(symbols), market_parts_of(symbols, research=research)


def _on_notes(asked: str, research: Research) -> tuple[str, list[Part]]:
    symbols = _noted_markets(asked, research)
    left = len(symbols) - SHOWN_NAMES
    listed = ", ".join([*symbols[:SHOWN_NAMES], *([f"{left} more"] if left > 0 else [])])
    where = f"stands in the notes on {listed}. Shown: {listed} and" if symbols else "is read as"
    first = f'"{cut(asked, 80)}" {where} every note that says it.'
    return first, market_parts_of(symbols, [asked], research=research)


def _found(parts: Sequence[Part]) -> bool:
    return any(part.items or part.remarks for part in parts)


def what_do_we_know(text: str = "") -> str:
    """Everything on record about the market or the word in `text`, as a text to print.

    A symbol ("BTC/USD", "btc"), a plain word ("gold") or a word of a note all work. Without a text
    each market with research is one line, and what waits and the next step follow.
    """
    research, asked = read_research(), clean(text)
    if not asked:
        return _all_markets(research)
    symbols = _named_markets(asked, research)
    first, parts = _on_markets(symbols, research) if symbols else _on_notes(asked, research)
    if not _found(parts):
        # In small letters a symbol may be a plain word (ALL, NOW), so it is tried last.
        symbols = _symbols_in(asked.upper(), _symbols(research), 3)
        first, parts = _on_markets(symbols, research)
    if not _found(parts):
        return "\n".join([_nothing_on(asked, research), *_problem_lines(research.problems)])
    return _text(first, parts, research.problems)
