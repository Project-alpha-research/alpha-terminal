"""Everything on record about some markets, as plain parts: runs, ideas, studies, notes, next step.

Why it is built this way: a printed answer and a Notebook page must never say two different things,
so both are drawn from this one list. A part holds every item, newest first, and whoever draws it
says what was left out for room. Nothing is left out for being poor. The records are read once, and
a file that cannot be read becomes one sentence, so that it hides nothing else. A figure is the
ledger row's own and stands beside its commission and any doubt about the run; nothing is measured
here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from alpha_terminal.engine.clean import figures_contracts
from alpha_terminal.engine.ledger import LedgerError, main_sharpe, market_key, read_rows
from alpha_terminal.engine.recorded import warnings_of
from alpha_terminal.engine.trials import MANY_RULES, earlier_looks, own_rows, searched_by
from alpha_terminal.follow.book import journal
from alpha_terminal.follow.start import why_not
from alpha_terminal.ideas.card import read_cards
from alpha_terminal.ideas.memory import today
from alpha_terminal.ideas.memory_records import (
    Entry,
    Lesson,
    LessonStates,
    is_market,
    joined,
    read_lessons,
    read_queue,
)
from alpha_terminal.ideas.records import RecordsError, damage_lines, key_of
from alpha_terminal.ideas.run_names import RunNames
from alpha_terminal.ideas.saved import SavedIdeaError, load_ideas
from alpha_terminal.ideas.shelf import Study, load_shelf
from alpha_terminal.ideas.story_records import failed, is_test, market_name
from alpha_terminal.ideas.topics import Topic, topic_of
from alpha_terminal.journal import JournalError
from alpha_terminal.reports.ideas import tried_names
from alpha_terminal.reports.words import kind_words, market_parts
from alpha_terminal.setup_lab.controls import TRADES
from alpha_terminal.setup_lab.report import trades_words
from alpha_terminal.text import day

OUTSIDE = "These were made outside this program and are not in the count of tries."
WAITING = ("set aside", "waiting for data")
Item = tuple[str, ...]  # pieces of one line, so that a long piece is cut and the others stay


@dataclass(frozen=True)
class Part:
    heading: str
    items: tuple[Item, ...]
    what: str  # what the items are, for the sentence on those that are not shown
    remarks: tuple[str, ...] = ()  # sentences on the part, shown also when it has no items
    # For each item the sentence on joined contracts, when its figure is of a future; else empty.
    contracts: tuple[str, ...] = ()


def one_name(symbol: str) -> str:
    """The market as the tries are counted: SPY_LONG is SPY with older bars."""
    return market_key(symbol, "").partition("|")[0]


def symbol_of(row: Mapping) -> str:
    return one_name(market_parts(row)[0])


def _day(row: Mapping) -> str:
    return str(row.get("recorded_at") or "")[:10]


# --- the records ---------------------------------------------------------------------------------


@dataclass
class Research:
    """All records, read once. `problems` holds one sentence for each file that is not whole."""

    rows: list[dict] = field(default_factory=list)
    ideas: list[dict] = field(default_factory=list)  # the saved ideas, oldest first
    cards: list = field(default_factory=list)  # the last changed at the end
    lessons: list[Lesson] = field(default_factory=list)
    queue: list[Entry] = field(default_factory=list)
    studies: list[Study] = field(default_factory=list)
    followed: set[str] = field(default_factory=set)  # the ids of the saved ideas
    problems: list[str] = field(default_factory=list)
    tried: dict[int, str] = field(default_factory=dict)  # the library's idea of a run
    states: LessonStates = field(default_factory=LessonStates)
    now: str = field(default_factory=today)

    @property
    def tests(self) -> list[dict]:
        """The rows that tested one market."""
        return [row for row in self.rows if is_test(row) and is_market(symbol_of(row))]

    @property
    def many(self) -> list[dict]:
        """The rows that tested many markets at once."""
        return [row for row in self.rows if is_test(row) and not is_market(symbol_of(row))]

    def markets(self) -> list[str]:
        """Each market with a run, the newest run first; then those with notes only."""
        found = [symbol_of(row) for row in reversed(self.tests)]
        found += [market for lesson in self.lessons for market in lesson.markets]
        found += [entry.market for entry in self.queue if entry.market]
        return list(dict.fromkeys(found))

    def hunted(self) -> list[str]:
        """Each market an edge hunt or a search of markets read; it may have no run of its own."""
        read = (
            s
            for row in self.rows
            if row.get("kind") in MANY_RULES
            for s in row.get("symbols") or []
        )
        return list(dict.fromkeys(one_name(symbol) for symbol in read))


def _on_one_name(lesson: Lesson) -> Lesson:
    runs = (run | {"market": one_name(str(run.get("market") or ""))} for run in lesson.runs)
    return replace(lesson, market=one_name(lesson.market), runs=tuple(runs))


def read_research(*, count_new_bars: bool = True) -> Research:
    """Read all records. `count_new_bars=False` is for a page that must not change by itself."""
    found = Research(states=LessonStates(count_new_bars=count_new_bars))

    def tried[T](work: Callable[[], T], other: T) -> T:
        try:
            return work()
        except (LedgerError, SavedIdeaError, RecordsError, JournalError) as error:
            found.problems.append(str(error))
            return other

    found.rows, found.tried = tried(read_rows, []), tried_names()
    found.ideas = [one | {"symbol": one_name(one["symbol"])} for one in tried(load_ideas, [])]
    for name, work in (("cards", read_cards), ("lessons", read_lessons), ("queue", read_queue)):
        values, damaged = tried(work, ({}, 0))
        setattr(found, name, values)
        found.problems += damage_lines(damaged, name)
    found.cards = [one for one in found.cards.values() if one.name]
    # One name for one market, settled here: a note on SPY_LONG is a note on SPY.
    found.lessons = [_on_one_name(one) for one in found.lessons]
    found.queue = [replace(one, market=one_name(one.market)) for one in found.queue]
    # Also one that ended: the owner stopped it, so it is no next step.
    lines, broken = tried(journal().read, ([], []))
    found.followed = {line["idea"] for line in lines if line["type"] == "start"}
    found.problems += broken
    shelf = load_shelf()
    found.studies = shelf.studies
    found.problems += shelf.problems
    return found


# --- what a run measured -------------------------------------------------------------------------


def _paid(row: Mapping) -> str:
    pct = (row.get("costs") or {}).get("pct")
    if pct is None:
        return "commission not on record"
    return f"{pct:.2f}% a side" if pct > 0 else "not after costs"


def figure(row: Mapping) -> str:
    """What the run measured, in a few words, with its commission."""
    if failed(row):
        reason = " ".join(str(row.get("error") or "no reason on record").split())
        return f"it ended with an error: {reason[:160].rstrip('.')}"
    readings = row.get("readings") or {}
    sharpe, name = main_sharpe(row)
    if sharpe is not None:
        said = f"{name.replace('Out', 'out')} {sharpe:.2f} a year"  # it stands inside a sentence
    elif readings.get("horizons"):
        # The middle one, so that no result decides which horizon is told.
        held = sorted(readings["horizons"], key=int)
        bars = held[len(held) // 2]
        read = readings["horizons"][bars]
        mean = read.get("mean")
        said = "no complete match" if mean is None else f"mean {mean * 100:+.2f}% over {bars} bars"
        trades = readings.get("counted") == TRADES
        matches = f"{readings.get('matches', 0):,} matches"
        said += f", {trades_words(read['n']) if trades else matches}"
    else:
        said = "no figure on record"
    return f"{said}, {_paid(row)}"


def tries_words(rows: list[dict], markets: Sequence[str]) -> str:
    """The tries on these markets; those of a machine would hide what your own few say."""
    every, own = (
        sum(earlier_looks(some, market, "")[0] for market in markets)
        for some in (rows, own_rows(rows))
    )
    who = searched_by(rows, markets)
    return f"{every}" if own == every else f"{every} ({own} your own, the others by {who})"


def tried_markets(symbols: Iterable[str], rows: Iterable[Mapping], ledger: list[dict]) -> list[str]:
    """The market and bar size pairs to count tries on, the daily bars first.

    Each pair with a run, and the daily bars of each symbol when they have a try: ALPHA's own
    searches try daily bars also where the owner has no daily run.
    """
    daily = {market_key(symbol, "1d") for symbol in symbols}
    found = {market_key(*market_parts(row)) for row in rows}
    found |= {market for market in daily - found if earlier_looks(ledger, market, "")[0]}
    return sorted(found, key=lambda market: (not market.endswith("|1d"), market))


# --- the parts -----------------------------------------------------------------------------------


def _last_run(rows: Sequence[Mapping], names: RunNames) -> Part:
    if not rows:
        return Part("Last run", (), "runs")
    row = rows[-1]
    market = market_name(row)
    line = f"run {row['run_index']}, {_day(row)}, {kind_words(row.get('kind'))}, {market},"
    item = (line, f"{names.of(row)}:", f"{figure(row)}.", *warnings_of(row))
    return Part("Last run", (item,), "runs", contracts=(figures_contracts([row]),))


def _idea_item(name: str, runs: Sequence[Mapping]) -> Item:
    wrong = sum(failed(row) for row in runs)
    count = f"{len(runs)} run{'' if len(runs) == 1 else 's'}"
    count += f" ({wrong} with an error)" if wrong else ""
    first, last = _day(runs[0]), _day(runs[-1])
    made = f"on {last}" if first == last else f"from {first} to {last}"
    done = [row for row in runs if not failed(row)]
    if not done:
        return (f"{name}:", f"{count}, {made}, none with a result.")
    row = done[-1]
    bars = f"bars {day(row.get('bars_from'))} to {day(row.get('bars_to'))}."
    return (
        f"{name}:",
        f"{count}, {made};",
        f"newest result run {row['run_index']}:",
        f"{figure(row)},",
        bars if row.get("bars_to") else "days not on record.",
        *warnings_of(row),
    )


def _ideas(
    symbols: Sequence[str], rows: Sequence[Mapping], ledger: list[dict], names: RunNames
) -> Part:
    groups: dict[str, list[Mapping]] = {}
    for row in rows:
        name = names.of(row)
        groups[name] = [*groups.pop(name, []), row]  # the last tried at the end
    items = [_idea_item(name, runs) for name, runs in reversed(groups.items())]
    tries = [
        f"Tries on {market.replace('|', ' ')}: {tries_words(ledger, [market])}."
        for market in tried_markets(symbols, rows, ledger)
    ]
    # An item shows the figure of its newest run with a result.
    done = ([row for row in runs if not failed(row)][-1:] for runs in reversed(groups.values()))
    contracts = tuple(figures_contracts(newest) for newest in done)
    return Part("Ideas tried", tuple(items), "ideas", tuple(tries), contracts)


def _studies(studies: Sequence[Study], topic: Topic) -> Part:
    items = [
        (
            study.question,
            f"Result: {study.result}",
            f"Dates: {study.dates}",
            f"Limits: {' '.join(study.limits) or 'none noted'}",
        )
        for study in studies
        if topic.says(*study.topics, study.question, study.markets)
    ]
    remark = (OUTSIDE,) if items else ()
    return Part("Your own earlier studies", tuple(items), "studies", remark)


def lesson_doubts(lesson: Lesson, rows: Sequence[Mapping]) -> Item:
    """Each doubt about the runs of a lesson, after the numbers of the runs it is about."""
    runs = {run["run"] for run in lesson.runs}
    found: dict[str, list[int]] = {}
    for row in rows:
        for doubt in warnings_of(row) if row["run_index"] in runs else ():
            found.setdefault(doubt, []).append(row["run_index"])
    return tuple(piece for doubt, of in found.items() for piece in (f"Run {joined(of)}:", doubt))


def _lesson_contracts(lesson: Lesson, rows: Sequence[Mapping]) -> str:
    """For the figures of the runs a lesson rests on, which stand behind its text."""
    runs = {run["run"] for run in lesson.runs}
    return figures_contracts(row for row in rows if row["run_index"] in runs)


def _lesson_item(lesson: Lesson, state: str, rows: Sequence[Mapping]) -> Item:
    about = f" ({lesson.market})" if lesson.market else ""
    return (
        f"Lesson {lesson.number}, {lesson.day}{about}:",
        " ".join(part for part in (lesson.text, lesson.scope) if part),
        *(f"[{ground}]" for ground in lesson.grounds()),
        *lesson_doubts(lesson, rows),
        f"State: {state.rstrip('.')}.",
    )


def entry_item(entry: Entry) -> Item:
    until = f" | until {entry.until}" if entry.until else ""
    market = f" | {entry.market}" if entry.market else ""
    return (entry.name, f"| {entry.state}{market} |", entry.why, f"| {entry.day}{until}")


def _can_follow(idea: Mapping, research: Research) -> bool:
    row = next((row for row in research.rows if row["run_index"] == idea["run"]), None)
    return row is not None and not why_not(row)


def next_step(
    research: Research, topic: Topic, entries: Sequence[Entry], rows: Sequence[Mapping]
) -> Part:
    """The first that exists: due, to investigate, saved and not followed, a card without a run."""
    due = next((entry for entry in entries if entry.due(research.now)), None)
    look = next((entry for entry in entries if entry.state == "investigate"), None)
    idea = next(
        (
            idea
            for idea in reversed(research.ideas)
            if (idea["symbol"] in topic.symbols or topic.says(idea["name"]))
            and idea["id"] not in research.followed
            and _can_follow(idea, research)
        ),
        None,
    )
    tested = {key_of(idea["name"]) for idea in research.ideas if idea["run"] is not None}
    empty = next(
        (
            one
            for one in reversed(research.cards)
            if not one.runs
            and topic.says(one.name, one.fields.get("claim", ""))
            and key_of(one.name) not in tested
        ),
        None,
    )
    item: Item
    if due:
        item = (
            f'"{due.name}"',
            f"is due since {due.until} ({due.state}:",
            f"{due.why.rstrip('.')}).",
        )
    elif look:
        item = ("Look into", f'"{look.name}":', f"{look.why.rstrip('.')}.")
    elif idea:
        item = (f'"{idea["name"]}"', "is saved and not followed on paper. Ask to follow it.")
    elif empty:
        item = (f'The card "{empty.name}"', "has no run yet. Test it.")
    elif rows:
        item = (f"No next step is noted. Ask what to check next for run {rows[-1]['run_index']}.",)
    else:
        return Part("Next step", (), "steps")
    return Part("Next step", (item,), "steps")


def market_parts_of(
    symbols: Iterable[str], words: Iterable[str] = (), *, research: Research | None = None
) -> list[Part]:
    """What is on record about these markets, and in the notes that say one of `words`.

    The words that name a market ("gold" for GLD) are always looked for. Give `research` to read
    the records once for many markets. Files that are not whole are in `research.problems`.
    """
    held = research or read_research()
    topic, names = topic_of(symbols, words), RunNames(held.rows, held.cards, held.ideas, held.tried)
    rows = [row for row in held.tests if symbol_of(row) in topic.symbols]
    lessons = [
        one
        for one in held.lessons
        if set(one.markets) & set(topic.symbols) or topic.says(one.text, one.scope)
    ]
    noted = [_lesson_item(one, held.states.of(one), held.rows) for one in lessons]
    joining = tuple(_lesson_contracts(one, held.rows) for one in lessons)
    entries = [
        entry
        for entry in held.queue
        if entry.market in topic.symbols or topic.says(entry.name, entry.why)
    ]
    waiting = [entry_item(entry) for entry in entries if entry.state in WAITING]
    return [
        _last_run(rows, names),
        _ideas(topic.symbols, rows, held.rows, names),
        _studies(held.studies, topic),
        Part("Lessons", tuple(noted), "lessons", contracts=joining),
        Part("Set aside or waiting for data", tuple(waiting), "notes"),
        next_step(held, topic, entries, rows),
    ]
