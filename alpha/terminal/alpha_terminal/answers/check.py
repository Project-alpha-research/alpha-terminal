"""`check_answer`: which numbers of a drafted answer come from the stored runs, and which do not.

Why it is built this way: an assistant that writes many figures can slip one in that no run made,
or put a right figure under a wrong name, and the owner cannot see it. So every number is compared
with the stored figures at the precision it was written with, and the rest is listed. It reads
numbers, names, days and markets; it does not judge the reasoning. It blocks nothing: the text it
returns is a note for the writer. With two runs, a figure belongs to the run its sentence names,
because the right number beside the wrong run is as wrong as an invented one. So is the figure of
holding the market under the name of the rule. In a table the names stand in the row and in the head
of the column (`tables`). Whose figure a number is stands in `owners`, the party that its own clause
names in `parties`, what the words call it in `names`, the figures of the stored trades in `trades`,
the direction of a difference in `direction`, a gain that is called a loss in `losses`, the days and
years in `days`, the number of tries in `tries`, the words for a run that ended with an error in
`failures`, the market of a run in `markets`, and `values` compares two numbers. The number and word
patterns are ported from Project-ALPHA's `alpha results check`; its citation tags and its old labels
are not carried.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from alpha_terminal.answers.days import DAY, day_notes
from alpha_terminal.answers.direction import wrong_direction
from alpha_terminal.answers.facts import (
    TOPIC_WORDS,
    Fact,
    differences,
    has_readings,
    run_facts,
)
from alpha_terminal.answers.failures import says_it_failed
from alpha_terminal.answers.losses import gain_told_as_loss, may_be_loss
from alpha_terminal.answers.markets import market_of_figure, markets_in, wrong_markets
from alpha_terminal.answers.names import EXPOSURE, SPELLED, has_other_unit, topic_of
from alpha_terminal.answers.owners import (
    NUMBER,
    RUN,
    RUNS,
    failed_owner,
    runs_named,
    sentence_after,
    sentence_before,
    sides_around,
)
from alpha_terminal.answers.parties import Party, party_at
from alpha_terminal.answers.tables import cell_at
from alpha_terminal.answers.trades import TRADE_TOPICS, stored_profits, trade_facts
from alpha_terminal.answers.tries import said_tries, tries_for
from alpha_terminal.answers.values import equals, is_apart
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.run_store import RunStoreError, load_script
from alpha_terminal.reports.words import market_parts
from alpha_terminal.text import fit

SHOWN = 12
LIMITS = "This compares numbers, names, days and markets. It does not check the reasoning."
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
# Not a measured figure: a clock time, a list number, a name such as `run 12`, `h=5` or an index,
# and the 95% that names a range.
_SKIPPED = re.compile(
    rf"\b\d{{1,2}}:\d{{2}}\b|(?m:^[ \t]*\d+[.)](?=\s))|{RUNS}|\bh=\d+"
    r"|\b95%(?=[ -](?:sharpe |wilson |block-bootstrap )?(?:range|interval|confidence)\b)"
    r"|\b(?:S&P|Nasdaq|Russell|Dow)[ -]\d+",
    re.IGNORECASE,
)
_DIFFERENCE = re.compile(
    r"\s*(?:(?:percentage\s+)?(points?)\b(?:\s+(?:higher|lower|more|less))?"
    r"|(?:higher|lower|more|less|fewer)\b)",
    re.IGNORECASE,
)
_OF_TRADES = re.compile(r"\b(?:trades?|won|win(?:s|ners?|ning)?)\b", re.IGNORECASE)


@dataclass
class Findings:
    checked: int = 0
    notes: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # small counts without a name


@dataclass(frozen=True)
class _Facts:
    """What the numbers of an answer are compared with."""

    known: Sequence[Fact]
    gaps: Sequence[Fact]  # the differences between two of them
    failed: set[int]  # the runs that ended with an error
    unread: set[int]  # the runs whose stored trades cannot be read
    only: int | None  # the run, when the answer is about one run
    market_of: dict[int, str]  # of each run that was sent and has facts
    markets: set[str]  # all markets on record
    tries: set[int]  # the places in the text that give the number of tries of a run


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group())


def _answers_to(fact: Fact, topic: str) -> bool:
    """The fact may carry this name. The shares of a Setup Lab horizon have a name of their own, and
    "win rate" is a fair word for one."""
    key = (fact.pair[0] if fact.pair else fact).key
    return not topic or fact.topic == topic or (topic in TRADE_TOPICS and " " in key)


def _runs_in_words(runs: set[int]) -> str:
    return f"run{'s' if len(runs) > 1 else ''} {' and '.join(str(n) for n in sorted(runs))}"


def _not_kept(written: str, runs: set[int]) -> str:
    whose = _runs_in_words(runs)
    return f"{written}: the trades of {whose} are not kept, so it cannot be compared."


def _named_by(
    visible: str,
    scanned: str,
    span: tuple[int, int],
    owners: set[int],
    fits: Sequence[Fact],
    facts: _Facts,
) -> tuple[set[int], str]:
    """The runs a number may belong to, and the words that say who names them. A clause that names
    a market and no run leaves the runs on that market."""
    place = "table" if cell_at(visible, span[0]) else "sentence"
    # A run without facts here has its own note, and says nothing about the number.
    named = owners & set(facts.market_of)
    market = market_of_figure(visible, scanned, *span, facts.markets)
    there = {run for run, its in facts.market_of.items() if its == market}
    # A setting is no result: a rule on QQQ may read "the 200-day average of SPY".
    if there and all(fact.key or fact.pair for fact in fits):
        return (named & there) or there, f"The {place} names {market}"
    return named, f"The {place} names {_runs_in_words(named)}"


def _note_on(
    written: str,
    topic: str,
    fits: Sequence[Fact],
    named: set[int],
    sides: set[str],
    party: Party,
    names: str,
) -> str | None:
    """What to look at in a number, given the facts of the same value; None when it is on record.
    `names` says what the text beside it names: "The sentence names run 2"."""
    right = [f for f in fits if _answers_to(f, topic)]
    here = [f for f in right if not named or not f.run or f.run in named]
    if any((not f.side or f.side in sides) and party.takes(f) for f in here):
        return None
    if here:
        fact, parts = here[0], {"earlier", "recent"}
        # A figure of one part under the name of the other was not meant for the whole run.
        other = fact.side in parts and "".join(sides & parts)
        owner = party.owner or (f"the {other} part's" if other else "the run's own")
        what = TOPIC_WORDS.get(fact.topic, "a figure").partition(" ")[2]
        return f"{written} is written as {owner} {what}. In run {fact.run} it is: {fact.label}."
    if right:
        return f"{written} is from run {right[0].run} ({right[0].label}). {names}."
    if not fits:
        return f"{written}: not from a run."
    near = [f for f in fits if f.run in named] or fits
    known = next((f for f in near if f.topic), near[0])
    return f"{written} is written as {TOPIC_WORDS[topic]}. In run {known.run} it is: {known.label}."


def _fits(
    scanned: str, match: re.Match[str], gap: re.Match[str] | None, topic: str, facts: _Facts
) -> list[Fact]:
    """The facts, or for "0.21 higher" the differences, that have the value written."""
    written = match.group()
    if gap:
        fits = [f for f in facts.gaps if is_apart(written, bool(gap.group(1)), f)]
        # A difference has no name of its own to correct: under another name it is no fit.
        fits = [f for f in fits if _answers_to(f, topic)]
    else:
        loss = may_be_loss(scanned, *match.span())
        fits = [f for f in facts.known if equals(written, f, loss, topic)]
    # Every stored return is a return a year.
    yearly = not has_other_unit(scanned, match.end())
    fits = [f for f in fits if yearly or f.topic != "return"]
    # The trades a year are worked out, so only a number that is called so is compared with them.
    return [f for f in fits if topic == "peryear" or f.topic != "peryear"]


def _check_numbers(scanned: str, visible: str, facts: _Facts, out: Findings) -> None:
    """`scanned` has blanks for what is not a figure; `visible` has the run numbers, place by
    place the same."""
    for match in NUMBER.finditer(scanned):
        written, (start, end) = match.group(), match.span()
        gap = _DIFFERENCE.match(scanned, end)
        money = visible[:start].endswith("$")
        topic = topic_of(scanned, start, gap.end() if gap else end, written, money)
        plain = re.fullmatch(r"\d+", written)
        # A bare count up to 10 or a year is ordinary language unless a word makes it a figure.
        if plain and not topic and (int(written) <= 10 or 1900 <= int(written) <= 2100):
            if int(written) <= 10:
                out.skipped.append(written)
            continue
        out.checked += 1
        owners = runs_named(visible, scanned, start, end)
        failed = failed_owner(visible, start, end, owners, facts.failed)
        if failed:
            out.notes.append(f"{written}: run {failed} ended with an error, so it has no figures.")
            continue
        if topic == EXPOSURE:
            said = f"{written} is written as the time in the market."
            out.notes.append(f"{said} The ledger does not keep that.")
            continue
        if start in facts.tries:
            continue
        fits = _fits(scanned, match, gap, topic, facts)
        named, names = _named_by(visible, scanned, (start, end), owners, fits, facts)
        sides = sides_around(visible, start, end)
        party = party_at(visible, scanned, start, end, facts.known)
        note = _note_on(written, topic, fits, named, sides, party, names)
        unread = named & facts.unread if named else facts.unread
        sentence = sentence_before(scanned, start) + sentence_after(scanned, end)
        of_trades = topic in TRADE_TOPICS or not topic and not fits and _OF_TRADES.search(sentence)
        if note and unread and of_trades:
            note = _not_kept(written, unread)
        elif gap and not note:
            size = f"{written} points" if gap.group(1) else written
            note = wrong_direction(visible, start, end, size, fits, facts.only)
        elif not note:
            own = [f for f in fits if not named or f.run in named]
            note = gain_told_as_loss(written, scanned, start, own, sides)
        if note:
            out.notes.append(note)


def _check_markets(
    text: str, asked: Sequence[Mapping], rows: Sequence[Mapping], out: Findings
) -> None:
    own = {market_parts(row)[0] for row in asked}
    others = {market_parts(row)[0] for row in rows} - own
    for name in sorted(markets_in(text, others)):
        out.notes.append(f"{name}: not a market of these runs ({', '.join(sorted(own))}).")
    out.notes += wrong_markets(text, rows, own)


def _check_said(
    text: str, kept: Sequence[Mapping], tries_said: Mapping[int, set[int]], out: Findings
) -> None:
    """What an answer with results must say: the tries, and costs that were off. `tries_said` are
    the places that give the tries of each run."""
    gives_result = re.search(r"sharpe|return|a year|profit", text, re.IGNORECASE)
    if not gives_result:
        return
    for row in kept:
        tries = (row.get("readings") or {}).get("alphaTrialCount")
        if tries is not None and tries > 1 and not tries_said[row["run_index"]]:
            out.notes.append(
                f"The answer does not say that run {row['run_index']} is one of "
                f"{tries} tries on this market."
            )
        off = (row.get("costs") or {}).get("on") is False
        if off and re.search(r"(?<!not )\bafter costs\b", text, re.IGNORECASE):
            out.notes.append(f"Run {row['run_index']} had no costs: its result is not after costs.")


def _ended_with_error(row: Mapping) -> bool:
    return "error" in (row.get("labels") or [])


def _pick_rows(text: str, runs: Sequence[int], rows: Sequence[Mapping], out: Findings) -> list:
    """The finished rows asked for; a run in the text that is not among them is named."""
    said = [int(n) for group in RUN.findall(text) for n in re.findall(r"\d+", group)]
    kept, bare = [], []
    markets = {market_parts(row)[0] for row in rows}
    for number in dict.fromkeys([*runs, *said]):
        if not 1 <= number <= len(rows):
            out.notes.append(f"There is no run {number}. The newest run is run {len(rows)}.")
        elif _ended_with_error(rows[number - 1]):
            if not says_it_failed(text, number, rows[number - 1], markets):
                out.notes.append(f"Run {number} ended with an error, so it has no figures.")
        elif number in runs:
            kept.append(rows[number - 1])
            if not has_readings(rows[number - 1]):
                bare.append(
                    f"Run {number} keeps no figures in the ledger, "
                    "so its numbers cannot be compared."
                )
        else:
            out.notes.append(f"Run {number} is named in the answer but was not sent in runs=.")
    out.notes[:0] = bare
    return kept


def _facts_of(
    runs: Sequence[int],
    kept: Sequence[Mapping],
    rows: Sequence[Mapping],
    script_of: Callable[[Mapping], str],
    profits_of: Callable[[Mapping], Sequence[float] | None] | None,
    tries: set[int],
) -> _Facts:
    known, unread = [], set()
    for row in kept:
        known += run_facts(row, script_of(row))
        profits = profits_of(row) if profits_of else None
        if profits is not None:
            known += trade_facts(row["run_index"], profits)
        elif profits_of and "totalTrades" in (row.get("readings") or {}):
            unread.add(row["run_index"])
    failed = {number for number, row in enumerate(rows, 1) if _ended_with_error(row)}
    only = runs[0] if len(set(runs)) == 1 else None
    sent = {fact.run for fact in known}
    market_of = {n: market_parts(row)[0] for row in kept if (n := row["run_index"]) in sent}
    markets = {market_parts(row)[0] for row in rows}
    gaps = differences(known)
    return _Facts(known, gaps, failed, unread, only, market_of, markets, tries)


def compare_text(
    text: str,
    runs: Sequence[int],
    rows: Sequence[Mapping],
    script_of: Callable[[Mapping], str] = lambda row: "",
    profits_of: Callable[[Mapping], Sequence[float] | None] | None = None,
) -> Findings:
    """The pure check: the answer against ledger rows that are already read. `profits_of` gives the
    profits of a run's stored trades, or None when they cannot be read; without it no figure of the
    trades is compared."""
    out = Findings()
    visible = _CODE.sub(_blank, text.replace("\u2212", "-").replace("\uff04", "$"))
    # "-$30" is the number -30; every place in the text stays where it is.
    visible = re.sub(r"(?<![\w.,%])-\$(?=\d)", "$-", visible)
    kept = _pick_rows(visible, runs, rows, out)
    scanned = DAY.sub(_blank, _SKIPPED.sub(_blank, visible)).replace("$", " ")
    said = said_tries(visible, scanned, rows)
    tries_said = {row["run_index"]: tries_for(said, row, rows) for row in kept}
    tries = set().union(*tries_said.values())
    facts = _facts_of(runs, kept, rows, script_of, profits_of, tries)
    _check_numbers(scanned, visible, facts, out)
    for spelled in SPELLED.finditer(scanned):
        out.notes.append(
            f'"{spelled.group()}" is written in words: write it in digits to check it.'
        )
    if kept:
        days, beside = day_notes(visible, kept)
        out.checked += days
        out.notes += beside
        asked = [rows[number - 1] for number in runs if 1 <= number <= len(rows)]
        _check_markets(visible, asked, rows, out)
        _check_said(visible, kept, tries_said, out)
    return out


def _script(row: Mapping) -> str:
    try:
        return load_script(row["script_sha256"]) if row.get("script_sha256") else ""
    except RunStoreError:
        return ""


def _text(checked: int, runs: Sequence[int], notes: Sequence[str], skipped: Sequence[str]) -> str:
    """The notes as a list, short enough to be read whole."""
    names = ", ".join(str(n) for n in runs[:SHOWN])
    if len(runs) > SHOWN:
        names += f" and {len(runs) - SHOWN} more"
    more = f" and {len(skipped) - 5} more" if len(skipped) > 5 else ""
    small = f"Not compared: {', '.join(skipped[:5])}{more} (small counts without a name)."
    tail = [small] if skipped else []
    if not notes:
        known = "all others are" if skipped else "all are"
        first = f"Checked {checked} numbers against run {names}: {known} on record."
        return "\n".join([first, *tail])
    beyond = max(0, len(notes) - SHOWN)
    return fit(
        [f"Checked {checked} numbers against run {names}. To look at:"],
        [f"- {note}" for note in notes[:SHOWN]],
        [LIMITS, *tail],
        left_out=lambda n: f"- and {n + beyond} more." if n + beyond else "",
    )


def check_answer(text: str, runs: Sequence[int]) -> str:
    """The note for the writer of an answer. It never stops the answer."""
    try:
        rows = read_rows()
    except LedgerError as problem:
        return f"The answer could not be checked. {problem}"
    if not rows or not runs:
        return "Nothing to check against: name the run numbers of the answer in runs=[...]."
    found = compare_text(text, runs, rows, _script, stored_profits)
    notes, skipped = (list(dict.fromkeys(said)) for said in (found.notes, found.skipped))
    return _text(found.checked, runs, notes, skipped)
