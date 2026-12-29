"""`check_answer`: which numbers of a drafted answer come from the stored runs, and which do not.

Why it is built this way: an assistant that writes many figures can slip one in that no run made,
or put a right figure under a wrong name, and the owner cannot see it. So every number is compared
with the stored figures at the precision it was written with, and the rest is listed. It reads
numbers, names, days and markets; it does not judge the reasoning. It blocks nothing: the text it
returns is a note for the writer. With two runs, a figure belongs to the run its sentence names,
because the right number beside the wrong run is as wrong as an invented one. So is the figure of
holding the market under the name of the rule. In a table the names stand in the row and in the head
of the column (`tables`). Whose figure a number is stands in `owners`, what the words call it in
`names`, the figures of the stored trades in `trades`, the direction of a difference in `direction`,
and `values` compares two numbers. The number and word patterns are ported from Project-ALPHA's
`alpha results check`; its citation tags and its old labels are not carried.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from alpha_terminal.answers.direction import wrong_direction
from alpha_terminal.answers.facts import (
    TOPIC_WORDS,
    Fact,
    differences,
    has_readings,
    run_days,
    run_facts,
)
from alpha_terminal.answers.names import EXPOSURE, has_other_unit, topic_of
from alpha_terminal.answers.owners import (
    NUMBER,
    RUN,
    RUNS,
    failed_owner,
    names_market,
    runs_named,
    says_it_failed,
    sentence_after,
    sentence_before,
    sides_around,
)
from alpha_terminal.answers.tables import cell_at
from alpha_terminal.answers.trades import TRADE_TOPICS, stored_profits, trade_facts
from alpha_terminal.answers.values import equals, is_apart
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.run_store import RunStoreError, load_script
from alpha_terminal.reports.words import market_parts
from alpha_terminal.text import fit

SHOWN = 12
LIMITS = "This compares numbers, names, days and markets. It does not check the reasoning."
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_DAY = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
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
_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million)"
)
_SPELLED = re.compile(
    rf"\b{_WORD}(?:[\s-]+(?:and[\s-]+)?{_WORD})*(?=\s+(?:trades?|tries|percent)\b)", re.IGNORECASE
)
_TRIES = r"\b(?:tries|trials|try count)\b"
_OF_TRADES = re.compile(r"\b(?:trades?|won|win(?:s|ners?|ning)?)\b", re.IGNORECASE)
_LOSS = re.compile(r"\b(?:fall|fell|lost|loss|drawdown|down|dropped)\b", re.IGNORECASE)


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


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group())


def _answers_to(fact: Fact, topic: str) -> bool:
    """The fact may carry this name. The shares of a Setup Lab horizon have a name of their own, and
    "win rate" is a fair word for one."""
    key = (fact.pair[0] if fact.pair else fact).key
    return not topic or fact.topic == topic or (topic in TRADE_TOPICS and " " in key)


def _not_kept(written: str, runs: set[int]) -> str:
    names = " and ".join(str(n) for n in sorted(runs))
    whose = f"run{'s' if len(runs) > 1 else ''} {names}"
    return f"{written}: the trades of {whose} are not kept, so it cannot be compared."


def _note_on(
    written: str, topic: str, fits: Sequence[Fact], named: set[int], sides: set[str], place: str
) -> str | None:
    """What to look at in a number, given the facts of the same value; None when it is on record.
    `place` is where its names were read: "sentence" or "table"."""
    right = [f for f in fits if _answers_to(f, topic)]
    here = [f for f in right if not named or not f.run or f.run in named]
    if any(not f.side or f.side in sides for f in here):
        return None
    if here:
        fact, parts = here[0], {"earlier", "recent"}
        # A figure of one part under the name of the other was not meant for the whole run.
        other = fact.side in parts and "".join(sides & parts)
        owner = f"the {other} part's" if other else "the run's own"
        what = TOPIC_WORDS.get(fact.topic, "a figure").partition(" ")[2]
        return f"{written} is written as {owner} {what}. In run {fact.run} it is: {fact.label}."
    if right:
        runs = " and ".join(str(n) for n in sorted(named))
        return (
            f"{written} is from run {right[0].run} ({right[0].label}). "
            f"The {place} names run{'s' if len(named) > 1 else ''} {runs}."
        )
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
        loss = bool(_LOSS.search(sentence_before(scanned, match.start())))
        fits = [f for f in facts.known if equals(written, f, loss, topic)]
    # Every stored return is a return a year.
    yearly = not has_other_unit(scanned, match.end())
    return [f for f in fits if yearly or f.topic != "return"]


def _check_numbers(scanned: str, visible: str, facts: _Facts, out: Findings) -> None:
    """`scanned` has blanks for what is not a figure; `visible` has the run numbers, place by
    place the same."""
    sent = {fact.run for fact in facts.known}
    for match in NUMBER.finditer(scanned):
        written, (start, end) = match.group(), match.span()
        gap = _DIFFERENCE.match(scanned, end)
        topic = topic_of(scanned, start, gap.end() if gap else end, written)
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
        fits = _fits(scanned, match, gap, topic, facts)
        # A run without facts here has its own note, and says nothing about the number.
        named = owners & sent
        sides = sides_around(visible, start, end)
        place = "table" if cell_at(visible, start) else "sentence"
        note = _note_on(written, topic, fits, named, sides, place)
        unread = named & facts.unread if named else facts.unread
        sentence = sentence_before(scanned, start) + sentence_after(scanned, end)
        of_trades = topic in TRADE_TOPICS or not topic and not fits and _OF_TRADES.search(sentence)
        if note and unread and of_trades:
            note = _not_kept(written, unread)
        elif gap and not note:
            size = f"{written} points" if gap.group(1) else written
            note = wrong_direction(visible, start, end, size, fits)
        if note:
            out.notes.append(note)


def _check_days(text: str, rows: Sequence[Mapping], out: Findings) -> None:
    known = set().union(*(run_days(row) for row in rows))
    first, last = min(known, default=""), max(known, default="")
    for found in dict.fromkeys(_DAY.findall(text)):
        out.checked += 1
        if found not in known:
            where = "inside" if first <= found <= last else "outside"
            out.notes.append(f"{found}: not a day on record for these runs ({where} their period).")
    for year in dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", _DAY.sub(" ", text))):
        if known and not first[:4] <= year <= last[:4]:
            out.notes.append(f"{year}: outside the period of these runs ({first} to {last}).")


def _check_markets(text: str, rows: Sequence[Mapping], markets: set[str], out: Findings) -> None:
    own = {market_parts(row)[0] for row in rows}
    for name in sorted(markets - own):
        if names_market(text, name):
            out.notes.append(f"{name}: not a market of these runs ({', '.join(sorted(own))}).")


def _says_tries(text: str, run: int, tries: int) -> bool:
    """The answer gives this run's tries: "14 tries", "one of 14 earlier tries", "Tries | 14", or a
    cell in the row or the column of the tries that does not stand under another run."""
    for found in re.finditer(rf"(?<![\d.,]){tries}(?![\d.,]*\d)", text):
        start, end = found.span()
        cell = cell_at(text, start)
        near = (
            re.match(rf"[^\d\n]{{0,20}}{_TRIES}", text[end:], re.IGNORECASE)
            or re.search(rf"{_TRIES}[^\d\n]{{0,10}}$", text[:start], re.IGNORECASE)
            or (cell and re.search(_TRIES, f"{cell.row_head}\n{cell.column_head}", re.IGNORECASE))
        )
        named = runs_named(text, text, start, end) if cell else set()
        if near and (not named or run in named):
            return True
    return False


def _check_said(text: str, rows: Sequence[Mapping], out: Findings) -> None:
    """What an answer with results must say: the tries, and costs that were off."""
    gives_result = re.search(r"sharpe|return|a year|profit", text, re.IGNORECASE)
    if not gives_result:
        return
    for row in rows:
        tries = (row.get("readings") or {}).get("alphaTrialCount")
        if tries is not None and tries > 1 and not _says_tries(text, row["run_index"], tries):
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
    for number in dict.fromkeys([*runs, *said]):
        if not 1 <= number <= len(rows):
            out.notes.append(f"There is no run {number}. The newest run is run {len(rows)}.")
        elif _ended_with_error(rows[number - 1]):
            if not says_it_failed(text, number, rows[number - 1]):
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
    kept: Sequence[Mapping],
    rows: Sequence[Mapping],
    script_of: Callable[[Mapping], str],
    profits_of: Callable[[Mapping], Sequence[float] | None] | None,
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
    return _Facts(known, differences(known), failed, unread)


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
    scanned = _DAY.sub(_blank, _SKIPPED.sub(_blank, visible)).replace("$", " ")
    _check_numbers(scanned, visible, _facts_of(kept, rows, script_of, profits_of), out)
    for spelled in _SPELLED.finditer(scanned):
        out.notes.append(
            f'"{spelled.group()}" is written in words: write it in digits to check it.'
        )
    if kept:
        _check_days(visible, kept, out)
        asked = [rows[number - 1] for number in runs if 1 <= number <= len(rows)]
        _check_markets(visible, asked, {market_parts(row)[0] for row in rows}, out)
        _check_said(visible, kept, out)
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
