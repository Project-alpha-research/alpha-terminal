"""`check_answer`: which numbers of a drafted answer come from the stored runs, and which do not.

Why it is built this way: an assistant that writes many figures can slip one in that no run made,
or put a right figure under a wrong name, and the owner cannot see it. So every number is compared
with the stored figures at the precision it was written with, and the rest is listed. It reads
numbers, names, days and markets; it does not judge the reasoning. It blocks nothing: the text it
returns is a note for the writer. With two runs, a figure belongs to the run its sentence names,
because the right number beside the wrong run is as wrong as an invented one. So is the figure of
holding the market under the name of the rule. In a table the names stand in the row and in the head
of the column (`tables`). The number and word patterns are ported from Project-ALPHA's
`alpha results check`; its citation tags and its old labels are not carried.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from alpha_terminal.answers.facts import (
    TOPIC_WORDS,
    Fact,
    differences,
    has_readings,
    run_days,
    run_facts,
    sides_named,
)
from alpha_terminal.answers.tables import cell_at
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.run_store import RunStoreError, load_script
from alpha_terminal.reports.words import market_parts
from alpha_terminal.text import fit

SHOWN = 12
LIMITS = "This compares numbers, names, days and markets. It does not check the reasoning."
# "runs 12, 15 and 18" is a list; after "run 12," the next number is a figure. In "it runs
# 42 trades" the number is a figure too.
_RUNS = r"\bruns\s+(?:\d+(?:,\s*\d+)*,?\s+and\s+)?\d+\b(?!\s+(?:trades?|bars|tries)\b)|\brun\s+\d+"
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_DAY = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Not a measured figure: a clock time, a list number, a name such as `run 12`, `h=5` or an index,
# and the 95% that names a range.
_SKIPPED = re.compile(
    rf"\b\d{{1,2}}:\d{{2}}\b|(?m:^[ \t]*\d+[.)](?=\s))|{_RUNS}|\bh=\d+"
    r"|\b95%(?=[ -](?:sharpe |wilson |block-bootstrap )?(?:range|interval|confidence)\b)"
    r"|\b(?:S&P|Nasdaq|Russell|Dow)[ -]\d+",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.,])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w%]|\.\d)")
_RUN = re.compile(_RUNS, re.IGNORECASE)
# "0.52 in run 18": the run that follows a figure owns it.
_RUN_AFTER = re.compile(
    r"\s*(?:a year|trades?|tries|bars)?\s*(?:\(|(?:in|of|for)\s+)(run\s+\d+)", re.IGNORECASE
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
# What the words around a number call it. A unit right after the number speaks first.
_AFTER = (
    (r"\s*trades?\b", "trades"),
    (r"\s*(?:tries|trials)\b", "tries"),
    (r"\s*bars\b", "bars"),
    (r"\s*(?:a side|commission)\b", "commission"),
    (r"\s*a year\b(?!,? after)", "return"),
)
_BEFORE = (
    (r"deflated sharpe", "deflated"),
    (r"sharpe", "sharpe"),
    (r"worst fall|drawdown|deepest fall", "fall"),
    (r"profit factor", "factor"),
    (r"net profit", "profit"),
    (r"returns?\b", "return"),
    (r"commission", "commission"),
    # In a table and in "Trades: 42" the count stands after its name.
    (r"\btrades\s*[|:]", "trades"),
    (r"\btries\s*[|:]", "tries"),
)
_TRIES = r"\b(?:tries|trials|try count)\b"
_COUNTS = ("trades", "tries", "bars")
_LOSS = re.compile(r"\b(?:fall|fell|lost|loss|drawdown|down|dropped)\b", re.IGNORECASE)


@dataclass
class Findings:
    checked: int = 0
    notes: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # small counts without a name


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group())


def _sentence_before(text: str, at: int) -> str:
    return re.split(r"(?<=[.!?;])\s+|\n", text[:at])[-1]


def _sides_around(text: str, start: int, end: int) -> set[str]:
    """The sides named in the sentence of a number, or in its row and the head of its column."""
    cell = cell_at(text, start)
    if cell:
        row = text[:start].rpartition("\n")[2]
        return sides_named(f"{row} {cell.column_head}", text[end:].partition("\n")[0])
    after = re.split(r"(?<=[.!?;])\s+|\n", text[end:], maxsplit=1)[0]
    return sides_named(_sentence_before(text, start), after)


def _named(text: str, start: int, end: int, written: str) -> str:
    """The topic the words give this number, or "" when they give none."""
    after = text[end:]
    for pattern, topic in _AFTER:
        # "Sharpe 0.84 a year" is a Sharpe: only a percentage is a return a year.
        if topic == "return" and not written.endswith("%"):
            continue
        if re.match(pattern, after, re.IGNORECASE):
            return topic
    before = _sentence_before(text, start)[-60:]
    best, place = "", -1
    for pattern, topic in _BEFORE:
        for found in re.finditer(pattern, before, re.IGNORECASE):
            if found.end() > place:
                best, place = topic, found.end()
    # The word belongs to the nearest number after it; "Sharpe 0.84 to 1.20" and a list share it.
    between = before[place:] if place >= 0 else ""
    return best if len(re.findall(r"[a-z]{4,}", between, re.IGNORECASE)) <= 4 else ""


def _equal(written: str, fact: Fact, loss: bool, topic: str) -> bool:
    """The stored value, rounded to the decimals that were written, is the number written. An
    amount may also be rounded to its zeros: 14,917 is "about 15,000"."""
    percent = written.endswith("%")
    if percent and fact.unit == "number" or not percent and fact.unit == "percent":
        return False
    text = written.rstrip("%").replace(",", "")
    decimals = len(text.partition(".")[2])
    stored = fact.value * (100 if percent and fact.unit == "share" else 1)
    said = float(text)
    if loss and said > 0:
        stored = abs(stored)
    if fact.topic == "fall":  # a fall is stored without a sign, and many people write -18.3%
        said = abs(said)
    unit, digits = 10.0**-decimals, text.lstrip("+-")
    amount = not percent and topic in ("", "profit") and fact.topic not in _COUNTS
    if amount and not decimals and len(digits.rstrip("0")) >= 2:
        unit = 10.0 ** (len(digits) - len(digits.rstrip("0")))
    return abs(stored - said) <= 0.5 * unit + 1e-9 * max(1.0, abs(stored))


def _apart(written: str, points: bool, gap: Fact) -> bool:
    """The difference is the number written. People subtract rounded figures, so one unit of the
    last decimal is allowed; "lower" says the sign."""
    percent = written.endswith("%") or (points and gap.unit != "number")
    if percent == (gap.unit == "number"):
        return False
    text = written.rstrip("%").replace(",", "")
    value = gap.value * (100 if gap.unit == "share" else 1)
    room = 10 ** -len(text.partition(".")[2])
    return abs(value - abs(float(text))) <= room + 1e-9 * max(1.0, value)


def _numbers(said: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", said)}


def _runs_named(visible: str, start: int, end: int) -> set[int]:
    """The run a number belongs to: the one right after it, else the one in the head of its column
    or in the first cell of its row, else the last one before it in its sentence. Empty when none is
    named, or when the number is the old one of "up from"."""
    after = _RUN_AFTER.match(visible, end)
    if after:
        return _numbers(after.group(1))
    before = _sentence_before(visible, start)
    if re.search(r"\b(?:up|down) from\s*$", before, re.IGNORECASE):
        return set()
    cell = cell_at(visible, start)
    for head in (cell.column_head, cell.row_head) if cell else ():
        runs = _numbers(" ".join(_RUN.findall(head)))
        if len(runs) == 1:
            return runs
    named = _RUN.findall(before)
    return _numbers(named[-1]) if named else set()


def _note_on(
    written: str, topic: str, fits: Sequence[Fact], named: set[int], sides: set[str], place: str
) -> str | None:
    """What to look at in a number, given the facts of the same value; None when it is on record.
    `place` is where its names were read: "sentence" or "table"."""
    right = [f for f in fits if not topic or f.topic == topic]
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


def _check_numbers(scanned: str, visible: str, facts: Sequence[Fact], out: Findings) -> None:
    """`scanned` has blanks for what is not a figure; `visible` has the run numbers, place by
    place the same."""
    gaps, sent = differences(facts), {fact.run for fact in facts}
    for match in _NUMBER.finditer(scanned):
        written = match.group()
        gap = _DIFFERENCE.match(scanned, match.end())
        topic = _named(scanned, match.start(), gap.end() if gap else match.end(), written)
        plain = re.fullmatch(r"\d+", written)
        # A bare count up to 10 or a year is ordinary language unless a word makes it a figure.
        if plain and not topic and (int(written) <= 10 or 1900 <= int(written) <= 2100):
            if int(written) <= 10:
                out.skipped.append(written)
            continue
        out.checked += 1
        if gap:
            fits = [f for f in gaps if _apart(written, bool(gap.group(1)), f)]
            # A difference has no name of its own to correct: under another name it is no fit.
            fits = [f for f in fits if not topic or f.topic == topic]
        else:
            loss = bool(_LOSS.search(_sentence_before(scanned, match.start())))
            fits = [f for f in facts if _equal(written, f, loss, topic)]
        # A run without facts here has its own note, and says nothing about the number.
        named = _runs_named(visible, match.start(), match.end()) & sent
        sides = _sides_around(visible, match.start(), match.end())
        place = "table" if cell_at(visible, match.start()) else "sentence"
        note = _note_on(written, topic, fits, named, sides, place)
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
        if re.search(rf"(?<![\w/]){re.escape(name)}(?![\w/])", text):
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
        named = _runs_named(text, start, end) if cell else set()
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


def _pick_rows(text: str, runs: Sequence[int], rows: Sequence[Mapping], out: Findings) -> list:
    """The finished rows asked for; a run in the text that is not among them is named."""
    said = [int(n) for group in _RUN.findall(text) for n in re.findall(r"\d+", group)]
    kept, bare = [], []
    for number in dict.fromkeys([*runs, *said]):
        if not 1 <= number <= len(rows):
            out.notes.append(f"There is no run {number}. The newest run is run {len(rows)}.")
        elif "error" in (rows[number - 1].get("labels") or []):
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


def compare_text(
    text: str,
    runs: Sequence[int],
    rows: Sequence[Mapping],
    script_of: Callable[[Mapping], str] = lambda row: "",
) -> Findings:
    """The pure check: the answer against ledger rows that are already read."""
    out = Findings()
    visible = _CODE.sub(_blank, text.replace("\u2212", "-").replace("\uff04", "$"))
    kept = _pick_rows(visible, runs, rows, out)
    facts = [fact for row in kept for fact in run_facts(row, script_of(row))]
    scanned = _DAY.sub(_blank, _SKIPPED.sub(_blank, visible)).replace("$", " ")
    _check_numbers(scanned, visible, facts, out)
    for spelled in _SPELLED.finditer(scanned):
        out.notes.append(
            f'"{spelled.group()}" is written in words: write it in digits to check it.'
        )
    if kept:
        _check_days(visible, kept, out)
        _check_markets(visible, kept, {market_parts(row)[0] for row in rows}, out)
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
    found = compare_text(text, runs, rows, _script)
    notes, skipped = (list(dict.fromkeys(said)) for said in (found.notes, found.skipped))
    return _text(found.checked, runs, notes, skipped)
