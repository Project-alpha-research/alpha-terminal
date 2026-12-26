"""`check_answer`: which numbers of a drafted answer come from the stored runs, and which do not.

Why it is built this way: an assistant that writes many figures can slip one in that no run made,
or put a right figure under a wrong name, and the owner cannot see it. So every number is compared
with the stored figures at the precision it was written with, and the rest is listed. It reads
numbers, names, days and markets; it does not judge the reasoning. It blocks nothing: the text it
returns is a note for the writer. The number and word patterns are ported from Project-ALPHA's
`alpha results check`; its citation tags and its old labels are not carried.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from alpha_terminal.answers.facts import TOPIC_WORDS, Fact, run_days, run_facts
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.run_store import RunStoreError, load_script
from alpha_terminal.reports.words import market_parts

SHOWN = 12
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_DAY = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Not a measured figure: a clock time, a list number, a name such as `run 12`, `h=5` or an index,
# and the 95% that names a range.
_SKIPPED = re.compile(
    r"\b\d{1,2}:\d{2}\b|(?m:^[ \t]*\d+[.)](?=\s))|\bruns?\s+\d+(?:(?:,\s*|\s+and\s+)\d+)*|\bh=\d+"
    r"|\b95%(?=[ -](?:sharpe |wilson |block-bootstrap )?(?:range|interval|confidence)\b)"
    r"|\b(?:S&P|Nasdaq|Russell|Dow)[ -]\d+",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.,])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w%]|\.\d)")
_RUN = re.compile(r"\bruns?\s+(\d+(?:(?:,\s*|\s+and\s+)\d+)*)", re.IGNORECASE)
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
)
_LOSS = re.compile(r"\b(?:fall|fell|lost|loss|drawdown|down|dropped)\b", re.IGNORECASE)


@dataclass
class Findings:
    checked: int = 0
    notes: list[str] = field(default_factory=list)


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group())


def _sentence_before(text: str, at: int) -> str:
    return re.split(r"(?<=[.!?;])\s+|\n", text[:at])[-1]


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


def _equal(written: str, fact: Fact, loss: bool) -> bool:
    """The stored value, rounded to the decimals that were written, is the number written."""
    percent = written.endswith("%")
    if percent and fact.unit == "number" or not percent and fact.unit == "percent":
        return False
    text = written.rstrip("%").replace(",", "")
    decimals = len(text.partition(".")[2])
    stored = fact.value * (100 if percent and fact.unit == "share" else 1)
    said = float(text)
    if loss and said > 0:
        stored = abs(stored)
    return abs(stored - said) <= 0.5 * 10**-decimals + 1e-9 * max(1.0, abs(stored))


def _check_numbers(text: str, facts: Sequence[Fact], out: Findings) -> None:
    for match in _NUMBER.finditer(text):
        written = match.group()
        topic = _named(text, match.start(), match.end(), written)
        plain = re.fullmatch(r"\d+", written)
        # A bare count up to 10 or a year is ordinary language unless a word makes it a figure.
        if plain and not topic and (int(written) <= 10 or 1900 <= int(written) <= 2100):
            continue
        out.checked += 1
        loss = bool(_LOSS.search(_sentence_before(text, match.start())))
        fits = [f for f in facts if _equal(written, f, loss)]
        if any(f.topic == topic for f in fits) or (fits and not topic):
            continue
        if fits:
            known = next((f for f in fits if f.topic), fits[0])
            out.notes.append(
                f"{written} is written as {TOPIC_WORDS[topic]}. "
                f"In run {known.run} it is: {known.label}."
            )
        else:
            out.notes.append(f"{written}: not from a run.")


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


def _check_said(text: str, rows: Sequence[Mapping], out: Findings) -> None:
    """What an answer with results must say: the tries, and costs that were off."""
    gives_result = re.search(r"sharpe|return|a year|profit", text, re.IGNORECASE)
    if not gives_result:
        return
    for row in rows:
        tries = (row.get("readings") or {}).get("alphaTrialCount")
        number = rf"(?<![\d.,]){tries}(?![\d.,]*\d)"
        name = r"\b(?:tries|trials|try count)\b"
        # "14 tries", "one of 14 earlier tries", or a table row "Tries | 14".
        shown = re.search(
            rf"{number}[^\d\n]{{0,20}}{name}|{name}[^\d\n]{{0,10}}{number}", text, re.I
        )
        if tries is not None and tries > 1 and not shown:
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
    kept = []
    for number in dict.fromkeys([*runs, *said]):
        if not 1 <= number <= len(rows):
            out.notes.append(f"There is no run {number}. The newest run is run {len(rows)}.")
        elif "error" in (rows[number - 1].get("labels") or []):
            out.notes.append(f"Run {number} ended with an error, so it has no figures.")
        elif number in runs:
            kept.append(rows[number - 1])
        else:
            out.notes.append(f"Run {number} is named in the answer but was not sent in runs=.")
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
    _check_numbers(scanned, facts, out)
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


def check_answer(text: str, runs: Sequence[int]) -> str:
    """The note for the writer of an answer. It never stops the answer."""
    try:
        rows = read_rows()
    except LedgerError as problem:
        return f"The answer could not be checked. {problem}"
    if not rows or not runs:
        return "Nothing to check against: name the run numbers of the answer in runs=[...]."
    found = compare_text(text, runs, rows, _script)
    names = ", ".join(str(n) for n in runs)
    if not found.notes:
        return f"Checked {found.checked} numbers against run {names}: all are on record."
    shown = [f"- {note}" for note in dict.fromkeys(found.notes)]
    lines = [f"Checked {found.checked} numbers against run {names}. To look at:", *shown[:SHOWN]]
    if len(shown) > SHOWN:
        lines.append(f"- and {len(shown) - SHOWN} more.")
    lines.append("This compares numbers, names, days and markets. It does not check the reasoning.")
    return "\n".join(lines)
