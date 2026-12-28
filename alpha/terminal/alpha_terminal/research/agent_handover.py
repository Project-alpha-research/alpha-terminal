"""What the research agent is told before it starts: what was tried, and what is known here.

Why it is built this way: RD-Agent remembers the rounds of its own job only, so without this text a
new theme begins as if nothing was ever tried. The text goes to the model provider. The earlier
factors were made there and the library is public, so those two go by default. The lessons and the
reasons in the queue are the owner's own words: they stay here until he says yes, and the answer
says how many stay. Nothing is cut in the middle of a line, because half a lesson can say the
opposite of the whole one. A list that cannot be read is named and never stops a job.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from alpha_terminal.ideas.library import LibraryError, Record, load_records
from alpha_terminal.ideas.memory_records import SET_ASIDE, LessonStates, read_lessons, read_queue
from alpha_terminal.ideas.records import RecordsError
from alpha_terminal.research import agent_files as files
from alpha_terminal.research.agent_files import read_json

LIMIT = 6000
FACTORS, IDEAS, LESSONS = 40, 15, 15
FILE = "handover.txt"
LAST_LINE = (
    "Build on these or go elsewhere. Do not repeat a factor unless you change it, and say what you "
    "changed."
)
KEEPS = "It keeps what was handed over at its start."
# One and many of each thing, in the order of the text.
WORDS = {
    "factors": ("earlier factor", "earlier factors"),
    "ideas": ("library idea", "library ideas"),
    "lessons": ("lesson", "lessons"),
    "set_aside": ("idea set aside", "ideas set aside"),
}
TITLES = {
    "factors": "Already tried by you, the newest first:",
    "ideas": "Published ideas in the library that share a word with the theme:",
    "lessons": "Lessons of the user, the newest first, each with its state today:",
    "set_aside": "Ideas the user set aside, with the reason:",
}


@dataclass(frozen=True)
class Handover:
    text: str  # "" when nothing is known
    counts: Mapping[str, int]  # how many of each thing the text holds
    stays: Mapping[str, int] = field(default_factory=dict)  # the owner's notes that are not in it
    left_out: tuple[str, ...] = ()  # why a part is missing that should be there


def handover(theme: str, asset_class: str, lessons: bool = False) -> Handover:
    """What is known before a job on `theme` starts; `lessons` is the owner's yes to his notes.

    A factor of any class of markets is told, with its class: the idea may carry over to
    `asset_class` or may not, and only the reader of the text can judge that.
    """
    problems: list[str] = []

    def lines_of(read: Callable[[], list[str]]) -> list[str]:
        try:
            return read()
        except (LibraryError, RecordsError, OSError, ValueError) as error:
            problems.append(str(error))
            return []

    found = {
        "factors": lines_of(lambda: _factor_lines(asset_class)),
        "ideas": lines_of(lambda: _idea_lines(theme)),
    }
    own = {"lessons": lines_of(lambda: _lesson_lines(lessons)), "set_aside": lines_of(_aside_lines)}
    if lessons:
        found |= own
    shown = _fitted(found)
    problems += [
        f"{TITLES[name].rstrip(':')}. These were too long to fit."
        for name, lines in found.items()
        if lines and not shown[name]
    ]
    text = "\n\n".join([*_parts(found, shown), LAST_LINE]) if any(shown.values()) else ""
    stays = {} if lessons else {name: len(lines) for name, lines in own.items() if lines}
    return Handover(text, {n: c for n, c in shown.items() if c}, stays, tuple(problems))


def said_of(given: Handover) -> str:
    """What the owner is told: what went to the model provider, and what did not."""
    if given.text:
        said = [f"Handed over first: {_counted(given.counts)}."]
        if {"lessons", "set_aside"} & set(given.counts):
            said.append("The model provider sees them.")
    else:
        said = ["Nothing to hand over yet."]
    if given.stays:
        stay = _counted(given.stays, " and ")
        verb = "stays" if sum(given.stays.values()) == 1 else "stay"
        said.append(
            f"Your {stay} {verb} on this Mac. To hand them over too, ask the owner; after a yes: "
            "agent.start(theme, lessons=True)."
        )
    said += [f"Left out: {problem}" for problem in given.left_out]
    return " ".join(said)


def _counted(counts: Mapping[str, int], joint: str = ", ") -> str:
    return joint.join(f"{n} {WORDS[name][n != 1]}" for name, n in counts.items())


# --- the four parts ---


def _factor_lines(asset_class: str) -> list[str]:
    """Each factor of each job, the newest first; `asset_class` stands in a job without its own."""
    lines = []
    for job in sorted((files.root() / "jobs").glob("*/job.json"), reverse=True):
        facts = read_json(job)
        about = f"{facts.get('asset_class', asset_class)}, held {facts['horizon']} days"
        for path in _newest_first(job.parent):
            reading = read_json(path)
            lines.append(f"- {reading['name']}: {about}, {_factor_words(reading)}")
    return lines


def _newest_first(job: Path) -> list[Path]:
    """The readings by the round they belong to; one that is in no round yet is the newest."""
    round_of = {}
    for path in (job / "rounds").glob("*.json"):
        entry = read_json(path)
        round_of |= dict.fromkeys(entry["factors"], entry["round"])
    found = sorted((job / "factors").glob("*/reading.json"))
    return sorted(found, key=lambda path: -round_of.get(path.parent.name, float("inf")))


def _factor_words(reading: Mapping) -> str:
    if "readings" not in reading:
        return "gave no values"
    value = reading["readings"].get
    if not value("alphaPanelPeriods", 1):
        return "gave no usable days"  # its figures are all 0.0, which reads like a measured zero
    parts = [
        f"{word} {number:+.3f}"
        for word, number in (
            ("earlier", value("alphaPanelEarlierIcMean")),
            ("recent", value("alphaPanelRecentIcMean")),
        )
        if number is not None
    ]
    said = f"rank correlation {', '.join(parts) or 'not defined'}"
    # Told here too: the highest number of a list is often the one that looked ahead.
    return f"{said}, look-ahead suspected" if value("alphaPanelLookaheadFlags") else said


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{4,}", text.casefold()))


def _idea_lines(theme: str) -> list[str]:
    """Public ideas that share a word with the theme, those that share the most words first."""
    wanted = _words(theme)

    def shared(record: Record) -> int:
        topic = record.imported.category if record.imported else ""
        return len(wanted & _words(f"{record.name} {record.idea} {topic}"))

    public = [record for record in load_records("all") if record.tier != "private"]
    found = sorted((r for r in public if shared(r)), key=lambda r: (-shared(r), r.name))
    return [f"- {record.name}" for record in found]


def _lesson_lines(with_state: bool) -> list[str]:
    """The lessons that are not replaced. A state reads bars, so only a told lesson has one."""
    states = LessonStates(count_new_bars=False)
    current = [lesson for lesson in read_lessons()[0] if lesson.replaced_by is None]
    lines = []
    for number, lesson in enumerate(current):
        about = ", ".join(part for part in (lesson.market, lesson.scope) if part)
        said = f"- {lesson.text}{f' ({about})' if about else ''}"
        if with_state and number < LESSONS:
            stop = "" if said.endswith((".", "!", "?")) else "."
            said += f"{stop} State: {states.of(lesson).rstrip('.')}."
        lines.append(said)
    return lines


def _aside_lines() -> list[str]:
    return [f"- {entry.name}: {entry.why}" for entry in read_queue()[0] if entry.state == SET_ASIDE]


# --- how much of it fits ---


def _parts(found: Mapping[str, list[str]], shown: Mapping[str, int]) -> list[str]:
    """The parts that hold something, each with the number of lines that are not shown."""
    parts = []
    for name, lines in found.items():
        if shown[name]:
            left = len(lines) - shown[name]
            more = [f"and {left} more"] if left else []
            parts.append("\n".join([TITLES[name], *lines[: shown[name]], *more]))
    return parts


def _fitted(found: Mapping[str, list[str]]) -> dict[str, int]:
    """How many lines of each part go in: the longest part gives up its last line, again and again.

    So a long list of factors cannot push out the few lessons, nor one long lesson the factors.
    """
    most = {"factors": FACTORS, "ideas": IDEAS, "lessons": LESSONS, "set_aside": LESSONS}
    shown = {name: min(len(lines), most[name]) for name, lines in found.items()}
    while len("\n\n".join([*_parts(found, shown), LAST_LINE])) > LIMIT:
        longest = max(shown, key=lambda name: sum(map(len, found[name][: shown[name]])))
        shown[longest] -= 1
    return shown
