"""What stands in the two lists of `ideas/memory.py`, read back: each lesson and each waiting idea.

Why it is built this way: the state of a lesson is a reading of today and is never stored. The
engine version and the closes of the bars are what a result rests on, so each run of a lesson is
looked at again: is the engine newer now, and has the source changed closes that the run saw? New
days at the end and lost days at the start are no change, and neither is a later split
(`engine/changed_bars.py`). What cannot be compared is said and never guessed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from alpha_terminal import engine
from alpha_terminal.engine.changed_bars import changed_closes
from alpha_terminal.engine.recorded import RecordedError, load_run
from alpha_terminal.ideas.records import read_notes
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.text import day

LESSONS, QUEUE = "lessons", "queue"
STATES = ("watch", "investigate", "waiting for data", "set aside", "revisit")
SET_ASIDE = "set aside"
UNDATED = "investigate"  # it has no day to wait for
OWN_VIEW = "your view, not from a run"
HOLDS = "holds as noted"
NOT_COMPARED = "data not compared"
SHOWN_RUNS = 4


# A scan of the library, a mix of ideas, the eight funds of `bot_test` and a ranking of a whole
# class are no one market.
NO_MARKET = ("", "LIBRARY", "MIX", "FUNDS8", "UNKNOWN")


def is_market(symbol: str) -> bool:
    return symbol not in NO_MARKET and not symbol.startswith("PANEL:")


def joined(parts: Sequence[object]) -> str:
    *first, last = [str(part) for part in parts]
    return f"{', '.join(first)} and {last}" if first else last


# --- lessons -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Lesson:
    number: int
    day: str
    text: str
    market: str
    scope: str
    runs: tuple[Mapping, ...]  # what was noted of each run it rests on
    replaced_by: int | None = None

    @property
    def markets(self) -> tuple[str, ...]:
        """The markets it speaks of: its own and those of its runs."""
        named = [self.market, *(str(run.get("market") or "") for run in self.runs)]
        return tuple(dict.fromkeys(name for name in named if is_market(name)))

    def grounds(self) -> list[str]:
        """The first runs it rests on and how many more there are, each as words of its own."""
        if not self.runs:
            return [OWN_VIEW]
        more = len(self.runs) - SHOWN_RUNS
        shown = [_run_words(run) for run in self.runs[:SHOWN_RUNS]]
        words = f"{more} more run{'' if more == 1 else 's'}"
        return [*shown, *([words] if more > 0 else [])]

    def rests_on(self) -> str:
        return ", ".join(self.grounds())


def _run_words(run: Mapping) -> str:
    """The run with the figure it had, which always states its commission."""
    pct = run.get("commission_pct")
    paid = "commission not on record" if pct is None else f"{pct:.2f}% a side"
    paid = "not after costs" if pct == 0 else paid
    if run.get("sharpe") is not None:
        name = run.get("sharpe_name", "Sharpe")  # kept only when it is another one
        return f"run {run['run']} ({name} {run['sharpe']:.2f}, {paid})"
    if run.get("net_profit") is not None:
        return f"run {run['run']} (net profit {run['net_profit']:,.0f}, {paid})"
    return f"run {run['run']}"


def _is_lesson(row: Mapping) -> bool:
    runs = row.get("runs")
    return (
        all(isinstance(row.get(key), str) for key in ("text", "market", "scope", "at"))
        and isinstance(row.get("n"), int)
        and isinstance(runs, list)
        and all(isinstance(run, dict) and isinstance(run.get("run"), int) for run in runs)
    )


def read_lessons(market: str = "") -> tuple[list[Lesson], int]:
    """The lessons, newest first, and how many lines of the file cannot be used.

    With a `market`, only the lessons that speak of it.
    """
    rows, damaged = read_notes(LESSONS)
    usable = [row for row in rows if _is_lesson(row)]
    replaced = {row["replaces"]: row["n"] for row in usable if isinstance(row.get("replaces"), int)}
    found = [
        Lesson(
            row["n"],
            row["at"][:10],
            row["text"],
            row["market"],
            row["scope"],
            tuple(row["runs"]),
            replaced.get(row["n"]),
        )
        for row in reversed(usable)
    ]
    if market:
        found = [lesson for lesson in found if market in lesson.markets]
    return found, damaged + len(rows) - len(usable)


def _engine_reason(lesson: Lesson) -> str:
    """The runs that an earlier engine version measured; empty when there is none."""
    by_version: dict[int, list[int]] = {}
    for run in lesson.runs:
        version = run.get("engine_version")
        if isinstance(version, int) and version < engine.ENGINE_VERSION:
            by_version.setdefault(version, []).append(run["run"])
    if not by_version:
        return ""
    used = joined(
        [
            f"run{'s' if len(runs) > 1 else ''} {joined(runs)} used engine {version}"
            for version, runs in sorted(by_version.items())
        ]
    )
    return f"{used}, today it is {engine.ENGINE_VERSION}. Run it again to see if it still holds."


@dataclass(frozen=True)
class _Bars:
    """How the stored bars of one run differ from the library's bars of its market today."""

    changed: tuple[int, ...] = ()
    newer: int | None = None  # None when the run was cut at an end date of its own


def _compared(run: int) -> _Bars | None:
    """None when there is nothing to compare: no stored bars, no daily bars, or another source."""
    try:
        rec = load_run(run)
        symbol, frame = rec.market
        source = str((rec.row.get("readings") or {}).get("alphaDataSource") or "")
        if frame != "1d" or source.startswith("My Data file"):
            return None
        held = stored_bars(symbol)
    # KeyError: the run was recorded before scripts and results were stored.
    except (RecordedError, BarsStoreError, KeyError):
        return None
    found = changed_closes(rec.bars, held)
    if not found.common:
        return None
    ended = bool((rec.row.get("options") or {}).get("to"))
    newer = None if ended else int((held["ts"] > rec.bars["ts"].iloc[-1]).sum())
    return _Bars(found.changed, newer)


class LessonStates:
    """The state of each lesson today. One object reads the bars of a run once.

    `count_new_bars=False` leaves out the one thing that changes each day by itself, for a text
    that must stay the same while the records do.
    """

    def __init__(self, *, count_new_bars: bool = True) -> None:
        self._count_new_bars = count_new_bars
        self._seen: dict[int, _Bars | None] = {}

    def _bars(self, run: int) -> _Bars | None:
        if run not in self._seen:
            self._seen[run] = _compared(run)
        return self._seen[run]

    def of(self, lesson: Lesson) -> str:
        if lesson.replaced_by is not None:
            return f"replaced by lesson {lesson.replaced_by}"
        if not lesson.runs:
            return HOLDS
        found = [self._bars(run["run"]) for run in lesson.runs]
        changed = sorted({ts for one in found if one for ts in one.changed})
        reasons = [_engine_reason(lesson)]
        if changed:
            one = len(changed) == 1
            closes = f"{len(changed)} earlier {'close was' if one else 'closes were'}"
            first = f"{'' if one else 'the first '}on {day(changed[0])}"
            reasons.append(f"{closes} changed by the source, {first}.")
        said = " ".join(reason for reason in reasons if reason)
        if said:
            return f"old: {said}"
        if None in found:
            return f"{HOLDS}; {NOT_COMPARED}"
        newer = min((one.newer for one in found if one and one.newer is not None), default=0)
        if not newer or not self._count_new_bars:
            return HOLDS
        return f"{HOLDS}; {newer:,} new bar{'' if newer == 1 else 's'} since"


# --- the queue -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    name: str
    key: str
    state: str
    why: str
    market: str
    until: str
    day: str
    set_aside: int  # how many times the idea was set aside, this time included

    def due(self, now: str) -> bool:
        return bool(self.until) and self.state != UNDATED and self.until < now


def _is_entry(row: Mapping) -> bool:
    texts = ("name", "key", "state", "why", "market", "until", "at")
    return all(isinstance(row.get(key), str) for key in texts) and row["state"] in STATES


def read_queue() -> tuple[list[Entry], int]:
    """The newest state of each idea, the last changed first, and how many lines are unusable."""
    rows, damaged = read_notes(QUEUE)
    found: dict[str, Entry] = {}
    for row in rows:
        if not _is_entry(row):
            damaged += 1
            continue
        old = found.pop(row["key"], None)
        again = row["state"] == SET_ASIDE and (old is None or old.state != SET_ASIDE)
        found[row["key"]] = Entry(
            **{name: row[name] for name in ("name", "key", "state", "why", "market", "until")},
            day=row["at"][:10],
            set_aside=(old.set_aside if old else 0) + again,
        )
    return list(reversed(found.values())), damaged
