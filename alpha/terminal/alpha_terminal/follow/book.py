"""The follow journal: what is followed now, what each day read, and the daily update.

A follow is its first journal line (`start.py` writes it). The reruns happen before the journal is
locked, because a script may take minutes; what is still missing is decided under the lock
(`Journal.add`).

A challenger, a newer version followed beside an idea, has the same lines with one field more:
`beside`, the id of the idea. The id of the challenger is `<idea id>~<run>`. `active` leaves it out,
so whoever asks for the followed ideas sees the ideas alone.

A find of the edge hunt (`alpha_terminal.hunt.pick`) has a first line of the kind `hunt`. It holds
many markets, so its days come from `hunt/paper.py` and the bars library, not from a script on one.

The first line of a follow of a script may hold `hides_open`: whether the script writes a trade only
after it ended (`replay.hides_open_trades`). Without the field nothing was checked.

The paper account is the rule on the prices that the source has now, each day read on the bars up to
that day and no later one. Two days read on two sets of prices do not fit together: a close that the
source corrects, a split that it adjusts late or a bar that comes late would be counted twice. So a
written day that reads differently now is read once more on the bars of now up to that day. That
reading is `counts` in its `changed` line, and the account takes the newest one, or else the `day`
line (`paper_days`). `now` in the same line is the rerun on all bars. It also holds what a script
wrote afterwards, so the account never takes it.

A `changed` line from before this rule has no `counts`. It moves a figure only in a scan that saw a
bar come late or go away, from the first such day on. The lines of one scan share their `at`, so an
old journal needs no rewrite.

A line of the type `bars` holds the price jumps and the gaps that the newest scan found in the bars
since the start (`replay.faults_since`). A scan writes one only when that differs from the line
before it, so a journal without such a line had no fault, or no scan since this rule. The finds of
the edge hunt have none.

An idea that ends in an error gets one line that says so, and the next idea goes on.
"""

from __future__ import annotations

import math
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby

from lse_terminal.backtest.contract import BacktestError

from alpha_terminal.follow.replay import (
    Seen,
    data_files,
    faults_since,
    read_bars,
    replay,
)
from alpha_terminal.ideas.saved import SETUP_LAB
from alpha_terminal.journal import Journal, JournalError
from alpha_terminal.markets.bars import Pacer
from alpha_terminal.owner_code import RULE_ERRORS
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi

# What the owner's script, the bars or the terminal can raise; our own errors are RuntimeErrors.
PROBLEMS = (*RULE_ERRORS, BacktestError, OSError, SystemExit)
BARS = "bars"  # the type of the line on the faults of the bars
HUNT = "hunt"  # the kind of a follow that `alpha_terminal.hunt.pick` starts
ROUNDING = 1e-4  # a smaller difference of a day's return is no change
GONE = Seen("no bar", 0.0)
# Why a written day reads differently later.
HISTORY = "LSE changed its history, or the script reads later bars"
WROTE_LATER = "the script wrote this trade only after it ended"
NOT_CHECKED = (
    "LSE changed its history, the script reads later bars, or it wrote this trade only after it "
    "ended"
)
# Said beside the figures of a script with `hides_open`.
FINISHED_ONLY = "Finished trades only, and not all of their days."


def journal() -> Journal:
    return Journal(state_dir() / "follow" / "journal.jsonl", "follow journal")


def cost_words(pct: float) -> str:
    return f"commission {pct:.2f}% a side" if pct > 0 else "commission 0, not after costs"


def error_words(error: BaseException) -> str:
    plain = isinstance(error, RuntimeError | BacktestError)
    return str(error) if plain else f"{type(error).__name__}: {error}"


def running(rows: Iterable[Mapping]) -> list[Mapping]:
    """The first line of each follow that has not ended: the ideas and their challengers."""
    rows = list(rows)
    ended = {row["follow"] for row in rows if row["type"] == "end"}
    return [row for row in rows if row["type"] == "start" and row["follow"] not in ended]


def active(rows: Iterable[Mapping]) -> list[Mapping]:
    """The first line of each followed idea that has not ended, without the challengers."""
    return [row for row in running(rows) if not row.get("beside")]


def challenger_of(rows: Iterable[Mapping], plan: Mapping) -> Mapping | None:
    """The first line of the challenger that is followed beside the idea now."""
    beside = (row for row in running(rows) if row.get("beside"))
    return next((row for row in beside if row["beside"] == plan["idea"]), None)


def tested_as(plan: Mapping) -> str:
    """Which test a follow began with, in words."""
    if plan.get("kind") == HUNT:
        return f"idea {plan['number']} of the edge hunt"
    return f"run {plan['run']}"


def own_fields(plan: Mapping) -> dict:
    """What each line of a follow carries to say whose line it is."""
    return {key: plan[key] for key in ("follow", "beside") if key in plan}


def _seen(reading: Mapping) -> Seen:
    return Seen(reading["position"], reading["return"], tuple(reading.get("names", ())))


def newest_seen(rows: Iterable[Mapping], follow_id: str) -> dict[str, Seen]:
    """The newest reading of each day of one follow. It may hold what the script wrote afterwards,
    so a return on paper comes from `paper_days`."""
    found = {}
    for row in rows:
        if row["follow"] == follow_id and row["type"] in ("day", "changed"):
            found[row["day"]] = _seen(row if row["type"] == "day" else row["now"])
    return dict(sorted(found.items()))


def bar_faults(rows: Iterable[Mapping], follow_id: str) -> list[str]:
    """What the newest scan found wrong in the bars of one follow since its start, in sentences."""
    found = [row["faults"] for row in rows if row["follow"] == follow_id and row["type"] == BARS]
    return found[-1] if found else []


@dataclass(frozen=True)
class PaperDays:
    """The days of one follow as the paper account counts them."""

    seen: dict[str, Seen]  # by day, oldest first: its position and its return, of one reading
    late: list[str]  # their bar came after that of a later day, or came back
    gone: list[str]  # they have no bar any more
    reread: frozenset[str]  # they count as the scan read them that saw a bar come late or go away
    as_written: frozenset[str]  # they read differently later, but an old line does not say `counts`

    @property
    def returns(self) -> dict[str, float]:
        return {day: seen.ret for day, seen in self.seen.items()}

    def how_counted(self, days: Iterable[str]) -> str:
        """How these days count, which read differently later."""
        return how_counted(len(self.as_written.intersection(days)))


def how_counted(old: int) -> str:
    """How days count that read differently later, when `old` of them count as first written."""
    if not old:
        return "Each day counts on the prices of now, read on the bars up to that day."
    return (
        f"{old} of these days count{'s' if old == 1 else ''} as first written: an older version of "
        "the terminal noted the change and did not read the day again."
    )


def paper_days(rows: Iterable[Mapping], follow_id: str) -> PaperDays:
    """Each day by its newest reading on the bars up to it: `counts`, or else its `day` line.

    The lines without `counts`, from an older journal, count from a bar that came late or went away
    on, by the readings of the scan that saw it."""
    mine = [r for r in rows if r["follow"] == follow_id and r["type"] in ("day", "changed")]
    made: dict[str, Seen] = {}
    late: set[str] = set()
    gone: set[str] = set()
    reread: set[str] = set()
    as_written: set[str] = set()
    newest = ""
    # A line that is not written yet has no `at`: such lines are the scan of now.
    for _, scan in groupby(mine, key=lambda row: row.get("at")):
        again: dict[str, Mapping] = {}  # the line of a day that this scan reads differently
        moved: set[str] = set()  # the days whose bar turned up or went away
        for row in scan:
            day = row["day"]
            if row["type"] == "day":
                made[day] = _seen(row)
                if day < newest:
                    moved.add(day)
                    late.add(day)
                newest = max(newest, day)
                continue
            again[day] = row
            if row["now"]["position"] == GONE.position:
                moved.add(day)
                gone.add(day)
                late.discard(day)
            elif row["was"].get("position") == GONE.position:
                moved.add(day)
                late.add(day)
                gone.discard(day)
        for day in again.keys() & made.keys():
            by_move = bool(moved) and day >= min(moved)
            now = again[day]["now"]
            counts = again[day].get("counts", now if by_move else None)
            if counts is None:
                if day not in reread:
                    as_written.add(day)
                continue
            made[day] = _seen(counts)
            as_written.discard(day)
            # What the script wrote afterwards is no work of the bar, so it keeps its own reason.
            if by_move and abs(counts["return"] - now["return"]) <= ROUNDING:
                reread.add(day)
            else:
                reread.discard(day)
    return PaperDays(
        dict(sorted(made.items())),
        sorted(late),
        sorted(gone),
        frozenset(reread),
        frozenset(as_written),
    )


def paper_returns(rows: Iterable[Mapping], follow_id: str) -> list[float]:
    """What the paper account made on each day, oldest first."""
    return list(paper_days(rows, follow_id).returns.values())


def _why_changed(plan: Mapping, was: str, now: str) -> str:
    """The reason of a changed day, by what the start of the follow found out about the script."""
    if was != "none" or now not in ("long", "short") or plan.get("kind") == SETUP_LAB:
        return HISTORY  # the script of a Setup Lab idea closes its open trade
    hides = plan.get("hides_open")
    if hides is None:
        return NOT_CHECKED
    return WROTE_LATER if hides else HISTORY


def changed_days(rows: Iterable[Mapping], plan: Mapping) -> list[tuple[str, list[str]]]:
    """The days that read differently later, under each reason, from the lines of one follow.

    `plan` is its first line. A day is told by its first reading beside its newest one, so it has
    one reason."""
    was: dict[str, str] = {}
    now: dict[str, str] = {}
    for row in rows:
        if row["type"] == "changed":
            was.setdefault(row["day"], row["was"]["position"])
            now[row["day"]] = row["now"]["position"]
    found: dict[str, list[str]] = {}
    for day in sorted(was):
        found.setdefault(_why_changed(plan, was[day], now[day]), []).append(day)
    return list(found.items())


# --- the daily update -----------------------------------------------------------------------------


def _differs(was: Seen, now: Seen) -> bool:
    held = (was.position, was.names) != (now.position, now.names)
    return held or abs(was.ret - now.ret) > ROUNDING


def _new_lines(
    rows: list[dict],
    plan: Mapping,
    upto: Mapping[str, Seen],
    latest: Mapping[str, Seen],
    faults: list[str],
) -> list[dict]:
    """The faults of the bars when they are new, the days not written yet, then the days that the
    newest rerun reads differently.

    `upto` holds each such day on the bars up to it."""
    follow_id = plan["follow"]
    if follow_id not in {row["follow"] for row in running(rows)}:
        return []
    written = newest_seen(rows, follow_id)
    lines: list[dict] = []
    for day, seen in upto.items():
        if day not in written:
            written[day] = seen
            lines.append({"type": "day", **own_fields(plan), "day": day} | seen.as_json())
    changed: list[dict] = []
    for day, was in sorted(written.items()):
        now = latest.get(day, GONE)
        counts = GONE if now is GONE else upto.get(day)
        # Without `counts` another update wrote the day since this rerun began: the next scan reads
        # it on the bars up to it.
        if _differs(was, now) and counts is not None:
            line = {"type": "changed", **own_fields(plan), "day": day}
            readings = {"was": was.as_json(), "now": now.as_json(), "counts": counts.as_json()}
            changed.append(line | readings)
    for count, line in enumerate(lines, start=1):
        made = paper_returns([*rows, *lines[:count], *changed], follow_id)
        line["equity"] = math.prod(1 + ret for ret in made)
    new = faults != bar_faults(rows, follow_id)
    bars = [{"type": BARS, **own_fields(plan), "faults": faults}] if new else []
    return [*bars, *lines, *changed]


def _changed_words(days: list[str]) -> str:
    if len(days) == 1:
        return f"1 written day now reads differently, on {days[0]}"
    return f"{len(days)} written days now read differently, the first {days[0]}"


def _error_line(rows: list[dict], plan: Mapping, text: str) -> list[dict]:
    """The error, unless it is what the follow's last line says already."""
    mine = [row for row in rows if row["follow"] == plan["follow"]]
    if not mine or mine[-1]["type"] == "end" or mine[-1].get("error") == text:
        return []
    return [{"type": "error", **own_fields(plan), "error": text}]


def _to_read(written: Mapping[str, Seen], latest: Mapping[str, Seen]) -> list[str]:
    """The days that are not written yet or read differently now."""
    return [day for day, now in latest.items() if day not in written or _differs(written[day], now)]


def _hunt_days(plan: Mapping, written: Container[str]) -> tuple[dict[str, Seen], dict[str, Seen]]:
    from alpha_terminal.hunt.paper import read_days

    upto, latest = (
        {day: Seen.of_names(*one) for day, one in days.items()} for days in read_days(plan, written)
    )
    return upto, latest


def _rerun(
    api: TerminalApi, pacer: Pacer, plan: Mapping, written: Mapping[str, Seen]
) -> tuple[dict[str, Seen], dict[str, Seen], list[str]]:
    """The days to write a line for, each on the bars up to it, all days on the bars of now, and
    the faults of these bars."""
    if plan.get("kind") == HUNT:
        upto, latest = _hunt_days(plan, written)
        again = set(_to_read(written, latest))
        if again <= upto.keys():
            return upto, latest, []
        return *_hunt_days(plan, written.keys() - again), []
    raw, files = read_bars(api, plan["symbol"], pacer), data_files()
    whole = replay(plan, raw, files)
    latest = whole.days
    newest = max(latest, default=None)
    upto = {
        day: latest[day] if day == newest else replay(plan, raw, files, day).days[day]
        for day in _to_read(written, latest)
    }
    return upto, latest, faults_since(plan["start"], whole)


def _update(api: TerminalApi, pacer: Pacer, plan: Mapping, written: Mapping[str, Seen]) -> list:
    """Rerun one idea or challenger and write what is new; the sentences to say about it."""
    who = f'{"Challenger" if plan.get("beside") else "Follow of"} "{plan["name"]}"'
    try:
        upto, latest, faults = _rerun(api, pacer, plan, written)
    except PROBLEMS as error:
        text = error_words(error)
        journal().add(lambda rows: _error_line(rows, plan, text))
        return [f"{who}: no day was added. {text}"]
    lines = journal().add(lambda rows: _new_lines(rows, plan, upto, latest, faults))
    added = sum(line["type"] == "day" for line in lines)
    said = [f"{who}: {added} new {'day' if added == 1 else 'days'} written."]
    said += [
        f"{who}: {_changed_words(days)}: {reason}." for reason, days in changed_days(lines, plan)
    ]
    return said


def update_follows(
    api: TerminalApi, pacer: Pacer | None = None, hunt: bool | None = None
) -> list[str]:
    """Add the new completed days of every followed idea and challenger; the sentences to print.

    An idea of the edge hunt reads the bars library, which a scan fills after the other ideas:
    `hunt` True updates those ideas alone, and False the others alone.
    """
    pacer = pacer or Pacer()
    said: list[str] = []
    try:
        rows, problems = journal().read()
        said += problems
        for plan in running(rows):
            if hunt is not None and hunt != (plan.get("kind") == HUNT):
                continue
            said += _update(api, pacer, plan, newest_seen(rows, plan["follow"]))
    except JournalError as error:
        said.append(str(error))
    return said
