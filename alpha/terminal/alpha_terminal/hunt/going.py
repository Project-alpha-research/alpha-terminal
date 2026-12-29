"""Whether the hunt really goes on now: what a text may say of a hunt that is not at its end.

Why it is built this way: the store knows only that a hunt was started. Its program ends when the
memory is short, and long work starts none, so "searching" alone says nothing about now. Two things
can be seen without a guess: a step holds its lock while it works, and the status file of the ALPHA
panel names a job of this computer that starts the steps. When neither is there, the text gives the
words to go on.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from datetime import time as clock

import filelock

from alpha_terminal.hunt.makers import GROUNDS
from alpha_terminal.hunt.store import SEARCHING, hunt_folder

NIGHT = (clock(22, 0), clock(6, 30))
BY_NIGHT = "works only from 22:00 to 06:30."
WORKS_NOW = "It works now."
# As in the panel (`WORKING` and `OLD_MS` in widgets/ui/ui.js).
_JOB_IS_THERE = ("running", "waiting")
_OLD = timedelta(minutes=20)


def is_night(now: datetime | None = None) -> bool:
    at = (now or datetime.now()).time()
    return at >= NIGHT[0] or at < NIGHT[1]


def step_lock(seconds: float) -> filelock.FileLock:
    """The lock a step holds while it works; to take it waits up to `seconds`."""
    return filelock.FileLock(str(hunt_folder() / "step.lock"), timeout=seconds)


def can_work(hunts: Sequence[dict], night: bool) -> list[dict]:
    """The open hunts that a step can work on, the one it takes first."""
    return [h for h in hunts if h["state"] == SEARCHING and (night or not h["night"])]


def now_words(hunts: Sequence[dict]) -> dict[int, str]:
    """What is so at this moment, for the number of each hunt that is not at its end."""
    going = [hunt for hunt in hunts if hunt["state"] == SEARCHING]
    if not going:
        return {}
    # One look at the clock and one at the lock, so that two hunts cannot contradict each other.
    able, works = can_work(going, is_night()), _step_works()
    return {hunt["hunt"]: _words(hunt, able, works) for hunt in going}


def _words(hunt: dict, able: Sequence[dict], works: bool) -> str:
    if hunt not in able:
        return f"It {BY_NIGHT} {who_goes_on(hunt)}"
    if able[0] != hunt:
        return f"It comes after hunt {able[0]['hunt']}."
    if works:
        return WORKS_NOW
    if hunt["note"]:
        return f"It does not work at this moment. {who_goes_on(hunt)}"
    return (
        f"It was started and no step has ended yet; in a minute this says more. {who_goes_on(hunt)}"
    )


def _step_works() -> bool:
    try:
        with step_lock(0):
            return False
    except filelock.Timeout:
        return True


def who_goes_on(hunt: Mapping) -> str:
    """That a job goes on with the hunt, or the words that do it.

    The kinds and the last day are named because a start without them would add all other ideas and
    remove the day.
    """
    if _job_is_there():
        return "A job of this computer goes on with it by itself."
    kinds = json.loads(hunt["families"] or "null")
    parts = [f"Go on with the edge hunt on {GROUNDS[hunt['ground']].words} now"]
    parts += [f"only the kinds {', '.join(kinds)}"] if kinds else []
    parts += [f"until {hunt['until']}"] if hunt["until"] else []
    return f'Nothing here is known to go on with it by itself. To go on, say: "{", ".join(parts)}."'


def _job_is_there() -> bool:
    # Imported here: the hunt must load fast.
    from fastapi import HTTPException

    from alpha_terminal.alpha_panel import system_status

    try:
        status = system_status()
    except HTTPException:
        return False
    jobs = status.get("jobs")
    if not isinstance(jobs, dict) or jobs.get("hunt") not in _JOB_IS_THERE:
        return False
    try:
        written = datetime.fromisoformat(status.get("written"))
    except (TypeError, ValueError):
        return False  # a file that does not say its age can be an old one
    return datetime.now(UTC) - written.astimezone(UTC) <= _OLD
