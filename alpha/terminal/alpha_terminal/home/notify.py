"""Tell the owner once, with one Mac notification, what the daily scan found new.

Why it is built this way: the scan runs while the owner does something else, and the job tries it
again every hour until the day is done. So each piece of news has a key (which idea, which bar), the
told keys are kept in `told.json`, and they are written before anything is sent: a notification
that is lost is better than the same one every hour. All news of a scan goes into one short text.

What is news: a saved setup that matches on a bar that is not old (`home/matches.py`), and a
followed idea whose position is another one than on its day before (`follow/book.py`). The days of
the last week are looked at, not the newest two alone, because several days can come at once after
days without a scan. A day whose bar came after that of a later day is left out: put in front of a
change that was told, it would make the same change new.

A saved setup that could not be read is counted in the text, because it may have matched. It is told
once: its key has no day, and goes only when a scan has read the setup. So a market that is refused
for weeks gives one notification, and a new refusal after that gives another.

The newest `KEPT_KEYS` keys are kept, and beside them each key that can still be news: one of this
scan, one of a day of the last week, because its market may only not have answered in this scan, and
one of a setup that has not been read since.

The text is handed to the system as an argument after `--` and is never a part of the script: a name
with quotes runs nothing, and one that begins with a minus is not read as an option. The words say
what happened and never what to do.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.follow.book import active, journal
from alpha_terminal.home.matches import SetupToday
from alpha_terminal.journal import JournalError
from alpha_terminal.paths import state_dir
from alpha_terminal.text import cut

TOLD = "told.json"
KEPT_KEYS = 500
DAYS_BACK = 7
MOST_ITEMS = 3
MOST_CHARS = 180
UNREAD = "unread|"
NAME_CHARS = 60
SCRIPT = """on run argv
display notification (item 1 of argv) with title "ALPHA"
end run"""


@dataclass(frozen=True)
class News:
    key: str
    name: str
    said: str  # what stands after the name


def match_news(found: Iterable[SetupToday]) -> list[News]:
    return [
        News(f"match|{one.id}|{one.bar_day}", one.name, f" matches on {one.symbol}")
        for one in found
        if one.match and not one.stale and not one.error
    ]


def _first_day(day: pd.Timestamp) -> str:
    """The first day of the week that is looked at; `day` is its last."""
    return f"{day - timedelta(days=DAYS_BACK - 1):%Y-%m-%d}"


def follow_news(rows: Sequence[Mapping], day: pd.Timestamp) -> list[News]:
    """Each change of position in the days of the last week, from the lines of the journal.

    Only the lines of the type `day` are days. Each follow has its own lines, so an idea that is
    followed anew starts anew. A script that hides its open trade has no known position, as on Home.
    """
    first = _first_day(day)
    news = []
    for plan in active(rows):
        if plan.get("hides_open"):
            continue
        in_time: list[Mapping] = []
        for row in rows:
            if row["type"] != "day" or row["follow"] != plan["follow"]:
                continue
            if not in_time or row["day"] >= in_time[-1]["day"]:
                in_time.append(row)
        for before, now in pairwise(in_time):
            old, new = before["position"], now["position"]
            if now["day"] >= first and old != new:
                key = f"follow|{plan['idea']}|{now['day']}|{new}"
                news.append(News(key, plan["name"], f": {old} to {new}"))
    return news


def words(news: Sequence[News], left_out: int = 0, unread: int = 0) -> str:
    """At most three items and a count of the others; long names are cut until the text fits.

    `left_out` is how many saved setups the scan did not reach, `unread` how many it could not read.
    """
    end = []
    if unread:
        end.append(f"{unread} saved setup{'' if unread == 1 else 's'} could not be read.")
    if left_out:
        setups = "setup was" if left_out == 1 else "setups were"
        end.append(f"{left_out} saved {setups} not looked at.")
    if not news:
        return " ".join(end)
    more = len(news) - MOST_ITEMS
    for most in range(NAME_CHARS, 3, -1):
        items = [cut(one.name, most) + one.said for one in news[:MOST_ITEMS]]
        told = ". ".join(items) + (f", and {more} more." if more > 0 else ".")
        text = " ".join([told, *end])
        if len(text) <= MOST_CHARS:
            return text
    return cut(text, MOST_CHARS)


def _told(path: Path) -> tuple[list[str], str]:
    """The keys that were told, and a sentence when the file was damaged and is now set aside."""
    try:
        keys = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(keys, list) and all(isinstance(key, str) for key in keys):
            return keys, ""
    except FileNotFoundError:
        return [], ""
    except ValueError:  # not JSON, or not text
        pass
    aside = path.with_name(f"told-damaged-{datetime.now(UTC):%Y%m%dT%H%M%S}.json")
    path.replace(aside)
    return [], (
        f"Notification: not sent. The list of what was told could not be read and is now {aside}. "
        "The next news is told again."
    )


def _kept(told: Sequence[str], news: Iterable[News], day: pd.Timestamp) -> list[str]:
    """The keys to store: the newest, and each older one that can still be news."""
    now, first = {one.key for one in news}, _first_day(day)
    old = len(told) - KEPT_KEYS

    def in_question(key: str) -> bool:
        dated = key.split("|")[2:3]  # the day stands third in the key of a match and of a follow
        return key in now or key.startswith(UNREAD) or (bool(dated) and dated[0] >= first)

    return [key for place, key in enumerate(told) if place >= old or in_question(key)]


def _send(text: str) -> str:
    """Show the notification; a sentence when it could not be shown."""
    command = ["/usr/bin/osascript", "-e", SCRIPT, "--", text]
    try:
        done = subprocess.run(command, timeout=10, capture_output=True, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"Notification: not shown. {error}"
    if done.returncode:
        said = " ".join(done.stderr.decode("utf-8", "replace").split())[:200]
        return f"Notification: not shown. {said or f'osascript ended with {done.returncode}.'}"
    return ""


def tell(found: Sequence[SetupToday], day: pd.Timestamp, left_out: int = 0) -> list[str]:
    """Tell what is new in this scan; gives sentences for the scan's notes, none when all is well.

    `found` are the saved setups of this scan, `day` is its last completed day and `left_out` is how
    many setups it did not reach.
    """
    try:
        rows, _ = journal().read()  # the update of the same scan has said what is wrong with a line
    except JournalError as error:
        rows, notes = [], [f"Notification: without the followed ideas. {error}"]
    else:
        notes = []
    news = [*match_news(found), *follow_news(rows, day)]
    path = state_dir() / TOLD
    try:
        told, damaged = _told(path)
        read = {UNREAD + one.id for one in found if not one.error}
        still = [key for key in told if key not in read]
        fresh = [one for one in news if one.key not in still]
        unread = [UNREAD + one.id for one in found if one.error and UNREAD + one.id not in still]
        if fresh or unread or damaged or still != told:
            keys = _kept([*still, *(one.key for one in fresh), *unread], news, day)
            write_whole(path, json.dumps(keys, indent=1).encode())
    except OSError as error:
        # Not sent: without the record the same news would come every hour.
        return [*notes, f"Notification: not sent. {path} cannot be used: {error}"]
    problem = damaged or (_send(words(fresh, left_out, len(unread))) if fresh or unread else "")
    return [*notes, problem] if problem else notes
