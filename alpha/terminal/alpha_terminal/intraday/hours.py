"""The days and hours on which the New York stock exchanges trade, from 2016 on.

Why it is built this way: a bar list cannot say when a session ends early, because LSE's stock
bars go on after the close. The rules below are those of the exchange (NYSE, "Holidays and Trading
Hours"); the two closings for a day of mourning follow no rule and are listed. No calendar package
is installed, and the general US holiday list is wrong here: the exchange is closed on Good Friday
and open on Columbus Day and Veterans Day.
"""

from __future__ import annotations

from datetime import date, time, timedelta
from functools import lru_cache

from dateutil.easter import easter

NEW_YORK = "America/New_York"
OPEN = time(9, 30)
CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)
FIRST_YEAR = 2016
MOURNING = (date(2018, 12, 5), date(2025, 1, 9))


def _nth(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _moved(day: date) -> date:
    """A holiday on Saturday is kept on Friday, one on Sunday on Monday."""
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


@lru_cache(maxsize=64)
def closed_days(year: int) -> frozenset[date]:
    """The weekdays of `year` without trading."""
    may_end = date(year, 5, 31)
    days = {
        _nth(year, 1, 0, 3),  # Martin Luther King
        _nth(year, 2, 0, 3),  # Presidents
        easter(year) - timedelta(days=2),  # Good Friday
        may_end - timedelta(days=may_end.weekday()),  # Memorial
        _moved(date(year, 7, 4)),
        _nth(year, 9, 0, 1),  # Labor
        _nth(year, 11, 3, 4),  # Thanksgiving
        _moved(date(year, 12, 25)),
    }
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:  # on a Saturday it is not kept: the old year must be closed first
        days.add(_moved(new_year))
    if year >= 2022:
        days.add(_moved(date(year, 6, 19)))
    return frozenset(days | {d for d in MOURNING if d.year == year})


def is_session(day: date) -> bool:
    return day.weekday() < 5 and day not in closed_days(day.year)


def close_of(day: date) -> time:
    """When the session of `day` ends: 13:00 after Thanksgiving and before two holidays."""
    after_thanks = _nth(day.year, 11, 3, 4) + timedelta(days=1)
    early = day == after_thanks or (day.month, day.day) in ((7, 3), (12, 24))
    return EARLY_CLOSE if early and is_session(day) else CLOSE
