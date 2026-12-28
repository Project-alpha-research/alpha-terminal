"""The days and hours on which the New York stock exchanges trade, from 1990 to 2035.

Why it is built this way: a bar list cannot say when a session ends early, because LSE's stock bars
go on after the close. The days and the early closes come from `research.us_calendar`, the one place
that knows the exchange's calendar.
"""

from __future__ import annotations

from datetime import date, time

from alpha_terminal.research.us_calendar import NEW_YORK, closing_times

__all__ = ["CLOSE", "NEW_YORK", "OPEN", "close_of", "is_session"]

OPEN = time(9, 30)
CLOSE = time(16, 0)


def is_session(day: date) -> bool:
    return day in closing_times()


def close_of(day: date) -> time:
    """When the session of `day` ends: 13:00 after Thanksgiving and before two holidays."""
    return closing_times().get(day, CLOSE)
