"""The trading days of the US stock exchanges, and the Fed's planned meetings.

Why it is built this way: a calendar idea must know today that tomorrow is the last session of the
month. Reading that from later bars would be look-ahead. So the days come from the package
`exchange_calendars`, calendar XNYS, the New York Stock Exchange, which keeps two lists apart. Its
regular holidays follow fixed rules and are known years ahead: `planned_sessions` uses these alone.
The days on which the exchange closed at short notice, such as a storm, are left out by `sessions`
only, because no rule could know them before. This module is the one place that asks the package;
`intraday.hours` reads the hours from here.

Fed dates: federalreserve.gov, pages "Historical Materials by Year" and "Meeting calendars"; the
last day of each scheduled meeting. Calls between meetings are left out, and so is the meeting of
17-18 March 2020, which was cancelled. The dates of 2027 are the Fed's tentative ones.
"""

from __future__ import annotations

from datetime import date, time
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from exchange_calendars import ExchangeCalendar

FIRST, LAST = "1990-01-01", "2035-12-31"
NEW_YORK = "America/New_York"
# Year: month and day of each scheduled decision.
_FED = """
1994 0204 0322 0517 0706 0816 0927 1115 1220
1995 0201 0328 0523 0706 0822 0926 1115 1219
1996 0131 0326 0521 0703 0820 0924 1113 1217
1997 0205 0325 0520 0702 0819 0930 1112 1216
1998 0204 0331 0519 0701 0818 0929 1117 1222
1999 0203 0330 0518 0630 0824 1005 1116 1221
2000 0202 0321 0516 0628 0822 1003 1115 1219
2001 0131 0320 0515 0627 0821 1002 1106 1211
2002 0130 0319 0507 0626 0813 0924 1106 1210
2003 0129 0318 0506 0625 0812 0916 1028 1209
2004 0128 0316 0504 0630 0810 0921 1110 1214
2005 0202 0322 0503 0630 0809 0920 1101 1213
2006 0131 0328 0510 0629 0808 0920 1025 1212
2007 0131 0321 0509 0628 0807 0918 1031 1211
2008 0130 0318 0430 0625 0805 0916 1029 1216
2009 0128 0318 0429 0624 0812 0923 1104 1216
2010 0127 0316 0428 0623 0810 0921 1103 1214
2011 0126 0315 0427 0622 0809 0921 1102 1213
2012 0125 0313 0425 0620 0801 0913 1024 1212
2013 0130 0320 0501 0619 0731 0918 1030 1218
2014 0129 0319 0430 0618 0730 0917 1029 1217
2015 0128 0318 0429 0617 0729 0917 1028 1216
2016 0127 0316 0427 0615 0727 0921 1102 1214
2017 0201 0315 0503 0614 0726 0920 1101 1213
2018 0131 0321 0502 0613 0801 0926 1108 1219
2019 0130 0320 0501 0619 0731 0918 1030 1211
2020 0129 0429 0610 0729 0916 1105 1216
2021 0127 0317 0428 0616 0728 0922 1103 1215
2022 0126 0316 0504 0615 0727 0921 1102 1214
2023 0201 0322 0503 0614 0726 0920 1101 1213
2024 0131 0320 0501 0612 0731 0918 1107 1218
2025 0129 0319 0507 0618 0730 0917 1029 1210
2026 0128 0318 0429 0617 0729 0916 1028 1209
2027 0127 0317 0428 0609 0728 0915 1027 1117
"""


@lru_cache(maxsize=1)
def _exchange() -> ExchangeCalendar:
    import exchange_calendars  # here, so that the terminal starts without it

    return exchange_calendars.get_calendar("XNYS", start=FIRST, end=LAST)


@lru_cache(maxsize=1)
def planned_sessions() -> pd.DatetimeIndex:
    """Every session from 1990 to 2035 as the rules plan it; a calendar idea reads this one."""
    closed = _exchange().regular_holidays.holidays(FIRST, LAST)
    return pd.bdate_range(FIRST, LAST).difference(closed)


def sessions(first: str, last: str) -> pd.DatetimeIndex:
    """The sessions that were held from `first` to `last`, both included."""
    held = _exchange().sessions
    return held[(held >= first) & (held <= last)]


def closed_weekdays(days: pd.DatetimeIndex) -> np.ndarray:
    """True for each Monday to Friday on which the exchange was closed, at short notice too.

    A day outside the years of the calendar is not known, so it is False.
    """
    days = days.normalize()
    asked = (days.day_of_week < 5) & (days >= FIRST) & (days <= LAST)
    if not asked.any():
        return asked  # no day to look up, so the package is not loaded
    return asked & ~days.isin(sessions(FIRST, LAST))


@lru_cache(maxsize=1)
def closing_times() -> dict[date, time]:
    """The New York time at which each session from 1990 to 2035 ends: 16:00, or earlier."""
    closes = _exchange().closes.dt.tz_convert(NEW_YORK)
    return dict(zip(closes.index.date, closes.dt.time, strict=True))


@lru_cache(maxsize=1)
def fed_days() -> pd.DatetimeIndex:
    """The planned decision days of the Fed, 1994 to 2027."""
    rows = [line.split() for line in _FED.split("\n") if line]
    return pd.to_datetime([year + day for year, *days in rows for day in days], format="%Y%m%d")


def days_of(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(df["ts"], unit="s")).normalize()


def next_session(df: pd.DataFrame, ahead: int = 1) -> pd.DatetimeIndex:
    """For each bar, the planned session `ahead` sessions after the bar's own day."""
    plan = planned_sessions()
    return plan[plan.searchsorted(days_of(df), side="right") + ahead - 1]


def sessions_left(df: pd.DataFrame) -> np.ndarray:
    """For each bar, how many planned sessions its month still has after it: 0 is the last one."""
    plan, days = planned_sessions(), days_of(df)
    month_ends = days + pd.offsets.MonthEnd(0)
    return plan.searchsorted(month_ends, side="right") - plan.searchsorted(days, side="right")


def fed_cycle_day(days: pd.DatetimeIndex) -> np.ndarray:
    """Sessions since the last planned Fed decision: 0 on its day, -1 on the session before one.

    A day before the first known decision gives -999.
    """
    plan, fed = planned_sessions(), planned_sessions().get_indexer(fed_days())
    at = plan.searchsorted(days)
    after = np.searchsorted(fed, at, side="right")
    since = np.where(after > 0, at - fed[np.maximum(after - 1, 0)], -999)
    eve = np.isin(at + 1, fed)
    return np.where(eve, -1, since)
