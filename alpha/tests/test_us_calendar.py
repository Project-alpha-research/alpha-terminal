"""The exchange calendar and the Fed's planned days, against dates known from outside."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from datetime import time

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.intraday import hours
from alpha_terminal.markets import us_calendar as cal


def frame(first: str, last: str) -> pd.DataFrame:
    return pd.DataFrame({"ts": cal.sessions(first, last).as_unit("s").asi8})


def test_the_number_of_sessions_in_a_year() -> None:
    # As the New York Stock Exchange held them; 2001 and 2012 had closures at short notice.
    held = {1993: 253, 2001: 248, 2008: 253, 2012: 250, 2019: 252, 2022: 251, 2023: 250, 2025: 250}
    assert {y: len(cal.sessions(f"{y}-01-01", f"{y}-12-31")) for y in held} == held


@pytest.mark.parametrize(
    ("day", "is_open"),
    [
        ("2024-03-29", False),  # Good Friday, which is no federal holiday
        ("2024-10-14", True),  # Columbus Day, which is a federal one
        ("2021-12-31", True),  # New Year's Day 2022 was a Saturday: no Friday off
        ("2021-12-24", False),  # Christmas Day 2021 was a Saturday
        ("2023-01-02", False),  # New Year's Day 2023 was a Sunday
        ("2021-06-18", True),  # Juneteenth is kept since 2022
        ("2022-06-20", False),
        ("1997-01-20", True),  # Martin Luther King Day is kept since 1998
        ("1998-01-19", False),
        ("2012-10-29", True),  # planned, and closed for the storm
    ],
)
def test_the_planned_days(day: str, is_open: bool) -> None:
    assert (pd.Timestamp(day) in cal.planned_sessions()) is is_open


def _hash(days: pd.DatetimeIndex) -> str:
    return hashlib.sha256(" ".join(days.strftime("%Y-%m-%d")).encode()).hexdigest()[:16]


def test_no_day_up_to_2026_moves_with_a_new_version_of_the_package() -> None:
    """The hashes come from the hand-written holiday rules that stood here before the package."""
    planned = cal.planned_sessions()
    planned = planned[planned < "2027"]
    held = cal.sessions("1990-01-01", "2026-12-31")
    every = pd.date_range("2016-01-01", "2026-12-31")
    early = every[[hours.close_of(day.date()) == time(13) for day in every]]
    assert (len(planned), len(held), len(early)) == (9329, 9318, 23)
    assert _hash(planned) == "daa23a1762f522ae"
    assert _hash(held) == "f6aa7427417cd384"
    assert _hash(early) == "fc0a4f5ff301cb9c"


def test_the_hours_and_the_sessions_are_the_same_days() -> None:
    every = pd.date_range("2016-01-01", "2035-12-31")
    told = every[[hours.is_session(day.date()) for day in every]]
    assert told.equals(cal.sessions("2016-01-01", "2035-12-31"))


def test_no_closure_at_short_notice_is_known_before() -> None:
    """All that the package lists since 1990, also one that a later version adds."""
    listed = pd.DatetimeIndex(cal._exchange().adhoc_holidays)
    once = listed[(listed >= "1990-01-01") & (listed.day_of_week < 5)]
    assert len(once) >= 11 and pd.Timestamp("2025-01-09") in once
    assert once.isin(cal.planned_sessions()).all()
    assert not once.isin(cal.sessions("1990-01-01", "2035-12-31")).any()
    # What a rule reads on the bar before each closure: the closed day still counts as the next one.
    for day in once.difference(pd.DatetimeIndex(["2001-09-12", "2001-09-13", "2001-09-14"])):
        eve = cal.planned_sessions()[cal.planned_sessions() < day][[-1]]
        assert cal.next_session(pd.DataFrame({"ts": eve.as_unit("s").asi8}))[0] == day


def test_the_terminal_starts_without_the_package() -> None:
    code = "import sys, alpha_terminal.launcher, alpha_terminal.intraday.hours; "
    code += "import alpha_terminal.markets.bars; "
    code += "sys.exit('exchange_calendars' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0


def test_a_closure_at_short_notice_is_in_no_plan() -> None:
    assert len(cal.sessions("2012-10-26", "2012-10-31")) == 2
    df = frame("2012-10-25", "2012-10-31")
    # On Friday the 26th the plan still had Monday, Tuesday and Wednesday.
    assert cal.sessions_left(df).tolist() == [4, 3, 0]


def test_only_a_weekday_inside_the_years_of_the_calendar_is_a_closed_one() -> None:
    told = {
        "1989-12-25": False,  # before the first year
        "1990-01-01": True,
        "2024-03-29": True,
        "2024-03-30": False,  # a Saturday
        "2024-04-01": False,
        "2025-01-09": True,  # at short notice
        "2036-01-01": False,  # after the last year
    }
    assert cal.closed_weekdays(pd.DatetimeIndex(list(told))).tolist() == list(told.values())


def test_sessions_left_over_good_friday() -> None:
    df = frame("2024-03-25", "2024-04-02")
    assert cal.sessions_left(df).tolist() == [3, 2, 1, 0, 21, 20]
    assert f"{cal.next_session(df)[3]:%Y-%m-%d}" == "2024-04-01"
    assert f"{cal.next_session(df, 2)[2]:%Y-%m-%d}" == "2024-04-01"


def test_a_bar_on_a_closed_day_counts_from_that_day() -> None:
    saturday = pd.DataFrame({"ts": [int(pd.Timestamp("2024-03-30").timestamp())]})
    assert cal.sessions_left(saturday).tolist() == [0]
    assert f"{cal.next_session(saturday)[0]:%Y-%m-%d}" == "2024-04-01"


def test_the_fed_days() -> None:
    days = cal.fed_days()
    assert len(days) == 271
    assert days.is_monotonic_increasing and days.is_unique
    assert (cal.planned_sessions().get_indexer(days) >= 0).all()
    per_year = days.year.value_counts()
    assert per_year.drop(2020).eq(8).all() and per_year[2020] == 7
    assert pd.Timestamp("2020-03-15") not in days


def test_the_days_of_the_fed_cycle() -> None:
    # Decision on Wednesday 31 January 2024, the next on Wednesday 20 March.
    days = pd.DatetimeIndex(["2024-01-29", "2024-01-30", "2024-01-31", "2024-02-05", "2024-02-13"])
    assert cal.fed_cycle_day(days)[1:].tolist() == [-1, 0, 3, 9]
    assert cal.fed_cycle_day(pd.DatetimeIndex(["1990-02-01"])).tolist() == [-999]
    assert np.isin(-1, cal.fed_cycle_day(pd.DatetimeIndex(["2024-03-19"])))
