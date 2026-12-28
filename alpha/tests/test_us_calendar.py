"""The exchange calendar and the Fed's planned days, against dates known from outside."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.research import us_calendar as cal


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


def test_a_closure_at_short_notice_is_in_no_plan() -> None:
    assert len(cal.sessions("2012-10-26", "2012-10-31")) == 2
    df = frame("2012-10-25", "2012-10-31")
    # On Friday the 26th the plan still had Monday, Tuesday and Wednesday.
    assert cal.sessions_left(df).tolist() == [4, 3, 0]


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
