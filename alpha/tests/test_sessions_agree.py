"""The two lists of exchange days say the same, so that neither can drift away from the other.

`intraday.hours` holds the opening hours from 2016 on, `research.us_calendar` the sessions since
1990. Both work out the same holidays from the exchange's rules, each in its own way.
"""

from __future__ import annotations

import pandas as pd
from alpha_terminal.intraday import hours
from alpha_terminal.research.us_calendar import sessions


def test_both_calendars_agree_on_each_day() -> None:
    every = pd.date_range("2016-01-01", "2035-12-31")
    told = every[[hours.is_session(day.date()) for day in every]]
    assert told.equals(sessions("2016-01-01", "2035-12-31"))
