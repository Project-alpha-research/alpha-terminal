"""The last day a market traded, and the next day it is planned to trade, by its class.

Why it is built this way: a match on the newest bar is news only while its market has not traded
since, and the rule enters on the next day the market trades. Both are read off a calendar, because
the bars of those days are missing or do not exist yet.

Stocks and funds follow the calendar of the US exchanges (`markets.us_calendar`). No calendar is
kept for the other markets: they rest at the weekend and on two fixed days. An index is between the
two. The US indices have no bar on a US holiday, and an index of another country can have one. So
such a day counts as rest for every index when we look back, where a bar that is there does no harm,
and only for the US indices when we look ahead.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.markets.universe import WEEKEND_DROPPED
from alpha_terminal.markets.us_calendar import (
    FIRST,
    LAST,
    closed_weekdays,
    planned_sessions,
    sessions,
)

_SUNDAY_BAR = frozenset({"forex", "futures", "commodity"})
_INDEX_CLASSES = frozenset({"index", "volatility"})
# The names before an ending such as `.IDX`.
_US_INDICES = frozenset({"SPX", "NDX", "DJI", "RUT", "VIX"})
# Beside the weekend, the days (month, day) on which each market but a coin counts as resting.
_REST_DAYS = frozenset({(12, 25), (1, 1)})


def _at_rest(day: pd.Timestamp, *, sunday_bar: bool = False) -> bool:
    """Does a market that is no stock, fund or coin rest on this day?"""
    weekend = (5,) if sunday_bar else (5, 6)
    return day.day_of_week in weekend or (day.month, day.day) in _REST_DAYS


def _us_closed(day: pd.Timestamp) -> bool:
    return bool(closed_weekdays(pd.DatetimeIndex([day]))[0])


def last_day_traded(day: pd.Timestamp, asset_class: str | None) -> pd.Timestamp:
    """The last day up to and including `day` on which a market of this class traded.

    A class that is not known counts as one that rests at the weekend. A market that does have a bar
    on a day of rest is not harmed: its bar is newer than the day given here.
    """
    if asset_class == "crypto":
        return day
    if asset_class in WEEKEND_DROPPED:
        if day <= pd.Timestamp(LAST):
            held = sessions(FIRST, f"{day:%Y-%m-%d}")
            if len(held):
                return held[-1]
        return pd.offsets.BDay().rollback(day)
    while _at_rest(day) or (asset_class in _INDEX_CLASSES and _us_closed(day)):
        day -= pd.Timedelta(days=1)
    return day


def next_day_traded(day: pd.Timestamp, asset_class: str | None, symbol: str) -> pd.Timestamp:
    """The day after `day` on which this market is planned to trade.

    A closing at short notice was not known on `day`, so the planned sessions are read. A coin gets
    the next calendar day, and a class with a Sunday bar can get a Sunday.
    """
    after = day + pd.Timedelta(days=1)
    if asset_class == "crypto":
        return after
    us_index = asset_class in _INDEX_CLASSES and symbol.partition(".")[0] in _US_INDICES
    if asset_class in WEEKEND_DROPPED or us_index:
        if day >= pd.Timestamp(FIRST):
            plan = planned_sessions()
            at = plan.searchsorted(day, side="right")
            if at < len(plan):
                return plan[at]
        return pd.offsets.BDay().rollforward(after)
    while _at_rest(after, sunday_bar=asset_class in _SUNDAY_BAR):
        after += pd.Timedelta(days=1)
    return after
