"""Which days a follow should have and has not, and the sentences that say so.

Why it is built this way: a day that is not in the journal is a fault only when the market traded on
it. The US exchanges have a calendar that knows each holiday before any bar comes, so a fund is
asked there and not at the bars of another fund, which can have the same hole. A coin trades every
day. No calendar is kept for the other classes, so the other markets of the class in the bars
library show which weekdays were trading days.

It is a reading: it writes nothing. A day that comes later is written by the next scan.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pandas as pd

from alpha_terminal.follow.losing import PaperRun
from alpha_terminal.markets.universe import WEEKDAY_CLASSES, WEEKEND_DROPPED
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.research import bars_store

# The daily scan runs shortly after 00:30 UTC, so before this hour yesterday is not missing yet.
SCAN_DONE_HOUR = 2
MAX_NAMED = 5  # days named in one sentence


def _weekdays_only(paper: PaperRun) -> bool:
    if (asset_class := paper.plan["asset_class"]) is not None:
        return asset_class in WEEKDAY_CLASSES
    # A class nobody could name: a market with weekend bars trades on the weekend.
    days = pd.to_datetime(paper.rec.bars["ts"].iloc[:-1], unit="s").dt.day_of_week
    return not bool((days >= 5).any())


def _library_days(paper: PaperRun) -> pd.DatetimeIndex:
    """The days on which another market of the same class has a bar in the bars library."""
    plan, days = paper.plan, pd.DatetimeIndex([])
    try:
        held = bars_store.index()
    except bars_store.BarsStoreError:
        return days
    for row in held:
        if row.get("asset_class") == plan["asset_class"] and row["symbol"] != plan["symbol"]:
            with contextlib.suppress(bars_store.BarsStoreError):  # the other markets still tell
                bars = bars_store.stored_bars(row["symbol"])
                days = days.union(pd.to_datetime(bars["ts"], unit="s"))
    return days


def _traded(paper: PaperRun, days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Those of the days on which this market trades, as far as it can be known."""
    asset_class = paper.plan["asset_class"]
    if days.empty:
        return days
    if asset_class in WEEKEND_DROPPED:
        return days.intersection(sessions(days[0], days[-1]))
    if not _weekdays_only(paper):
        return days
    days = days[days.day_of_week < 5]
    if asset_class is None or days.empty:
        return days
    # After the newest day of the others a holiday cannot be told from a day that was not read.
    held = _library_days(paper)
    return days if held.empty else days[(days > held.max()) | days.isin(held)]


def missing_days(paper: PaperRun, now: datetime) -> list[str]:
    """The days after the start and before today on which this market trades and which have no line
    in the journal."""
    today = now.astimezone(UTC).date()
    end = today if now.astimezone(UTC).hour >= SCAN_DONE_HOUR else today - timedelta(days=1)
    first = pd.Timestamp(paper.plan["start"]) + pd.Timedelta(days=1)
    days = pd.date_range(first, pd.Timestamp(end) - pd.Timedelta(days=1))
    days = days[~days.isin(pd.DatetimeIndex(list(paper.account.returns)))]
    return [f"{on:%Y-%m-%d}" for on in _traded(paper, days)]


def named(days: Sequence[str]) -> str:
    more = f" and {len(days) - MAX_NAMED} more" if len(days) > MAX_NAMED else ""
    return f"{', '.join(days[:MAX_NAMED])}{more}"


def no_paper_day(last: str, missing: Sequence[str]) -> str:
    many = "1 day is" if len(missing) == 1 else f"{len(missing)} days are"
    return (
        f"No paper day since {last}: {many} missing. The scan did not run, the source sent no bar, "
        "or it was a holiday."
    )


def no_bar_inside(inside: Sequence[str]) -> str:
    if len(inside) == 1:
        return (
            f"1 day inside the follow has no bar: {inside[0]}. The return of the day after it "
            "holds both days."
        )
    return (
        f"{len(inside)} days inside the follow have no bar: {named(inside)}. The return of the "
        "day after a hole holds the days of the hole too."
    )
