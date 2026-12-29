"""Half-hour bars of 40 New York sessions in a row, with a false step or a hole in them.

Two calls read the same bars and must say the same of them, so both test files take them from here.
Every price is 100 from session 1 (1 April 2024) to session 20, and `step` from the open of session
21 (Monday 29 April) on. No holiday lies between them.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
from alpha_terminal.intraday.load import COLUMNS

NEW_YORK = "America/New_York"
AFTER = datetime(2024, 6, 1, tzinfo=UTC)
FULL_WEEK = [f"2024-04-{n}" for n in range(15, 20)]  # between Friday 12 and Monday 22 April


def _stamp(at: str) -> int:
    return int(pd.Timestamp(at, tz=NEW_YORK).timestamp())


def step_bars(step: float = 100) -> pd.DataFrame:
    rows = []
    for day in pd.bdate_range("2024-04-01", periods=40):
        first = pd.Timestamp(f"{day:%Y-%m-%d} 04:00", tz=NEW_YORK)
        for at in pd.date_range(first, periods=32, freq="30min"):
            ts = int(at.timestamp())
            price = 100.0 if ts < _stamp("2024-04-29 09:30") else float(step)
            rows.append((ts, price, price, price, price, 10.0))
    return pd.DataFrame(rows, columns=COLUMNS)


def without_days(bars: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    held = pd.to_datetime(bars["ts"], unit="s", utc=True).dt.tz_convert(NEW_YORK)
    return bars[~held.dt.strftime("%Y-%m-%d").isin(days)].reset_index(drop=True)


def without_first_bars(bars: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    """`bars` without the bar of 09:30 on each of `days`."""
    return bars[~bars["ts"].isin([_stamp(f"{day} 09:30") for day in days])].reset_index(drop=True)


# The bars, and the sentence they must bring; None where they must bring none.
FAULTS = {
    "up": (
        step_bars(160),
        "1 one-day move over 50% up or 30% down (largest +60% on 2024-04-29): "
        "check that it is a real price.",
    ),
    "down": (
        step_bars(55),
        "1 one-day move over 50% up or 30% down (largest -45% on 2024-04-29): "
        "check that it is a real price.",
    ),
    "just under, up": (step_bars(149), None),
    "just under, down": (step_bars(71), None),
    "flat": (step_bars(), None),
    "hole": (
        without_days(step_bars(), FULL_WEEK),
        "1 gap over 7 days (longest 10 days, from 2024-04-12).",
    ),
    "one day less": (without_days(step_bars(), FULL_WEEK[2:3]), None),
    "one incomplete day": (without_first_bars(step_bars(), FULL_WEEK[2:3]), None),
    "a week of incomplete days": (without_first_bars(step_bars(), FULL_WEEK), None),
}


def check_faults(text: str, wanted: str | None) -> None:
    """`text` has `wanted` once and no other sentence on a fault."""
    assert text.count("one-day move") + text.count("over 7 days") == (wanted is not None)
    if wanted:
        assert text.splitlines().count(wanted) == 1
