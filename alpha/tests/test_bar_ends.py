"""When a bar ends: the expected ends are written out by hand."""

from __future__ import annotations

import pandas as pd
import pytest
from alpha_terminal.bar_ends import bar_ends


def ends(*starts: str, lone: int = 0) -> list[str]:
    ts = pd.Series(pd.DatetimeIndex(starts).as_unit("s").asi8)
    return [f"{end:%m-%d %H:%M}" for end in pd.to_datetime(bar_ends(ts, lone=lone), unit="s")]


def test_each_month_ends_where_the_next_one_starts() -> None:
    got = ends(*(f"2024-{month:02}-01" for month in range(1, 13)))
    assert got[:-1] == [f"{month:02}-01 00:00" for month in range(2, 13)]
    assert got[1] == "03-01 00:00" and got[3] == "05-01 00:00"
    # The last has no next one: the shortest month seen, so early and never late.
    assert got[-1] == "12-30 00:00"


@pytest.mark.parametrize(
    ("starts", "expected"),
    [
        # A daily bar before a long weekend, and the last one, last a day.
        (
            ["2024-01-11", "2024-01-12", "2024-01-16", "2024-01-17"],
            ["01-12 00:00", "01-13 00:00", "01-17 00:00", "01-18 00:00"],
        ),
        (
            ["2024-01-01", "2024-01-08", "2024-01-15"],
            ["01-08 00:00", "01-15 00:00", "01-22 00:00"],
        ),
        (
            ["2024-01-02 19:00", "2024-01-02 20:00", "2024-01-03 14:00", "2024-01-03 15:00"],
            ["01-02 20:00", "01-02 21:00", "01-03 15:00", "01-03 16:00"],
        ),
        # Two of three distances are 2 hours, and the last bar still takes the shortest.
        (
            ["2024-01-02 10:00", "2024-01-02 12:00", "2024-01-02 14:00", "2024-01-02 15:00"],
            ["01-02 12:00", "01-02 14:00", "01-02 15:00", "01-02 16:00"],
        ),
    ],
)
def test_days_weeks_and_hours_keep_their_usual_length(starts, expected) -> None:
    assert ends(*starts) == expected


def test_a_repeated_start_ends_with_its_twin() -> None:
    got = ends("2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03")
    assert got == ["01-02 00:00", "01-03 00:00", "01-03 00:00", "01-04 00:00"]


def test_one_bar_alone_lasts_what_the_caller_says() -> None:
    assert ends("2024-01-01") == ["01-01 00:00"]
    assert ends("2024-01-01", lone=86400) == ["01-02 00:00"]
    assert ends() == []
