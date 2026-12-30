"""The calendar records on the real calendar: days worked out by hand, over a holiday where one is.

Prices are flat; what is tested is which days a rule marks or holds.
"""

from __future__ import annotations

import tomllib

import numpy as np
import pandas as pd
from alpha_terminal.engine.moved_names import with_new_names
from alpha_terminal.ideas.library import PUBLISHED_DIR
from alpha_terminal.markets.us_calendar import sessions


def _code(name: str) -> str:
    record = tomllib.loads((PUBLISHED_DIR / f"{name}.toml").read_text(encoding="utf-8"))
    return record["run"]["code"]


def bars(first: str, last: str, close: float | np.ndarray = 100.0) -> pd.DataFrame:
    days = sessions(first, last)
    frame = pd.DataFrame({"ts": days.as_unit("s").asi8})
    return frame.assign(open=close, high=close, low=close, close=close, volume=1.0)


def day(df: pd.DataFrame, i: int) -> str:
    return f"{pd.to_datetime(df['ts'], unit='s')[i]:%Y-%m-%d}"


def marked(name: str, df: pd.DataFrame) -> list[str]:
    space = {"pd": pd, "np": np}
    exec(compile(with_new_names(_code(name)), name, "exec"), space)
    return [day(df, i) for i in np.flatnonzero(space["rule"](df))]


def held(name: str, df: pd.DataFrame) -> list[tuple[str, str]]:
    space = {"df": df.copy(), "params": {}}
    exec(compile(with_new_names(_code(name)), name, "exec"), space)
    return [(day(df, t["entry_i"]), day(df, t["exit_i"])) for t in space["trades"]]


def test_the_turn_of_the_month_over_good_friday() -> None:
    # The last session of March 2024 is Thursday the 28th. The match is the bar before it.
    df = bars("2024-03-01", "2024-04-30")
    assert marked("turn-of-the-month", df) == ["2024-03-27", "2024-04-29"]
    # Buy on the 28th; the fourth close from there is that of the third session of April.
    i = [day(df, k) for k in range(len(df))].index("2024-03-27")
    assert day(df, i + 4) == "2024-04-03"


def test_bonds_are_bought_for_the_last_three_sessions() -> None:
    df = bars("2024-03-01", "2024-04-15")
    assert marked("month-end-bonds", df) == ["2024-03-25"]
    i = [day(df, k) for k in range(len(df))].index("2024-03-25")
    assert [day(df, i + 1), day(df, i + 3)] == ["2024-03-26", "2024-03-28"]


def test_november_to_april() -> None:
    df = bars("2022-10-03", "2023-06-30")
    assert held("halloween-effect", df) == [("2022-11-01", "2023-05-01")]


def test_a_monday_holiday_gives_no_monday() -> None:
    # Memorial Day, 27 May 2024, is a Monday.
    df = bars("2024-05-16", "2024-06-05")
    assert held("monday", df) == [("2024-05-20", "2024-05-21"), ("2024-06-03", "2024-06-04")]


def test_the_session_before_a_holiday() -> None:
    df = bars("2024-12-16", "2025-01-15")
    assert held("before-a-holiday", df) == [
        ("2024-12-24", "2024-12-26"),
        ("2024-12-31", "2025-01-02"),
    ]


def test_the_week_of_option_expiry_that_holds_a_holiday() -> None:
    # The third Friday of April 2025, the 18th, is Good Friday; the week starts on the 14th.
    df = bars("2025-04-01", "2025-05-30")
    assert held("option-expiry-week", df) == [
        ("2025-04-14", "2025-04-21"),
        ("2025-05-12", "2025-05-19"),
    ]


def test_a_month_needs_five_earlier_years() -> None:
    df = bars("2010-01-04", "2016-12-30")
    months = pd.to_datetime(df["ts"], unit="s").dt.month.to_numpy()
    # The close steps up on the first session of each March and down again in April.
    price = np.where(months == 3, 110.0, 100.0)
    df = df.assign(open=price, high=price, low=price, close=price)
    # March of 2010 to 2014 are the five; the first month held is March 2015.
    assert held("same-month-market", df) == [
        ("2015-03-02", "2015-04-01"),
        ("2016-03-01", "2016-04-01"),
    ]


def test_the_weekend_in_utc() -> None:
    days = pd.date_range("2024-03-06", "2024-03-19", freq="D")
    df = pd.DataFrame({"ts": days.as_unit("s").asi8}).assign(close=1.0)
    assert held("bitcoin-weekend", df) == [
        ("2024-03-09", "2024-03-11"),
        ("2024-03-16", "2024-03-18"),
    ]
