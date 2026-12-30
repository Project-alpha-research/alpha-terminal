"""The records on Fed days, fear, rebalancing and recessions: days worked out by hand.

Prices are flat; what is tested is which days a rule marks or holds.
"""

from __future__ import annotations

import tomllib

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import context
from alpha_terminal.engine.moved_names import with_new_names
from alpha_terminal.ideas import steps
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


def test_stocks_are_bought_when_bonds_did_better(monkeypatch: pytest.MonkeyPatch) -> None:
    df = bars("2024-02-01", "2024-04-30")
    month = pd.to_datetime(df["ts"], unit="s").dt.month.to_numpy()
    stocks = np.select([month == 2, month == 3], [100.0, 95.0], 99.0)
    bonds = df.assign(close=np.select([month == 2, month == 3], [100.0, 98.0], 99.0))
    monkeypatch.setattr(steps, "stored_bars", lambda symbol: bonds)
    df = df.assign(close=stocks)
    # March: -5% against -2%, so stocks are under 60%. April: +4.2% against +1.0%, over 60%.
    assert marked("bonds-behind-stocks-at-month-end", df) == ["2024-03-22"]


def test_even_weeks_after_the_fed() -> None:
    # Decision on 31 January 2024. Day -1 is the 30th; day 3 is 5 February, so out on the 6th.
    df = bars("2024-01-29", "2024-02-29")
    got = held("even-weeks-after-the-fed", df)
    assert got[0] == ("2024-01-30", "2024-02-06")
    # Day 9 is 13 February and day 13 the 20th, over Presidents' Day.
    assert got[1] == ("2024-02-13", "2024-02-21")


def _known(monkeypatch: pytest.MonkeyPatch, values: dict[str, float], other: float) -> None:
    def known_on(df: pd.DataFrame, names: list[str], symbol: str | None = None) -> pd.DataFrame:
        days = [day(df, i) for i in range(len(df))]
        return pd.DataFrame({names[0]: [values.get(d, other) for d in days]}, index=df.index)

    monkeypatch.setattr(context, "known_on", known_on)


def test_fear_that_rose_before_a_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    df = bars("2024-01-02", "2024-03-28")
    _known(monkeypatch, {"2024-01-29": 16.0, "2024-03-18": 13.0}, 14.0)
    # Decisions on 31 January and 20 March: two sessions before each are 29 January and 18 March.
    assert marked("fear-before-the-fed", df) == ["2024-01-29"]


def test_a_jump_of_three_points(monkeypatch: pytest.MonkeyPatch) -> None:
    df = bars("2024-01-02", "2024-01-31")
    _known(monkeypatch, {"2024-01-10": 17.0, "2024-01-11": 19.9, "2024-01-12": 23.0}, 14.0)
    assert marked("path-after-a-fear-spike", df) == ["2024-01-10", "2024-01-12"]


def test_a_recession_counts_from_its_announcement() -> None:
    # Said on Monday 8 June 2020 and over on Monday 19 July 2021; known at that bar's end.
    df = bars("2020-01-02", "2021-12-31")
    assert held("defensive-sectors-in-recession", df) == [("2020-06-09", "2021-07-20")]
