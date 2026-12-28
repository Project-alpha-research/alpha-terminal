"""Numbers from outside the price as switches of the hunt, and the switch of the month's end.

Each number is above or below its own median of the past 252 days that have one, as it was known at
the close of each day (`context.known_on`); a number that is corrected later counts from the day of
its correction. Only the 12 signals held 20 days get these switches, both sides and both kinds: a
switch multiplies the ideas, and each idea is one more try.

Some numbers are young. So their days are counted first, before and after the cut, and every idea
says when one side has few of them. It is searched all the same.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.context import known_on
from alpha_terminal.hunt.reading import CUT, days_a_year
from alpha_terminal.local_data import LocalDataError

YEAR, HALF_YEAR = 252, 126
FEW_DAYS = 500
HOLD = 20
MONTH_FAMILY, MONTH_END = "end of the month", "month end"
MONTH_WORDS = "when the month ends or begins"
MONTH_DAYS = 3
_FUNDING = ("funding_binance", "funding")


@dataclass(frozen=True)
class Input:
    """One outside number. `series` are its names in `known_on`; the second one follows the first
    from the day after the cut."""

    family: str
    series: tuple[str, ...]
    high: str
    low: str
    why: str
    coins_only: bool = False


INPUTS = {
    "curve": Input(
        "yield curve",
        ("T10Y2Y",),
        "when the yield curve is steep",
        "when the yield curve is flat",
        "A flat yield curve goes with fear for the economy, and fear changes who has to sell.",
    ),
    "conditions": Input(
        "financial conditions",
        ("NFCI",),
        "when money is tight",
        "when money is easy",
        "When money is tight, who borrowed has to sell.",
    ),
    "stock crowd": Input(
        "crowd in S&P 500 futures",
        ("sp500_crowding",),
        "when speculators crowd into S&P 500 futures",
        "when speculators stay out of S&P 500 futures",
        "A crowd on one side has few buyers left, and it leaves together.",
    ),
    "gold crowd": Input(
        "crowd in gold futures",
        ("gold_crowding",),
        "when speculators crowd into gold futures",
        "when speculators stay out of gold futures",
        "A crowd in gold shows who looks for shelter.",
    ),
    "bitcoin crowd": Input(
        "crowd in bitcoin futures",
        ("bitcoin_crowding",),
        "when speculators crowd into bitcoin futures",
        "when speculators stay out of bitcoin futures",
        "A crowd on one side has few buyers left, and it leaves together.",
        coins_only=True,
    ),
    "funding": Input(
        "funding of bitcoin",
        _FUNDING,
        "when bitcoin funding is high",
        "when bitcoin funding is low",
        "High funding means that many pay to hold bitcoin with borrowed money, and they can be "
        "forced to sell.",
        coins_only=True,
    ),
}
FAMILIES = (*(one.family for one in INPUTS.values()), MONTH_FAMILY)
SEAM = (
    "Bitcoin funding is one series from two files: that of Binance up to the end of 2022, and that "
    "of Bybit from 2023 on."
)


# --- the days of a switch --------------------------------------------------------------------


def known(name: str, index: pd.DatetimeIndex) -> pd.Series:
    seconds = (index - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    symbol = "BTC/USD" if name in _FUNDING else None
    found = known_on(pd.DataFrame({"ts": seconds}), [name], symbol)[name]
    return pd.Series(found.to_numpy(dtype=float), index=index)


def with_median(value: pd.Series) -> tuple[pd.Series, pd.Series]:
    """A number by day, and its median of the past 252 days that have one."""
    usual = value.dropna().rolling(YEAR, min_periods=HALF_YEAR).median()
    return value, usual.reindex(value.index)


def _joined(one: Input, index: pd.DatetimeIndex) -> tuple[pd.Series, str]:
    """The number on each day, and a sentence on a file that is missing.

    Without one of two files the other one is used where it has values.
    """
    if len(one.series) == 1:
        return known(one.series[0], index), ""
    parts: list[pd.Series] = []
    missing: list[str] = []
    for name in one.series:
        try:
            parts.append(known(name, index))
        except LocalDataError as error:
            missing.append(str(error))
    if not parts:
        raise LocalDataError(missing[0])
    if missing:
        return parts[0], f"One of the two files of bitcoin funding is missing. {missing[0]}"
    first, second = parts
    return first.where(index <= CUT, second), ""


def _month_end(index: pd.DatetimeIndex) -> pd.Series:
    """The last 3 and the first 3 trading days of a month, from the days so far.

    The days that are left in a month come from the weekdays, or from all days in a market that has
    shown a weekend; no later bar and no list of holidays is read. So a holiday near the end can
    move the switch by a day.
    """
    month = pd.Series(index.to_period("M"), index=index)
    # Bars that begin in the middle of a month do not show its first days.
    first = (month.groupby(month.to_numpy()).cumcount() < MONTH_DAYS) & (index.day <= 10)
    day, end = index.to_numpy().astype("datetime64[D]"), index.to_period("M").asfreq("D", "end")
    after = end.to_timestamp().to_numpy().astype("datetime64[D]") + np.timedelta64(1, "D")
    left = np.where(
        np.maximum.accumulate(index.day_of_week >= 5),
        (after - day).astype(int) - 1,
        np.busday_count(day + np.timedelta64(1, "D"), after),
    )
    return first | (left < MONTH_DAYS)


def knows(switch: str) -> bool:
    return switch == MONTH_END or switch.rpartition(" ")[0] in INPUTS


def on_days(switch: str, index: pd.DatetimeIndex) -> pd.Series:
    """True on each day on which the switch is on; a day without the number is a day off."""
    if switch == MONTH_END:
        return _month_end(index)
    name, _, end = switch.rpartition(" ")
    value, usual = with_median(_joined(INPUTS[name], index)[0])
    return value > usual if end == "high" else value < usual


# --- what is there ---------------------------------------------------------------------------


def years_words(family: str, index: pd.DatetimeIndex) -> str:
    """A sentence when a number has few days before or after the cut; nothing for enough days."""
    one = next((one for one in INPUTS.values() if one.family == family), None)
    return few_days(*with_median(_joined(one, index)[0])) if one else ""


def few_days(value: pd.Series, usual: pd.Series) -> str:
    """The sentence on a number and its median, by day."""
    index = value.index
    if not len(index):
        return ""
    there, year = index[(value.notna() & usual.notna()).to_numpy()], days_a_year(index)
    sides = (("to search", (there <= CUT).sum()), ("for the second look", (there > CUT).sum()))
    short = [f"{days / year:.1f} years {what}" for what, days in sides if days < FEW_DAYS]
    return f"This input has {' and '.join(short)}." if short else ""


def usable(coins: bool) -> tuple[list[str], str]:
    """The inputs whose files are on this computer, and a sentence on those left out."""
    days = pd.date_range("2024-01-01", periods=2, freq="D")
    there, left, said = [], [], []
    for name, one in INPUTS.items():
        if one.coins_only and not coins:
            continue
        try:
            said.append(_joined(one, days)[1])
            there.append(name)
        except LocalDataError:
            left.append(one.family)
    if "funding" in there and not any(said):
        said.append(SEAM)
    if left:
        said.append(f"Left out, because their files are not on this computer: {', '.join(left)}.")
    return there, " ".join(filter(None, said))


def cell(family: str, coins: bool, index: pd.DatetimeIndex) -> str:
    """What the map says of one number on one ground, apart from its tries."""
    name = next((name for name, one in INPUTS.items() if one.family == family), None)
    if name is None:
        return ""
    if INPUTS[name].coins_only and not coins:
        return "only for coins"
    try:
        return years_words(family, index)
    except LocalDataError:
        return f"no data yet: {family}"


def switches(coins: bool) -> Iterator[tuple[str, str, str, str]]:
    """Each switch that can be used: its name, its words, its family and the reason for it."""
    for name in usable(coins)[0]:
        one = INPUTS[name]
        for end in ("high", "low"):
            yield f"{name} {end}", getattr(one, end), one.family, one.why
    why = "Pensions, wages and funds buy and sell at the turn of the month."
    yield MONTH_END, MONTH_WORDS, MONTH_FAMILY, why
