"""Put outside data on bars, each value only from the moment it could be known.

Why it is built this way: one backward join on the time a value became usable serves every source,
so no caller writes its own join and reads a corrected number too early. A bar's own moment is its
end: a value that came during the bar is known at its close, and a trade on it is a trade at the
next open. A value that is too old is empty and never carried on.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median_low

import pandas as pd

from alpha_terminal.bar_ends import bar_ends
from alpha_terminal.context import sources
from alpha_terminal.local_data import LocalDataError

DAY_SECONDS = 86_400


def known_names() -> list[str]:
    return sources.names()


def _age(days: pd.Series, came: pd.Series, period: pd.Series) -> str:
    """Of which day the numbers are, and where they end.

    `days` holds the whole days from the day a number speaks of to its bar, `came` the moment the
    number became usable and `period` its day; all three are empty on a bar without a number.
    A number of the bar's own day, such as funding, is 0 days old, or less at the end of a day.
    """
    have = days.notna().to_numpy()
    last = have.nonzero()[0][-1]
    usual = int(median_low(days[have]))
    text = ""
    if usual > 0:
        unit = "day" if usual == 1 else "days"
        text = f" The number on a bar is usually of {usual} {unit} earlier."
    # A corrected number is a new one, so the moment is compared and not the day it speaks of.
    again = int((came == came[last]).sum()) - 1
    without = len(have) - 1 - last
    ends = []
    if again:
        ends.append("1 later bar repeats it" if again == 1 else f"{again} later bars repeat it")
    if without:
        bars = "bar has" if without == 1 else f"{without} bars have"
        ends.append(f"the last {bars} none")
    parts = f"; {' and '.join(ends)}" if ends else ""
    return f"{text} The newest number is of {period[last]:%Y-%m-%d}{parts}."


def known_on(df: pd.DataFrame, names: Sequence[str], symbol: str | None = None) -> pd.DataFrame:
    """`df` with one more column for each name: the newest value known at each bar's close.

    `df` needs `ts` in seconds, rising, as `load_bars`, `load_long` and a script's `df` have it.
    `symbol` is the coin or stock for `funding`, `open_interest` and `short_volume`.
    A name is a code, in any capitals, or the words of a series ("VIX"); one name can be plain text.
    `attrs["known"]` holds one text for each name: what it is, on which bars, and how old.
    """
    if isinstance(df, str):
        raise LocalDataError(
            'known_on needs the bars, not a name: known_on(load_bars("SPY"), ["VIXCLS"]).'
        )
    out = df.copy()
    # One bar alone is read as a day.
    ends = pd.to_datetime(bar_ends(df["ts"], lone=DAY_SECONDS), unit="s").dt.as_unit("us")
    told = []
    for name in dict.fromkeys([names] if isinstance(names, str) else names):
        series = sources.read_series(name, symbol)
        left = pd.DataFrame({"end": ends})
        joined = pd.merge_asof(left, series.rows, left_on="end", right_on="usable")
        value, age = joined["value"], None
        if series.stale_days is not None:
            # From the start of the bar, so a daily bar and the value of that day are 0 days apart.
            starts = pd.to_datetime(df["ts"], unit="s").reset_index(drop=True)
            age = starts - joined["period"]
            value = value.where(age <= pd.Timedelta(days=series.stale_days))
        out[name] = value.to_numpy()
        have = value.notna()
        if have.any():
            days = pd.to_datetime(df["ts"], unit="s").to_numpy()[have.to_numpy()]
            first, last = (f"{pd.Timestamp(day):%Y-%m-%d}" for day in (days[0], days[-1]))
            text = f"{name}: {series.words}; on {have.sum()} of {len(df)} bars, {first} to {last}."
            if age is not None:
                kept = joined[["usable", "period"]].where(have)
                text += _age(age.dt.days.where(have), kept["usable"], kept["period"])
            told.append(text)
        else:
            told.append(f"{name}: {series.words}; no value on these bars.")
    out.attrs = {**df.attrs, "known": told}
    return out
