"""Put outside data on bars, each value only from the moment it could be known.

Why it is built this way: one backward join on the time a value became usable serves every source,
so no caller writes its own join and reads a corrected number too early. A bar's own moment is its
end: a value that came during the bar is known at its close, and a trade on it is a trade at the
next open. A value that is too old is empty and never carried on.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from alpha_terminal.context import sources

DAY_SECONDS = 86_400


def known_names() -> list[str]:
    return sources.names()


def _bar_ends(df: pd.DataFrame) -> pd.Series:
    """The moment each bar closes, from its start and the usual distance between bars."""
    step = df["ts"].diff().median()
    seconds = DAY_SECONDS if pd.isna(step) else int(step)
    return pd.to_datetime(df["ts"] + seconds, unit="s").dt.as_unit("us")


def known_on(df: pd.DataFrame, names: Sequence[str], symbol: str | None = None) -> pd.DataFrame:
    """`df` with one more column for each name: the newest value known at each bar's close.

    `df` needs `ts` in seconds, rising, as `load_bars`, `load_long` and a script's `df` have it.
    `symbol` is the coin or stock for `funding`, `open_interest` and `short_volume`.
    `attrs["known"]` holds one sentence for each name.
    """
    out = df.copy()
    ends = _bar_ends(df)
    told = []
    for name in dict.fromkeys(names):
        series = sources.read_series(name, symbol)
        left = pd.DataFrame({"end": ends})
        joined = pd.merge_asof(left, series.rows, left_on="end", right_on="usable")
        value = joined["value"]
        if series.stale_days is not None:
            # From the start of the bar, so a daily bar and the value of that day are 0 days apart.
            starts = pd.to_datetime(df["ts"], unit="s").reset_index(drop=True)
            value = value.where(starts - joined["period"] <= pd.Timedelta(days=series.stale_days))
        out[name] = value.to_numpy()
        have = value.notna()
        if have.any():
            days = pd.to_datetime(df["ts"], unit="s").to_numpy()[have.to_numpy()]
            first, last = (f"{pd.Timestamp(day):%Y-%m-%d}" for day in (days[0], days[-1]))
            told.append(
                f"{name}: {series.words}; on {have.sum()} of {len(df)} bars, {first} to {last}."
            )
        else:
            told.append(f"{name}: {series.words}; no value on these bars.")
    out.attrs = {**df.attrs, "known": told}
    return out
