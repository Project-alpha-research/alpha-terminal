"""What was known inside a New York trading day, at the close of each bar.

Why it is built this way: every value stands on the bar at whose close it is known, so a rule that
reads bar t and trades at the next open cannot see ahead. The opening range is empty until the bar
that completes it. The hours come from `hours.py`, so a day across a clock change and a day that
ends at 13:00 have the right bars. For Bitcoin the same hours mark the New York part of its day.
"""

from __future__ import annotations

from datetime import date, time

import numpy as np
import pandas as pd

from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.intraday.hours import NEW_YORK, OPEN, close_of, is_session
from alpha_terminal.intraday.load import MINUTES, IntradayError

COLUMNS = [
    "day", "minute", "regular", "last", "day_open", "day_high", "day_low", "range_high",
    "range_low", "vwap", "prior_close",
]  # fmt: skip


def _minutes(at: time) -> int:
    return at.hour * 60 + at.minute


def _ends(days: pd.Series) -> dict[date, int]:
    """For each day the minutes from the open to the session's end; 0 for no session."""
    begun = _minutes(OPEN)
    return {d: _minutes(close_of(d)) - begun if is_session(d) else 0 for d in days.unique()}


def sessions(bars: pd.DataFrame, timeframe: str = "30m", opening: int = 30) -> pd.DataFrame:
    """`bars` with one more column for each name in `COLUMNS`; empty outside the session.

    `day`: the New York day. `minute`: minutes from 09:30 to the start of the bar. `regular`: the
    whole bar lies inside the session. `last`: the bar ends at the session's end. `day_open`,
    `day_high`, `day_low`: so far, this bar included. `range_high`, `range_low`: the first
    `opening` minutes, from the bar that completes them on. `vwap`: the average price so far,
    weighted by volume. `prior_close`: the close of the last session before this one.
    """
    length = MINUTES.get(timeframe)
    if length is None:
        raise IntradayError(f"Bars can be {', '.join(MINUTES)} long, not {timeframe}.")
    if opening < length or opening % length:
        raise IntradayError(f"An opening range of {opening} minutes does not fit {timeframe} bars.")
    out = bars.reset_index(drop=True).copy()
    local = pd.to_datetime(out["ts"], unit="s", utc=True).dt.tz_convert(NEW_YORK)
    out["day"] = local.dt.date
    out["minute"] = local.dt.hour * 60 + local.dt.minute - _minutes(OPEN)
    ends = out["day"].map(_ends(out["day"])).astype(int)
    out["regular"] = out["minute"].ge(0) & (out["minute"] + length).le(ends)
    out["last"] = out["regular"] & (out["minute"] + length).eq(ends)
    inside = out[out["regular"]]
    by_day = inside.groupby("day", sort=False)
    known = pd.DataFrame(index=inside.index)
    known["day_open"] = by_day["open"].transform("first")
    known["day_high"], known["day_low"] = by_day["high"].cummax(), by_day["low"].cummin()
    done = inside["minute"] + length >= opening
    first = inside[inside["minute"] < opening].groupby("day", sort=False)
    known["range_high"] = inside["day"].map(first["high"].max()).where(done)
    known["range_low"] = inside["day"].map(first["low"].min()).where(done)
    money = (inside["high"] + inside["low"] + inside["close"]) / 3 * inside["volume"]
    traded = by_day["volume"].cumsum()
    known["vwap"] = money.groupby(inside["day"], sort=False).cumsum() / traded.where(traded > 0)
    closes = by_day["close"].last()
    known["prior_close"] = inside["day"].map(closes.shift(1))
    return out.join(known.astype("float64"))[[*bars.columns, *COLUMNS]]


def session_faults(marked: pd.DataFrame) -> list[str]:
    """The sentences on price jumps and gaps between the closes of the sessions, by the daily rule.

    Read from `sessions` and not from `day_table`: a session left out as incomplete still has bars,
    so it must not look like a hole.
    """
    closes = marked[marked["regular"]].groupby("day", sort=True)["close"].last()
    ts = pd.to_datetime(closes.index).as_unit("s").asi8
    return data_flags(pd.DataFrame({"ts": ts, "close": closes.to_numpy()}), ())[1]


def day_table(marked: pd.DataFrame, timeframe: str = "30m") -> pd.DataFrame:
    """One row for each whole session of `sessions`: its prices, first and last bar, and the night.

    A session without its first or its last bar is left out; `attrs["incomplete"]` counts them.
    With one-hour bars the first half hour of a session has no bar of its own, so `open` is the
    price at 10:00.
    """
    inside = marked[marked["regular"]]
    by_day = inside.groupby("day", sort=True)
    start = 30 if timeframe == "1h" else 0
    table = pd.DataFrame(
        {
            "ts": by_day["ts"].first(),
            "open": by_day["open"].first(),
            "high": by_day["high"].max(),
            "low": by_day["low"].min(),
            "close": by_day["close"].last(),
            "volume": by_day["volume"].sum(),
            "first_close": by_day["close"].first(),
            "last_open": by_day["open"].last(),
            "bars": by_day.size(),
        }
    )
    whole = by_day["minute"].first().eq(start) & by_day["last"].last()
    # The night before a session after a missing one would hold a whole day, so it stays empty.
    table["prior_close"] = table["close"].shift(1).where(whole.shift(1, fill_value=False))
    table = table[whole]
    table.attrs["incomplete"] = int((~whole).sum())
    return table.replace([np.inf, -np.inf], np.nan)
