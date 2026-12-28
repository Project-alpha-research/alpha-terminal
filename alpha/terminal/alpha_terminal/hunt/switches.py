"""The four switches of the hunt: days on which money may go in, by the mood of the whole market.

Many effects are said to pay only in fear or only in a rise. With a switch an idea is read on those
days alone, and it is an idea of its own and one more try. The fear is the VIX as it was known on
each day (`context.known_on`); the rise is the group's own index, made from the markets that are
read and no others. A day on which a switch is not known is a day off.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.context import known_on
from alpha_terminal.local_data import LocalDataError

ALWAYS = "always"
_VIX = "VIXCLS"
_YEAR, _HALF_YEAR, _LONG = 252, 126, 200
SWITCHES = {
    "fear high": "when the VIX is high",
    "fear low": "when the VIX is low",
    "group rising": "when the group rises",
    "group falling": "when the group falls",
}


def _fear(index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """The VIX as known at each close, and its median of the past 252 days that have one."""
    seconds = (index - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    known = known_on(pd.DataFrame({"ts": seconds}), [_VIX])[_VIX]
    vix = pd.Series(known.to_numpy(dtype=float), index=index).dropna()
    usual = vix.rolling(_YEAR, min_periods=_HALF_YEAR).median()
    return vix.reindex(index), usual.reindex(index)


def _group(close: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The index of equal parts of all markets, and its mean of 200 days."""
    index = (1 + close.pct_change(fill_method=None).mean(axis=1).fillna(0.0)).cumprod()
    return index, index.rolling(_LONG).mean()


def on_days(switch: str, close: pd.DataFrame) -> pd.Series:
    """True on each day on which the switch is on, from what was known at that day's close."""
    if switch not in SWITCHES:
        raise ValueError(f"No switch {switch}.")
    now, usual = _fear(close.index) if switch.startswith("fear") else _group(close)
    return now > usual if switch in ("fear high", "group rising") else now < usual


def usable() -> tuple[list[str], str]:
    """The switches whose data is on this computer, and a sentence on those left out."""
    days = pd.date_range("2024-01-01", periods=2, freq="D")
    try:
        _fear(days)
    except LocalDataError as error:
        left = [name for name in SWITCHES if not name.startswith("fear")]
        return left, f"Left out: the two switches on the VIX. {error}"
    return list(SWITCHES), ""
