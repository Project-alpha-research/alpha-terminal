"""The four switches of the hunt: days on which money may go in, by the mood of the whole market.

Many effects are said to pay only in fear or only in a rise. With a switch an idea is read on those
days alone, and it is an idea of its own and one more try. The fear is the VIX as it was known on
each day (`context.known_on`); the rise is the group's own index, made from the markets that are
read and no others. A day on which a switch is not known is a day off.
"""

from __future__ import annotations

import pandas as pd

from alpha_terminal.hunt import outside
from alpha_terminal.local_data import LocalDataError

ALWAYS = "always"
_VIX = "VIXCLS"
_LONG = 200
SWITCHES = {
    "fear high": "when the VIX is high",
    "fear low": "when the VIX is low",
    "group rising": "when the group rises",
    "group falling": "when the group falls",
}


def _fear(index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """The VIX as known at each close, and its median of the past 252 days that have one."""
    return outside.with_median(outside.known(_VIX, index))


def _group(close: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The index of equal parts of all markets, and its mean of 200 days."""
    index = (1 + close.pct_change(fill_method=None).mean(axis=1).fillna(0.0)).cumprod()
    return index, index.rolling(_LONG).mean()


def on_days(switch: str, close: pd.DataFrame) -> pd.Series:
    """True on each day on which the switch is on, from what was known at that day's close."""
    if outside.knows(switch):
        return outside.on_days(switch, close.index)
    if switch not in SWITCHES:
        raise ValueError(f"No switch {switch}.")
    now, usual = _fear(close.index) if switch.startswith("fear") else _group(close)
    return now > usual if switch in ("fear high", "group rising") else now < usual


def years_words(switch: str, index: pd.DatetimeIndex) -> str:
    """A sentence when the VIX has few days before or after the cut."""
    return outside.few_days(*_fear(index)) if switch.startswith("fear") else ""


def usable() -> tuple[list[str], str]:
    """The switches whose data is on this computer, and a sentence on those left out."""
    days = pd.date_range("2024-01-01", periods=2, freq="D")
    try:
        _fear(days)
    except LocalDataError as error:
        left = [name for name in SWITCHES if not name.startswith("fear")]
        return left, f"Left out: the two switches on the VIX. {error}"
    return list(SWITCHES), ""
