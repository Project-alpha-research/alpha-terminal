"""The result cut into every period of 1, 3 and 5 years that starts with a month.

Why it is built this way: one figure over all years hides what a person who had started in a poor
month went through. The windows are cut from the stored returns, so nothing runs again, and a
window that is not complete does not count. They overlap: the text says how many of them are
separate, because three hundred overlapping windows are not three hundred proofs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.engine.recorded import Recorded
from alpha_terminal.luck.figures import a_year, growth, stored_returns
from alpha_terminal.text import table

LENGTHS = (1, 3, 5)  # years


def _length(years: int) -> str:
    return "1 year" if years == 1 else f"{years} years"


def _ends(days: pd.DatetimeIndex, from_: np.ndarray, years: int) -> np.ndarray:
    """The first bar on or after the same day `years` later; the number of bars when none is."""
    return days.searchsorted(days[from_] + pd.DateOffset(years=years))


def _cut(days: pd.DatetimeIndex, equity: np.ndarray, years: int) -> list[dict]:
    """Every complete window. One that starts after the account was gone has no return."""
    months = days.year * 12 + days.month
    first_bars = np.flatnonzero(np.r_[True, np.diff(months) != 0])
    return [
        {
            "from": f"{days[a]:%Y-%m-%d}",
            "to": f"{days[b]:%Y-%m-%d}",
            "pct": a_year(float(equity[b] / equity[a]), years),
        }
        for a, b in zip(first_bars, _ends(days, first_bars, years), strict=True)
        if b < len(days) and equity[a] > 0
    ]


def _summary(each: list[dict]) -> dict:
    if not each:
        return {"each": []}
    pcts = [window["pct"] for window in each]
    worst = each[int(np.argmin(pcts))]
    return {
        "each": each,
        "low": worst["pct"],
        "low_from": worst["from"],
        "low_to": worst["to"],
        "middle": float(np.median(pcts)),
        "high": max(pcts),
        "gained": sum(pct > 0 for pct in pcts),
    }


def _whole_years(days: pd.DatetimeIndex) -> int:
    years = 0
    while days[0] + pd.DateOffset(years=years + 1) <= days[-1]:
        years += 1
    return years


def _lines(found: dict[int, dict], whole: int) -> list[str]:
    shown = {years: part for years, part in found.items() if part["each"]}
    missing = [str(years) for years in found if years not in shown]
    lines = []
    if shown:
        rows = [["Windows of", "Count", "Gained", "Middle", "Best", "Worst, a year"]]
        rows += [
            [
                _length(years),
                str(len(part["each"])),
                str(part["gained"]),
                f"{part['middle']:+.1f}%",
                f"{part['high']:+.1f}%",
                f"{part['low']:+.1f}%, {part['low_from']} to {part['low_to']}",
            ]
            for years, part in shown.items()
        ]
        apart = ", ".join(
            f"{whole // years} separate window{'' if whole // years == 1 else 's'} of "
            f"{_length(years)}"
            for years in shown
        )
        lines += [
            "One window starts with each month:",
            table(rows),
            f"Overlapping windows are not separate proof: these bars hold only {apart}.",
        ]
    if missing:
        named = " or ".join(filter(None, [", ".join(missing[:-1]), missing[-1]]))
        lines.append(f"No complete window of {named} year{'' if named == '1' else 's'}.")
    return lines


def windows(rec: Recorded) -> tuple[list[str], dict]:
    """The lines and the figures of the windows, from the stored returns alone."""
    days = pd.to_datetime(pd.Index(rec.bars["ts"]), unit="s")
    equity = growth(stored_returns(rec))
    found = {years: _summary(_cut(days, equity, years)) for years in LENGTHS}
    return _lines(found, _whole_years(days)), found
