"""The same rule started on other days: some months later, and one to twenty bars later.

Why it is built this way: a later start covers a shorter period, and a shorter period alone changes
a result. So each late start stands beside the original over exactly the same days. Many rules act
every n bars counted from the first bar; leaving out the first few bars moves the day they act and
nothing else, so twenty-one such starts show what that one day was worth. The reruns are inner work
on the stored bars and each start is reported, also one that is left out.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha_terminal.engine.recorded import Recorded, RecordedError, rerun
from alpha_terminal.luck.figures import on_run_bars, stored_returns, year_figures
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.text import cut, day, table

MONTHS = (3, 6, 12)
START_DAYS = 21  # the first bar of the run and the twenty after it: about a month of stock days
MIN_BARS = 60
SAME_PCT = 0.01  # starts this close, in percentage points a year, are the same to the eye
_COLD = "The script starts cold: a slow average has no value in its first bars."
_NOT_MOVED = (
    "The start day does not move this rule. A rule tied to the calendar (such as the last day of "
    "a month) has its day as a setting; use all_versions for that."
)


@dataclass
class _Skipped:
    """The starts without figures: a name for a late start, a count for the start days."""

    reasons: dict[str, list[str]] = field(default_factory=dict)
    days: dict[str, int] = field(default_factory=dict)
    error: str = ""

    def add(self, reason: str, name: str = "") -> None:
        if name:
            self.reasons.setdefault(reason, []).append(name)
        else:
            self.reasons.setdefault(reason, [])
            self.days[reason] = self.days.get(reason, 0) + 1

    def lines(self) -> list[str]:
        found = []
        for reason, names in self.reasons.items():
            days = self.days.get(reason, 0)
            told = [*names, *([f"{days} of the {START_DAYS} start days"] if days else [])]
            found.append(f"{reason}: {', '.join(told)}.")
        return found + ([f"The first error: {self.error}"] if self.error else [])


_FEW = f"Left out, fewer than {MIN_BARS} bars"
_LATE = "Did not fit in the time"
_BROKEN = "Ended with an error"


def _started_at(
    rec: Recorded, bar: int, left: Callable[[], float], skipped: _Skipped, name: str = ""
) -> np.ndarray | None:
    """The returns, on the bars of the run, of the script started on bar `bar`."""
    if len(rec.bars) - bar < MIN_BARS:
        skipped.add(_FEW, name)
        return None
    seconds = left()
    if seconds < 0:
        skipped.add(_LATE, name)
        return None
    try:
        # A script that prints would bury the one text of this call under some 24 copies. The limit
        # is at least 1 s, because the engine reads 0 as no limit of ours.
        with contextlib.redirect_stdout(io.StringIO()):
            bars = rec.bars.iloc[bar:].reset_index(drop=True)
            got = rerun(rec, bars=bars, seconds=max(seconds, 1.0))
    except RecordedError as error:
        if left() < 0:
            skipped.add(_LATE, name)
            return None
        skipped.error = skipped.error or cut(error, 160)
        skipped.add(_BROKEN, name)
        return None
    return on_run_bars(rec.bars["ts"].to_numpy(dtype="int64"), got.ts[1:], got.returns)


def _late_starts(rec: Recorded, left: Callable[[], float], skipped: _Skipped) -> list[dict]:
    """Each late start beside the original, both from the close of the late start's first bar."""
    stamps = rec.bars["ts"].to_numpy(dtype="int64")
    original = stored_returns(rec)
    rows = []
    for months in MONTHS:
        wanted = pd.Timestamp(stamps[0], unit="s") + pd.DateOffset(months=months)
        bar = int(np.searchsorted(stamps, wanted.timestamp()))
        moved = _started_at(rec, bar, left, skipped, f"{months} months later")
        if moved is None:
            continue
        pct, sharpe = year_figures(moved[bar + 1 :], rec.per_year)
        original_pct, original_sharpe = year_figures(original[bar + 1 :], rec.per_year)
        rows.append(
            {
                "months": months,
                "first_day": day(int(stamps[bar])),
                "pct": pct,
                "sharpe": sharpe,
                "original_pct": original_pct,
                "original_sharpe": original_sharpe,
            }
        )
    return rows


def _start_days(rec: Recorded, left: Callable[[], float], skipped: _Skipped) -> dict:
    """The return a year of the script started on each of the first bars, over the same days."""
    found = {}
    for bar in range(START_DAYS):
        moved = _started_at(rec, bar, left, skipped)
        if moved is not None:
            # From the close of one bar that is later than every start.
            found[bar] = year_figures(moved[START_DAYS + 1 :], rec.per_year)[0]
    if not found:
        return {}
    pcts = np.array(list(found.values()))
    return {
        "each": found,
        "own": found.get(0),
        "low": float(pcts.min()),
        "middle": float(np.median(pcts)),
        "high": float(pcts.max()),
        "gained": int((pcts > 0).sum()),
        "count": len(pcts),
        "from": day(int(rec.bars["ts"].iloc[START_DAYS])),
    }


def _sharpe(value: float | None) -> str:
    return NOT_DEFINED if value is None else f"{value:.2f}"


def _late_lines(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    shown = [["Started later", "First day", "Return a year", "Sharpe", "This run, same days", ""]]
    shown += [
        [
            f"{row['months']} months",
            row["first_day"],
            f"{row['pct']:+.1f}%",
            _sharpe(row["sharpe"]),
            f"{row['original_pct']:+.1f}%",
            f"Sharpe {_sharpe(row['original_sharpe'])}",
        ]
        for row in rows
    ]
    return [table(shown), _COLD]


def _day_lines(found: dict) -> list[str]:
    if not found:
        return []
    own = NOT_DEFINED if found["own"] is None else f"{found['own']:+.2f}%"
    lines = [
        f"Started 0 to {START_DAYS - 1} bars later, all measured from {found['from']}: return a "
        f"year of this run's own start {own}; lowest {found['low']:+.2f}%, middle "
        f"{found['middle']:+.2f}%, highest {found['high']:+.2f}%; {found['gained']} of "
        f"{found['count']} gained."
    ]
    if found["count"] == START_DAYS and found["high"] - found["low"] <= SAME_PCT:
        lines.append(_NOT_MOVED)
    return lines


def starts(rec: Recorded, left: Callable[[], float]) -> tuple[list[str], dict]:
    """The lines and the figures of the run started on other days, within the seconds `left`."""
    skipped = _Skipped()
    rows = _late_starts(rec, left, skipped)
    days = _start_days(rec, left, skipped)
    lines = [*_late_lines(rows), *_day_lines(days), *skipped.lines()]
    return lines, {"late_starts": rows, "start_days": days}
