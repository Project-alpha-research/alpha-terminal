"""The days and the years of an answer, compared with the bars of its runs.

Why it is built this way: a run says nothing about the time after its last bar, so its period is the
first to the last bar. The day it was recorded is years later in many answers. It is a known day,
and its year is right only where the words tell when the test was made.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Mapping, Sequence

from alpha_terminal.text import day

DAY = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_MONTHS = "|".join(filter(None, [*calendar.month_name, *calendar.month_abbr]))
# "In December 2026", "on December 1, 2026" and "tested in 2026".
_MADE_IN = re.compile(
    rf"\b(?:(?:{_MONTHS})\.?(?:\s+\d{{1,2}},)?|(?:recorded|tested|made)\s+in)\s+$", re.IGNORECASE
)


def _bar_days(row: Mapping) -> set[str]:
    return {day(row.get("bars_from")), day(row.get("bars_to"))} - {""}


def _recorded(row: Mapping) -> str:
    return str(row.get("recorded_at") or "")[:10]


def day_notes(text: str, rows: Sequence[Mapping]) -> tuple[int, list[str]]:
    """How many days were compared, and the notes on the days and years that do not fit. Rows
    without bars have no period, so no year is judged."""
    bars = set().union(*(_bar_days(row) for row in rows))
    splits = {str((row.get("readings") or {}).get("alphaSplitDate") or "") for row in rows}
    known = bars | splits | {_recorded(row) for row in rows}
    first, last = min(bars, default=""), max(bars, default="")
    days, notes = dict.fromkeys(DAY.findall(text)), []
    for found in days:
        if found not in known:
            where = "inside" if first <= found <= last else "outside"
            period = f" ({where} their period)" if bars else ""
            notes.append(f"{found}: not a day on record for these runs{period}.")
    plain, recorded = DAY.sub(" ", text), {_recorded(row)[:4] for row in rows}
    for match in _YEAR.finditer(plain) if bars else ():
        year = match.group()
        made = year in recorded and _MADE_IN.search(plain[: match.start()])
        if not first[:4] <= year <= last[:4] and not made:
            notes.append(f"{year}: outside the period of these runs ({first} to {last}).")
    return len(days), list(dict.fromkeys(notes))
