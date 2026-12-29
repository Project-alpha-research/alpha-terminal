"""How many separate episodes a calendar idea rests on, from which day to which, in how many years.

Why it is built this way: a calendar idea can hold thousands of days and still be about thirty
events, and only the events count when one asks whether it was luck. The number is read from the
result that was just made, never worked out a second time: the separate matches of Setup Lab (the
runs of days without a break, for a rule whose days lie close together), or the trades of a script
from the file that its ledger row names. So it can never differ from the figures above it, and no
row is written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from alpha_terminal.engine import run_store
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.ideas.library import Run
from alpha_terminal.setup_lab.controls import TRADES, run_starts
from alpha_terminal.text import day

FAMILY = "calendar"


def _sentence(count: int, first: float, last: float, years: str = "") -> str:
    word = "episode" if count == 1 else "episodes"
    return f"{count} separate {word}, from {day(first)} to {day(last)}{years}."


def _years(days: Sequence[float]) -> str:
    """Matches come in clusters, so many of them in few years are fewer events than they look."""
    years = len({day(ts)[:4] for ts in days})
    return f", in {years} different years" if years > 1 else ", in one year"


def of_setup(run: Run, results: Sequence[tuple[str, pd.DataFrame, Mapping]]) -> list[str]:
    """One line for each run of a calendar setup: its separate matches, or its runs of days.

    `results` holds the name of each run, its bars and the data that `setup_lab` gave for them. A
    run without a match has no episode to date.
    """
    if run.family != FAMILY:
        return []
    lines = []
    for name, df, data in results:
        bars = data["match_bars"]
        if data["counted"] == TRADES:
            bars = run_starts(bars)
        days = df["ts"].to_numpy()[bars]
        if len(days):
            said = _sentence(len(days), days[0], days[-1], _years(days))
            lines.append(said if len(results) == 1 else f"{name}: {said}")
    return lines


def of_script(run: Run, run_ids: Sequence[int]) -> list[str]:
    """One line for each recorded run of a calendar script: the trades it made.

    A run that was not recorded, or whose file is gone, has no line; the figures stay.
    """
    wanted = {n for n in run_ids if n}
    if run.family != FAMILY or not wanted:
        return []
    try:
        rows = [row for row in read_rows() if row.get("run_index") in wanted]
    except LedgerError:
        return []
    lines = []
    for row in rows:
        try:
            trades = run_store.load_result(row.get("result_sha256") or "")["trades"]
        except run_store.RunStoreError:
            continue
        if trades:
            first, last = min(t["entry_ts"] for t in trades), max(t["exit_ts"] for t in trades)
            said = _sentence(len(trades), first, last)
            lines.append(said if len(rows) == 1 else f"{row['symbol']}: {said}")
    return lines
