"""How much a result depends on its start, on the years it covers and on one part of it.

Prompts that lead here: "How much of run 12 depends on when I started?" and "Does run 12 hang on
one lucky trade or one good year?"

    from alpha_terminal.luck import luck_check
    print(luck_check(12))

Why it is built this way: the same rule can look good or poor by the day it happened to start, and
nobody plans that day. So the stored run is started on other days (`starts`) and cut into periods
of 1, 3 and 5 years (`windows`), always beside the original over the same days. Then one year, one
trade or one market at a time is left out (`without`). No start is picked, so the call adds no try;
it writes one ledger row. All parts share one time budget, because `run_python` stops after 120 s
and then returns nothing at all.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from alpha_terminal.engine.recorded import SURVIVORS, RecordedError, load_run, record_look
from alpha_terminal.luck.starts import starts
from alpha_terminal.luck.windows import windows
from alpha_terminal.luck.without import without
from alpha_terminal.text import Reading

__all__ = ["luck_check"]

MAX_CHARS = 2950
FEW_YEARS = 6  # printed when the text with every year would be too long


def luck_check(
    run: int, *, seconds: float = 100, clock: Callable[[], float] = time.monotonic
) -> Reading:
    """Read how the recorded test `run` depends on its start and its period.

    `seconds` and `clock` are for tests; the assistant leaves them out.
    """
    began = clock()
    try:
        rec = load_run(run)
    except RecordedError as error:
        return Reading(str(error), {})

    def left() -> float:
        return seconds - (clock() - began)

    start_lines, start_data = starts(rec, left)
    window_lines, window_data = windows(rec)
    left_out = without(rec, left)
    recorded = record_look(rec.row, "luck_check", {})

    def text(years: int | None) -> str:
        return "\n".join(
            [
                rec.headline(),
                *start_lines,
                *window_lines,
                "These starts are not tries, because no start is picked.",
                *left_out.lines(years),
                recorded,
                SURVIVORS,
            ]
        )

    full = text(None)
    return Reading(
        full if len(full) < MAX_CHARS else text(FEW_YEARS),
        {**start_data, "windows": window_data, "without": left_out.data},
    )
