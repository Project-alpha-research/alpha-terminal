"""How much a result depends on the day it started and on the years it covers.

A prompt that leads here: "How much of run 12 depends on when I started?"

    from alpha_terminal.luck import luck_check
    print(luck_check(12))

Why it is built this way: the same rule can look good or poor by the day it happened to start, and
nobody plans that day. So the stored run is started on other days (`starts`) and cut into periods
of 1, 3 and 5 years (`windows`), always beside the original over the same days. No start is picked,
so the call adds no try; it writes one ledger row. All parts share one time budget, because
`run_python` stops after 120 s and then returns nothing at all.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from alpha_terminal.engine.recorded import SURVIVORS, RecordedError, load_run, record_look
from alpha_terminal.luck.starts import starts
from alpha_terminal.luck.windows import windows
from alpha_terminal.text import Reading

__all__ = ["luck_check"]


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
    start_lines, start_data = starts(rec, lambda: seconds - (clock() - began))
    window_lines, window_data = windows(rec)
    lines = [
        rec.headline(),
        *start_lines,
        *window_lines,
        "These starts are not tries, because no start is picked.",
        record_look(rec.row, "luck_check", {}),
        SURVIVORS,
    ]
    return Reading("\n".join(lines), {**start_data, "windows": window_data})
