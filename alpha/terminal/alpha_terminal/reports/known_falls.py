"""Known market falls behind the pictures of a run, and a small table of what it did in them.

Why it is built this way: a loss reads differently when the whole market fell. The windows and the
figures come from the one table in `engine/crises.py`, which `how_bad` prints too, so a picture and
a text cannot disagree. The dates have hindsight, and the table says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from alpha_terminal.engine.crises import Replay, replay
from alpha_terminal.engine.recorded import Recorded
from alpha_terminal.notebook import Line
from alpha_terminal.reports.svg import GREY, Axes, span, svg_text, titled
from alpha_terminal.text import table

if TYPE_CHECKING:  # `result_charts` shades its pictures with this module
    from alpha_terminal.reports.result_charts import Drawn

ROW = 14  # px between two names
CHAR = 3.4  # px, half the width of a letter


def falls_inside(rec: Recorded) -> list[Replay]:
    """The known market falls with bars of this run, and what the run did in them."""
    ts = rec.bars["ts"].to_numpy(dtype="int64")
    return [
        fall
        for fall in replay(rec)
        if ((ts >= fall.window.opens) & (ts < fall.window.closes)).any()
    ]


def _full_name(fall: Replay) -> str:
    return f"{fall.window.name} ({fall.part})" if fall.part else fall.window.name


def shades(
    falls: Sequence[Replay], ts: np.ndarray, axes: Axes, *, under: bool = False
) -> list[str]:
    """Each fall as a grey span with its name, at the top or at the bottom of the picture.

    `ts` are the times of the market's bars.
    """
    parts = []
    for number, fall in enumerate(falls):
        # From the last bar of the first day to the last bar of the last day, at any bar size.
        opens, closes = np.searchsorted(ts, [fall.window.opens, fall.window.closes]) - 1
        first = max(int(ts[max(opens, 0)]), axes.start)
        last = min(int(ts[closes]), axes.end)
        if last < first:
            continue
        words = f"{fall.window.name}, in part" if fall.part else fall.window.name
        room = CHAR * len(words)
        middle = (axes.x(first) + axes.x(last)) / 2
        x = round(min(max(middle, axes.left + room), axes.right - room), 1)
        # Falls can stand close together, so their names take turns on three lines.
        down = ROW * (number % 3)
        y = axes.bottom - 6 - down if under else axes.top + 12 + down
        name = svg_text(x, y, words, f'text-anchor="middle" fill="{GREY}"')
        parts.append(titled("fall", _full_name(fall), [span(axes, first, last, GREY), name]))
    return parts


def _pct(value: float) -> str:
    return f"{value:z.1%}"


def fall_lines(run: Drawn) -> list[Line]:
    """The small table of the known falls inside the run's dates."""
    if not run.known_falls:
        return [Line("No known market fall lies in this run's dates.")]
    rows = [["Known market fall", f"Run {run.rec.run}", "Holding", "Bars in a trade"]]
    for fall in run.known_falls:
        cells = [fall.why_not, "", ""]
        if not fall.why_not:
            cells = [_pct(fall.strategy), _pct(fall.market), f"{fall.held:.0%}"]
        rows.append([_full_name(fall), *cells])
    said = "The dates are known only afterwards."
    if "dividend" in run.rec.bars:
        said += " Holding is the price alone here, without dividends."
    return [Line(table(rows), mono=True), Line(said)]
