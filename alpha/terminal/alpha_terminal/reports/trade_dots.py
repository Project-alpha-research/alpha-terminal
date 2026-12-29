"""Each trade of a run as a dot: its worst point against its best point.

Why it is built this way: a stop and a target are chosen from how far trades went against and for
the owner, and a dot shows both at once. A ring stands on the largest loss and on the trade that
cost the account most, so neither is lost among hundreds. Each level that most trades kept to is the
value of a real trade, so that the sentence on it is true for any number of trades.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from alpha_terminal.anatomy import Excursion, kept_to, worst_first
from alpha_terminal.notebook import Line
from alpha_terminal.reports.result_charts import Drawn, axes_of, finish, plain_number
from alpha_terminal.reports.svg import (
    BLUE,
    DARK,
    RED,
    Axes,
    Note,
    round_ticks,
    svg_text,
    titled,
    value_marks,
)
from alpha_terminal.reports.trade_words import (
    Point,
    after,
    circle,
    count_words,
    counted,
    stroke,
    tone,
)
from alpha_terminal.text import day

MOST_DOTS = 400
OWN_TEST = (
    "Dots describe finished trades. A stop chosen from this picture is a new idea and needs its "
    "own test."
)


class _Scale:
    """The trades in R when each has a stop, else in percent of the entry price."""

    def __init__(self, found: Sequence[Excursion]) -> None:
        self.in_r = all(one.risk for one in found)
        self.unit = " R" if self.in_r else "%"
        size = [one.risk if self.in_r else 0.01 for one in found]
        self.worst = np.array([one.worst for one in found]) / size
        self.best = np.array([one.best for one in found]) / size
        self.result = np.array([one.pnl_pct / 100 for one in found]) / size

    def say(self, value: float) -> str:
        return f"{value:+z.2f}{self.unit}"

    def tick(self, value: float) -> str:
        return f"{plain_number(value)}{self.unit}"


def _ringed(run: Drawn) -> list[int]:
    """The largest loss and, when it is another, the trade that cost the account most."""
    worst = int(worst_first(run.excursions)[0])
    return [worst, *([run.account_cost.place] if run.account_cost else [])]


def _chosen(found: Sequence[Excursion], ringed: Sequence[int]) -> list[int]:
    """The trades to draw: all, or the largest results either way; those with a ring are in."""
    if len(found) <= MOST_DOTS:
        return list(range(len(found)))
    size = np.abs([one.pnl_pct for one in found])
    order = np.argsort(-size, kind="stable").tolist()
    room = [k for k in order if k not in ringed][: MOST_DOTS - len(ringed)]
    kept = {*ringed, *room}
    return [k for k in order if k in kept]


def dots_picture(run: Drawn, noted: bool) -> str:
    found, ringed = run.excursions, _ringed(run)
    scale, chosen = _Scale(found), _chosen(found, ringed)
    across = round_ticks(0.0, max(float(-scale.worst.min()), 0.1))
    ticks = round_ticks(0.0, max(float(scale.best.max()), 0.1))
    axes = axes_of(across, ticks, noted)

    def at(k: int) -> Point:
        return axes.x(-scale.worst[k]), axes.y(scale.best[k])

    body = value_marks(axes, ticks, scale.tick)
    for depth in across:
        x = round(axes.x(depth) + 8, 1)
        body.append(svg_text(x, axes.bottom + 18, scale.tick(-depth), 'text-anchor="end"'))
    for k in chosen:
        title = (
            f"In {day(found[k].entry_ts)}, out {day(found[k].exit_ts)}: worst "
            f"{scale.say(scale.worst[k])}, best {scale.say(scale.best[k])}, "
            f"result {scale.say(scale.result[k])}"
        )
        look = f'fill="{tone(found[k].pnl)}" fill-opacity="0.6"'
        body.append(titled("dot", title, [circle(at(k), 3.2, look)]))
    for k in ringed:
        x, y = at(k)
        left = x > (axes.left + axes.right) / 2
        look = 'text-anchor="end"' if left else ""
        body.append(circle((x, y), 6, f'class="ring" fill="none" stroke="{DARK}"'))
        label = round(x + (-9 if left else 9), 1)
        body.append(svg_text(label, y + 4, day(found[k].entry_ts), look))
    notes = None
    if noted:
        notes, lines = _dot_notes(run, scale, axes, at, chosen)
        body += lines
    return finish(run, "best point (up) against worst point (right)", body, notes)


def _dot_notes(
    run: Drawn,
    scale: _Scale,
    axes: Axes,
    at: Callable[[int], Point],
    chosen: Sequence[int],
) -> tuple[list[Note], list[str]]:
    """The notes, and a faint line at each of the two levels that most trades kept to."""
    found, cost = run.excursions, run.account_cost
    results = np.array([one.pnl for one in found])
    gained, lost = results > 0, results < 0
    notes, lines = [Note(count_words(counted(found), results))], []
    if lost.any():
        worst = int(worst_first(found)[0])
        size, when = scale.say(scale.result[worst]), day(found[worst].entry_ts)
        notes.append(Note(f"Largest loss: {size}, in on {when}.", at(worst)))
        if cost:
            notes.append(Note(cost.say(), at(cost.place)))
        height = kept_to(scale.best[lost], 0.9)
        y = axes.y(height)
        lines.append(stroke([(axes.left, y), (axes.right, y)], RED, 0.8))
        words = f"9 in 10 of the trades that lost never rose above {scale.say(height)}."
        notes.append(Note(words, (axes.right - 10, y)))
    else:
        notes.append(Note("No trade lost."))
    if gained.any():
        depth = -kept_to(-scale.worst[gained], 0.9)
        x = axes.x(-depth)
        lines.append(stroke([(x, axes.top), (x, axes.bottom)], BLUE, 0.8))
        words = f"9 in 10 of the trades that gained never fell below {scale.say(depth)}."
        notes.append(Note(words, (x, axes.top + 10)))
    else:
        notes.append(Note("No trade gained."))
    risen = scale.best > 0
    if not risen.any():
        return notes, lines
    # A trade can give back no more than it had: a loss below the entry was never a gain.
    back = np.where(risen, scale.best - np.maximum(scale.result, 0.0), -np.inf)
    given = int(np.argmax(back))
    words = (
        f"Gave back the most: {scale.say(scale.best[given])} at its best point, "
        f"{scale.say(scale.result[given])} at the end."
    )
    return [*notes, Note(words, at(given) if given in chosen else None)], lines


def dot_lines(run: Drawn) -> list[Line]:
    found = run.excursions
    unit = "In R, the money risked between the entry and the stop."
    bare = [one for one in found if not one.risk]
    if bare:
        have = f"{counted(bare)} {'has' if len(bare) == 1 else 'have'}"
        unit = f"In percent of the entry price, because {have} no usable stop on record."
    said = [f"{unit} Worst and best point are before costs, results are {after(run)}."]
    if len(found) > MOST_DOTS:
        said.append(
            f"Drawn are the {MOST_DOTS} trades with the largest results either way, of "
            f"{len(found):,}."
        )
        if run.account_cost:
            said.append("The trade that cost the account most is always among them.")
    return [Line(" ".join([*said, OWN_TEST]))]
