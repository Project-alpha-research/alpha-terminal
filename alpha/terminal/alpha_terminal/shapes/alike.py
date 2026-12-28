"""How alike two stretches of price are, and which earlier stretches a lookalike reading counts.

Why it is built this way: neighbouring stretches share most of their bars, so only one of a group
may count. Taking the best of the group looks ahead: a rising stretch stays the best only when the
bars after it did not make a better one, so what followed it reads too low. On 6,000 random walks of
700 bars that tilt was 0.6% to 0.8% against the shape. The carried `find_lookalikes` picks that way,
so it is not used here. A stretch counts on the first day its likeness reaches a level, and a later
one only when it shares no bar with it: like the rule of Setup Lab, it reads no later bar.

The level is set in one of two ways. A fixed one, for the very alike stretches, reads nothing of the
history. For the closest it comes from the whole history, and what is left of the tilt there is
under 0.1%: it is the lowest that still gives the number of stretches asked for. That can be so low
that a shape which came back counts days before it is complete, so the fixed level is read too. With
the level set by the weakest stretch instead, that stretch is again the best of its group and a part
of the tilt comes back.

The likeness is the carried rescaling of each stretch to mean 0 and spread 1.
"""

from __future__ import annotations

import numpy as np

from alpha_patterns.lookalike import _constant, _znorm_rows


def likeness(close: np.ndarray, window: int) -> np.ndarray:
    """The correlation of the last `window` closes with every stretch that ends before they start.

    Item i is the stretch that starts at bar i; a flat stretch has no shape and gives NaN.
    """
    rows = _znorm_rows(close, window)
    alike = rows[: len(close) - 2 * window + 1] @ rows[-1] / window
    alike[_constant(close, window)[: len(alike)]] = np.nan
    return alike


def first_days(alike: np.ndarray, level: float, apart: int) -> list[int]:
    """The first stretch at `level` or more, then the next one that starts `apart` bars on."""
    chosen: list[int] = []
    for at in np.flatnonzero(alike >= level).tolist():
        if not chosen or at - chosen[-1] >= apart:
            chosen.append(at)
    return chosen


def closest(alike: np.ndarray, count: int, apart: int) -> tuple[list[int], float | None]:
    """At most `count` separate stretches, oldest first, and the level each of them reached.

    A likeness of 0 or less is a stretch that did not move the same way at all, so it is never one
    of the closest, however few there are.
    """
    chosen: list[int] = []
    reached = None
    for level in np.sort(alike[alike > 0])[::-1].tolist():
        found = first_days(alike, level, apart)
        if len(found) > count:
            break
        chosen, reached = found, level
    return chosen, reached
