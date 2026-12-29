"""Shapes: has price looked like this before, and which markets look unlike their own past.

`mine_shapes` sorts the stretches of a whole class of markets into groups of the same shape,
and `find_shape` looks for one stretch of a chart in the whole library.
"""

from __future__ import annotations

from alpha_terminal.shapes.find_shape import find_shape
from alpha_terminal.shapes.lookalike import lookalike
from alpha_terminal.shapes.mine_shapes import mine_shapes
from alpha_terminal.shapes.unusual import unusual_now, unusual_tables

__all__ = ["find_shape", "lookalike", "mine_shapes", "unusual_now", "unusual_tables"]
