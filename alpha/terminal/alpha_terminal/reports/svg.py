"""The parts of a picture: one SVG text in an image block, and what a line picture needs.

Why it is built this way: the terminal's asset route refuses SVG and neither matplotlib nor Pillow
is installed, so a picture is SVG text inside the page itself. The candle charts of a setup and the
pictures of a run share this one copy of the block and of the escaping, and the line of a report
page is thinned by the same rule. It draws and does not calculate: the values come in finished, and
only their place on the picture is worked out here.
"""

from __future__ import annotations

import base64
import math
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape

import numpy as np

from alpha_terminal.text import day

MAX_POINTS = 400  # of one line; more cannot be seen at this width and only makes the page slow
WIDTH, HEIGHT, FONT = 720, 280, 12  # a line picture
DARK, FAINT = "#111827", "#d1d5db"
BLUE, GREY, RED = "#2563eb", "#6b7280", "#b91c1c"
YEAR_ROOM = 44  # the width one year mark needs
NOTE_CHARS, NOTE_LINE, NOTE_GAP, NOTE_FOOT = 34, 15, 9, 4


def one_line(text: str) -> str:
    """A control character would make the SVG unreadable, so it becomes a space."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def svg_text(x: float, y: float, words: str, look: str = "") -> str:
    return f'<text x="{x}" y="{y}" {look}>{escape(words)}</text>'


def svg_document(width: int, height: int, font: int, body: Sequence[str], fill: str = "") -> str:
    """A whole SVG text on white; `fill` is the colour of a text that names none."""
    ink = f' fill="{fill}"' if fill else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="{font}"{ink}>'
        f'<rect width="{width}" height="{height}" fill="#fff"/>{"".join(body)}</svg>'
    )


def data_address(svg: str) -> str:
    """The picture as an address that holds it whole, for a page that loads nothing."""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def image_block(number: int, x: int, y: int, w: int, h: int, name: str, svg: str) -> dict:
    """The picture as block `number` of a Notebook page."""
    return {
        "id": f"b{number}",
        "type": "image",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "name": name,
        "src": data_address(svg),
    }


@dataclass(frozen=True)
class Axes:
    """The place of a time (epoch seconds) and a value on the picture."""

    start: float
    end: float
    low: float
    high: float
    left: float = 76
    right: float = 700
    top: float = 32
    bottom: float = 254

    def x(self, ts: float) -> float:
        return self.left + (self.right - self.left) * (ts - self.start) / (self.end - self.start)

    def y(self, value: float) -> float:
        share = (value - self.low) / (self.high - self.low)
        return self.bottom - (self.bottom - self.top) * share


def round_ticks(low: float, high: float) -> list[float]:
    """4 to 6 values at 1, 2, 2.5 or 5 times a power of ten, from at or below `low` to at or above
    `high`."""
    if high <= low:
        low = high - max(abs(high) * 0.01, 0.01)
    power = math.floor(math.log10((high - low) / 5))
    # Each step is at most twice the one before it, so the first with 6 or fewer has at least 4.
    for step in (lead * 10.0**p for p in (power, power + 1) for lead in (1, 2, 2.5, 5)):
        first, last = math.floor(low / step), math.ceil(high / step)
        if last - first < 6:
            break
    return [k * step for k in range(first, last + 1)]


def _year_marks(axes: Axes) -> list[str]:
    """A mark at each 1 January, or at every second, fifth or tenth when they stand too close."""
    first, last = (datetime.fromtimestamp(ts, UTC).year for ts in (axes.start, axes.end))
    look = 'text-anchor="middle"'
    room = (axes.right - axes.left) / YEAR_ROOM
    every = next((n for n in (1, 2, 5, 10) if (last - first) / n <= room), 20)
    marks = []
    for year in range(first + 1, last + 1):
        if year % every == 0:
            x = round(axes.x(datetime(year, 1, 1, tzinfo=UTC).timestamp()), 1)
            marks.append(f'<path d="M{x} {axes.top}V{axes.bottom}" stroke="{FAINT}"/>')
            marks.append(svg_text(x, axes.bottom + 18, str(year), look))
    if marks:
        return marks
    return [
        svg_text(axes.left, axes.bottom + 18, day(axes.start)),
        svg_text(axes.right, axes.bottom + 18, day(axes.end), 'text-anchor="end"'),
    ]


def value_marks(axes: Axes, ticks: Sequence[float], label: Callable[[float], str]) -> list[str]:
    drawn = []
    for tick in ticks:
        y = round(axes.y(tick), 1)
        drawn.append(f'<path d="M{axes.left} {y}H{axes.right}" stroke="{FAINT}"/>')
        drawn.append(svg_text(axes.left - 6, y + 4, label(tick), 'text-anchor="end"'))
    return drawn


def draw_axes(axes: Axes, ticks: Sequence[float], label: Callable[[float], str]) -> list[str]:
    return [*_year_marks(axes), *value_marks(axes, ticks, label)]


def titled(kind: str, title: str, parts: Sequence[str]) -> str:
    """A mark of one class; its title shows when the pointer stands on it."""
    return f'<g class="{kind}"><title>{escape(title)}</title>{"".join(parts)}</g>'


def span(axes: Axes, start: float, end: float, colour: str) -> str:
    """A shaded time from the top to the bottom of the picture, at least 1 px wide."""
    left, right = axes.x(start), axes.x(end)
    return (
        f'<rect x="{left:.1f}" y="{axes.top}" width="{max(right - left, 1):.1f}" '
        f'height="{axes.bottom - axes.top}" fill="{colour}" fill-opacity="0.18"/>'
    )


def thin(values: np.ndarray, most: int = MAX_POINTS) -> np.ndarray:
    """The places of at most `most` points: the first, the last, and the lowest and the highest of
    each of `most / 2 - 1` equal parts, so that no thinning hides the deepest point."""
    if len(values) <= most:
        return np.arange(len(values))
    kept = {0, len(values) - 1}
    for part in np.array_split(np.arange(len(values)), most // 2 - 1):
        kept |= {int(part[values[part].argmin()]), int(part[values[part].argmax()])}
    return np.array(sorted(kept))


def _places(axes: Axes, ts: np.ndarray, values: np.ndarray) -> str:
    return " ".join(f"{axes.x(ts[i]):.1f},{axes.y(values[i]):.1f}" for i in thin(values))


def line(axes: Axes, ts: np.ndarray, values: np.ndarray, colour: str) -> str:
    return (
        f'<polyline class="line" points="{_places(axes, ts, values)}" fill="none" '
        f'stroke="{colour}" stroke-width="1.5"/>'
    )


def area(axes: Axes, ts: np.ndarray, values: np.ndarray, colour: str) -> str:
    """The room between the line and 0, in a light tint of its colour."""
    zero = f"{axes.y(0):.1f}"
    return (
        f'<polygon points="{axes.x(ts[0]):.1f},{zero} {_places(axes, ts, values)} '
        f'{axes.x(ts[-1]):.1f},{zero}" fill="{colour}" fill-opacity="0.25"/>'
    )


@dataclass(frozen=True)
class Note:
    text: str
    at: tuple[float, float] | None = None  # the point on the picture it speaks of


def draw_notes(notes: Sequence[Note], x: float) -> list[str]:
    """The notes under each other from `x` on, each with a thin pointer to its point.

    They stand beside the picture and in the order of their points from the top, so that no text
    hides a line and few pointers cross. Notes that would run out of the picture stand closer.
    """
    drawn, y = [], 40.0
    ordered = sorted(notes, key=lambda n: HEIGHT if n.at is None else n.at[1])
    wrapped = [textwrap.wrap(note.text, NOTE_CHARS) for note in ordered]
    room = HEIGHT - NOTE_FOOT - y - NOTE_LINE * (sum(map(len, wrapped)) - 1)
    gap = min(NOTE_GAP, room / max(len(ordered) - 1, 1))
    for note, lines in zip(ordered, wrapped, strict=True):
        body = [svg_text(x, round(y + NOTE_LINE * i, 1), words) for i, words in enumerate(lines)]
        if note.at is not None:
            to_x, to_y = note.at
            body.append(
                f'<path d="M{x - 4} {round(y - 4, 1)}L{to_x:.1f} {to_y:.1f}" stroke="{DARK}" '
                f'stroke-width="0.6"/><circle cx="{to_x:.1f}" cy="{to_y:.1f}" r="2.5"/>'
            )
        drawn.append(f'<g class="note">{"".join(body)}</g>')
        y += NOTE_LINE * len(lines) + gap
    return drawn
