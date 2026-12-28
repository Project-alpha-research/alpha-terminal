"""The three pictures of a recorded run: its account beside holding, its falls, its calendar.

Why it is built this way: a picture and the sentences on it must show the same figure, so both read
it from one `Drawn`, which takes each figure from tested code and from what the run stored. The
drawing only places it. A figure that is not defined for the run raises `NoPicture` with the reason,
so that the page can say it and still draw the others.
"""

from __future__ import annotations

from calendar import month_abbr, month_name
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from alpha_terminal.engine.recorded import Recorded
from alpha_terminal.reports.svg import (
    DARK,
    FONT,
    HEIGHT,
    WIDTH,
    Axes,
    Note,
    area,
    draw_axes,
    draw_notes,
    line,
    one_line,
    round_ticks,
    svg_document,
    svg_text,
)
from alpha_terminal.text import cut, day
from alpha_validation.metrics import DrawdownEpisode, drawdown_episodes

BLUE, GREY, RED = "#2563eb", "#6b7280", "#b91c1c"
SECONDS = 86400
BESIDE, NOTES_AT = 452, 480  # the right edge of a picture with notes, and where the notes start
ROWS = 18  # the years that fit under each other in 12 px


class NoPicture(ValueError):
    """The picture cannot be drawn; the message says why in one sentence."""


@dataclass(frozen=True)
class Drawn:
    """A run with the figures its pictures show; the falls and months exist only when defined."""

    rec: Recorded
    equity: pd.Series
    holding: pd.Series

    @property
    def market(self) -> str:
        return one_line(" ".join(part for part in self.rec.market if part))

    @cached_property
    def ts(self) -> np.ndarray:
        return self.equity.index.to_numpy(dtype="int64")

    @cached_property
    def gone(self) -> int | None:
        """The first bar with nothing left in the account; its returns end there."""
        lost = np.flatnonzero(self.equity.to_numpy() <= 0)
        return int(lost[0]) if len(lost) else None

    def need_line(self) -> None:
        if len(self.equity) < 2:
            raise NoPicture(f"Run {self.rec.run} has one bar, so there is nothing to draw.")

    def need_percent(self) -> None:
        self.need_line()
        if self.gone is not None:
            raise NoPicture(
                f"The account was at 0 or below on {day(self.ts[self.gone])}, so its falls and "
                "its months have no percentages."
            )

    @cached_property
    def growth(self) -> np.ndarray:
        """The account over its first value. The stored returns multiply up to an old peak only to
        about 16 digits, and a fall of that size is none, so the later digits are cut off."""
        self.need_percent()
        return np.round(self.equity.to_numpy() / self.equity.iloc[0], 12)

    @cached_property
    def falls(self) -> tuple[DrawdownEpisode, ...]:
        return drawdown_episodes(self.growth, top=3)

    @cached_property
    def below(self) -> np.ndarray:
        """How far each bar lies below the last peak: 0 or a negative share."""
        return self.growth / np.maximum.accumulate(self.growth) - 1

    @cached_property
    def calendar(self) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
        """The return of each month and of each year.

        The first bar has no return: a run that begins on the last day of a month has no row for it.
        """
        self.need_percent()
        months, years = self._returns("M"), self._returns("Y")
        return (
            {(part.year, part.month): value for part, value in months.items()},
            {part.year: value for part, value in years.items()},
        )

    def _returns(self, period: str) -> dict[pd.Period, float]:
        """The account at the end of each period over its end before, from the second bar on."""
        when = pd.to_datetime(self.ts[1:], unit="s").to_period(period)
        ends = self.equity.iloc[1:].set_axis(when).groupby(level=0).last()
        return (ends / ends.shift(fill_value=self.equity.iloc[0]) - 1).to_dict()


def money(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.2f}"


def signed(value: float) -> str:
    return f"{value:+z.1%}"


def _days(count: float) -> str:
    whole = round(count / SECONDS)
    return "1 day" if whole == 1 else f"{whole:,} days"


def _plain_number(value: float) -> str:
    """An axis label with no more digits than its round step needs."""
    return f"{round(value, 10) + 0.0:,.10f}".rstrip("0").rstrip(".")


def _finish(run: Drawn, title: str, body: list[str], notes: Sequence[Note] | None) -> str:
    """The whole picture: the title with its market, the drawing, and the notes when asked for."""
    head = svg_text(8, 18, cut(f"{run.market}: {title}", 70), 'font-weight="bold"')
    beside = [] if notes is None else draw_notes(notes, NOTES_AT)
    return svg_document(WIDTH, HEIGHT, FONT, [head, *body, *beside], DARK)


def _axes(run: Drawn, ticks: Sequence[float], noted: bool) -> Axes:
    right = BESIDE if noted else Axes.right
    return Axes(run.ts[0], run.ts[-1], ticks[0], ticks[-1], right=right)


def _account_notes(run: Drawn, axes: Axes) -> list[Note]:
    ts, equity, number = run.ts, run.equity.to_numpy(), run.rec.run

    def at(bar: int) -> tuple[float, float]:
        return axes.x(ts[bar]), axes.y(equity[bar])

    held = float(run.holding.iloc[-1])
    ends = Note(f"Holding ended at {money(held)}.", (axes.x(ts[-1]), axes.y(held)))
    if run.gone is not None:
        gone = f"The account of run {number} was gone on {day(ts[run.gone])}."
        return [Note(gone, at(run.gone)), ends]
    notes = [Note(f"Run {number} ended at {money(equity[-1])}.", at(-1)), ends]
    if not run.falls:
        return [*notes, Note("The account never closed below an earlier peak.")]
    worst = run.falls[0]
    back, peak = worst.recovery_index, worst.peak_index
    notes += [
        Note(f"The deepest fall, {-worst.depth:.1%}, started on {day(ts[peak])}.", at(peak)),
        Note(f"Its lowest day was {day(ts[worst.trough_index])}.", at(worst.trough_index)),
        Note("The fall is not regained yet.")
        if back is None
        else Note(f"The fall was regained on {day(ts[back])}.", at(back)),
    ]
    every = drawdown_episodes(run.growth, top=len(run.growth))
    spans = [(ts[-1 if e.recovery_index is None else e.recovery_index], e) for e in every]
    end, longest = max(spans, key=lambda span: span[0] - ts[span[1].peak_index])
    until = "the last bar" if longest.recovery_index is None else day(end)
    length = _days(end - ts[longest.peak_index])
    return [*notes, Note(f"The longest time below a peak was {length}, up to {until}.")]


def account_picture(run: Drawn, noted: bool) -> str:
    """The account beside holding the market."""
    run.need_line()
    # Nothing is known of an account after it was gone, so its line ends there.
    known = len(run.equity) if run.gone is None else run.gone + 1
    equity, held = run.equity.to_numpy()[:known], run.holding.to_numpy()
    ticks = round_ticks(min(equity.min(), held.min()), max(equity.max(), held.max()))
    axes = _axes(run, ticks, noted)
    body = [
        *draw_axes(axes, ticks, _plain_number),
        line(axes, run.ts, held, GREY),
        line(axes, run.ts[:known], equity, BLUE),
        svg_text(WIDTH - 100, 18, f"blue: run {run.rec.run}", f'text-anchor="end" fill="{BLUE}"'),
        svg_text(WIDTH - 12, 18, "grey: holding", f'text-anchor="end" fill="{GREY}"'),
    ]
    return _finish(run, "the account", body, _account_notes(run, axes) if noted else None)


def _falls_notes(run: Drawn, axes: Axes) -> list[Note]:
    ts, notes = run.ts, []
    for number, fall in enumerate(run.falls, start=1):
        low, back = ts[fall.trough_index], fall.recovery_index
        down = _days(low - ts[fall.peak_index])
        after = "not regained yet" if back is None else f"regained {_days(ts[back] - low)} later"
        text = f"Fall {number}: {-fall.depth:.1%} in {down} to {day(low)}, {after}."
        notes.append(Note(text, (axes.x(low), axes.y(fall.depth))))
    notes.append(Note(f"Below a peak on {np.mean(run.below < 0):.0%} of the bars."))
    last = float(run.below[-1])
    if last < 0:
        ends = f"At the last bar: {-last:.1%} below the peak."
    else:
        ends = "At the last bar the account stood at its peak."
    return [*notes, Note(ends, (axes.x(ts[-1]), axes.y(last)))]


def falls_picture(run: Drawn, noted: bool) -> str:
    """How far the account lay below its last peak."""
    ticks = round_ticks(float(run.below.min()), 0.0)
    axes = _axes(run, ticks, noted)
    body = [
        *draw_axes(axes, ticks, lambda tick: f"{_plain_number(tick * 100)}%"),
        area(axes, run.ts, run.below, RED),
        line(axes, run.ts, run.below, RED),
    ]
    title = f"falls of run {run.rec.run} from its last peak"
    return _finish(run, title, body, _falls_notes(run, axes) if noted else None)


def _month(key: tuple[int, int]) -> str:
    return f"{month_name[key[1]]} {key[0]}"


def calendar_notes(run: Drawn, at: dict) -> list[Note]:
    """`at` holds the place of each cell; a year too old for the grid has none."""
    months, years = run.calendar
    best, worst = max(months, key=months.__getitem__), min(months, key=months.__getitem__)
    good, poor = max(years, key=years.__getitem__), min(years, key=years.__getitem__)
    gains = sorted((v for v in months.values() if v > 0), reverse=True)
    notes = [
        Note(f"Best month: {_month(best)}, {signed(months[best])}.", at.get(best)),
        Note(f"Worst month: {_month(worst)}, {signed(months[worst])}.", at.get(worst)),
        Note(f"{len(gains)} of {len(months)} months gained ({len(gains) / len(months):.0%})."),
        Note(f"Best year: {good}, {signed(years[good])}.", at.get(good)),
        Note(f"Worst year: {poor}, {signed(years[poor])}.", at.get(poor)),
    ]
    if gains:
        share = sum(gains[:3]) / sum(gains)
        text = f"The best three months made {share:.0%} of the gains of all months that gained."
        notes.append(Note(text))
    return notes


def _cell(kind: str, value: float, top: float, box: tuple[float, float, float, float]) -> str:
    """One month or year: its number on a tint that is stronger the larger it is beside `top`."""
    x, y, w, h = box
    tint = "none" if value == 0 else BLUE if value > 0 else RED
    strength = 0.12 + 0.38 * abs(value) / top if top else 0
    number = f"{value * 100:z.1f}" if abs(value) < 1 else f"{value * 100:.0f}"
    look = f'class="{kind}" text-anchor="middle"'
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w - 1:.1f}" height="{h - 1:.1f}" '
        f'fill="{tint}" fill-opacity="{strength:.2f}"/>'
        f"{svg_text(round(x + w / 2, 1), round(y + h / 2 + 4, 1), number, look)}"
    )


def calendar_picture(run: Drawn, noted: bool) -> str:
    """One row a year with its twelve months and its total."""
    months, years = run.calendar
    left, top = 40, 48
    width = ((BESIDE + 8 if noted else WIDTH - 12) - left) / 13
    shown = list(years)[-ROWS:]
    height = min(24.0, (HEIGHT - top - 2) / len(shown))
    largest = [max(map(abs, part.values())) for part in (months, years)]
    names = [*month_abbr[1:], "Year"]
    body = [
        svg_text(round(left + width * (i + 0.5), 1), top - 8, name, 'text-anchor="middle"')
        for i, name in enumerate(names)
    ]
    at: dict = {}
    for row, year in enumerate(shown):
        y = top + height * row
        body.append(svg_text(6, round(y + height / 2 + 4, 1), str(year)))
        cells = [(m - 1, "month", (year, m), months.get((year, m))) for m in range(1, 13)]
        for column, kind, key, value in [*cells, (12, "year", year, years[year])]:
            if value is None:
                continue
            x = left + width * column
            body.append(_cell(kind, value, largest[kind == "year"], (x, y, width, height)))
            at[key] = (x + width - 3, y + height / 2)
    title = f"months and years of run {run.rec.run}, percent"
    return _finish(run, title, body, calendar_notes(run, at) if noted else None)
