"""The rolling Sharpe of a recorded run, over the share of each window in a trade.

Why it is built this way: one Sharpe for the whole run hides when it was earned. The windows come
from `Drawn.rolling`; a window whose returns do not vary has no Sharpe, so the line has a gap there
and no made-up value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.reports.result_charts import (
    WINDOW,
    Drawn,
    NoPicture,
    Picture,
    axes_of,
    finish,
    plain_number,
)
from alpha_terminal.reports.svg import (
    BLUE,
    GREY,
    Axes,
    Note,
    area,
    draw_axes,
    line,
    round_ticks,
    svg_text,
    value_marks,
)
from alpha_terminal.text import day


def _pieces(axes: Axes, values: pd.Series) -> list[str]:
    """A line that is broken where it has no value."""
    known = np.flatnonzero(values.notna())
    parts = np.split(known, np.flatnonzero(np.diff(known) > 1) + 1)
    ts, ys = values.index.to_numpy(), values.to_numpy()
    return [line(axes, ts[part], ys[part], BLUE) for part in parts]


def _draw(run: Drawn, noted: bool) -> str:
    sharpe, held = run.rolling["sharpe"], run.rolling["held"]
    if sharpe.isna().all():
        raise NoPicture(
            f"The returns of this run did not vary in any {WINDOW} bars, so it has no rolling "
            "Sharpe."
        )
    ts = sharpe.index.to_numpy()
    ticks = round_ticks(min(sharpe.min(), 0.0), max(sharpe.max(), 0.0))
    whole = axes_of(ts, ticks, noted)
    axes = Axes(ts[0], ts[-1], ticks[0], ticks[-1], right=whole.right, bottom=182)
    share = Axes(ts[0], ts[-1], 0, 1, right=whole.right, top=212)
    zero = axes.y(0)
    words = "Share of those bars in a trade"
    body = [
        *value_marks(axes, ticks, plain_number),
        f'<path d="M{axes.left} {zero:.1f}H{axes.right}" stroke="{GREY}"/>',
        *_pieces(axes, sharpe),
        *draw_axes(share, (0, 1), lambda tick: f"{tick:.0%}"),
        area(share, ts, held.to_numpy(), GREY),
        svg_text(share.left, share.top - 8, words, f'fill="{GREY}"'),
    ]
    title = f"Sharpe a year of run {run.rec.run}, last {WINDOW} bars"
    return finish(run, title, body, _notes(sharpe.dropna(), axes) if noted else None)


def _notes(sharpe: pd.Series, axes: Axes) -> list[Note]:
    def note(word: str, ts: int) -> Note:
        value = float(sharpe[ts])
        words = f"{word}: {value:.2f}, the {WINDOW} bars to {day(ts)}."
        return Note(words, (axes.x(ts), axes.y(value)))

    return [
        note("Highest", sharpe.idxmax()),
        note("Lowest", sharpe.idxmin()),
        note("Newest", sharpe.index[-1]),
        Note(f"Share of windows below 0: {(sharpe < 0).mean():.0%}.", (axes.right, axes.y(0))),
    ]


def _about(run: Drawn) -> list[str]:
    said = "Windows overlap."
    if run.rolling["sharpe"].isna().any():
        said += " A gap in the line: the returns did not vary there, so they have no Sharpe."
    return [said]


def rolling_picture() -> Picture:
    return Picture(f"Sharpe of the last {WINDOW} bars", _draw, _about)
