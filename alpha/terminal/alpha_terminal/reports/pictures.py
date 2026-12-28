"""Pictures of a recorded run on a Notebook page of its own: when it made its money.

`print(show_result(12))` draws the account beside holding, its falls from the last peak, and its
months and years. Example prompt: "Show me when it made its money."

Why it is built this way: a page of figures does not show when a run made its money. The pictures
have their own page because the scan writes the report pages again each day, and pictures would make
that slow. Each picture stands there twice, plain first, so that the owner looks before the notes
say what to see. Every figure comes from tested code and from what the run stored; the drawing only
places it. Nothing new is measured, so the call writes no ledger row and adds no try.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence

import httpx
import pandas as pd

from alpha_terminal.engine.benchmarks import hold
from alpha_terminal.engine.recorded import RecordedError, load_run
from alpha_terminal.engine.run_series import equity_by_bar
from alpha_terminal.notebook import Line, layout
from alpha_terminal.reports.result_charts import (
    ROWS,
    Drawn,
    NoPicture,
    account_picture,
    calendar_notes,
    calendar_picture,
    falls_picture,
    money,
    signed,
)
from alpha_terminal.reports.svg import HEIGHT, WIDTH, image_block
from alpha_terminal.reports.write import ReportError, write_named_page
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, day

WRAP = 90  # characters; the height of a block follows its line breaks
HINDSIGHT = "These pictures look back on one run. Nothing here is a signal."
BARS = (
    "Bars are in UTC, and a daily bar holds the extended hours too. Stock lists hold survivors "
    "only: delisted names are absent."
)
PART_MONTHS = (
    "Percent of the account in each month, and in the year in the last column; blue gained and "
    "red lost. The first and the last month can be part months."
)


def _open(run: int) -> Drawn:
    rec = load_run(run)
    equity = equity_by_bar(rec)
    held = hold(rec.bars, rec.capital, rec.cost_pct / 100).equity_curve
    # A script can drop bars, so holding is cut to the bars the account has.
    return Drawn(rec, equity, pd.Series(dict(held)).loc[equity.index])


def _account_lines(run: Drawn) -> list[str]:
    return [
        f"Holding buys at the open of {day(run.rec.bars['ts'].iloc[0])} and sells at the last "
        f"close, with the same start of {money(run.rec.capital)} and the same commission."
    ]


def _calendar_lines(run: Drawn) -> list[str]:
    years = run.calendar[1]
    if len(years) <= ROWS:
        return [PART_MONTHS]
    older = ", ".join(f"{year} {signed(years[year])}" for year in list(years)[:-ROWS])
    return [
        PART_MONTHS,
        f"The grid holds the newest {ROWS} of {len(years)} years. The years before: {older}.",
    ]


PICTURES = (
    ("Account beside holding", account_picture, _account_lines),
    ("Falls from the last peak", falls_picture, lambda _run: []),
    ("Months and years", calendar_picture, _calendar_lines),
)


def _text_blocks(texts: Sequence[Line], y: int, count: int) -> tuple[list[dict], int]:
    wrapped = [Line(textwrap.fill(t.text, WRAP), t.size, bold=t.bold) for t in texts]
    return layout(wrapped, y=y, first_id=count + 1)


def _document(run: Drawn, name: str) -> list[dict]:
    head = [Line(name, 28, bold=True), *map(Line, (run.rec.headline(), BARS, HINDSIGHT))]
    blocks, y = _text_blocks(head, 40, 0)
    for heading, draw, about in PICTURES:
        try:
            both = [draw(run, noted) for noted in (False, True)]
            said = about(run)
        except NoPicture as why:
            both, said = [], [str(why)]
        placed, y = _text_blocks([Line(heading, 18, bold=True), *map(Line, said)], y, len(blocks))
        blocks += placed
        for svg, suffix in zip(both, ("", ", with notes"), strict=False):
            number = len(blocks) + 1
            blocks.append(image_block(number, 40, y, WIDTH, HEIGHT, heading + suffix, svg))
            y += HEIGHT + 16
    return blocks


def _facts(run: Drawn) -> tuple[list[str], dict]:
    """The best month, the worst month and the deepest fall, and the figures behind them."""
    try:
        (months, years), falls = run.calendar, run.falls
    except NoPicture as why:
        return [str(why)], {}
    best, worst = calendar_notes(run, {})[:2]
    deepest = "Deepest fall: none, the account never closed below an earlier peak."
    if falls:
        low = day(run.ts[falls[0].trough_index])
        deepest = f"Deepest fall: {-falls[0].depth:.1%}, lowest on {low}."
    figures = {
        "months": {f"{year}-{month:02d}": value for (year, month), value in months.items()},
        "years": {str(year): value for year, value in years.items()},
        "deepest_fall": falls[0].depth if falls else 0.0,
    }
    return [best.text, worst.text, deepest], figures


def show_result(run: int, *, api: TerminalApi | None = None) -> Reading:
    """The call for `run_python`: draw run `run` on its own Notebook page and say where it is."""
    try:
        drawn = _open(run)
    except RecordedError as problem:
        return Reading(str(problem), {})
    run = drawn.rec.run  # it may be typed as 1.0, and one run has one page
    name = f"Pictures of run {run} ({drawn.market})"
    facts, figures = _facts(drawn)
    blocks = _document(drawn, name)
    try:
        page = write_named_page(f"pictures-{run}", name, blocks, api)
    except (ReportError, TerminalApiError, httpx.HTTPError, OSError) as error:
        said = [f"The page was not written. {error}"]
    else:
        said = [f"Open Workspace, Notebook, {page.name}."]
        if page.action == "unchanged":
            said.append("Nothing changed: the page already shows this run.")
    return Reading("\n".join([drawn.rec.headline(), *said, *facts, HINDSIGHT]), figures)
