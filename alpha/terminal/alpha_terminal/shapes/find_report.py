"""The answer of `find_shape` in words, and its Notebook page with a small chart of each find.

Why it is built this way: any stretch has lookalikes, also in random prices, so the figure that
counts is the difference to the other dates of the same markets, and it stands above the list. The
list and the page go by date and never by result: a find that lost stands where its day puts it.
This module only formats: every figure is worked out before it gets here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import httpx
import pandas as pd

from alpha_terminal.notebook import EVEN_LETTERS, EVEN_SIZE, Line, layout
from alpha_terminal.reports.svg import svg_text
from alpha_terminal.reports.write import ReportError, write_named_page
from alpha_terminal.research.reading import pct
from alpha_terminal.setup_lab.many_report import GROUP_WORDS
from alpha_terminal.setup_lab.pictures import (
    LEFT,
    WIDTH,
    chart_svg,
    place_charts,
)
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import broken, day, fit

if TYPE_CHECKING:
    from alpha_terminal.shapes.find_shape import Stretch

Read = Callable[[str], pd.DataFrame]
LISTED = 12
DRAWN = 24
ANY = "Any stretch has lookalikes, also in random prices. Read the difference, not the likeness."
LEGEND = (
    "The orange band is the last day of a stretch, and the bars on the light blue background came "
    "after it. The dashed line is the next open. The finds stand in the order of their dates, good "
    "and bad."
)


def _count(number: int, word: str, many: str = "") -> str:
    return f"{number:,} {word if number == 1 else many or word + 's'}"


def _difference(part: Mapping) -> str:
    if part["range"] is None:
        few = "one block" if part["blocks"] == 1 else f"only {part['blocks']} blocks"
        limits = f"no range: {few} of days"
    else:
        low, high = part["range"]
        limits = f"{pct(low)} to {pct(high)}, {_count(part['blocks'], 'block')}"
    return f"difference {pct(part['difference'])} ({limits})"


def _part(part: Mapping) -> str:
    return f"{part['n']}, {_difference(part)}" if part["n"] else "none"


def _figure_lines(data: Mapping) -> list[str]:
    lines = []
    for horizon, row in data["rows"].items():
        after = f"After {_count(horizon, 'day')}: "
        waits = f"{_count(row['not_over'], 'find')} not over yet"
        if not row["n"]:
            lines.append(f"{after}{waits}.")
            continue
        late = f"; {waits}" if row["not_over"] else ""
        # Without this the two parts would not add up to all finds.
        then = f" | in neither, still open that day: {row['open_then']}" if row["open_then"] else ""
        lines += [
            f"{after}{_count(row['n'], 'find')}, mean {pct(row['mean'])}, "
            f"{_difference(row['whole'])}{late}",
            f"  over by {data['to']}: {_part(row['known'])} | later: {_part(row['later'])}{then}",
        ]
    horizon, row = list(data["rows"].items())[-1]
    if row["n"]:
        lines.append(
            f"Went up after {_count(horizon, 'day')}: {row['up']} of {row['n']}. All dates of "
            f"these markets: {row['usual_up']:.0%}."
        )
    return lines


def _list_head(data: Mapping) -> str:
    after = "/".join(str(h) for h in data["rows"])
    return f"Market, days, likeness, its own move, return after {after} days, newest first:"


def _find_line(find: Mapping) -> str:
    after = " ".join(_after(value) for value in find["after"].values())
    return f"{_days(find)} {find['likeness']:.2f} {pct(find['move'], 1)} | {after}"


def _older(left: int) -> str:
    if not left:
        return ""
    return f"{left} {'older one is' if left == 1 else 'older ones are'} in .data['finds']."


def _after(value: float | None) -> str:
    return "not over" if value is None else pct(value, 1)


def _which(data: Mapping) -> list[str]:
    """How the finds were chosen, and what is not among them."""
    finds, lines = len(data["finds"]), []
    if finds:
        lines += [
            f"Counted: {_count(finds, 'separate stretch', 'separate stretches')}, each "
            f"on the first day its likeness reached {data['level']:.2f} (1.00 is the same shape; "
            "size and price level do not count).",
            "That level comes from the whole library, also from later years, so a search on "
            f"{data['to']} would not have shown exactly these.",
        ]
    else:
        lines.append("No stretch is alike: none reached a likeness above 0.50.")
    if data["same_days"]:
        had = "other market had" if data["same_days"] == 1 else "other markets had"
        lines.append(
            f"{data['same_days']} {had} this shape (0.90 or more) on the same days: the same "
            "event, so not counted."
        )
    return lines


def _cost_words(data: Mapping) -> str:
    cost = data["commission_pct"]
    source = "default" if data["commission_from"] == "default" else "as sent"
    after = "" if cost > 0 else ", so not after costs"
    return (
        f"Returns run from the next open, after costs of {cost:.2f}% a side ({source}){after}. "
        "Difference: less the mean of the dates of the same market, with its 95% range over blocks "
        "of days."
    )


def _head(data: Mapping) -> list[str]:
    group = GROUP_WORDS.get(data["group"], data["group"])
    of = "" if data["group"] == "all" else f" ({group})"
    left = data["left_out"]
    first = [f"{symbol} ({why.rstrip('.')})" for symbol, why in left.items()][:1]
    named = f" Left out: {_count(len(left), 'market')}, first {first[0]}." if left else ""
    return [
        f"The shape of {data['symbol']} from {data['from']} to {data['to']} ({data['count']} daily "
        f"bars, {pct(data['move'], 1)}), beside {data['searched']:,} stretches of "
        f"{_count(data['markets'], 'market')}{of} on other days.{named}",
        *data["said"],
    ]


def _around(data: Mapping, newest: Sequence[Mapping]) -> tuple[list[str], list[str]]:
    """The lines above the list of the `newest` finds, and those below it."""
    head, tail = [*_head(data), *_which(data)], []
    if newest:
        head += [_cost_words(data), *_figure_lines(data), _list_head(data)]
        tail.append(ANY)
    tail += [
        f"UTC days; stock lists hold survivors only. The library's last day: {data['last_day']}.",
        *data["notes"],
        *([data["page"]] if data["page"] else []),
        data["recorded"],
    ]
    return head, tail


def render(data: Mapping) -> str:
    """The text; when it is too long the list gives up its oldest lines, and says how many."""
    newest = data["finds"][::-1][:LISTED]
    head, tail = _around(data, newest)
    more = len(data["finds"]) - len(newest)
    return fit(
        head, [_find_line(find) for find in newest], tail, left_out=lambda n: _older(more + n)
    )


# --- the page ---


def _picture(bars: pd.DataFrame, last: int, title: str, under: list[str], data: Mapping) -> str:
    """The stretch that ends on bar `last`, with the bars after it on the second colour."""
    return chart_svg(bars, last, title, under, before=data["count"] - 1, after=max(data["rows"]))


def _under(find: Mapping) -> list[str]:
    """The likeness of a find, and its return after each horizon, two on a line."""
    first = f"likeness {find['likeness']:.2f}, its own move {pct(find['move'], 1)}"
    after = [
        f"{_count(horizon, 'day')} later {'not over yet' if value is None else pct(value)}"
        for horizon, value in find["after"].items()
    ]
    return [
        svg_text(LEFT, 218, first),
        *(
            svg_text(LEFT if place % 2 == 0 else WIDTH / 2, 235 + 17 * (place // 2), words)
            for place, words in enumerate(after)
        ),
    ]


def _days(row: Mapping) -> str:
    return f"{row['symbol']} {day(row['from'])} to {day(row['to'])}"


def _text_lines(data: Mapping) -> list[Line]:
    """The text of the answer, for a reader: a sentence is wrapped by their page, a list is not."""
    newest = data["finds"][::-1][:LISTED]
    head, tail = _around(data, newest)
    lines = [Line("\n".join(head))]
    if newest:
        rows = [broken(_find_line(find), EVEN_LETTERS, "  ") for find in newest]
        lines.append(Line("\n".join(rows), EVEN_SIZE, mono=True))
    if left := len(data["finds"]) - len(newest):
        verb = "is" if left == 1 else "are"
        tail = [f"{_count(left, 'older find')} {verb} not in this list.", *tail]
    return [*lines, Line("\n".join(tail))]


def _page_blocks(data: Mapping, title: str, stretch: Stretch, read: Read) -> list[dict]:
    drawn = data["finds"][-DRAWN:]
    left = len(data["finds"]) - len(drawn)
    legend = LEGEND + (f" {_count(left, 'older find')} not drawn." if left else "")
    blocks, y = layout([Line(title, 28, bold=True), *_text_lines(data), Line(legend)])
    asked = f"{data['symbol']} {data['from']} to {data['to']}"
    heading = "The stretch you asked for"
    own = _picture(stretch.bars, stretch.last, asked, [], data)
    placed, y = place_charts(blocks, heading, [(f"{heading}: {asked}", own)], y)
    blocks += placed
    if drawn:
        frames = {symbol: read(symbol) for symbol in {find["symbol"] for find in drawn}}
        charts = [
            (_days(f), _picture(frames[f["symbol"]], f["end"], _days(f), _under(f), data))
            for f in drawn
        ]
        blocks += place_charts(blocks, "The finds, oldest first", charts, y)[0]
    return blocks


def write_page(api: TerminalApi | None, data: Mapping, stretch: Stretch, read: Read) -> str:
    """Draw the asked stretch and the newest finds by date; the sentence to print."""
    title = f"The shape of {data['symbol']}, {data['from']} to {data['to']}"
    key = f"find-shape|{data['symbol']}|{data['from']}|{data['to']}|{data['group']}"
    try:
        page = write_named_page(key, title, _page_blocks(data, title, stretch, read), api).name
    except (ReportError, TerminalApiError, httpx.HTTPError, OSError) as error:
        return f"The page was not written. {error}"
    return f"Open Workspace, Notebook, {page}."
