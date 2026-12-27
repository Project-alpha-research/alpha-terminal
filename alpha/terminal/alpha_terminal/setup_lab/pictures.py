"""Every match of a setup as a small candle chart on a Notebook page.

A number cannot show the owner whether a rule finds what they meant, so they see the bars. Each
chart is one SVG text inside an image block: the terminal's asset route refuses SVG, and an ink
block rounds the corners of a candle. The figures are those of Setup Lab, which also writes the
ledger row; this module only picks the matches and draws them.
"""

from __future__ import annotations

import base64
import textwrap
from html import escape

import httpx
import numpy as np
import pandas as pd

from alpha_terminal.notebook import REPORT_FOLDER, Line, layout
from alpha_terminal.reports.write import ReportError, numbered_name, write_page
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.report import day_text, percent
from alpha_terminal.setup_lab.study import Rule, complete_returns, forward_returns, setup_lab
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

BEFORE, AFTER = 40, 20  # bars drawn on each side of the match
NEWEST, EXTREMES = 12, 3
WIDTH, HEIGHT = 360, 260  # one chart, in the page's own units
LEFT, RIGHT, TOP, BOTTOM = 8, 352, 28, 200  # the part of a chart that holds the candles
COLUMNS, GAP, MARGIN = 3, 16, 40
PAGE_WIDTH = COLUMNS * (WIDTH + GAP) - GAP
WRAP = 125  # characters of the table's font that fit in the page's width
TITLE_CHARS = 48
LEGEND = (
    "Each chart: 40 bars before the match and 20 after it. The orange band is the match bar, the "
    "dashed line is the entry at the next bar's open, and the bars on the light blue background "
    "came after the match."
)


def _text(x: float, y: float, words: str, look: str = "") -> str:
    return f'<text x="{x}" y="{y}" {look}>{escape(words)}</text>'


def _band(kind: str, x: float, width: float, colour: str) -> str:
    return (
        f'<rect class="{kind}" x="{x:.1f}" y="{TOP}" width="{width:.1f}" '
        f'height="{BOTTOM - TOP}" fill="{colour}"/>'
    )


def _plot(df: pd.DataFrame, match: int, before: int, after: int) -> list[str]:
    """The candles around the match, which has the same place in each chart, also near an end."""
    first = max(0, match - before)
    bars = df.iloc[first : match + after + 1]
    slot = (RIGHT - LEFT) / (before + 1 + after)
    opened, closed = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    body_low, body_high = np.minimum(opened, closed), np.maximum(opened, closed)
    # A missing high or low leaves the body without a wick, and the other bars keep their scale.
    lows = np.fmin(bars["low"].to_numpy(float), body_low)
    highs = np.fmax(bars["high"].to_numpy(float), body_high)
    bottom, span = lows.min(), (highs.max() - lows.min()) or 1.0

    def height(price: float) -> float:
        return BOTTOM - (BOTTOM - TOP) * (price - bottom) / span

    def left(bar: int) -> float:
        return LEFT + slot * (bar - match + before)

    drawn = [_band("match", left(match), slot, "#fdba74")]
    has_entry = after > 0 and match + 1 < len(df)
    if has_entry:
        drawn.append(_band("after", left(match + 1), RIGHT - left(match + 1), "#e8f1fd"))
        drawn.append(_text(RIGHT - 2, TOP - 4, "after the match", 'text-anchor="end" fill="#555"'))
    for i in range(len(bars)):
        x, top = left(first + i), height(body_high[i])
        colour = "#15803d" if closed[i] >= opened[i] else "#b91c1c"
        middle = x + slot / 2
        drawn.append(
            f'<path d="M{middle:.1f} {height(highs[i]):.1f}V{height(lows[i]):.1f}" '
            f'stroke="{colour}"/>'
            f'<rect class="body" x="{x + 0.8:.1f}" y="{top:.1f}" width="{slot - 1.6:.1f}" '
            f'height="{max(height(body_low[i]) - top, 0.8):.1f}" fill="{colour}"/>'
        )
    if has_entry:
        y = height(float(df["open"].iloc[match + 1]))
        drawn.append(
            f'<line class="entry" x1="{left(match + 1):.1f}" x2="{RIGHT}" y1="{y:.1f}" '
            f'y2="{y:.1f}" stroke="#1d4ed8" stroke-dasharray="4 2"/>'
        )
    return drawn


def chart(
    df: pd.DataFrame, match: int, label: list[str], *, before: int = BEFORE, after: int = AFTER
) -> str:
    """One match as a whole SVG text; `label` holds the text elements around the candles."""
    body = [*_plot(df, match, before, after), *label]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif" font-size="11">'
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#fff"/>{"".join(body)}</svg>'
    )


def _label(
    df: pd.DataFrame, match: int, title: str, returns: dict[int, dict[int, float]], after: str
) -> list[str]:
    """The title of a chart, and under it the match's date, its entry and its returns."""
    if match + 1 < len(df):
        entry = f"entry: {df['open'].iloc[match + 1]:.7g}, the next open"
    else:
        entry = "entry: next open, not known yet"
    five, twenty = (
        f"{h} bars: {percent(own[match]) if match in own else 'not complete yet'}"
        for h, own in returns.items()
    )
    short = title if len(title) <= TITLE_CHARS else title[: TITLE_CHARS - 1] + "…"
    return [
        _text(LEFT, 14, short, 'font-weight="bold"'),
        _text(LEFT, 218, day_text(int(df["ts"].iloc[match])), 'font-weight="bold"'),
        _text(RIGHT, 218, after, 'text-anchor="end"'),
        _text(LEFT, 235, entry),
        _text(LEFT, 252, five),
        _text(WIDTH / 2, 252, twenty),
    ]


def _rows(matches: list[int], after_twenty: dict[int, float]) -> list[tuple[str, list[int]]]:
    """The heading and the matches of each part of the sheet."""
    newest = matches[::-1][:NEWEST]
    if len(matches) <= NEWEST:
        return [(f"Matches drawn: {len(newest)}, all of them, newest first", newest)]
    ranked = sorted(after_twenty, key=after_twenty.__getitem__, reverse=True)
    among = f"by the 20-bar return, of all {len(ranked)} matches with 20 bars after them"
    return [
        (f"The newest {NEWEST} of {len(matches)} matches, newest first", newest),
        (f"The {EXTREMES} best {among}", ranked[:EXTREMES]),
        (f"The {EXTREMES} worst {among}, worst first", ranked[: -EXTREMES - 1 : -1]),
    ]


def _document(
    df: pd.DataFrame, table: str, title: str, symbol: str, data: dict
) -> tuple[list[dict], int]:
    """The blocks of the page and the number of charts on it."""
    pct = data["commission_pct"]
    matches = data["match_bars"]
    returns: dict[int, dict[int, float]] = {}
    for horizon in (5, 20):
        usable = forward_returns(df, data["warmup"], horizon, pct)
        complete, own = complete_returns(matches, usable, len(df), horizon)
        returns[horizon] = dict(zip(complete.tolist(), own.tolist(), strict=True))
    costs = "after costs" if pct > 0 else "not after costs"
    wrapped = "\n".join(textwrap.fill(line, WRAP) for line in table.split("\n"))
    lines = [Line(wrapped, size=14, mono=True), Line(LEGEND)]
    blocks, y = layout(lines, w=PAGE_WIDTH)
    drawn = 0
    for heading, chosen in _rows(matches, returns[20]):
        head, y = layout(
            [Line(heading, 18, bold=True)], y=y, w=PAGE_WIDTH, first_id=len(blocks) + 1
        )
        blocks += head
        for place, match in enumerate(chosen):
            row, column = divmod(place, COLUMNS)
            svg = chart(df, match, _label(df, match, title, returns, costs))
            blocks.append(
                {
                    "id": f"b{len(blocks) + 1}",
                    "type": "image",
                    "x": MARGIN + column * (WIDTH + GAP),
                    "y": y + row * (HEIGHT + GAP),
                    "w": WIDTH,
                    "h": HEIGHT,
                    "name": f"{symbol} {day_text(int(df['ts'].iloc[match]))}",
                    "src": "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode(),
                }
            )
        y += -(-len(chosen) // COLUMNS) * (HEIGHT + GAP)
        drawn += len(chosen)
    return blocks, drawn


def _one_line(text: str) -> str:
    """A control character would make the SVG unreadable, so it becomes a space."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def _write(name: str, blocks: list[dict], api: TerminalApi | None) -> str:
    """Write the page and return the name it has in the Notebook."""
    client = api or TerminalApi()
    try:
        receipt = write_page(
            client, name, REPORT_FOLDER, blocks, lambda copy: numbered_name(name, copy)
        )
    finally:
        if api is None:
            client.close()
    return receipt.name


def show_setup(
    df: pd.DataFrame,
    rule: Rule,
    *,
    symbol: str,
    name: str,
    warmup: int = 0,
    commission_pct: float | None = None,
    api: TerminalApi | None = None,
) -> str:
    """Draw the matches of `rule` on a Notebook page; the answer says where it is.

    `df`, `rule`, `warmup` and `commission_pct` are those of `setup_lab`, and the answer holds its
    table. The same name on the same market replaces the page, unless the owner changed it.
    """
    name, shown = _one_line(name), _one_line(symbol)
    if not name:
        raise SetupLabError("Give the setup a name: its page is found by it.")
    result = setup_lab(df, rule, symbol=symbol, warmup=warmup, commission_pct=commission_pct)
    if not result.data["match_bars"]:
        said = f"The rule matched no bar of {shown}, so there is nothing to draw and no page."
        # The first note says that the ledger could not be written.
        return said if result.data["run_id"] else f"{said} {result.data['notes'][0]}"
    blocks, drawn = _document(df, result.text, f"{shown}: {name}", shown, result.data)
    try:
        page = _write(f"Setup: {name} on {shown}", blocks, api)
    except (ReportError, TerminalApiError, httpx.HTTPError, OSError) as error:
        return f"The page was not written. {error}\n{result.text}"
    return (
        f"Charts drawn: {drawn}. Open Workspace, Notebook, {REPORT_FOLDER}, {page}.\n{result.text}"
    )
