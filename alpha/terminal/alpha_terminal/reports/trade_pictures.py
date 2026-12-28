"""The trades of a recorded run in pictures.

Why it is built this way: a list of trades hides when they came and what the price did meanwhile.
The marks stand on the market's own closes, at the prices the run stored, and each mark holds its
figures as a title, so that nothing has to be read off an axis. With many trades one picture shows
where all of them began and a second one the newest forty; the largest loss is never left out, and
neither is the trade that cost the account most. The dots of the trades are in `trade_dots.py`.
Everything is read from records, so nothing here writes a ledger row or adds a try.

Prompt: "Show me the trades of run 12 on the chart, and the worst one."
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import numpy as np

from alpha_terminal.engine.held import empty_line
from alpha_terminal.reports.known_falls import shades
from alpha_terminal.reports.result_charts import (
    Drawn,
    NoPicture,
    Picture,
    axes_of,
    count_days,
    finish,
    plain_number,
)
from alpha_terminal.reports.rolling_picture import rolling_picture
from alpha_terminal.reports.svg import (
    DARK,
    RED,
    Axes,
    Note,
    draw_axes,
    line,
    round_ticks,
    titled,
)
from alpha_terminal.reports.trade_dots import dot_lines, dots_picture
from alpha_terminal.reports.trade_words import (
    Point,
    circle,
    count_words,
    counted,
    extreme_words,
    marks_words,
    stroke,
    tone,
)
from alpha_terminal.text import day

ALL_SHOWN, NEWEST = 60, 40  # trades
ROOM = 5  # bars drawn before and after the newest trades
TICKS = "Each small mark under the line is an entry. Of the trades, only {} are drawn here."

# --- the price with its trades -------------------------------------------------------------------


def _lowest(trades: Sequence[dict]) -> dict:
    return min(trades, key=lambda t: t["pnl_pct"])


def _highest(trades: Sequence[dict]) -> dict:
    return max(trades, key=lambda t: t["pnl_pct"])


def _trade_mark(axes: Axes, trade: dict) -> str:
    """A triangle at the entry, a dot at the exit, a thin line between, and the planned stop."""
    x, y = axes.x(trade["entry_ts"]), axes.y(trade["entry_price"])
    end = (axes.x(trade["exit_ts"]), axes.y(trade["exit_price"]))
    colour, up = tone(trade["pnl"]), 1 if trade["direction"] == "long" else -1
    corners = f"{x:.1f},{y - 5 * up:.1f} {x - 4:.1f},{y + 3 * up:.1f} {x + 4:.1f},{y + 3 * up:.1f}"
    parts = [
        stroke([(x, y), end], colour, 1),
        f'<polygon points="{corners}" fill="{colour}"/>',
        circle(end, 2.5, f'fill="{colour}"'),
    ]
    if trade.get("stop") is not None:
        level = axes.y(trade["stop"])
        planned = stroke([(x - 5, level), (x + 5, level)], RED, 1.5)
        parts.append(titled("stop", f"stop {trade['stop']:.10g}", [planned]))
    title = (
        f"{trade['direction']}, in {day(trade['entry_ts'])} at {trade['entry_price']:.10g}, "
        f"out {day(trade['exit_ts'])} at {trade['exit_price']:.10g}, {trade['pnl_pct']:+.2f}%"
    )
    return titled("trade", title, parts)


def _entry_ticks(run: Drawn, axes: Axes) -> str:
    """A small tick under the line at every entry."""
    entered = np.array([trade["entry_ts"] for trade in run.trades])
    closes = run.close[np.searchsorted(run.bar_ts, entered)]
    ways = "".join(
        f"M{axes.x(ts):.1f} {axes.y(close) + 6:.1f}v7"
        for ts, close in zip(entered, closes, strict=True)
    )
    path = f'<path d="{ways}" stroke="{DARK}" stroke-width="0.8" fill="none"/>'
    return titled("entries", f"{len(entered)} entries", [path])


def _price(run: Drawn, noted: bool, *, newest: bool = False) -> str:
    run.need_line()
    trades = run.trades[-NEWEST:] if newest else run.trades
    many = not newest and len(trades) > ALL_SHOWN
    cost = [run.account_cost.trade] if run.account_cost else []
    drawn = [_lowest(trades), _highest(trades), *cost] if many else trades
    shown = slice(None)
    if newest:
        ends = (trades[0]["entry_ts"], max(t["exit_ts"] for t in trades))
        first, last = np.searchsorted(run.bar_ts, ends)
        shown = slice(max(int(first) - ROOM, 0), int(last) + ROOM + 1)
    ts, close = run.bar_ts[shown], run.close[shown]
    levels = [t[key] for t in drawn for key in ("entry_price", "exit_price")]
    levels += [t["stop"] for t in drawn if t.get("stop") is not None]
    ticks = round_ticks(min(close.min(), *levels), max(close.max(), *levels))
    axes = axes_of(ts, ticks, noted)
    body = [
        *shades(run.known_falls, run.bar_ts, axes),
        *draw_axes(axes, ticks, plain_number),
        line(axes, ts, close, DARK),
        *([_entry_ticks(run, axes)] if many else []),
        *(_trade_mark(axes, trade) for trade in drawn),
    ]
    title = f"{'the newest ' if newest else ''}trades of run {run.rec.run}"
    return finish(run, title, body, _price_notes(run, trades, axes) if noted else None)


def _idle(run: Drawn, trades: Sequence[dict]) -> tuple[int, int]:
    """The longest time without a trade: from the start, between trades, or to the end."""
    older = run.trades[: -len(trades)]
    whole = not older
    # A trade that is not among the newest can still be open during them.
    since = [trades[0]["entry_ts"], *(trade["exit_ts"] for trade in older)]
    free = int(run.bar_ts[0]) if whole else max(since)
    spans = []
    for trade in trades:
        spans.append((free, trade["entry_ts"]))
        free = max(free, trade["exit_ts"])
    spans.append((free, int(run.bar_ts[-1]) if whole else free))
    return max(spans, key=lambda span: span[1] - span[0])


def _price_notes(run: Drawn, trades: Sequence[dict], axes: Axes) -> list[Note]:
    def out(trade: dict) -> Point:
        return axes.x(trade["exit_ts"]), axes.y(trade["exit_price"])

    name = counted(trades)
    if len(trades) < len(run.trades):
        name = f"The newest {name}"
    low, high = _lowest(trades), _highest(trades)
    first, last = _idle(run, trades)
    notes = [
        Note(count_words(name, [t["pnl"] for t in trades])),
        Note(extreme_words(run, low), out(low)) if low["pnl_pct"] < 0 else Note("No trade lost."),
        Note(extreme_words(run, high), out(high))
        if high["pnl_pct"] > 0
        else Note("No trade gained."),
    ]
    cost = run.account_cost
    if cost and cost.trade in trades:
        notes.append(Note(cost.say(), out(cost.trade)))
    if last > first:
        at = int(np.searchsorted(run.bar_ts, (first + last) // 2))
        words = f"Longest time without a trade: {count_days(last - first)}, "
        place = (axes.x(run.bar_ts[at]), axes.y(run.close[at]))
        notes.append(Note(f"{words}{day(first)} to {day(last)}.", place))
    else:
        notes.append(Note("There was no time without a trade."))
    held = max(trades, key=lambda t: t["exit_ts"] - t["entry_ts"])
    entry = (axes.x(held["entry_ts"]), axes.y(held["entry_price"]))
    length = count_days(held["exit_ts"] - held["entry_ts"])
    return [*notes, Note(f"Longest held: {length}, from {day(held['entry_ts'])}.", entry)]


# --- what the page takes from here ---------------------------------------------------------------


def why_no_trades(run: Drawn) -> str:
    """Why the trades cannot be drawn; empty when they can."""
    if not run.trades:
        return f"Run {run.rec.run} made no trades, so there is no trade to draw."
    if any(t.get(key) is None for t in run.trades for key in ("entry_price", "exit_price")):
        return f"Run {run.rec.run} was recorded before trade prices were kept. Run the test again."
    return ""


def _no_trades(run: Drawn, _noted: bool) -> str:
    raise NoPicture(why_no_trades(run))


def _price_lines(run: Drawn) -> list[str]:
    empty = run.held[1]
    return [marks_words(run, run.trades), *([empty_line(empty)] if empty else [])]


def _tick_lines(run: Drawn) -> list[str]:
    drawn = "the largest loss and the largest gain"
    if run.account_cost:
        drawn = "the largest loss, the largest gain and the one that cost the account most"
    return [TICKS.format(drawn), *_price_lines(run)]


def _newest_lines(run: Drawn) -> list[str]:
    return [marks_words(run, run.trades[-NEWEST:])]


def trade_pictures(run: Drawn) -> list[Picture]:
    """The pictures of the trades and of the rolling Sharpe, as this run needs them."""
    if why_no_trades(run):
        return [Picture("Trades", _no_trades), rolling_picture()]
    price = [Picture("Trades on the price", _price, _price_lines)]
    if len(run.trades) > ALL_SHOWN:
        newest = partial(_price, newest=True)
        price = [
            Picture("Every entry on the price", _price, _tick_lines),
            Picture(f"The newest {NEWEST} trades on the price", newest, _newest_lines),
        ]
    dots = Picture("Worst point against best point", dots_picture, under=dot_lines)
    return [*price, dots, rolling_picture()]


def trade_facts(run: Drawn) -> list[str]:
    """The largest loss and, when it is another, the trade that cost the account most; without a
    loss the largest gain."""
    if why_no_trades(run):
        return []
    low, high = _lowest(run.trades), _highest(run.trades)
    if low["pnl_pct"] < 0:
        cost = run.account_cost
        return [extreme_words(run, low), *([cost.say()] if cost else [])]
    said = [extreme_words(run, high)] if high["pnl_pct"] > 0 else []
    return [" ".join(["No trade lost.", *said])]
