"""The trades of a recorded run in pictures.

Why it is built this way: a list of trades hides when they came and what the price did meanwhile.
The marks stand on the market's own closes, at the prices the run stored, and each mark holds its
figures as a title, so that nothing has to be read off an axis. With many trades one picture shows
where all of them began and a second one the newest forty; the largest loss is never left out.
Everything is read from records, so nothing here writes a ledger row or adds a try.

Prompt: "Show me the trades of run 12 on the chart, and the worst one."
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from alpha_terminal.anatomy import Excursion, worst_first
from alpha_terminal.engine.held import empty_line
from alpha_terminal.notebook import Line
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
    BLUE,
    DARK,
    GREY,
    RED,
    Axes,
    Note,
    draw_axes,
    line,
    round_ticks,
    svg_text,
    titled,
    value_marks,
)
from alpha_terminal.text import day

ALL_SHOWN, NEWEST = 60, 40  # trades
MOST_DOTS = 400
ROOM = 5  # bars drawn before and after the newest trades
MARKS = (
    "The line is the close. A triangle is an entry, up for long and down for short, and a dot is "
    "an exit. Blue gained and red lost."
)
STOPS = "A short red line at an entry is its planned stop."
TICKS = (
    "Each small mark under the line is an entry. Of the trades, only the largest loss and the "
    "largest gain are drawn here."
)
OWN_TEST = (
    "Dots describe finished trades. A stop chosen from this picture is a new idea and needs its "
    "own test."
)

Point = tuple[float, float]


def _tone(pnl: float) -> str:
    return BLUE if pnl > 0 else RED if pnl < 0 else GREY


def _stroke(ends: Sequence[Point], colour: str, width: float) -> str:
    (x1, y1), (x2, y2) = ends
    return (
        f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{colour}" stroke-width="{width}"/>'
    )


def _circle(at: Point, radius: float, look: str) -> str:
    return f'<circle cx="{at[0]:.1f}" cy="{at[1]:.1f}" r="{radius}" {look}/>'


def _counted(trades: Sequence[object]) -> str:
    return "1 trade" if len(trades) == 1 else f"{len(trades):,} trades"


def _count_words(name: str, results: Sequence[float]) -> str:
    gained, lost = (sum(sign * pnl > 0 for pnl in results) for sign in (1, -1))
    return f"{name}: {gained} gained, {lost} lost."


# --- the price with its trades -------------------------------------------------------------------


def _after(run: Drawn) -> str:
    return "after costs" if run.rec.cost_pct > 0 else "not after costs"


def _lowest(trades: Sequence[dict]) -> dict:
    return min(trades, key=lambda t: t["pnl_pct"])


def _highest(trades: Sequence[dict]) -> dict:
    return max(trades, key=lambda t: t["pnl_pct"])


def _extreme_words(run: Drawn, trade: dict) -> str:
    kind = "loss" if trade["pnl_pct"] < 0 else "gain"
    return (
        f"Largest {kind}: {trade['pnl_pct']:+.1f}% {_after(run)}, "
        f"{day(trade['entry_ts'])} to {day(trade['exit_ts'])}."
    )


def _trade_mark(axes: Axes, trade: dict) -> str:
    """A triangle at the entry, a dot at the exit, a thin line between, and the planned stop."""
    x, y = axes.x(trade["entry_ts"]), axes.y(trade["entry_price"])
    end = (axes.x(trade["exit_ts"]), axes.y(trade["exit_price"]))
    tone, up = _tone(trade["pnl"]), 1 if trade["direction"] == "long" else -1
    corners = f"{x:.1f},{y - 5 * up:.1f} {x - 4:.1f},{y + 3 * up:.1f} {x + 4:.1f},{y + 3 * up:.1f}"
    parts = [
        _stroke([(x, y), end], tone, 1),
        f'<polygon points="{corners}" fill="{tone}"/>',
        _circle(end, 2.5, f'fill="{tone}"'),
    ]
    if trade.get("stop") is not None:
        level = axes.y(trade["stop"])
        planned = _stroke([(x - 5, level), (x + 5, level)], RED, 1.5)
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
    drawn = [_lowest(trades), _highest(trades)] if many else trades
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

    name = _counted(trades)
    if len(trades) < len(run.trades):
        name = f"The newest {name}"
    low, high = _lowest(trades), _highest(trades)
    first, last = _idle(run, trades)
    notes = [
        Note(_count_words(name, [t["pnl"] for t in trades])),
        Note(_extreme_words(run, low), out(low)) if low["pnl_pct"] < 0 else Note("No trade lost."),
        Note(_extreme_words(run, high), out(high))
        if high["pnl_pct"] > 0
        else Note("No trade gained."),
    ]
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


# --- the worst point against the best point ------------------------------------------------------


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


def _chosen(found: Sequence[Excursion]) -> list[int]:
    """The trades to draw: all, or the largest results either way; the largest loss is in."""
    if len(found) <= MOST_DOTS:
        return list(range(len(found)))
    size = np.abs([one.pnl_pct for one in found])
    kept = np.argsort(-size, kind="stable")[:MOST_DOTS].tolist()
    worst = int(worst_first(found)[0])
    return kept if worst in kept else [*kept[:-1], worst]


def _dots(run: Drawn, noted: bool) -> str:
    found = run.excursions
    scale, chosen = _Scale(found), _chosen(found)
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
        look = f'fill="{_tone(found[k].pnl)}" fill-opacity="0.6"'
        body.append(titled("dot", title, [_circle(at(k), 3.2, look)]))
    worst = int(worst_first(found)[0])
    x, y = at(worst)
    left = x > (axes.left + axes.right) / 2
    look = 'text-anchor="end"' if left else ""
    body.append(_circle((x, y), 6, f'class="ring" fill="none" stroke="{DARK}"'))
    label = svg_text(round(x + (-9 if left else 9), 1), y + 4, day(found[worst].entry_ts), look)
    body.append(label)
    notes = None
    if noted:
        notes, lines = _dot_notes(found, scale, axes, at, chosen)
        body += lines
    return finish(run, "best point (up) against worst point (right)", body, notes)


def _dot_notes(
    found: Sequence[Excursion],
    scale: _Scale,
    axes: Axes,
    at: Callable[[int], Point],
    chosen: Sequence[int],
) -> tuple[list[Note], list[str]]:
    """The notes, and a faint line at each of the two levels that most trades kept to."""
    results = np.array([one.pnl for one in found])
    gained, lost = results > 0, results < 0
    notes, lines = [Note(_count_words(_counted(found), results))], []
    if lost.any():
        worst = int(worst_first(found)[0])
        size, when = scale.say(scale.result[worst]), day(found[worst].entry_ts)
        notes.append(Note(f"Largest loss: {size}, in on {when}.", at(worst)))
        height = float(np.quantile(scale.best[lost], 0.9))
        y = axes.y(height)
        lines.append(_stroke([(axes.left, y), (axes.right, y)], RED, 0.8))
        words = f"9 in 10 of the trades that lost never rose above {scale.say(height)}."
        notes.append(Note(words, (axes.right - 10, y)))
    else:
        notes.append(Note("No trade lost."))
    if gained.any():
        depth = float(np.quantile(scale.worst[gained], 0.1))
        x = axes.x(-depth)
        lines.append(_stroke([(x, axes.top), (x, axes.bottom)], BLUE, 0.8))
        words = f"9 in 10 of the trades that gained never fell below {scale.say(depth)}."
        notes.append(Note(words, (x, axes.top + 10)))
    else:
        notes.append(Note("No trade gained."))
    given = int(np.argmax(scale.best - scale.result))
    words = (
        f"Gave back the most: {scale.say(scale.best[given])} at its best point, "
        f"{scale.say(scale.result[given])} at the end."
    )
    return [*notes, Note(words, at(given) if given in chosen else None)], lines


def _dot_lines(run: Drawn) -> list[Line]:
    found = run.excursions
    unit = "In R, the money risked between the entry and the stop."
    bare = [one for one in found if not one.risk]
    if bare:
        have = f"{_counted(bare)} {'has' if len(bare) == 1 else 'have'}"
        unit = f"In percent of the entry price, because {have} no usable stop on record."
    said = [f"{unit} Worst and best point are before costs, results are {_after(run)}."]
    if len(found) > MOST_DOTS:
        said.append(
            f"Drawn are the {MOST_DOTS} trades with the largest results either way, of "
            f"{len(found):,}."
        )
    return [Line(" ".join([*said, OWN_TEST]))]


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


def _marks(run: Drawn) -> str:
    planned = any(trade.get("stop") is not None for trade in run.trades)
    return f"{MARKS} {STOPS}" if planned else MARKS


def _price_lines(run: Drawn) -> list[str]:
    empty = run.held[1]
    return [_marks(run), *([empty_line(empty)] if empty else [])]


def trade_pictures(run: Drawn) -> list[Picture]:
    """The pictures of the trades and of the rolling Sharpe, as this run needs them."""
    if why_no_trades(run):
        return [Picture("Trades", _no_trades), rolling_picture()]
    price = [Picture("Trades on the price", _price, _price_lines)]
    if len(run.trades) > ALL_SHOWN:
        newest = partial(_price, newest=True)
        price = [
            Picture("Every entry on the price", _price, lambda run: [TICKS, *_price_lines(run)]),
            Picture(f"The newest {NEWEST} trades on the price", newest, lambda run: [_marks(run)]),
        ]
    dots = Picture("Worst point against best point", _dots, under=_dot_lines)
    return [*price, dots, rolling_picture()]


def trade_facts(run: Drawn) -> list[str]:
    """The one trade the owner asks for first; without a loss it is the largest gain."""
    if why_no_trades(run):
        return []
    low, high = _lowest(run.trades), _highest(run.trades)
    if low["pnl_pct"] < 0:
        return [_extreme_words(run, low)]
    said = [_extreme_words(run, high)] if high["pnl_pct"] > 0 else []
    return [" ".join(["No trade lost.", *said])]
