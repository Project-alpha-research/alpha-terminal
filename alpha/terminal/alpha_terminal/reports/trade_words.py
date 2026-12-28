"""The sentences and the small marks that the pictures of the trades share.

Why it is built this way: the price with its trades and the dots of the trades are two pictures of
one run, in two files. A count, a colour or a loss must read the same in both, so it is made here.
"""

from __future__ import annotations

from collections.abc import Sequence

from alpha_terminal.anatomy import OPEN_TOLERANCE
from alpha_terminal.reports.result_charts import Drawn
from alpha_terminal.reports.svg import BLUE, GREY, RED
from alpha_terminal.text import day

MARKS = (
    "The line is the close. A triangle is an entry, up for long and down for short, and a dot is "
    "an exit. Blue gained and red lost."
)
STOPS = "A short red line at an entry is its planned stop."
NO_SALE = "The test does not sell at a planned stop by itself; the script decides each exit."

Point = tuple[float, float]


def tone(pnl: float) -> str:
    return BLUE if pnl > 0 else RED if pnl < 0 else GREY


def stroke(ends: Sequence[Point], colour: str, width: float) -> str:
    (x1, y1), (x2, y2) = ends
    return (
        f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{colour}" stroke-width="{width}"/>'
    )


def circle(at: Point, radius: float, look: str) -> str:
    return f'<circle cx="{at[0]:.1f}" cy="{at[1]:.1f}" r="{radius}" {look}/>'


def counted(trades: Sequence[object]) -> str:
    return "1 trade" if len(trades) == 1 else f"{len(trades):,} trades"


def count_words(name: str, results: Sequence[float]) -> str:
    gained, lost = (sum(sign * pnl > 0 for pnl in results) for sign in (1, -1))
    return f"{name}: {gained} gained, {lost} lost."


def after(run: Drawn) -> str:
    return "after costs" if run.rec.cost_pct > 0 else "not after costs"


def extreme_words(run: Drawn, trade: dict) -> str:
    """The largest loss or gain; it says of what, when a percent of the account stands beside it."""
    kind = "loss" if trade["pnl_pct"] < 0 else "gain"
    whole = " of the trade" if run.account_cost else ""
    return (
        f"Largest {kind}: {trade['pnl_pct']:+.1f}%{whole} {after(run)}, "
        f"{day(trade['entry_ts'])} to {day(trade['exit_ts'])}."
    )


def _beyond(trade: dict) -> bool:
    """Whether the trade left at a worse price than its planned stop."""
    if trade.get("stop") is None:
        return False
    way = 1 if trade["direction"] == "long" else -1
    return way * (trade["stop"] - trade["exit_price"]) > OPEN_TOLERANCE * trade["stop"]


def marks_words(run: Drawn, trades: Sequence[dict]) -> str:
    """What the marks of a picture of these trades mean."""
    if all(trade.get("stop") is None for trade in run.trades):
        return MARKS
    said, past = f"{MARKS} {STOPS}", [trade for trade in trades if _beyond(trade)]
    if not past:
        return said
    return (
        f"{said} {NO_SALE} {counted(past)} left beyond {'its' if len(past) == 1 else 'their'} stop."
    )
