"""One very bad day, put at the worst moment of a recorded run.

Why it is built this way: a bad day at the end of a run seldom changes its worst fall; the same day
just after a high, with a full position and a slide still to come, does. So the day is tried on
every bar. One pass is enough: the worst fall with the day on bar j depends only on the highest
account before j, the lowest account from j on, and the size held over the close before j. The
extra move comes on top of that bar's own move, and the returns after it stay the same in percent.

The run stores no sizes, so its script is run once more on its own bars, as inner work. The worst
moment is found by looking back: this is a reading of a finished run and never a signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alpha_terminal.engine.recorded import Recorded, RecordedError, Rerun, rerun
from alpha_terminal.text import day

LOOKS_BACK = "The worst moment is found by looking back."
NEVER_HELD = "This run never held a position over a close."
OTHER_TIMES = (
    "One day at the worst moment: not read, because this script changes the times of its bars. "
    "Leave `ts` as it is and test again."
)
BALANCED = (
    "The long and the short positions of this run were of one value at every close, so one more "
    "very bad day would have taken nothing."
)


@dataclass(frozen=True)
class Shocked:
    fall: float  # the worst fall with the extra day, 1.0 is the whole account
    without: float  # the worst fall as it was
    bar: int | None  # where the extra day hurts most; None when it deepens nothing
    all_gone: bool  # the extra day alone is as large as the account


def held_over_close(again: Rerun, close: np.ndarray) -> np.ndarray:
    """For each bar, the net value held over the close before it, over the account at that close.

    `close` holds the closes of the bars in `again.ts`. Long is above 0 and short below. An account
    at or below 0 holds nothing that a move could take.
    """
    value = np.zeros(len(close))
    for trade in again.trades:
        span = slice(trade._entry_i, trade._exit_i)  # type: ignore[attr-defined]
        sign = 1.0 if trade.direction == "long" else -1.0
        value[span] += sign * trade.qty * close[span]
    alive = again.equity > 0
    share = np.where(alive, value / np.where(alive, again.equity, 1.0), 0.0)
    return np.r_[0.0, share[:-1]]


def worst_with(equity: np.ndarray, size: np.ndarray, shock: float, start: float) -> Shocked:
    """The largest worst fall when one bar moves `shock` more against the position.

    `size` is the position into each bar as a share of the account, and `start` the capital.
    """
    high = np.maximum.accumulate(np.r_[start, equity])
    without = min(1.0, max(0.0, float((1 - equity / high[1:]).max())))
    if len(equity) < 2:
        return Shocked(without, without, None, False)
    lowest = np.minimum.accumulate(equity[::-1])[::-1]
    taken = shock * np.abs(size)
    # Bar 0 is left out: nothing is held into it. high[j] is the highest account up to bar j - 1.
    falls = 1 - (1 - taken[1:]) * lowest[1:] / high[1:-1]
    bar = int(falls.argmax()) + 1
    found = min(1.0, float(falls[bar - 1]))
    if found <= without or not np.any(taken > 0):
        return Shocked(without, without, None, False)
    return Shocked(found, without, bar, bool(taken[bar] >= 1))


def _own_worst(rec: Recorded, size: np.ndarray) -> tuple[float, str]:
    """The market's largest one-bar move against the sides the run took, and its day."""
    moves = rec.bars["close"].pct_change().to_numpy()[1:]
    if not (size < 0).any():
        against = -moves
    elif not (size > 0).any():
        against = moves
    else:
        against = np.abs(moves)
    if not len(against) or not np.nanmax(against) > 0:
        return 0.0, ""
    at = int(np.nanargmax(against))
    return float(against[at]), day(rec.bars["ts"].iloc[at + 1])


def _sentence(lead: str, unit: str, found: Shocked, ts: np.ndarray) -> str:
    if found.bar is None:
        return f"{lead}: at no moment would it have made the worst fall of {found.fall:.1%} deeper."
    if found.all_gone:
        return f"{lead}, on {day(ts[found.bar])}. Such a {unit} would have taken the whole account."
    return (
        f"{lead}, on {day(ts[found.bar])}: worst fall {found.fall:.1%} "
        f"(without it {found.without:.1%})."
    )


def shock_reading(rec: Recorded, shock_pct: float) -> tuple[list[str], dict]:
    """The sentences and the figures of the named day and of the market's own worst day."""
    try:
        again = rerun(rec)
    except RecordedError as problem:
        return [f"One day at the worst moment: not read. {problem}"], {}
    closes = dict(zip(rec.bars["ts"].astype("int64"), rec.bars["close"], strict=True))
    if any(int(t) not in closes for t in again.ts):
        return [OTHER_TIMES], {}
    size = held_over_close(again, np.array([closes[int(t)] for t in again.ts], dtype="float64"))
    if not np.any(size):
        over_a_close = any(t.exit_ts > t.entry_ts for t in again.trades)
        return [BALANCED if over_a_close else NEVER_HELD], {}
    unit = "day" if rec.market[1] in ("1d", "") else "bar"
    own, own_day = _own_worst(rec, size)
    named = worst_with(again.equity, size, shock_pct / 100, rec.capital)
    lead = f"One extra {unit} {shock_pct:g}% against the position, at the worst moment"
    lines = [_sentence(lead, unit, named, again.ts)]
    figures = {"named": _figures(named, shock_pct / 100, again.ts)}
    if own > 0:
        found = worst_with(again.equity, size, own, rec.capital)
        lead = f"The same with the market's own worst {unit} for this run ({own:.1%} on {own_day})"
        lines.append(_sentence(lead, unit, found, again.ts))
        figures["market"] = {**_figures(found, own, again.ts), "seen_on": own_day}
    return [*lines, LOOKS_BACK], figures


def _figures(found: Shocked, shock: float, ts: np.ndarray) -> dict:
    return {
        "shock": shock,
        "worst_fall": found.fall,
        "without": found.without,
        "on": None if found.bar is None else day(ts[found.bar]),
        "all_gone": found.all_gone,
    }
