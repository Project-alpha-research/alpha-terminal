"""Six known market falls, and what a recorded run did in each of them.

Why it is built this way: made-up paths say what could happen, and a real fall says what did. The
table holds the best-known falls of the S&P 500 since 2000 and one of Bitcoin, from the highest to
the lowest close. It is the only such table here, so a text and a picture cannot disagree, and no
window is ever added because of its result. The dates have hindsight: nobody knew them before, and
each text that uses them must say so.

The figures come from the stored returns, trades and bars; nothing is rerun. A window runs from the
close of its first day to the close of its last day, so no bar after it can change its figures.
The market is holding it, so on bars with dividends each one is put back, as in `benchmarks`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from alpha_terminal.engine.benchmarks import dividends_put_back
from alpha_terminal.engine.recorded import Recorded
from alpha_terminal.text import day

DAY = 86400
SATURDAYS = 0.1  # a market that trades on Saturdays has one bar in seven there
HINDSIGHT = "These windows were named after they happened. Nobody knew the dates before."


@dataclass(frozen=True)
class Window:
    name: str
    first: str  # the day of the highest close
    last: str  # the day of the lowest close
    crypto_only: bool = False

    @property
    def opens(self) -> int:
        """The end of the first day in epoch seconds: a bar at or after it lies inside."""
        return _midnight(self.first) + DAY

    @property
    def closes(self) -> int:
        """The end of the last day in epoch seconds: a bar before it still lies inside."""
        return _midnight(self.last) + DAY


def _midnight(date: str) -> int:
    return int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=UTC).timestamp())


WINDOWS = (
    Window("2000 to 2002 fall", "2000-03-24", "2002-10-09"),
    Window("2008 crisis", "2007-10-09", "2009-03-09"),
    Window("2011 fall", "2011-04-29", "2011-10-03"),
    Window("Early 2020", "2020-02-19", "2020-03-23"),
    Window("2022 fall", "2022-01-03", "2022-10-12"),
    Window("2022 crypto fall", "2021-11-08", "2022-11-21", crypto_only=True),
)


@dataclass(frozen=True)
class Replay:
    """One window and what happened in it; the figures are None when the run has none there."""

    window: Window
    why_not: str = ""  # why there are no figures
    part: str = ""  # which part of the window the run covers, empty for all of it
    market: float | None = None  # close to close
    strategy: float | None = None
    worst_fall: float | None = None  # of the account inside the window
    held: float | None = None  # the share of bars with a position
    out: bool = False  # no trade was open at any time in the window

    def line(self) -> str:
        dates = f"{self.window.first} to {self.window.last}"
        name = f"{self.window.name} ({'; '.join(filter(None, (dates, self.part)))})"
        if self.why_not:
            return f"{name}: {self.why_not}."
        held = "no position" if self.out else f"a position on {self.held:.0%} of bars"
        return (
            f"{name}: market {_pct(self.market)}, strategy {_pct(self.strategy)}, "
            f"worst fall {_pct(self.worst_fall)}, {held}."
        )


def _pct(value: float) -> str:
    # Adding 0.0 turns a rounded -0.0 into 0.0.
    return f"{round(value * 100, 1) + 0.0:.1f}%"


def windows_of(symbol: str, ts: Sequence[int]) -> tuple[Window, ...]:
    """The windows that count for a market; `ts` are the times of its bars.

    The name alone does not tell a coin: currencies, metals and indices are written with a "/" too.
    Only coins trade on Saturdays.
    """
    days = np.asarray(ts, dtype="int64") // DAY
    # The epoch began on a Thursday, which is day 3 of a week that starts on Monday.
    crypto = "/" in symbol and len(days) > 0 and np.mean((days + 3) % 7 == 5) > SATURDAYS
    return tuple(w for w in WINDOWS if crypto or not w.crypto_only)


def replay(rec: Recorded) -> list[Replay]:
    """What the run and its market did in each window of that market, in the order of the table."""
    ts = rec.bars["ts"].to_numpy(dtype="int64")
    return [_replay_one(rec, ts, window) for window in windows_of(rec.market[0], ts)]


def _replay_one(rec: Recorded, ts: np.ndarray, window: Window) -> Replay:
    inside = np.flatnonzero((ts >= window.opens) & (ts < window.closes))
    if not len(inside):
        if ts[0] >= window.closes:
            return Replay(window, f"no bars (this run starts on {day(ts[0])})")
        if ts[-1] < window.opens:
            return Replay(window, f"no bars (this run ends on {day(ts[-1])})")
        return Replay(window, "no bars (a hole in the bars of this run)")
    whole_start, whole_end = ts[0] < window.opens, ts[-1] >= window.closes - DAY
    # The move into the first bar inside needs the close before it.
    if not whole_start:
        inside = inside[1:]
    if not len(inside):
        return Replay(window, "one bar only, so there is no move to show")
    from_ = "" if whole_start else f"from {day(ts[0])}"
    to = "" if whole_end else f"to {day(ts[-1])}"
    part = f"in part, {' '.join(p for p in (from_, to) if p)}" if from_ or to else ""
    return _figures(rec, ts, window, inside, part)


def _figures(
    rec: Recorded, ts: np.ndarray, window: Window, inside: np.ndarray, part: str
) -> Replay:
    first, last = int(ts[inside[0]]), int(ts[inside[-1]])
    times = np.array(rec.result["ts"], dtype="int64")
    returns = np.array(rec.result["returns"], dtype="float64")
    if ((times < first) & (returns <= -1)).any():
        return Replay(window, "the account was already gone")
    equity = np.r_[1.0, np.cumprod(1.0 + returns[(times >= first) & (times <= last)])]
    # A leveraged run can owe more than it had; the account is gone at 100%.
    fall = min(1.0, float((1.0 - equity / np.maximum.accumulate(equity)).max()))
    held = np.zeros(len(ts), dtype=bool)
    trades = rec.result["trades"]
    for trade in trades:
        held |= (ts >= trade["entry_ts"]) & (ts < trade["exit_ts"])
    close = dividends_put_back(rec.bars)["close"].to_numpy(dtype="float64")
    return Replay(
        window,
        part=part,
        market=float(close[inside[-1]] / close[inside[0] - 1] - 1),
        strategy=max(-1.0, float(equity[-1] - 1)),
        worst_fall=fall,
        held=float(held[inside].mean()),
        out=not any(t["entry_ts"] <= last and t["exit_ts"] >= first for t in trades),
    )
