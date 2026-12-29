"""Completed daily bars for each market: fetch, clean, and line up in one panel.

Day definition: "Bars are UTC days. A stock's close is its last trade before 00:00 UTC, extended
hours included." (`DAY_DEFINITION`). Every Home reading rests on these bars, so each cleaning step
exists to keep one known fault out of a reading, and each fault is recorded as a bit in `findings`
so the owner sees which markets had it.

The steps, in order, and why:
1. Drop bars not stamped 00:00 UTC (`MISPLACED`). A daily bar is stamped at its open; any other
   time is not a day bar and would shift the calendar.
2. Keep the last row of a repeated day (`DUPLICATE`). The later row is the provider's correction.
3. Sort ascending. Every later step, and every reading, assumes time runs forward.
4. Drop the forming bar. Its close is not final, and reading it would use a value not yet known.
5. Drop Saturday and Sunday bars of stocks and ETFs only (`WEEKEND_DROPPED`). Theirs are stub
   bars with no real trading; they are counted, not a finding. A Sunday bar of a currency, a
   future or a commodity is real trading and stays. For the same two classes, also drop a bar on a
   weekday when the US exchanges were closed (`research.us_calendar`), counted apart: a rule that
   counts bars would be off by one there. A day outside the calendar's years stays.
6. Drop a missing or non-positive close (`BAD_CLOSE`). Returns and logs cannot use it.
7. Flag a hole longer than `GAP_DAYS` days (`GAP`). A reading across a hole is not a daily one.
8. Flag a one-day move over 50% up or 30% down for stocks and ETFs (`JUMP_FOUND`). Prices are
   split-adjusted backward, so a jump that large is most likely a split the provider did not adjust.
   The fall has the lower limit: a 2-for-1 split is -50% plus the market's move of that day, so a
   limit of 50% misses it on each rising day. 30% also finds most 3-for-2 splits.
9. Flag fewer than `MIN_BARS` bars (`SHORT`). The market gets no readings.

The panel keeps each market's own bars. Where a market has no bar on a union day the cell is NaN,
and `Panel.series` returns the market's own column so a stock never sees a crypto weekend row.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from alpha_terminal.home.universe import WEEKEND_DROPPED, Market
from alpha_terminal.research.us_calendar import (
    FIRST,
    LAST,
    closed_weekdays,
    days_of,
    planned_sessions,
    sessions,
)
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

# The plan allows 60 calls a minute for the owner's key, and the terminal itself (the chart, the
# widgets) uses the same key. The scan keeps to 40 so the owner's screen still loads.
CALLS_PER_MINUTE = 40
# The most rows one request gives; the plan's 120 months of daily bars are fewer.
ALL_BARS = 5000
# One slow answer is one market's trouble; this many in a row say that the terminal hangs, and each
# further market would cost the client's whole time limit.
SLOW_IN_A_ROW = 3
# Shorter than this, no reading is made. The crash flag needs two years of bars
# (`bars_per_year`) and stays empty until it has them.
MIN_BARS = 300
GAP_DAYS = 7
JUMP_UP = 0.5
JUMP_DOWN = 0.3
JUMP_WORDS = f"over {JUMP_UP:.0%} up or {JUMP_DOWN:.0%} down"
DAY_DEFINITION = (
    "Bars are UTC days. "
    "A stock's close is its last trade before 00:00 UTC, extended hours included."
)
# The two lines a Home page carries once (status widget, daily brief); no other widget draws them.
NO_EDGE_LINE = "Readings; no tested edge."
FOOTER_LINE = "UTC daily bars; last bar {day}; survivors only."
DUPLICATE = 1
MISPLACED = 2
BAD_CLOSE = 4
GAP = 8
SHORT = 16
JUMP_FOUND = 32
FINDING_SENTENCES: dict[int, str] = {
    DUPLICATE: "{symbol}: doubled days were removed from its bars.",
    MISPLACED: "{symbol}: bars at a time other than 00:00 UTC were removed.",
    BAD_CLOSE: "{symbol}: bars with a missing or non-positive close were removed.",
    GAP: "{symbol}: its bars have a hole longer than 7 days.",
    SHORT: "{symbol}: fewer than 300 completed bars, so it has no readings.",
    JUMP_FOUND: (
        f"{{symbol}}: a one-day move {JUMP_WORDS}. Check for a split that is not adjusted."
    ),
}
# Said in place of the `SHORT` sentence where the number of bars is known (`alpha_short_history`).
SHORT_SENTENCE = "{symbol}: needs {needed} bars, has {bars}."
_FIELDS = ("open", "high", "low", "close")
_COLUMNS = ["open", "high", "low", "close", "volume"]
_WINDOW_SECONDS = 60.0
# A market with a Sunday bar has six bars a week. A class not named here has five: 252 and 21.
_BARS_PER_YEAR = {"crypto": 365, "forex": 313, "futures": 313, "commodity": 313}
_BARS_PER_MONTH = {"crypto": 30, "forex": 26, "futures": 26, "commodity": 26}
_SUNDAY_BAR = frozenset({"forex", "futures", "commodity"})
# No calendar is kept for the markets that are no stock, fund or coin; beside the weekend they count
# as resting on these two days (month, day).
_REST_DAYS = frozenset({(12, 25), (1, 1)})


def footer_line(day: pd.Timestamp | None) -> str:
    """The line with the day of the newest bar, or without that part when no bar was read."""
    if day is None:
        return FOOTER_LINE.replace(" last bar {day};", "")
    return FOOTER_LINE.format(day=day.strftime("%Y-%m-%d"))


def bars_per_year(asset_class: str) -> int:
    return _BARS_PER_YEAR.get(asset_class, 252)


def bars_per_month(asset_class: str) -> int:
    return _BARS_PER_MONTH.get(asset_class, 21)


def last_completed_day(now: datetime) -> pd.Timestamp:
    """The UTC day before the day that holds `now`, as a naive midnight."""
    if now.tzinfo is None:
        raise ValueError("`now` needs a time zone; a UTC day cannot be told from a naive time.")
    today = pd.Timestamp(now.astimezone(UTC).date())
    return today - pd.Timedelta(days=1)


class Pacer:
    """Keeps calls to at most `calls_per_minute` in any 60 seconds.

    With `rest_after`, a call that took longer than that many seconds is followed by a wait as long
    as the call: a slow answer says the owner's own pages are waiting for the same terminal.
    """

    def __init__(
        self,
        calls_per_minute: int = CALLS_PER_MINUTE,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        rest_after: float | None = None,
    ) -> None:
        self._limit = calls_per_minute
        self._clock = clock
        self._sleep = sleep
        self._rest_after = rest_after
        self._rest = 0.0
        self._calls: deque[float] = deque()

    def at(self, calls_per_minute: int, *, rest_after: float | None = None) -> Pacer:
        """A pacer with another rate that still counts the calls this one made."""
        other = Pacer(calls_per_minute, clock=self._clock, sleep=self._sleep, rest_after=rest_after)
        other._calls = self._calls
        return other

    def wait(self) -> None:
        if self._rest:
            self._sleep(self._rest)
            self._rest = 0.0
        self._forget_old()
        # More than one too many when the calls before were made at a higher rate (`at`).
        too_many = len(self._calls) - self._limit + 1
        if too_many > 0:
            last_to_leave = self._calls[too_many - 1]
            self._sleep(max(0.0, _WINDOW_SECONDS - (self._clock() - last_to_leave)))
            for _ in range(too_many):
                self._calls.popleft()
        self._calls.append(self._clock())

    def done(self) -> None:
        """The call that `wait` let through has ended."""
        took = self._clock() - self._calls[-1]
        if self._rest_after is not None and took > self._rest_after:
            self._rest = took

    def _forget_old(self) -> None:
        now = self._clock()
        while self._calls and now - self._calls[0] >= _WINDOW_SECONDS:
            self._calls.popleft()


def fetch_daily_bars(
    api: TerminalApi, symbol: str, pacer: Pacer, *, limit: int = ALL_BARS, provider: str = "lse"
) -> pd.DataFrame:
    """The newest `limit` bars in one call, in the order the terminal sent them.

    `provider` "userdata" reads a file in My Data; there a `limit` of 0 gives the whole file.
    """
    pacer.wait()
    try:
        answer = api.get(
            "/api/candles",
            {"provider": provider, "symbol": symbol, "timeframe": "1d", "limit": limit},
        )
    finally:
        pacer.done()
    candles = answer.get("candles") or []
    if not candles:
        return pd.DataFrame(columns=_COLUMNS, dtype=float, index=pd.DatetimeIndex([]))
    table = pd.DataFrame(candles, columns=["ts", *_COLUMNS])
    frame = table[_COLUMNS].astype(float)
    frame.index = pd.to_datetime(table["ts"], unit="s")
    return frame


def count_slow(error: TerminalApiError, before: int) -> int:
    """The slow markets in a row, `before` and this one; 0 when the terminal refused in time.

    Raises `error` when the next market would fail the same way: the terminal is gone, or hangs.
    """
    if not error.slow:
        if error.status is None:
            raise error
        return 0
    if before + 1 >= SLOW_IN_A_ROW:
        raise error
    return before + 1


@dataclass(frozen=True)
class CleanBars:
    frame: pd.DataFrame
    findings: int
    dropped: dict[str, int]


def on_weekend(days: pd.DatetimeIndex) -> np.ndarray:
    return days.day_of_week >= 5


def without_closed_days(bars: pd.DataFrame, asset_class: str | None) -> pd.DataFrame:
    """Bars with a `ts` column, without the days on which a stock or a fund did not trade.

    For a caller that wrote the class down earlier: the cleaner keeps these bars when the terminal
    cannot say the class today.
    """
    if asset_class not in WEEKEND_DROPPED:
        return bars
    days = days_of(bars)
    return bars[~(on_weekend(days) | closed_weekdays(days))]


def _at_rest(day: pd.Timestamp, *, sunday_bar: bool = False) -> bool:
    """Does a market that is no stock, fund or coin rest on this day?"""
    weekend = (5,) if sunday_bar else (5, 6)
    return day.day_of_week in weekend or (day.month, day.day) in _REST_DAYS


def last_day_traded(day: pd.Timestamp, asset_class: str | None) -> pd.Timestamp:
    """The last day up to and including `day` on which a market of this class traded.

    A class that is not known counts as one that rests at the weekend. A market that does have a bar
    on a day of rest is not harmed: its bar is newer than the day given here.
    """
    if asset_class == "crypto":
        return day
    if asset_class in WEEKEND_DROPPED:
        if day <= pd.Timestamp(LAST):
            held = sessions(FIRST, f"{day:%Y-%m-%d}")
            if len(held):
                return held[-1]
        return pd.offsets.BDay().rollback(day)
    while _at_rest(day):
        day -= pd.Timedelta(days=1)
    return day


def next_day_traded(day: pd.Timestamp, asset_class: str | None) -> pd.Timestamp:
    """The day after `day` on which a market of this class is planned to trade.

    A closing at short notice was not known on `day`, so the planned sessions are read. A coin gets
    the next calendar day, and a class with a Sunday bar can get a Sunday.
    """
    after = day + pd.Timedelta(days=1)
    if asset_class == "crypto":
        return after
    if asset_class in WEEKEND_DROPPED:
        if day >= pd.Timestamp(FIRST):
            plan = planned_sessions()
            at = plan.searchsorted(day, side="right")
            if at < len(plan):
                return plan[at]
        return pd.offsets.BDay().rollforward(after)
    while _at_rest(after, sunday_bar=asset_class in _SUNDAY_BAR):
        after += pd.Timedelta(days=1)
    return after


def clean_daily_bars(raw: pd.DataFrame, asset_class: str, now: datetime) -> CleanBars:
    if now.tzinfo is None:
        raise ValueError("`now` needs a time zone; a UTC day cannot be told from a naive time.")
    now_utc = pd.Timestamp(now.astimezone(UTC).replace(tzinfo=None))
    findings = 0
    frame = raw
    at_midnight = frame.index == frame.index.normalize()
    misplaced = int((~at_midnight).sum())
    frame = frame[at_midnight]
    if misplaced:
        findings |= MISPLACED
    repeated = frame.index.duplicated(keep="last")
    duplicate = int(repeated.sum())
    frame = frame[~repeated].sort_index()
    if duplicate:
        findings |= DUPLICATE
    forming = frame.index + pd.Timedelta(days=1) > now_utc
    frame = frame[~forming]
    weekend = closed_day = 0
    if asset_class in WEEKEND_DROPPED:
        stub, closed = on_weekend(frame.index), closed_weekdays(frame.index)
        weekend, closed_day = int(stub.sum()), int(closed.sum())
        frame = frame[~(stub | closed)]
    # NaN fails the comparison, so one test drops both a missing and a non-positive close.
    good = frame["close"] > 0
    bad_close = int((~good).sum())
    frame = frame[good]
    if bad_close:
        findings |= BAD_CLOSE
    findings |= _shape_findings(frame, asset_class)
    dropped = {
        "misplaced": misplaced,
        "duplicate": duplicate,
        "forming": int(forming.sum()),
        "weekend": weekend,
        "closed_day": closed_day,
        "bad_close": bad_close,
    }
    return CleanBars(frame=frame, findings=findings, dropped=dropped)


@dataclass(frozen=True)
class Fault:
    """A gap (`day` is the last bar before it, `size` its days) or a jump (`day` is the day of the
    new close, `size` the change as a fraction)."""

    day: pd.Timestamp
    size: float


def gaps_and_jumps(frame: pd.DataFrame) -> tuple[list[Fault], list[Fault]]:
    """Every gap and every jump in cleaned daily bars, oldest first, on any market.

    The one place that holds the rule: Home, the engine and Setup Lab all read it here. Which
    markets a jump is worth a flag on is the caller's choice.
    """
    steps = frame.index.to_series().diff()
    wide = steps > pd.Timedelta(days=GAP_DAYS)
    moves = frame["close"].pct_change()
    gaps = [Fault(end - step, step.days) for end, step in steps[wide].items()]
    # Rounded, because 70 / 100 - 1 is a hair below -0.3 and exactly at the limit is not over it.
    level = moves.round(9)
    found = moves[(level > JUMP_UP) | (level < -JUMP_DOWN)]
    jumps = [Fault(day, float(move)) for day, move in found.items()]
    return gaps, jumps


def _shape_findings(frame: pd.DataFrame, asset_class: str) -> int:
    """Faults that are reported and left in the bars: holes, jumps and too little history."""
    found = 0
    gaps, jumps = gaps_and_jumps(frame)
    if gaps:
        found |= GAP
    if asset_class in ("stock", "etf") and jumps:
        found |= JUMP_FOUND
    if len(frame) < MIN_BARS:
        found |= SHORT
    return found


@dataclass(frozen=True)
class Panel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    classes: Mapping[str, str]

    def series(self, field: str, symbol: str) -> pd.Series:
        """The market's own bars: its column with the days it has no bar removed."""
        if field not in _FIELDS:
            raise ValueError(f"Unknown field {field!r}; use one of {', '.join(_FIELDS)}.")
        return getattr(self, field)[symbol].dropna()


def build_panel(cleaned: Mapping[Market, CleanBars]) -> Panel:
    kept = {m: c.frame for m, c in cleaned.items() if not c.findings & SHORT}
    index = pd.DatetimeIndex([])
    for frame in kept.values():
        index = index.union(frame.index)
    fields = {
        field: pd.DataFrame(
            {m.symbol: f[field].reindex(index) for m, f in kept.items()}, index=index
        )
        for field in _FIELDS
    }
    return Panel(**fields, classes={m.symbol: m.asset_class for m in kept})
