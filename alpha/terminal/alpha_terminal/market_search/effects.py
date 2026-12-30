"""The fixed list of `search_markets`: well-known simple effects, each with several settings.

Every rule is one column of True and False. True at bar i means: decided at the close of bar i, hold
from the open of bar i + 1 to the open of bar i + 2. So a hold of 5 days is five True bars, a signal
that comes again makes the trade last from there, and `in_out` of `ideas.steps` turns a column into
the trades that the engine runs. The list was fixed before any market was read. Do not add a rule
because one market shows it: each rule makes the luck number of all others a little worse.

Sources stand beside each group. L is a record of ideas/library/published, S is hunt/signals.py.
No rule reads a price level, only ratios, because our prices know later splits.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import chain
from typing import NamedTuple

import numpy as np
import pandas as pd

from alpha_terminal.hunt.signals import SIGNALS
from alpha_terminal.research.us_calendar import days_of, planned_sessions

HOLDS = (1, 2, 3, 5, 10, 20)
YEAR = 252
SAME_PLAN = 0.98  # a storm or a day of mourning is in no plan
PLAN_BARS = 500  # the first bars alone choose the plan, or a later bar could change an earlier rule
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = "January February March April May June July August September October November December"
MONTH_NAMES = MONTHS.split()


class Effect(NamedTuple):
    family: str
    words: str
    on: np.ndarray  # True at the close of a bar where the effect shows
    holds: tuple[int, ...]  # days held after it; (0,) is "for as long as it is true"


class Rule(NamedTuple):
    family: str
    words: str
    hold: int


# --- what the rules read ---------------------------------------------------------------------


class Bars:
    def __init__(self, df: pd.DataFrame) -> None:
        self.o, self.h, self.l, self.c = (
            df[k].astype(float) for k in ("open", "high", "low", "close")
        )
        self.v = df["volume"].astype(float) if "volume" in df else self.c * np.nan
        # Under the names that the signals of the hunt read.
        self.high, self.low, self.close, self.volume = self.h, self.l, self.c, self.v
        self.r = self.c.pct_change(fill_method=None).fillna(0.0)
        self.usual = self.r.rolling(60, min_periods=40).std().shift(1)  # known before the day
        self.gap = (self.o / self.c.shift(1) - 1) / self.usual
        self.place = ((self.c - self.l) / (self.h - self.l).where(self.h > self.l)).fillna(0.5)
        self.range = (self.h - self.l) / self.c
        self.much = self.v / self.v.rolling(50).mean().shift(1)

    def back(self, k: int) -> pd.Series:
        return self.c / self.c.shift(k) - 1

    def size(self, k: int) -> pd.Series:
        """The move over k days, in times the usual one."""
        return self.back(k) / (self.usual * np.sqrt(k))

    def mean(self, k: int) -> pd.Series:
        return self.c.rolling(k).mean()

    def swings(self, k: int) -> pd.Series:
        return self.r.rolling(k).std()

    def rsi(self, k: int) -> pd.Series:  # Wilder 1978
        up = self.r.clip(lower=0).ewm(alpha=1 / k, adjust=False).mean()
        down = (-self.r.clip(upper=0)).ewm(alpha=1 / k, adjust=False).mean()
        return 100 * up / (up + down).where(up + down > 0)


def own_place(x: pd.Series) -> pd.Series:
    """The place of a value among those of its own past year, as in hunt/signals.py."""
    return x.rolling(YEAR, min_periods=YEAR // 2).rank(pct=True)


# --- moments: a trade of a fixed length follows ----------------------------------------------
# Each gives (family, words, True on the day).


def moments_of_the_price(b: Bars) -> Iterator[tuple]:
    # L short-term-reversal, bounce-after-a-fall, big-move-by-volume; Lehmann 1990; Jegadeesh 1990.
    for k in (1, 2, 3, 5, 10, 20):
        for z in (1.0, 1.5, 2.0, 2.5):
            than = f"over {k} day{'' if k == 1 else 's'} of more than {z:g} times the usual move"
            yield "fall", f"a fall {than}", b.size(k) < -z
            yield "rise", f"a rise {than}", b.size(k) > z
    for x in (0.05, 0.10, 0.15, 0.20):
        yield (
            "fall",
            f"a close {x:.0%} under the 20-day high",
            b.c < (1 - x) * b.c.rolling(20).max(),
        )
    # Donchian; L 52-week-high, coin-nine-breakouts, ten-year-high-breakout.
    for k in (5, 10, 20, 50, 100, 250):
        high, low = b.c > b.c.shift(1).rolling(k).max(), b.c < b.c.shift(1).rolling(k).min()
        yield "new high", f"the highest close of {k} days", high
        yield "new low", f"the lowest close of {k} days", low
    # L three-down-closes; Connors and Alvarez 2009.
    for k in (2, 3, 4, 5):
        yield "run of days", f"{k} falling days in a row", (b.r < 0).rolling(k).sum() == k
        yield "run of days", f"{k} rising days in a row", (b.r > 0).rolling(k).sum() == k
    # L low-close-in-range.
    for x in (0.1, 0.2, 0.3):
        part = f"{x:.0%} of the day's range"
        yield "close in the range", f"a close in the lowest {part}", b.place < x
        yield "close in the range", f"a close in the highest {part}", b.place > 1 - x
    # Wilder 1978; Connors and Alvarez 2009; Bollinger.
    for k, lines in ((2, (5, 10, 20)), (5, (20, 30)), (14, (30, 40))):
        for x in lines:
            yield "oversold", f"an RSI of {k} days under {x}", b.rsi(k) < x
            yield "overbought", f"an RSI of {k} days over {100 - x}", b.rsi(k) > 100 - x
    for k in (10, 20, 50):
        far = (b.c - b.mean(k)) / b.c.rolling(k).std()
        for z in (1.5, 2.0):
            yield "oversold", f"a close {z:g} spreads under the {k}-day average", far < -z
            yield "overbought", f"a close {z:g} spreads over the {k}-day average", far > z


def moments_of_the_day(b: Bars) -> Iterator[tuple]:
    # Bulkowski; Caporale and Plastun 2017. Seen at the close of the day of the gap.
    for z in (0.5, 1.0, 1.5):
        yield "gap", f"a gap up of more than {z:g} times the usual move", b.gap > z
        yield "gap", f"a gap down of more than {z:g} times the usual move", b.gap < -z
    # L high-volume-premium, jump-on-heavy-volume; Gervais, Kaniel and Mingelgrin 2001.
    for x in (1.5, 2.0, 3.0):
        words = f"volume over {x:g} times its 50-day average"
        yield "volume", words, b.much > x
        yield "volume", f"a rising day on {words}", (b.much > x) & (b.r > 0)
        yield "volume", f"a falling day on {words}", (b.much > x) & (b.r < 0)
    for x in (0.5, 0.7):
        yield "volume", f"volume under {x:g} times its 50-day average", b.much < x
    # Crabel 1990; Bollinger.
    wide = b.range / b.range.rolling(20).mean().shift(1)
    inside = (b.h < b.h.shift(1)) & (b.l > b.l.shift(1))
    yield "day's range", "a day inside the day before", inside
    yield "day's range", "a range under half the usual", wide < 0.5
    for k in (4, 7):
        yield "day's range", f"the narrowest day of {k}", b.range <= b.range.rolling(k).min()
    for word, side in (("", True), ("rising ", b.r > 0), ("falling ", b.r < 0)):
        yield (
            "day's range",
            f"a {word}day with a range over 1.8 times the usual",
            (wide > 1.8) & side,
        )
    for short, long, x in ((5, 20, 0.5), (10, 60, 0.5), (10, 60, 0.65)):
        calm = b.swings(short) / b.swings(long) < x
        yield "day's range", f"{short}-day swings under {x:g} of the {long}-day ones", calm
    # L sweep-of-low, spring; Marshall, Young and Rose 2006.
    floor, top = b.l.shift(1).rolling(20).min(), b.h.shift(1).rolling(20).max()
    o1, c1 = b.o.shift(1), b.c.shift(1)
    back_up, back_down = (b.l < floor) & (b.c > floor), (b.h > top) & (b.c < top)
    yield "candle", "a low under the 20-day low and a close back above it", back_up
    yield "candle", "a high over the 20-day high and a close back under it", back_down
    up, down = (c1 < o1) & (b.o <= c1) & (b.c >= o1), (c1 > o1) & (b.o >= c1) & (b.c <= o1)
    yield "candle", "a rising candle that swallows a falling one", up
    yield "candle", "a falling candle that swallows a rising one", down


def moments_of_the_year(b: Bars) -> Iterator[tuple]:
    # The 12 signals of S: the first day in the top or the lowest tenth of its own year.
    for name, signal in SIGNALS.items():
        place = own_place(signal.make(b))
        for word, there in (("highest", place > 0.9), ("lowest", place < 0.1)):
            first = there & ~there.shift(1, fill_value=False)
            yield "own year", f"{name} enters the {word} tenth of its own year", first


# --- conditions: in for as long as one is true -----------------------------------------------


def conditions(b: Bars) -> Iterator[tuple]:
    # L moving-average-trend, tactical-trend-10-month, trend-template; Brock and others 1992.
    pairs = [(1, k) for k in (10, 20, 50, 100, 200)] + [(5, 20), (10, 50), (20, 100), (50, 200)]
    for short, long in pairs:
        fast = "the close" if short == 1 else f"the {short}-day average"
        yield "trend", f"{fast} is above the {long}-day average", b.mean(short) > b.mean(long)
        yield "trend", f"{fast} is under the {long}-day average", b.mean(short) < b.mean(long)
    # L time-series-momentum, trend-three-speeds, intermediate-momentum; Moskowitz and others 2012.
    for k in (5, 10, 21, 63, 126, 252):
        yield "momentum", f"the price is higher than {k} days ago", b.back(k) > 0
        yield "momentum", f"the price is lower than {k} days ago", b.back(k) < 0
        yield "momentum", f"the rise over {k} days is larger than usual", b.size(k) > 1
        yield "momentum", f"the fall over {k} days is larger than usual", b.size(k) < -1
    near = b.c / b.c.rolling(YEAR, min_periods=126).max() - 1  # L 52-week-high
    for x in (0.03, 0.05, 0.10):
        yield "momentum", f"the close is within {x:.0%} of its year's high", near > -x
    for x in (0.10, 0.20):
        yield "momentum", f"the close is more than {x:.0%} under its year's high", near < -x
    # L low-volatility; Moreira and Muir 2017.
    for k in (10, 20, 60):
        place = own_place(b.swings(k))
        for x in (0.2, 0.33, 0.5):
            yield (
                "calm or wild",
                f"{k}-day swings are in the lowest {x:.0%} of their year",
                place < x,
            )
            yield (
                "calm or wild",
                f"{k}-day swings are in the highest {x:.0%} of their year",
                place > 1 - x,
            )
    # S money traded against its year; Lee and Swaminathan 2000.
    for k, long in ((5, 50), (20, 250)):
        ratio = b.v.rolling(k).mean() / b.v.rolling(long).mean()
        yield (
            "busy or quiet",
            f"{k}-day volume is over 1.2 times its {long}-day average",
            ratio > 1.2,
        )
        yield (
            "busy or quiet",
            f"{k}-day volume is under 0.8 times its {long}-day average",
            ratio < 0.8,
        )


# --- the calendar: about the next session, planned long before --------------------------------


def plan_for(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The sessions this market plans, from its first month to a year after its last bar.

    Those of the US exchanges when its bars keep to them; else each day of the week it trades on.
    Its first `PLAN_BARS` bars decide which: Toronto stands so near the line that later bars would
    move it across.
    """
    every = pd.date_range(days[0].replace(day=1), days[-1] + pd.Timedelta(days=400))
    planned, seen = planned_sessions(), days[:PLAN_BARS]
    ours = planned[(planned >= seen[0]) & (planned <= seen[-1])]
    if len(ours) and seen.isin(ours).mean() > SAME_PLAN and ours.isin(seen).mean() > SAME_PLAN:
        return planned[planned.isin(every)]
    count = np.bincount(seen.day_of_week, minlength=7)
    return every[(count > count.max() / 2)[every.day_of_week]]


def calendar(days: pd.DatetimeIndex) -> Iterator[Effect]:
    plan = plan_for(days)
    at = plan.searchsorted(days, side="right")  # the next planned session of each bar
    month = pd.Series(1, index=plan).groupby(plan.to_period("M"))
    place = month.cumcount().to_numpy()[at] + 1
    left = (month.transform("size") - month.cumcount()).to_numpy()[at] - 1
    next_day = plan[at]
    week, which = next_day.day_of_week.to_numpy(), next_day.month.to_numpy() - 1

    def during(family: str, words: str, on: np.ndarray) -> Effect:
        return Effect(family, words, np.asarray(on, dtype=bool), (0,))

    # L monday; French 1980; Gibbons and Hess 1981.
    for d in sorted(set(week)):
        yield Effect("weekday", f"every {DAY_NAMES[d]}", week == d, (1, 2, 3, 4))
    # L turn-of-the-month, month-end-bonds; Ariel 1987; Etula and others 2020.
    for a in range(6):
        for z in range(6):
            if 2 <= a + z <= 8:
                ends = [f"the last {a}"] * (a > 0) + [f"the first {z}"] * (z > 0)
                words = f"{' and '.join(ends)} sessions of each month"
                yield during("turn of the month", words, (left < a) | (place <= z))
    for start in range(3, 17, 2):
        for h in (5, 10):
            if start + h <= 21:
                words = f"sessions {start} to {start + h - 1} of each month"
                yield during("part of the month", words, (place >= start) & (place < start + h))
    # L halloween-effect, same-month-market; Bouman and Jacobsen 2002.
    for h in (1, 2, 3, 6):
        for m in range(12):
            names = dict.fromkeys((MONTH_NAMES[m], MONTH_NAMES[(m + h - 1) % 12]))
            yield during("months", f"each year in {' to '.join(names)}", (which - m) % 12 < h)
    # L option-expiry-week; Stivers and Sun 2013. The third Friday of a month.
    monday = next_day - pd.to_timedelta(week, unit="D")
    for shift, words in ((0, "the week of"), (7, "the week after"), (-7, "the week before")):
        friday = monday + pd.Timedelta(days=4 - shift)
        on = (friday.day >= 15) & (friday.day <= 21)
        yield during("expiry", f"{words} the monthly options expiry", on)
    # L before-a-holiday; Ariel 1990. A holiday is a weekday without a planned session.
    weekdays = pd.bdate_range(plan[0], plan[-1])
    shut = weekdays.difference(plan)
    after_next = plan[np.minimum(at + 1, len(plan) - 1)]
    before = shut.searchsorted(after_next) > shut.searchsorted(next_day)
    behind = shut.searchsorted(next_day) > shut.searchsorted(plan[np.maximum(at - 1, 0)])
    yield Effect("holiday", "the last session before a holiday", before, (1,))
    yield Effect("holiday", "the first session after a holiday", behind, (1, 2))


# --- all of them on one market ---------------------------------------------------------------


def effects(df: pd.DataFrame) -> Iterator[Effect]:
    b = Bars(df.reset_index(drop=True))
    for family, words, on in chain(
        moments_of_the_price(b), moments_of_the_day(b), moments_of_the_year(b)
    ):
        yield Effect(family, words, on.to_numpy(bool), HOLDS)
    for family, words, on in conditions(b):
        yield Effect(family, words, on.to_numpy(bool), (0,))
    yield from calendar(days_of(df))


def last_of(on: np.ndarray, hold: int) -> np.ndarray:
    """True for `hold` bars from each True one on."""
    total = np.concatenate([np.zeros(max(hold, 1), int), np.cumsum(on)])
    return total[max(hold, 1) :] > total[: len(on)]


def every_rule(df: pd.DataFrame) -> tuple[list[Rule], np.ndarray]:
    """The rules and their columns, bars down."""
    rules, columns = [], []
    for effect in effects(df):
        for hold in effect.holds:
            rules.append(Rule(effect.family, effect.words, hold))
            columns.append(last_of(effect.on, hold))
    return rules, np.column_stack(columns)


def one_rule(df: pd.DataFrame, words: str, hold: int) -> np.ndarray:
    """The column of one rule, for the script that the engine runs."""
    for effect in effects(df):
        if effect.words == words and hold in effect.holds:
            return last_of(effect.on, hold)
    raise ValueError(f"The list has no rule {words!r} with a hold of {hold} days.")
