"""Four known rules that live inside one day, as scripts for the terminal's own backtest.

Why it is built this way: each script takes its hours and its opening range from `sessions`, so a
clock change or a short day cannot shift it. Every decision is made on a completed bar and filled
at the next open; no position stays over the night. The night-against-day question needs no
script: `night_and_day` reads it from the sessions.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

_START = """from alpha_terminal.intraday.sessions import sessions
m = sessions(df, "30m")
day, inside, last = m["day"].to_numpy(), m["regular"].to_numpy(), m["last"].to_numpy()
"""
# One trade a day, held to the end of the session. `signal(i)` is 1, -1 or 0 at the close of bar i.
_ONE_A_DAY = """trades, entry, side, done = [], None, "", None
for i in range(len(m) - 1):
    if entry is not None:
        if last[i] or day[i + 1] != day[entry]:
            trades.append({"entry_i": entry, "exit_i": i + 1, "direction": side})
            entry = None
        continue
    same = inside[i] and inside[i + 1] and day[i + 1] == day[i]
    if same and day[i] != done and signal(i):
        entry, side, done = i + 1, "long" if signal(i) > 0 else "short", day[i]
"""
_OPENING = """close, high, low = (m[c].to_numpy() for c in ("close", "range_high", "range_low"))
def signal(i):
    return int(close[i] > high[i]) - int(close[i] < low[i])
"""
_REJECTION = """ends = m[m["regular"]].groupby("day")[["day_high", "day_low"]].last().shift(1)
top, bottom = (m["day"].map(ends[c]).to_numpy() for c in ("day_high", "day_low"))
high, low, close = (m[c].to_numpy() for c in ("high", "low", "close"))
def signal(i):
    return int(low[i] < bottom[i] < close[i]) - int(high[i] > top[i] > close[i])
"""
_VWAP = """away = float(params.get("away", 0.5))
ends = m[m["regular"]].groupby("day")[["day_high", "day_low"]].last()
usual = m["day"].map((ends["day_high"] - ends["day_low"]).rolling(14).mean().shift(1)).to_numpy()
gap = (m["close"] - m["vwap"]).to_numpy()
trades, entry, side = [], None, 0
for i in range(len(m) - 1):
    if entry is not None:
        if last[i] or day[i + 1] != day[entry] or side * gap[i] >= 0:
            name = "long" if side > 0 else "short"
            trades.append({"entry_i": entry, "exit_i": i + 1, "direction": name})
            entry = None
        continue
    same = inside[i] and inside[i + 1] and day[i + 1] == day[i]
    if same and abs(gap[i]) > away * usual[i]:
        entry, side = i + 1, 1 if gap[i] < 0 else -1
"""
_LAST_HALF = """close, before = m["close"].to_numpy(), m["prior_close"].to_numpy()
first = inside & m["minute"].eq(0).to_numpy()
trades, early = [], {}
for i in range(len(m) - 1):
    if first[i] and before[i] > 0:
        early[day[i]] = close[i] / before[i] - 1
    elif last[i] and early.get(day[i]):
        side = "long" if early[day[i]] > 0 else "short"
        trades.append({"entry_i": i, "exit_i": i + 1, "direction": side})
"""


@dataclass(frozen=True)
class DayIdea:
    rule: str
    source: str
    script: str
    markets: tuple[str, ...]


SCRIPTS: dict[str, DayIdea] = {
    "opening-range": DayIdea(
        "The first half-hour close above the high of the first half hour buys, below its low "
        "sells short; out at the end of the session.",
        "Zarattini and Aziz 2023, Can Day Trading Really Be Profitable? (SSRN 4416622) use five "
        "minutes, a stop and a target. Ours has neither.",
        _START + _OPENING + _ONE_A_DAY,
        ("SPY", "QQQ"),
    ),
    "vwap-return": DayIdea(
        "When the close is further from the session's VWAP than half the usual daily range, trade "
        "back towards it; out when it is reached or the session ends.",
        "A common trading rule. We know no paper that tests it.",
        _START + _VWAP,
        ("BTC/USD",),
    ),
    "rejection": DayIdea(
        "A bar that goes below yesterday's low and closes above it buys at the next open; the "
        "mirror at yesterday's high sells short; out at the end of the session.",
        "A common trading rule. We know no paper that tests it.",
        _START + _REJECTION + _ONE_A_DAY,
        ("SPY", "QQQ"),
    ),
    "last-half-hour": DayIdea(
        "The sign of the move from yesterday's close to 10:00 is traded in the last half hour.",
        "Gao, Han, Li and Zhou 2018, Market intraday momentum (Journal of Financial Economics "
        "129). They used the S&P 500 fund from 1993 to 2013.",
        _START + _LAST_HALF,
        ("SPY", "QQQ"),
    ),
}


def night_and_day(table: pd.DataFrame) -> pd.DataFrame:
    """From `sessions.day_table`: the night into each session and the session itself, in percent."""
    moves = pd.DataFrame(
        {
            "night": 100 * (table["open"] / table["prior_close"] - 1),
            "day": 100 * (table["close"] / table["open"] - 1),
        }
    )
    return moves.dropna()
