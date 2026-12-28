"""What the library's scripts share: from an answer per bar to a list of trades, long or cash.

Why it is built this way: a record holds the idea in a few lines, and the bookkeeping that every
script needs is written and tested once. The engine sizes a trade from free cash or takes a fixed
`qty`; it knows no "half invested". So a part position is made of equal steps, and each step is a
trade of its own with the size it had at its entry. A step is never cut in two later: a size that
changed after the entry would look like a script that reads the future.

Every value at bar i decides a fill at the open of bar i + 1.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import load_long
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars

DAY_SECONDS = 86_400
# Two sources of one market need not start on the same day; a month apart is another history.
SAME_START = 31 * DAY_SECONDS
OLDEST = 7 * DAY_SECONDS
SMALL = 1e-9


def in_out(inside: Sequence[bool]) -> list[dict]:
    """One whole-account trade for each stretch of True; a trade still open ends at the last bar."""
    trades: list[dict] = []
    entry, last = None, len(inside) - 1
    for i in range(last):
        if inside[i] and entry is None:
            entry = i + 1
        elif not inside[i] and entry is not None:
            trades.append({"entry_i": entry, "exit_i": i + 1})
            entry = None
    if entry is not None and entry < last:
        trades.append({"entry_i": entry, "exit_i": last})
    return trades


def step_trades(
    df: pd.DataFrame,
    target: Sequence[float],
    *,
    steps: int = 10,
    commission_pct: float = 0.10,
    capital: float = 100_000.0,
) -> list[dict]:
    """Hold `target` (0 to 1 of the account, one value per bar) in `steps` equal steps.

    A step is bought or sold only when the target is a whole step away, so small moves cost
    nothing. The newest step is sold first. `commission_pct` and `capital` are used for the sizes
    alone and are the engine's defaults; the engine charges its own commission.
    """
    opens = df["open"].to_numpy(dtype="float64")
    wanted = np.nan_to_num(np.asarray(target, dtype="float64"), nan=0.0).clip(0.0, 1.0) * steps
    rate, cash, last = commission_pct / 100.0, capital, len(df) - 1
    held: list[tuple[int, float]] = []  # (entry bar, shares), the oldest first
    trades: list[dict] = []
    for i in range(last):
        price, bar = opens[i + 1], i + 1
        while len(held) - wanted[i] >= 1.0 - SMALL:
            entry, qty = held.pop()
            cash += qty * price * (1.0 - rate)
            trades.append({"entry_i": entry, "exit_i": bar, "qty": qty})
        while wanted[i] - len(held) >= 1.0 - SMALL and bar < last:
            in_market = sum(qty for _, qty in held) * price
            equity = cash + in_market
            money = min(equity / steps, cash / (1.0 + rate))
            if money < 0.01 * equity / steps:
                break
            held.append((bar, money / price))
            cash -= money * (1.0 + rate)
    trades += [{"entry_i": entry, "exit_i": last, "qty": qty} for entry, qty in held]
    return sorted(trades, key=lambda t: (t["entry_i"], t["exit_i"]))


def hold_after(close: Sequence[float], enter: Sequence[bool], floor: Sequence[float]) -> np.ndarray:
    """True from a bar with `enter` until a close at or under the trailing stop.

    The stop is the highest `floor` from the entry bar to the bar before, so it never falls.
    """
    inside = np.zeros(len(close), dtype=bool)
    stop = None
    for i in range(len(close)):
        if stop is None:
            if enter[i] and np.isfinite(floor[i]):
                inside[i], stop = True, floor[i]
        elif close[i] <= stop:
            stop = None
        else:
            inside[i], stop = True, np.fmax(stop, floor[i])
    return inside


def forecast_change(forecast: pd.Series, bars: int = 10) -> pd.Series:
    """How much a forecast moved over the last `bars` bars; a constant forecast gives 0."""
    return forecast - forecast.shift(bars)


def closes_of(symbol: str, df: pd.DataFrame) -> pd.Series:
    """Another market's closes on the bars of `df`: the newest one, at most a week old.

    It reads the source that `df` came from: the bars library when that goes back as far, else the
    long files on this computer. A daily close of the same day is known at the same moment; on
    shorter bars it would be a look into the evening, so those are not accepted.
    """
    if df["ts"].diff().median() < DAY_SECONDS:
        raise LocalDataError(
            f"This idea reads the daily close of {symbol}, so it needs daily bars."
        )
    found: list[pd.DataFrame] = []
    for read in (stored_bars, load_long):
        try:
            found.append(read(symbol))
        except (BarsStoreError, LocalDataError):
            continue
    if not found:
        raise LocalDataError(
            f"This idea also reads {symbol}, and no bars of it are on this computer."
        )
    start = int(df["ts"].iloc[0])
    reaches = [bars for bars in found if int(bars["ts"].iloc[0]) <= start + SAME_START]
    other = (reaches or found[-1:])[0][["ts", "close"]]
    left = df[["ts"]].astype("int64")
    joined = pd.merge_asof(left, other.astype({"ts": "int64"}), on="ts", tolerance=OLDEST)
    return pd.Series(joined["close"].to_numpy(), index=df.index)
