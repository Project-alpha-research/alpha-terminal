"""The daily bars of one market for a research call: from the bars library, else from the terminal.

The library file is read first because it is on disk and holds the same cleaned bars. A market the
library does not hold is asked of the running terminal, as Setup Lab does. `as_of` cuts the bars
before anything reads them, so a call for an earlier day sees that day's past and no more. A bar
with a price that cannot be used is left out and named: one bad bar must not withhold a result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.research.bars_store import index, load_panel
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.setup_lab.load import load_bars
from alpha_terminal.text import day

COLUMNS = ("open", "high", "low", "close", "volume")


def market_bars(symbol: str) -> pd.DataFrame:
    """Completed daily bars: `ts` in seconds, then open, high, low, close and volume."""
    if not any(row["symbol"] == symbol for row in index()):
        return load_bars(symbol)
    panel = load_panel(symbols=[symbol], min_days=0)
    if symbol in panel.missing:
        return load_bars(symbol)
    frame = pd.DataFrame({name: getattr(panel, name)[symbol] for name in COLUMNS})
    frame = frame[frame["close"].notna()]
    seconds = frame.index.as_unit("s").asi8
    frame = frame.reset_index(drop=True)
    frame.insert(0, "ts", seconds)
    return frame


def bars_until(df: pd.DataFrame, as_of: str | None) -> pd.DataFrame:
    """The bars up to and including the day `as_of` (YYYY-MM-DD); all of them when it is None."""
    if as_of is None:
        return df
    try:
        last = pd.Timestamp(as_of).timestamp()
    except ValueError:
        raise ResearchError(f"as_of must be a day such as 2025-06-30, not {as_of!r}.") from None
    kept = df[df["ts"].to_numpy(dtype=np.int64) <= last].reset_index(drop=True)
    if kept.empty:
        raise ResearchError(f"There are no bars on or before {as_of}.")
    return kept


def whole_bars(
    df: pd.DataFrame, symbol: str, columns: tuple[str, ...] = COLUMNS[:4]
) -> pd.DataFrame:
    """The bars whose prices in `columns` are all above zero; the note names the ones left out."""
    prices = df[list(columns)].to_numpy(float)
    good = (np.isfinite(prices) & (prices > 0)).all(axis=1)
    if good.all():
        return df
    if not good.any():
        raise ResearchError(f"No daily bar of {symbol} has a usable price.")
    days = [day(ts) for ts in df["ts"][~good]]
    shown = ", ".join(days[:3]) + (f" and {len(days) - 3} more" if len(days) > 3 else "")
    word = "bar" if len(days) == 1 else "bars"
    kept = df[good].reset_index(drop=True)
    note = f"Left out: {len(days)} {word} with a missing or zero price ({shown})."
    kept.attrs["note"] = f"{df.attrs.get('note', '')} {note}".strip()
    return kept
