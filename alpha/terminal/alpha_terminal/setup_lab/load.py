"""The daily bars of one market, cleaned as Home cleans them, in the shape a rule reads.

The columns and the fresh RangeIndex are those of the engine's `df`, so one rule works in a
backtest and here.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from alpha_terminal.engine.clean import UNKNOWN_CLASS, WEEKEND_DROPPED, drop_sentence
from alpha_terminal.home.bars import Pacer, clean_daily_bars, fetch_daily_bars
from alpha_terminal.home.universe import classify
from alpha_terminal.terminal_api import TerminalApi


class SetupLabError(ValueError):
    """Setup Lab cannot answer; the message is a plain sentence that says what to change."""


def load_bars(
    symbol: str, *, api: TerminalApi | None = None, now: datetime | None = None
) -> pd.DataFrame:
    """Completed daily bars of `symbol`; `attrs["note"]` says which bars were dropped."""
    api = api or TerminalApi()
    raw = fetch_daily_bars(api, symbol, Pacer())
    found = classify(api, symbol)
    cleaned = clean_daily_bars(
        raw, found if found in WEEKEND_DROPPED else "", now or datetime.now(UTC)
    )
    if cleaned.frame.empty:
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")
    bars = cleaned.frame.reset_index(drop=True)
    bars.insert(0, "ts", cleaned.frame.index.as_unit("s").asi8)
    note = [drop_sentence(cleaned.dropped)]
    if found is None and bool((raw.index.day_of_week >= 5).any()):
        note.append(UNKNOWN_CLASS)
    bars.attrs["note"] = " ".join(s for s in note if s)
    return bars
