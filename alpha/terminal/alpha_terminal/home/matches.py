"""Which saved Setup Lab rules are True on the newest completed bar, as plain data.

Why it is built this way: the daily brief words the answer and Home draws it, so the rules run here
once a scan and both read the same list. A saved rule is the owner's own text, so it runs in the
engine under its time limit, as inner work: no ledger row and no new try, because nothing is tested.
The engine reports trades and not answers, so the script makes one trade, on a flat bar added after
the last one, when the rule is True on the newest completed bar. The rule never gets the added bar,
nor a bar after the day of the scan.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.follow.book import PROBLEMS, error_words
from alpha_terminal.follow.replay import with_flat_bar
from alpha_terminal.home.bars import last_day_traded
from alpha_terminal.ideas.saved import SETUP_LAB, load_ideas
from alpha_terminal.notes.market import class_of
from alpha_terminal.research.bars_store import BarsStoreError, rows_or_copy, stored_bars
from alpha_terminal.research.market_lists import in_group
from alpha_terminal.setup_lab.load import load_bars
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import day as day_text

MAX_IDEAS = 20
IMPORTS = "import numpy as np\nimport pandas as pd\n"
ONE_TRADE_IF_TRUE = """
_seen = rule(df.iloc[:-1].copy())
trades = [{"entry_i": len(df) - 1, "exit_i": len(df) - 1}] if bool(_seen[len(df) - 2]) else []
"""


@dataclass(frozen=True)
class SetupToday:
    """One saved setup on its newest bar; with an `error` its days and flags say nothing."""

    id: str
    name: str
    symbol: str
    run: int
    bar_day: str = ""
    match: bool = False
    stale: bool = False  # its market has traded since the newest bar
    error: str = ""
    enter_day: str = ""  # the next day after `bar_day` that its market is planned to trade


def bars_of(api: TerminalApi, symbol: str, now: datetime) -> pd.DataFrame:
    """The completed daily bars, from the bars library or else from the terminal."""
    # A small stock's file can be a week old, and the caller needs its newest bar: read it fresh.
    if any(row["symbol"] == symbol for row in in_group(rows_or_copy()[0])):
        with contextlib.suppress(BarsStoreError):
            return stored_bars(symbol)
    return load_bars(symbol, api=api, now=now)


def _matches(code: str, with_flat: pd.DataFrame, symbol: str) -> bool:
    script = f"{IMPORTS}{code}{ONE_TRADE_IF_TRUE}"
    with call("brief"):
        got = AlphaEngine().run(script, with_flat, symbol, "1d")
    return bool(got.trades)


def _read(api: TerminalApi, idea: Mapping, day: pd.Timestamp, now: datetime) -> SetupToday:
    symbol = idea["symbol"]
    who = {"id": idea["id"], "name": idea["name"], "symbol": symbol, "run": idea["run"]}
    try:
        bars, asset_class = bars_of(api, symbol, now), class_of(symbol, api)[0]
        bars = bars[bars["ts"] <= day.timestamp()]
        if bars.empty:
            raise BarsStoreError(f"There is no daily bar of {symbol} up to {day:%Y-%m-%d}.")
        with_flat = with_flat_bar(bars, asset_class)
        match = _matches(idea["code"], with_flat, symbol)
    except PROBLEMS as error:
        # An error with no text of its own must still read as an error.
        said = " ".join(error_words(error).split()) or type(error).__name__
        return SetupToday(**who, error=said)
    newest = day_text(int(bars["ts"].iloc[-1]))
    stale = newest < f"{last_day_traded(day, asset_class):%Y-%m-%d}"
    enter = day_text(int(with_flat["ts"].iloc[-1]))
    return SetupToday(**who, bar_day=newest, match=match, stale=stale, enter_day=enter)


def read_matches(
    api: TerminalApi, day: pd.Timestamp, now: datetime
) -> tuple[list[SetupToday], int]:
    """The newest saved setups on their bars up to `day`, and how many older ones are left out.

    Raises `SavedIdeaError` when the file of ideas cannot be used.
    """
    ideas = [idea for idea in load_ideas() if idea["kind"] == SETUP_LAB and idea.get("code")]
    ideas.sort(key=lambda idea: idea["saved_at"], reverse=True)
    found = [_read(api, idea, day, now) for idea in ideas[:MAX_IDEAS]]
    return found, len(ideas) - len(found)
