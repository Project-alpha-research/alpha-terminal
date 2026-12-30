"""Which saved Setup Lab rules are True on the newest completed bar, as plain data.

Why it is built this way: the daily brief words the answer and Home draws it, so the rules run here
once a scan and both read the same list. A saved rule is the owner's own text, so it runs in the
engine under its time limit, as inner work: no ledger row and no new try, because nothing is tested.
The engine reports trades and not answers, so the script makes one trade, on a flat bar added after
the last one, when the rule is True on the newest completed bar. The rule never gets the added bar,
nor a bar after the day of the scan.

Every saved setup is looked at, because a match that is missed today is never told: tomorrow its bar
is not the newest. The bars of a market are read once for all setups on it. When the library lacks
the newest bar, because the source refused the market in this scan, the terminal is asked once more:
the setup is then read on the right bar, or it has an error that the owner is told.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from time import monotonic

import pandas as pd

from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.state import call
from alpha_terminal.follow.book import PROBLEMS, error_words
from alpha_terminal.follow.replay import with_flat_bar
from alpha_terminal.home.trading_days import last_day_traded
from alpha_terminal.ideas.saved import SETUP_LAB, load_ideas
from alpha_terminal.notes.market import class_of
from alpha_terminal.research.bars_store import BarsStoreError, rows_or_copy, stored_bars
from alpha_terminal.research.market_lists import in_group
from alpha_terminal.setup_lab.load import load_bars
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.text import day as day_text

# For all setups together, so that many rules that never end cannot hold the scan for a day. One
# such rule takes the engine's 120 seconds, so 20 of them fit.
SECONDS = 2400.0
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


def bars_of(
    api: TerminalApi, symbol: str, now: datetime, upto: pd.Timestamp | None = None
) -> pd.DataFrame:
    """The completed daily bars, from the bars library or else from the terminal.

    With `upto`, stored bars that end before the last day the market traded up to then are not
    enough, and the terminal is asked. Without it they are given as they are, for a caller that
    names the day of the newest bar beside its figure.
    """
    # A small stock's file can be a week old, and the caller needs its newest bar: read it fresh.
    held = next((row for row in in_group(rows_or_copy()[0]) if row["symbol"] == symbol), None)
    if held is not None:
        with contextlib.suppress(BarsStoreError):
            bars = stored_bars(symbol)
            due = None if upto is None else last_day_traded(upto, held.get("asset_class"))
            if due is None or bars["ts"].max() >= due.timestamp():
                return bars
    return load_bars(symbol, api=api, now=now)


@dataclass(frozen=True)
class _Market:
    """The bars of one market up to the day of the scan, and what its days say of a match."""

    with_flat: pd.DataFrame
    bar_day: str
    stale: bool
    enter_day: str


def _said(error: BaseException) -> str:
    # An error with no text of its own must still read as an error.
    return " ".join(error_words(error).split()) or type(error).__name__


def _market(api: TerminalApi, symbol: str, day: pd.Timestamp, now: datetime) -> _Market | str:
    """The market, or why it cannot be read: a market without an answer is not asked again."""
    try:
        bars, asset_class = bars_of(api, symbol, now, day), class_of(symbol, api)[0]
        bars = bars[bars["ts"] <= day.timestamp()]
        if bars.empty:
            raise BarsStoreError(f"There is no daily bar of {symbol} up to {day:%Y-%m-%d}.")
        with_flat = with_flat_bar(bars, asset_class, symbol)
    except PROBLEMS as error:
        return _said(error)
    newest = day_text(int(bars["ts"].iloc[-1]))
    stale = newest < f"{last_day_traded(day, asset_class):%Y-%m-%d}"
    return _Market(with_flat, newest, stale, day_text(int(with_flat["ts"].iloc[-1])))


def _matches(code: str, with_flat: pd.DataFrame, symbol: str) -> bool:
    script = f"{IMPORTS}{code}{ONE_TRADE_IF_TRUE}"
    with call("brief"):
        got = AlphaEngine().run(script, with_flat, symbol, "1d")
    return bool(got.trades)


def _read(idea: Mapping, market: _Market | str) -> SetupToday:
    who = {key: idea[key] for key in ("id", "name", "symbol", "run")}
    if isinstance(market, str):
        return SetupToday(**who, error=market)
    try:
        match = _matches(idea["code"], market.with_flat, idea["symbol"])
    except PROBLEMS as error:
        return SetupToday(**who, error=_said(error))
    return SetupToday(
        **who,
        bar_day=market.bar_day,
        match=match,
        stale=market.stale,
        enter_day=market.enter_day,
    )


def read_matches(
    api: TerminalApi, day: pd.Timestamp, now: datetime, *, seconds: float = SECONDS
) -> tuple[list[SetupToday], int]:
    """Every saved setup on its bars up to `day`, the newest first, and how many were not reached.

    The reading stops when `seconds` are used up. Raises `SavedIdeaError` when the file of ideas
    cannot be used.
    """
    started = monotonic()
    ideas = [idea for idea in load_ideas() if idea["kind"] == SETUP_LAB and idea.get("code")]
    ideas.sort(key=lambda idea: idea["saved_at"], reverse=True)
    markets: dict[str, _Market | str] = {}
    found: list[SetupToday] = []
    for idea in ideas:
        if monotonic() - started >= seconds:
            break
        symbol = idea["symbol"]
        if symbol not in markets:
            markets[symbol] = _market(api, symbol, day, now)
        found.append(_read(idea, markets[symbol]))
    return found, len(ideas) - len(found)
