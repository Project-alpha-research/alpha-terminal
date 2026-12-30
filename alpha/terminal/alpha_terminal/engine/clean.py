"""The clean bars a test runs on: daily bars cleaned as on Home, each drop counted in the result.

Why it is built this way: a weekend stub bar, or a thin bar on a day the exchange was closed, is a
flat day inside the series (a fake zero return), and the unfinished bar carries a close that is not
final. Home drops them with `markets.bars.clean_daily_bars`, so the engine calls that one cleaner
and copies nothing. `prepare` runs once at the start of each outside call, and everything after it
(the window, the script, the ledger's data hash, the look-ahead check, the folds) sees only the
cleaned frame, so the three entry points cannot disagree and a script never sees a dropped bar. A
frame that loses every bar has nothing to test, so the call ends with what was dropped and what to
do. Bars at another hour are not moved to a day: which day is right depends on the file's time zone.

Daily is read from the bars (the median gap is exactly one day), because Monte Carlo and
walk-forward reach the engine with no label. Bars of another length lose only their unfinished last
bar; the other steps are rules about days.

`dividend_note` is here because it too says what the bars of a stock test hold. It goes by the name
alone and asks the terminal nothing, so it is also there on hourly bars and with no connection.
`contract_note` does the same for the contracts of a future, `contracts_note` for several markets,
`group_contracts` for a group of the library, `row_contracts` for a ledger row, `rows_contracts` for
several and `figures_contracts` for those of them that show a figure. `row_source` says of a row
where its bars came from.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime

import pandas as pd
from lse_terminal.backtest.contract import BacktestError, parse_run_pin

from alpha_terminal.bar_ends import bar_ends
from alpha_terminal.engine.ledger import main_sharpe
from alpha_terminal.engine.state import current, note
from alpha_terminal.markets.bars import clean_daily_bars, on_weekend
from alpha_terminal.markets.universe import classify
from alpha_terminal.markets.us_calendar import closed_weekdays
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

DAY_SECONDS = 86_400
# The cleaner's key, the suffix of the reading, and the plain words of what was dropped.
DROPS: tuple[tuple[str, str, str], ...] = (
    ("weekend", "Weekend", "weekend stub bar"),
    ("closed_day", "ClosedDay", "bar on a day the exchange was closed"),
    ("forming", "Forming", "unfinished bar"),
    ("misplaced", "Misplaced", "bar not stamped at 00:00 UTC"),
    ("duplicate", "Duplicate", "repeated day"),
    ("bad_close", "BadClose", "bar with a missing or zero close"),
)
UNKNOWN_CLASS = (
    "The market's class is not known, so its bars on weekends and on days the exchange was closed "
    "were kept."
)
STAMP_AT_MIDNIGHT = "Stamp each daily bar at 00:00 UTC of its day, then import the file again."
NO_BAR_LEFT = "No bar is left to test: choose data with more days."
DIVIDENDS_OUT = "Prices leave dividends out, for a strategy and for holding alike."
CONTRACTS_JOINED = (
    "How LSE joins one contract to the next is not known; a jump at a change of contract can be "
    "in these returns."
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


# The second seam (time); tests replace it.
clock: Callable[[], datetime] = _utc_now


def lookup(symbol: str) -> str | None:
    """The class of a market from the terminal, as Home reads it; None when it cannot be told."""
    try:
        return classify(TerminalApi(timeout=3.0), symbol)
    except (TerminalApiError, OSError):
        return None


def _is_daily(candles: pd.DataFrame | None) -> bool:
    if candles is None or len(candles) < 2:
        return False
    return float(candles["ts"].diff().median()) == DAY_SECONDS


def _plural(words: str, count: int) -> str:
    return words if count == 1 else re.sub(r"\b(bar|day)\b", r"\1s", words, count=1)


def drop_sentence(dropped: dict[str, int]) -> str:
    items = [
        f"{dropped[key]} {_plural(words, dropped[key])}"
        for key, _, words in DROPS
        if dropped.get(key)
    ]
    if not items:
        return ""
    return (
        "Dropped " + (", ".join(items[:-1]) + " and " if len(items) > 1 else "") + items[-1] + "."
    )


def file_source(note: str) -> str:
    """The first sentence of a note on bars, bare, when it is about a My Data file; else empty."""
    source = note.removeprefix("Data: ")
    return source.partition(". ")[0].rstrip(".") if source.startswith("My Data file") else ""


def row_source(row: Mapping) -> str:
    """Where a ledger row says its bars came from; empty when it does not say."""
    readings = row.get("readings") or {}
    told = row.get("data_source") or readings.get("alphaDataSource")
    # Older rows of Setup Lab hold it in the notes of their readings alone.
    return str(told or next(filter(None, map(file_source, readings.get("notes") or [])), ""))


def _from_my_data(bars: pd.DataFrame | None, source: str) -> bool:
    if not source and bars is not None:
        source = file_source(str(bars.attrs.get("note", "")))  # from `load_bars`
    return source.startswith("My Data file")


def dividend_note(symbol: str, bars: pd.DataFrame | None, source: str = "") -> str:
    """The sentence on dividends for a stock or a fund; empty for any other market."""
    name = symbol.upper()
    if not name or "/" in name or name.endswith(".F"):
        return ""
    if bars is not None and "dividend" in bars.columns:
        return ""
    # A file of the owner can hold anything; only our own long histories are known.
    if _from_my_data(bars, source) and not name.endswith("_LONG"):
        return ""
    return DIVIDENDS_OUT


def contract_note(symbol: str, bars: pd.DataFrame | None, source: str = "") -> str:
    """The sentence on the joining of contracts for a future; empty for any other market."""
    if not symbol.upper().endswith(".F") or _from_my_data(bars, source):
        return ""
    return CONTRACTS_JOINED


def contracts_note(symbols: Iterable[str]) -> str:
    """`contract_note` once for several markets; the caller leaves out those read from My Data."""
    return next(filter(None, (contract_note(symbol, None) for symbol in symbols)), "")


def group_contracts(group: str, symbols: Iterable[str]) -> str:
    """The sentence for a whole class of the library, or for these markets of any other group."""
    return CONTRACTS_JOINED if group == "futures" else contracts_note(symbols)


def row_contracts(row: Mapping) -> str:
    """The sentence when a ledger row read a future: one market, a pair, a list or the class."""
    if _from_my_data(None, row_source(row)):
        return ""
    name = str(row.get("market") or "").partition("|")[0]
    group = name.removeprefix("PANEL:")
    listed = (row.get("options") or {}).get("symbols")  # a list of many has no names in its market
    return group_contracts(group if group != name else "", listed or group.split("+"))


def rows_contracts(rows: Iterable[Mapping]) -> str:
    """`row_contracts` once for several ledger rows."""
    return next(filter(None, map(row_contracts, rows)), "")


def _has_figure(row: Mapping) -> bool:
    """Whether the row holds a Sharpe or the mean of a horizon; a run with an error has neither."""
    if row.get("error") or "error" in (row.get("labels") or []):
        return False
    horizons = ((row.get("readings") or {}).get("horizons") or {}).values()
    return main_sharpe(row)[0] is not None or any(one.get("mean") is not None for one in horizons)


def figures_contracts(rows: Iterable[Mapping]) -> str:
    """`rows_contracts` for an answer that shows kept figures: a row without one says nothing."""
    return rows_contracts(filter(_has_figure, rows))


def _without_unfinished(candles: pd.DataFrame | None) -> pd.DataFrame | None:
    """Bars that are not daily, without the last one when it has begun and has not ended."""
    if candles is None or len(candles) < 2:
        return candles  # the length of one bar alone is not known
    # A bar that starts after now has not begun, so it is not an unfinished one.
    now, starts = clock().timestamp(), candles["ts"]
    forming = (starts == starts.max()) & (starts <= now) & (bar_ends(starts) > now)
    count = int(forming.sum())
    if not count:
        return candles
    current().dropped = {"forming": count}
    note(drop_sentence(current().dropped))
    return candles[~forming].reset_index(drop=True)


def needs_class(days: pd.DatetimeIndex) -> bool:
    """Whether a bar stands on a day that only some classes of market trade on."""
    return bool(on_weekend(days).any() or closed_weekdays(days).any())


def prepare(candles: pd.DataFrame, symbol: str, script: str) -> pd.DataFrame:
    """The frame the call runs on, with the drops counted in the call state and noted once."""
    if not _is_daily(candles):
        return _without_unfinished(candles)
    current().daily = True
    name = symbol or (parse_run_pin(script) or {}).get("symbol") or ""
    stamps = pd.DatetimeIndex(pd.to_datetime(candles["ts"], unit="s"))
    class_counts = needs_class(stamps)
    asset_class = lookup(name) if class_counts and name else None
    indexed = candles.set_axis(stamps)
    cleaned = clean_daily_bars(indexed, asset_class or "", clock())
    current().dropped = {key: cleaned.dropped[key] for key, _, _ in DROPS}
    if cleaned.frame.empty:
        todo = STAMP_AT_MIDNIGHT if cleaned.dropped["misplaced"] else NO_BAR_LEFT
        raise BacktestError(f"{drop_sentence(cleaned.dropped)} {todo}")
    sentences = [drop_sentence(cleaned.dropped)]
    if class_counts and asset_class is None:
        sentences.append(UNKNOWN_CLASS)
    if any(sentences):
        note(" ".join(s for s in sentences if s))
    if not any(cleaned.dropped.values()):
        return candles
    return cleaned.frame[list(candles.columns)].reset_index(drop=True)
