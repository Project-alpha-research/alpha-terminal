"""The bars library: the cleaned daily bars of many markets, on disk under our state folder.

Why it is built this way: research tools read many markets at once, and the terminal call is the
slow part, so it is made once a day and the answer is kept. A market whose newest bar had not come
yet is asked again when the scan runs again on that day. Three rules hold:

1. Bars are cleaned once, by the one cleaner (`markets.bars.clean_daily_bars`).
2. A market with no bar on a day keeps NaN; nothing is forward-filled.
3. Every file is written atomically, so a reader never sees half a file.

The refresh is light, because the owner's pages and the demo account use the same terminal while it
runs. A market already held is asked for its newest bars only. When they agree with the file, the
file is extended; when they do not (a split moved the old levels, or the file lacks a day inside its
span), the whole history is read again.
Once in 30 days each market is read whole anyway, to find an old correction by the vendor. The
vendor's history window rolls, so the file keeps the bars that have left it.

A market never leaves the library. One that is no longer on the day's list is read once a week, so
its file does not look as if the market had ended; one that did end keeps its file and says so.

A small stock (`research.universe`) is read once a week too, so its bars can be a week old. A caller
that does not ask for the group `small` therefore never gets one.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from alpha_terminal.engine.datastore import frame_bytes
from alpha_terminal.files import write_whole
from alpha_terminal.home.trading_days import last_day_traded
from alpha_terminal.markets.bars import (
    BAD_CLOSE,
    DUPLICATE,
    MISPLACED,
    CleanBars,
    Pacer,
    clean_daily_bars,
    count_slow,
    fetch_daily_bars,
)
from alpha_terminal.markets.universe import DAILY, SMALL, Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.market_lists import (
    due_today,
    group_field,
    in_group,
    refreshed_on,
    refused_again,
    whole_due,
    write_list,
)
from alpha_terminal.research.market_lists import list_on as list_on  # read from here by callers
from alpha_terminal.research.refresh_summary import RefreshSummary
from alpha_terminal.research.small_stocks import end_together
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

FOLDER = "bars"
INDEX_NAME = "index.json"
INDEX_COPY = "index-copy.json"
MIN_DAYS = 250
NEWEST_BARS = 40
# A market whose newest bar is older than this many days has ended; a long holiday is shorter.
ENDED_AFTER_DAYS = 10
# Below Home's rate, and with a rest after a slow call: this part is long and nobody waits for it.
CALLS_PER_MINUTE = 25
SLOW_CALL_SECONDS = 5.0
SAME = 1e-9
# Faults the cleaner removes. The bars on disk no longer show them, so they are carried over.
_REMOVED_FAULTS = DUPLICATE | MISPLACED | BAD_CLOSE
_FIELDS = ("open", "high", "low", "close", "volume")


class BarsStoreError(RuntimeError):
    """The library cannot be read."""


@dataclass(frozen=True)
class ResearchPanel:
    """Wide frames on the union of the markets' days, one column per market."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    markets: tuple[Market, ...]
    missing: tuple[str, ...]
    short: tuple[str, ...]


def index(group: str = DAILY) -> list[dict]:
    """One row per market held of this group, sorted by symbol."""
    return in_group(_all_rows(INDEX_NAME), group)


def _all_rows(name: str) -> list[dict]:
    path = state_dir() / FOLDER / name
    if not path.exists():
        return []
    damaged = BarsStoreError(
        f"The bars library index cannot be read: {path}. Run alpha-terminal scan to write it again."
    )
    try:
        document = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise damaged from error
    rows = document.get("markets") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        raise damaged
    # A row without a symbol names no market; the next scan reads that market whole.
    rows = [row for row in rows if isinstance(row, dict) and isinstance(row.get("symbol"), str)]
    return sorted(rows, key=lambda row: row["symbol"])


def rows_or_copy() -> tuple[list[dict], bool]:
    """The rows of the index, small stocks too, or those of its copy, and whether it is damaged."""
    for name in (INDEX_NAME, INDEX_COPY):
        with contextlib.suppress(BarsStoreError):
            return _all_rows(name), name == INDEX_COPY
    return [], True


def listed(rows: Sequence[dict] | None = None, group: str = DAILY) -> list[dict]:
    """The rows of `index` that were on the newest list; a row of before that field counts too."""
    rows = in_group(_all_rows(INDEX_NAME) if rows is None else rows, group)
    newest = max((row["listed"] for row in rows if "listed" in row), default=None)
    return [row for row in rows if row.get("listed", newest) == newest]


def refresh(
    api: TerminalApi,
    markets: Sequence[Market],
    pacer: Pacer,
    *,
    today: date,
    known: Mapping[Market, CleanBars] | None = None,
) -> RefreshSummary:
    """Store each market's bars up to the day before `today`; `known` saves a second call.

    `markets` is the list of the day. A small stock, and a held market that is not on the list, is
    read on its own day of the week only.
    """
    found, damaged = rows_or_copy()
    # The copy keeps the markets that left the list; without a day of reading each is read whole.
    rows = {row["symbol"]: row | ({"refreshed_at": ""} if damaged else {}) for row in found}
    write_list(today, markets)
    due = due_today(rows, markets, today)
    pacer = pacer.at(CALLS_PER_MINUTE, rest_after=SLOW_CALL_SECONDS)
    # Midnight, so the answer does not depend on the hour the job runs.
    now = datetime.combine(today, time(0), UTC)
    written: list[str] = []
    skipped: list[str] = []
    failed: dict[str, str] = {}
    extended: list[str] = []
    slow = 0
    try:
        for market in due:
            symbol = market.symbol
            held = _held_bars(symbol)
            refreshed = refreshed_on(rows.get(symbol))
            if refreshed == today and held is not None and _is_current(held, market, today):
                skipped.append(symbol)
                continue
            grown = None
            cleaned = (known or {}).get(market)
            if cleaned is None:
                try:
                    if held is not None and refreshed and not whole_due(symbol, refreshed, today):
                        faults = rows[symbol]["findings"]
                        newest = fetch_daily_bars(api, symbol, pacer, limit=NEWEST_BARS)
                        grown = _extended(held, faults, newest, market, now)
                    if grown is None:
                        raw = fetch_daily_bars(api, symbol, pacer)
                        cleaned = clean_daily_bars(raw, market.asset_class, now)
                    slow = 0
                except TerminalApiError as error:
                    slow = count_slow(error, slow)
                    failed[symbol] = str(error)
                    # Only a 404 says that LSE no longer knows it; another error can pass by itself.
                    if 404 in (error.status, error.source_status):
                        _mark_ended(rows.get(symbol), held, today)
                    continue
            if grown is not None:
                cleaned = grown
                extended.append(symbol)
            elif cleaned.frame.empty:
                failed[symbol] = "LSE sent no daily bars"
                _mark_ended(rows.get(symbol), held, today)
                continue
            elif held is not None:
                cleaned = _with_older(held, cleaned, market, now)
            _write_bars(symbol, cleaned.frame)
            rows[symbol] = _index_row(market, cleaned, today, rows.get(symbol))
            written.append(symbol)
    finally:
        _write_index(rows)
    small = [market.symbol in rows for market in markets if market.group == SMALL]
    counts = (sum(small), len(small))
    return RefreshSummary(tuple(written), tuple(skipped), failed, tuple(extended), damaged, counts)


def _held_bars(symbol: str) -> pd.DataFrame | None:
    """The bars on disk, or None when the file is missing or cannot be read."""
    try:
        return _read_bars(symbol)
    except BarsStoreError:
        return None


def _is_current(held: pd.DataFrame, market: Market, today: date) -> bool:
    """Does the file hold the newest bar there can be, or has its market ended?"""
    due = last_day_traded(pd.Timestamp(today) - pd.Timedelta(days=1), market.asset_class)
    return bool(_ended(held.index, today)) or held.index.max() >= due


def _same(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    fields = list(_FIELDS)
    return np.allclose(left[fields], right[fields], rtol=SAME, atol=0, equal_nan=True)


def _extended(
    held: pd.DataFrame, faults: int, raw: pd.DataFrame, market: Market, now: datetime
) -> CleanBars | None:
    """The held bars with the newest ones added, or None when the two do not agree."""
    newest = clean_daily_bars(raw, market.asset_class, now)
    shared = held.index.intersection(newest.frame.index)
    if shared.empty or not _same(held.loc[shared], newest.frame.loc[shared]):
        return None
    # A file cleaned with an older rule lacks days all through it, not only among the newest bars.
    days = newest.frame.index
    inside = days[(days >= held.index[0]) & (days <= held.index[-1])]
    if len(inside) > len(shared):
        return None
    joined = _joined(held, newest, market, now)
    return replace(joined, findings=joined.findings | faults & _REMOVED_FAULTS)


def _with_older(held: pd.DataFrame, whole: CleanBars, market: Market, now: datetime) -> CleanBars:
    """A whole read, with the held bars from before the vendor's window in front of it."""
    first = whole.frame.index[:1]
    older = held[held.index < first[0]]
    # The window's first bar shows whether the older bars are still at today's price level. After a
    # split they are not, and nothing gives them again: joined, they would show a false jump.
    if older.empty or first[0] not in held.index or not _same(held.loc[first], whole.frame[:1]):
        return whole
    return _joined(older, whole, market, now)


def _joined(held: pd.DataFrame, newer: CleanBars, market: Market, now: datetime) -> CleanBars:
    """One history; the cleaner looks at all of it again, for holes, jumps and its length."""
    kept = held[~held.index.isin(newer.frame.index)]
    joined = clean_daily_bars(pd.concat([kept, newer.frame]), market.asset_class, now)
    return replace(joined, findings=joined.findings | newer.findings & _REMOVED_FAULTS)


def _file(symbol: str) -> Path:
    return state_dir() / FOLDER / f"{quote(symbol, safe='')}.csv.gz"


def _with_ts(frame: pd.DataFrame) -> pd.DataFrame:
    table = frame[list(_FIELDS)].reset_index(drop=True)
    table.insert(0, "ts", (frame.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1))
    return table


def _write_bars(symbol: str, frame: pd.DataFrame) -> None:
    write_whole(_file(symbol), gzip.compress(frame_bytes(_with_ts(frame)), mtime=0))


def _ended(days: pd.DatetimeIndex, today: date) -> str:
    """The last of the days a market has bars on, when it is too long ago; empty when it is not."""
    if days.empty or (today - days[-1].date()).days <= ENDED_AFTER_DAYS:
        return ""
    return f"{days[-1]:%Y-%m-%d}"


def _mark_ended(row: dict | None, held: pd.DataFrame | None, today: date) -> None:
    """For a market LSE gave no bars of: one such answer alone ends no market that still trades."""
    if row is None or not refused_again(row, today) or held is None:
        return
    if last := _ended(held.index, today):
        row["ended"] = last


def _index_row(market: Market, cleaned: CleanBars, today: date, before: Mapping | None) -> dict:
    days = cleaned.frame.index
    return {
        "symbol": market.symbol,
        "asset_class": market.asset_class,
        "rows": len(days),
        "first": f"{days[0]:%Y-%m-%d}",
        "last": f"{days[-1]:%Y-%m-%d}",
        "refreshed_at": today.isoformat(),
        "findings": cleaned.findings,
        # A market without a row is new, and only the list of today brings one.
        "listed": before["listed"] if before else today.isoformat(),
        "ended": _ended(days, today),
        "refused": "",  # the day of the first refusal since this good answer
        **group_field(market),
    }


def _write_index(rows: Mapping[str, dict]) -> None:
    ordered = [rows[symbol] for symbol in sorted(rows)]
    payload = json.dumps({"markets": ordered}, indent=1).encode()
    for name in (INDEX_NAME, INDEX_COPY):
        write_whole(state_dir() / FOLDER / name, payload)


def load_panel(
    asset_class: str | None = None,
    symbols: Sequence[str] | None = None,
    *,
    min_days: int = MIN_DAYS,
) -> ResearchPanel:
    """The held markets of one class, or of the group `small`, which end together."""
    group = SMALL if asset_class == SMALL else DAILY
    held = {row["symbol"]: row for row in index(group)}
    asked = list(held) if symbols is None else list(dict.fromkeys(symbols))
    bars: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    short: list[str] = []
    for symbol in asked:
        row = held.get(symbol)
        if row is None:
            missing.append(symbol)
        elif asset_class not in (None, SMALL, row["asset_class"]):
            continue
        elif row["rows"] < min_days:
            short.append(symbol)
        elif not _file(symbol).exists():
            missing.append(symbol)
        else:
            bars[symbol] = _read_bars(symbol)
    if group == SMALL:
        bars = end_together(bars, [symbol for symbol in bars if not held[symbol].get("ended")])
    return ResearchPanel(
        **{name: _wide(bars, name) for name in _FIELDS},
        markets=tuple(Market(s, held[s]["asset_class"], group) for s in bars),
        missing=tuple(missing),
        short=tuple(short),
    )


def stored_bars(symbol: str) -> pd.DataFrame:
    """One market's bars in the shape of `setup_lab.load_bars`: `ts` in seconds, a RangeIndex."""
    return _with_ts(_read_bars(symbol))


def _read_bars(symbol: str) -> pd.DataFrame:
    try:
        table = pd.read_csv(_file(symbol))
        table.index = pd.to_datetime(table.pop("ts"), unit="s").rename(None)
        return table[list(_FIELDS)].astype(float)
    # KeyError: a column is missing. ValueError: a cell or the table is not what pandas can parse.
    except (
        FileNotFoundError,
        gzip.BadGzipFile,
        zlib.error,
        EOFError,
        KeyError,
        ValueError,
    ) as error:
        raise BarsStoreError(
            f"The bars file for {symbol} cannot be read. Run alpha-terminal scan to write it again."
        ) from error


def count_stopped(close: pd.DataFrame) -> int:
    """How many markets of a panel are marked as ended, on a day that the panel reaches."""
    last = f"{close.index[-1]:%Y-%m-%d}"
    ended = {row["symbol"]: row.get("ended") for row in rows_or_copy()[0]}
    return sum(bool(ended.get(symbol)) and ended[symbol] <= last for symbol in close.columns)


def _wide(bars: Mapping[str, pd.DataFrame], name: str) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame(index=pd.DatetimeIndex([]))
    columns = {symbol: frame[name] for symbol, frame in bars.items()}
    return pd.concat(columns, axis=1, sort=True)


def library_frame() -> pd.DataFrame | None:
    """One row for the Home status line: how many markets, at the last day held."""
    rows = index()
    if not rows:
        return None
    last = pd.Timestamp(max(row["last"] for row in rows))
    return pd.DataFrame({"markets": [float(len(rows))]}, index=pd.DatetimeIndex([last]))
