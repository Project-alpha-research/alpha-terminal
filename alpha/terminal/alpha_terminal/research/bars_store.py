"""The bars library: the cleaned daily bars of many markets, on disk under our state folder.

Why it is built this way: research tools read many markets at once, and the terminal call is the
slow part, so it is made once a day and the answer is kept. Three rules hold:

1. Bars are cleaned once, by the Home cleaner (`home.bars.clean_daily_bars`).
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
"""

from __future__ import annotations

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

from alpha_terminal.engine.datastore import _write_atomically, frame_bytes
from alpha_terminal.home.bars import (
    BAD_CLOSE,
    DUPLICATE,
    MISPLACED,
    CleanBars,
    Pacer,
    clean_daily_bars,
    fetch_daily_bars,
)
from alpha_terminal.home.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research.market_lists import list_on as list_on  # read from here by callers
from alpha_terminal.research.market_lists import write_list
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

FOLDER = "bars"
INDEX_NAME = "index.json"
MIN_DAYS = 250
NOTE_LIMIT = 10
NEWEST_BARS = 40
WHOLE_READ_DAYS = 30
OFF_LIST_DAYS = 7
ENDED_ASK_DAYS = 30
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
class RefreshSummary:
    written: tuple[str, ...]
    skipped: tuple[str, ...]
    failed: Mapping[str, str]
    extended: tuple[str, ...] = ()  # the written markets that needed their newest bars only

    def reads(self) -> str:
        whole = len(self.written) - len(self.extended)
        return f"Bars library: {whole} markets read whole, {len(self.extended)} extended."

    def notes(self) -> list[str]:
        lines = [
            f"Bars library: wrote {len(self.written)} markets, "
            f"{len(self.skipped)} already current, {len(self.failed)} failed."
        ]
        named = list(self.failed.items())[:NOTE_LIMIT]
        lines += [f"{symbol}: not stored ({reason})." for symbol, reason in named]
        if len(self.failed) > NOTE_LIMIT:
            lines.append(f"{len(self.failed) - NOTE_LIMIT} more markets failed.")
        return lines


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


def index() -> list[dict]:
    """One row per market held, sorted by symbol."""
    path = state_dir() / FOLDER / INDEX_NAME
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


def listed() -> list[dict]:
    """The rows of `index` that were on the newest list; a row of before that field counts too."""
    rows = index()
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

    `markets` is the list of the day. The held markets that are not on it are read after it, each
    on its own day.
    """
    rows = {row["symbol"]: row for row in index()}
    write_list(today, markets)
    off_list = _off_list(rows, markets, today)
    pacer = pacer.at(CALLS_PER_MINUTE, rest_after=SLOW_CALL_SECONDS)
    # Midnight, so the answer does not depend on the hour the job runs.
    now = datetime.combine(today, time(0), UTC)
    written: list[str] = []
    skipped: list[str] = []
    failed: dict[str, str] = {}
    extended: list[str] = []
    try:
        for market in [*markets, *off_list]:
            symbol = market.symbol
            held = _held_bars(symbol)
            refreshed = _refreshed_on(rows.get(symbol))
            if held is not None and refreshed == today:
                skipped.append(symbol)
                continue
            grown = None
            cleaned = (known or {}).get(market)
            if cleaned is None:
                try:
                    if held is not None and refreshed and not _whole_due(symbol, refreshed, today):
                        faults = rows[symbol]["findings"]
                        newest = fetch_daily_bars(api, symbol, pacer, limit=NEWEST_BARS)
                        grown = _extended(held, faults, newest, market, now)
                    if grown is None:
                        raw = fetch_daily_bars(api, symbol, pacer)
                        cleaned = clean_daily_bars(raw, market.asset_class, now)
                except TerminalApiError as error:
                    if error.status is None:
                        raise  # the terminal is gone; the next market would fail the same way
                    failed[symbol] = str(error)
                    continue
            if grown is not None:
                cleaned = grown
                extended.append(symbol)
            elif cleaned.frame.empty:
                failed[symbol] = "LSE sent no daily bars"
                if symbol in rows:
                    rows[symbol]["ended"] = rows[symbol].get("last", "")
                continue
            elif held is not None:
                cleaned = _with_older(held, cleaned, market, now)
            _write_bars(symbol, cleaned.frame)
            rows[symbol] = _index_row(market, cleaned, today, rows.get(symbol))
            written.append(symbol)
    finally:
        _write_index(rows)
    return RefreshSummary(tuple(written), tuple(skipped), failed, tuple(extended))


def _off_list(rows: dict[str, dict], markets: Sequence[Market], today: date) -> list[Market]:
    """Stamp the rows of today's list with the day; give the other held markets due today."""
    on_list = {market.symbol for market in markets}
    due = []
    for symbol, row in rows.items():
        if symbol in on_list:
            row["listed"] = today.isoformat()
            continue
        if "listed" not in row:  # written before the field: read on a day means listed on that day
            refreshed = _refreshed_on(row)
            row["listed"] = refreshed.isoformat() if refreshed else ""
        every = ENDED_ASK_DAYS if row.get("ended") else OFF_LIST_DAYS
        turn = today.toordinal() % every == zlib.crc32(symbol.encode()) % every
        if turn and "asset_class" in row:
            due.append(Market(symbol, row["asset_class"]))
    return due


def _held_bars(symbol: str) -> pd.DataFrame | None:
    """The bars on disk, or None when the file is missing or cannot be read."""
    if not _file(symbol).exists():
        return None
    try:
        return _read_bars(symbol)
    except BarsStoreError:
        return None


def _refreshed_on(row: Mapping | None) -> date | None:
    """The day the index row was written, or None when the row is missing or cannot be used."""
    if row is None or not isinstance(row.get("findings"), int):
        return None
    try:
        return date.fromisoformat(row.get("refreshed_at"))
    except (TypeError, ValueError):
        return None


def _whole_due(symbol: str, refreshed: date, today: date) -> bool:
    """Has the market's day come since its last refresh? A day with no scan is not lost so."""
    # Not `hash`: Python changes it from one run to the next.
    offset = zlib.crc32(symbol.encode()) % WHOLE_READ_DAYS
    periods = [(day.toordinal() - offset) // WHOLE_READ_DAYS for day in (refreshed, today)]
    return periods[1] > periods[0]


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
    target = _file(symbol)
    payload = gzip.compress(frame_bytes(_with_ts(frame)), mtime=0)
    _write_atomically(target.parent, target, payload)


def _index_row(market: Market, cleaned: CleanBars, today: date, before: Mapping | None) -> dict:
    days = cleaned.frame.index
    last = f"{days[-1]:%Y-%m-%d}"
    return {
        "symbol": market.symbol,
        "asset_class": market.asset_class,
        "rows": len(days),
        "first": f"{days[0]:%Y-%m-%d}",
        "last": last,
        "refreshed_at": today.isoformat(),
        "findings": cleaned.findings,
        # A market without a row is new, and only the list of today brings one.
        "listed": before["listed"] if before else today.isoformat(),
        "ended": last if (today - days[-1].date()).days > ENDED_AFTER_DAYS else "",
    }


def _write_index(rows: Mapping[str, dict]) -> None:
    folder = state_dir() / FOLDER
    ordered = [rows[symbol] for symbol in sorted(rows)]
    payload = json.dumps({"markets": ordered}, indent=1).encode()
    _write_atomically(folder, folder / INDEX_NAME, payload)


def load_panel(
    asset_class: str | None = None,
    symbols: Sequence[str] | None = None,
    *,
    min_days: int = MIN_DAYS,
) -> ResearchPanel:
    held = {row["symbol"]: row for row in index()}
    asked = list(held) if symbols is None else list(dict.fromkeys(symbols))
    bars: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    short: list[str] = []
    for symbol in asked:
        row = held.get(symbol)
        if row is None:
            missing.append(symbol)
        elif asset_class is not None and row["asset_class"] != asset_class:
            continue
        elif row["rows"] < min_days:
            short.append(symbol)
        elif not _file(symbol).exists():
            missing.append(symbol)
        else:
            bars[symbol] = _read_bars(symbol)
    return ResearchPanel(
        **{name: _wide(bars, name) for name in _FIELDS},
        markets=tuple(Market(s, held[s]["asset_class"]) for s in bars),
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
